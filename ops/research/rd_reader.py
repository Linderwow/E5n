import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5n_paths as PATHS
import e5b_lab as L
import e5c_fast as C
import e5u_bandml as UB
import e5s_lab as S
import e5a_funds as FU
import db_events as DE
from e5b_lab import G
X = L.X; ND = L.ND
OUT = os.path.join(HERE, 'RD_RESULTS.txt'); CACHE = os.path.join(PATHS.CACHE, 'rd_cols.parquet'); LINES = []
SHIFTS = (1, 2, 3, 5, 8); HALVES = ((2018, 2021), (2022, 2026)); BAR_R, BAR_D = 0.60, 0.65
MEGA = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'NFLX']
SIGNED = ('bk_r5', 'bk_r15', 'bk_ro', 'tlt_r15', 'hyg_r15', 'uup_r15', 'smh_r5', 'smh_r15', 'smh_ro')
CENTRED = ('up5', 'up15', 'upv5', 'upv15', 'lev15', 'levo'); AGAINST = ('vx_r5', 'vx_r15', 'vx_ro'); PLAIN = ('disp5', 'qsz5')


def say(s=''):
    print(s, flush=True); LINES.append(s)


def grid_cols():
    if os.path.exists(CACHE): return pd.read_parquet(CACHE)
    syms = sorted({f.split('_')[0] for f in os.listdir(S.STOCKS) if f.endswith('.parquet')} - {'QQQ'})
    agg, _, used, n5 = S.stock_features(syms, min_n=30); x1, x2 = FU.features()
    g = pd.concat([agg, x1, x2], axis=1); g['nstk'] = n5; g.to_parquet(CACHE)
    return g


def index_file(name, col):
    v = pd.read_csv(os.path.join(PATHS.WEB, name + '_History.csv')); t = pd.to_datetime(v.DATE, format='%m/%d/%Y').values.astype('datetime64[D]')
    c = pd.to_numeric(v[col], errors='coerce').values.astype(float); ok = np.isfinite(c); o = np.argsort(t[ok], kind='stable')
    return t[ok][o], c[ok][o]


def before(t, c, days, back=0):
    j = np.searchsorted(t, days, side='left') - 1 - back; ok = j >= 0; j = np.clip(j, 0, None)
    age = (days - t[j]).astype('timedelta64[D]').astype(float)
    return np.where(ok & (age <= 7 + 2 * back), c[j], np.nan)


def day_cols(M):
    days = M.dates.values.astype('datetime64[D]'); I = {k: index_file(k, 'VVIX' if k == 'VVIX' else 'CLOSE') for k in ('VIX', 'VIX9D', 'VIX3M', 'VVIX', 'VXN')}
    vix = before(*I['VIX'], days); out = {'vix': vix, 'vix9': before(*I['VIX9D'], days) / vix, 'vix3': vix / before(*I['VIX3M'], days), 'vvix': before(*I['VVIX'], days),
                                          'vxn': before(*I['VXN'], days) / vix, 'dvix1': vix - before(*I['VIX'], days, 1), 'dvix5': vix - before(*I['VIX'], days, 5)}
    t, c = I['VIX']; j = np.searchsorted(t, days); same = np.where((j < len(t)) & (t[np.clip(j, 0, len(t) - 1)] == days), c[np.clip(j, 0, len(t) - 1)], np.nan) - vix
    ret = M.exit / M.o930 - 1; m = np.isfinite(same) & np.isfinite(ret) & np.isfinite(out['dvix1'])
    c_now = float(np.corrcoef(same[m], ret[m])[0, 1]); c_lag = float(np.corrcoef(out['dvix1'][m], ret[m])[0, 1])
    assert c_now < -0.3 and abs(c_lag) < 0.15, ('volatility file alignment', c_now, c_lag)
    cal = DE.calendars(); num = np.array([DE.dnum(d) for d in M.dates]); yr = M.dates.year.values; full = (yr >= 2013) & (yr <= 2025); counts = {}
    for k, lo, hi in (('fomc', 6, 9), ('bls', 26, 37), ('ism', 9, 12), ('auc', 18, 26)):
        f = np.isin(num, list(cal[k])).astype(float); out[k] = f; per = pd.Series(f[full]).groupby(yr[full]).sum(); counts[k] = (int(per.min()), int(per.max()))
        assert per.min() >= lo and per.max() <= hi, ('event count', k, per.min(), per.max())
    out['dow'] = M.dates.weekday.values.astype(float); out['opex'] = ((M.dates.weekday.values == 4) & (M.dates.day.values >= 15) & (M.dates.day.values <= 21)).astype(float)
    e = pd.read_csv(os.path.join(PATHS.WEB, 'earn_calendar.csv')); e['symbol'] = e.symbol.replace({'GOOG': 'GOOGL', 'FB': 'META'}); e = e[e.symbol.isin(MEGA)].drop_duplicates(['date', 'symbol'])
    n = pd.to_datetime(e.date).value_counts().reindex(M.dates).fillna(0.0).values; out['earn'] = n; out['earn_prev'] = np.r_[0.0, n[:-1]]
    return pd.DataFrame(out), c_now, c_lag, counts


def new_block(g, dc, r, gi, d, shift):
    rr = r - shift; ok = rr >= 0; rr = np.clip(rr, 0, None); row = rr * ND + gi; out = {}
    for c in SIGNED: out[c] = d * g[c].values[row]
    for c in CENTRED: out[c] = d * (g[c].values[row] - 0.5)
    for c in AGAINST: out[c] = -d * g[c].values[row]
    for c in PLAIN: out[c] = g[c].values[row]
    for c in dc.columns: out[c] = dc[c].values[rr]
    df = pd.DataFrame(out).add_prefix('n_'); df.loc[~ok, :] = np.nan
    return df


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def trade_score(T, pred, M):
    yr = T.date.dt.year.values; res = []
    for a, b in HALVES:
        m = (yr >= a) & (yr <= b) & np.isfinite(pred); y = T.usd.values[m]; p = pred[m]; sk = p < 0
        days = M.keep & (M.dates.year.values >= a) & (M.dates.year.values <= b)
        dlt = np.bincount(T.r.values[m][sk], weights=-y[sk], minlength=M.n)[days]; sd = dlt.std(ddof=1)
        res.append(dict(n=int(m.sum()), auc=auc(y > 0, p), cor=float(np.corrcoef(p, y)[0, 1]), skip=int(sk.sum()), sk_avg=float(y[sk].mean()) if sk.any() else 0.0,
                        keep_avg=float(y[~sk].mean()) if (~sk).any() else 0.0, saved=float(dlt.mean() * 252), t=float(dlt.mean() / sd * np.sqrt(len(dlt))) if sd > 0 else 0.0))
    return res


def trades_part(g, dc, M):
    T = UB.trades(); r = T.r.values; gi = (T.j0.values - 10) // 5; d = T.d.values; ALL = UB.COMPACT + [f for f in X.F.FEATS if f not in UB.COMPACT]
    assert 2900 <= len(T) <= 3400, len(T)
    NEW = list(new_block(g, dc, r, gi, d, 0).columns); blocks = {s: new_block(g, dc, r, gi, d, s) for s in (0,) + SHIFTS}
    yr = T.date.dt.year.values; have = np.isfinite(blocks[0]['n_up15'].values[yr >= 2018]).mean(); assert have >= 0.95, have
    say('R  WHICH BAND BREAKOUTS WILL PAY (trade level; %d band trades 2010-%d, %d in 2018-21, %d in 2022-26; stock columns on %.1f%% of the trades since 2018)'
        % (len(T), yr.max(), ((yr >= 2018) & (yr <= 2021)).sum(), (yr >= 2022).sum(), 100 * have))
    say('   winners: %.0f%% of trades 2018-21, %.0f%% 2022-26; average trade $%+.0f / $%+.0f' % (100 * (T.usd[(yr >= 2018) & (yr <= 2021)] > 0).mean(), 100 * (T.usd[yr >= 2022] > 0).mean(),
        T.usd[(yr >= 2018) & (yr <= 2021)].mean(), T.usd[yr >= 2022].mean()))
    say('   trial                                             | 2018-21: AUC   corr  skipped  skipped avg  kept avg  saved $/yr     t | 2022-26: AUC   corr  skipped  skipped avg  kept avg  saved $/yr     t | placebo AUC 2018-21 / 2022-26')
    SPEC = (('R1 reference: U1 as it is (107 indicators)', ALL, False), ('R2 107 indicators + 35 new columns', ALL, True), ('R3 compact 25 + 35 new columns', UB.COMPACT, True),
            ('R4 trade side + 35 new columns', ['side'], True))
    out = {}
    for name, cols, new in SPEC:
        Tn = pd.concat([T.reset_index(drop=True), blocks[0]], axis=1) if new else T; pred, _ = UB.walk(Tn, cols + (NEW if new else []), 'hgb'); sc = trade_score(T, pred, M); pl = []
        if new:
            for s in SHIFTS:
                Tp = pd.concat([T.reset_index(drop=True), blocks[s]], axis=1); pp, _ = UB.walk(Tp, cols + NEW, 'hgb'); pl.append([x['auc'] for x in trade_score(T, pp, M)])
        cell = lambda x: '%5.3f  %+5.3f  %7d  %+11.0f  %+8.0f  %+10.0f  %+5.2f' % (x['auc'], x['cor'], x['skip'], x['sk_avg'], x['keep_avg'], x['saved'], x['t'])
        ptxt = ('%.3f..%.3f / %.3f..%.3f' % (min(p[0] for p in pl), max(p[0] for p in pl), min(p[1] for p in pl), max(p[1] for p in pl))) if pl else '-'
        say('   %-49s |          %s |          %s | %s' % (name, cell(sc[0]), cell(sc[1]), ptxt)); out[name[:2]] = (sc, pl)
    say()
    sel = []
    for k in ('R2', 'R3', 'R4'):
        sc, pl = out[k]; ok = sc[0]['auc'] >= BAR_R and sc[0]['saved'] > 0 and sc[0]['t'] >= 2.0 and sc[0]['auc'] > max(p[0] for p in pl)
        if ok: sel.append(k)
    say('   SELECTION on 2018-21 (AUC >= %.2f, above all five placebos, $ saved with paired t >= 2.0): %s' % (BAR_R, ', '.join(sel) if sel else 'nothing selected')); bar = 2.0 if len(sel) == 1 else 2.4
    for k in sel:
        sc, pl = out[k]; ok = sc[1]['auc'] >= BAR_R and sc[1]['t'] >= bar and sc[1]['auc'] > max(p[1] for p in pl)
        say('   CONFIRMATION on 2022-26 %s: AUC %.3f, paired t %+.2f (bar %.1f) -> %s' % (k, sc[1]['auc'], sc[1]['t'], bar, 'CONFIRMED - to the engine gate and the gauntlet, not adopted' if ok else 'DEAD'))
    best = max(max(out[k][0][0]['auc'], out[k][0][1]['auc']) for k in ('R2', 'R3', 'R4')); both = max(min(out[k][0][0]['auc'], out[k][0][1]['auc']) for k in ('R2', 'R3', 'R4'))
    say('   best AUC in a single half %.3f; best AUC held in both halves %.3f against the bar %.2f; reference U1 %.3f / %.3f' % (best, both, BAR_R, out['R1'][0][0]['auc'], out['R1'][0][1]['auc']))
    say()
    return out, sel


def day_walk(Xa, y, yr):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = np.full(len(y), np.nan)
    for yy in range(HALVES[0][0], int(yr.max()) + 1):
        tr = (yr < yy) & np.isfinite(y); te = (yr == yy) & np.isfinite(y)
        if te.sum() == 0: continue
        use = np.isfinite(Xa[tr]).sum(0) >= 50
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False).fit(Xa[tr][:, use], y[tr])
        p[te] = m.predict_proba(Xa[te][:, use])[:, 1]
    return p


def day_part(g, dc, M):
    j = 55; gi = 9; assert M.dec[j] == 60 and G.T.dec.values[gi] == 60
    path = np.c_[M.px[:, j:], M.exit]; span = path.max(1) - path.min(1)
    with np.errstate(invalid='ignore', divide='ignore'): ye = np.where(span > 0, np.abs(path[:, -1] - path[:, 0]) / span, np.nan)
    yr = M.dates.year.values; med = float(np.nanmedian(ye[yr <= 2017])); y = np.where(np.isfinite(ye), (ye >= med).astype(float), np.nan)
    r = np.arange(M.n); F0 = G.T[X.F.FEATS].values[r * ND + gi].astype(float); one = np.ones(M.n); gg = np.full(M.n, gi)
    raw = lambda s: new_block(g, dc, r, gg, one, s).values.astype(float)

    def halves(p):
        res = []
        for a, b in HALVES:
            m = (yr >= a) & (yr <= b) & np.isfinite(p) & np.isfinite(y); res.append((auc(y[m], p[m]), float(((p[m] >= 0.5) == (y[m] > 0)).mean()), int(m.sum()), float(y[m].mean())))
        return res
    say('D  WILL THE REST OF THE DAY TREND? (the 10:30 call; label = efficiency of the 10:30 -> 16:00 path at or above its 2010-17 median %.3f)' % med)
    say('   trial                                             | 2018-21: AUC  right  sessions  trend days | 2022-26: AUC  right  sessions  trend days | placebo AUC 2018-21 / 2022-26')
    d0 = halves(day_walk(F0, y, yr)); d1 = halves(day_walk(np.c_[F0, raw(0)], y, yr)); pl = [halves(day_walk(np.c_[F0, raw(s)], y, yr)) for s in SHIFTS]
    cell = lambda x: '%5.3f  %4.0f%%  %8d  %9.0f%%' % (x[0], 100 * x[1], x[2], 100 * x[3])
    say('   %-49s |          %s |          %s | -' % ('D0 reference: the 83 model indicators', cell(d0[0]), cell(d0[1])))
    say('   %-49s |          %s |          %s | %.3f..%.3f / %.3f..%.3f' % ('D1 83 indicators + 35 new columns', cell(d1[0]), cell(d1[1]), min(p[0][0] for p in pl), max(p[0][0] for p in pl),
                                                                          min(p[1][0] for p in pl), max(p[1][0] for p in pl)))
    ok = min(d1[0][0], d1[1][0]) >= BAR_D and d1[0][0] > max(p[0][0] for p in pl) and d1[1][0] > max(p[1][0] for p in pl)
    say('   D1 against the bar (AUC >= %.2f in both halves, above all five placebos): %s' % (BAR_D, 'PASS' if ok else 'DEAD'))
    say()
    return d0, d1, pl, ok


def main():
    t0 = time.time(); C.load(); M = C.M
    say('RD  THE SITUATION READER WITH THE INFORMATION ADDED SINCE OCTOBER  rd_reader.py  %s  (RD_PLAN.txt, written first)' % time.strftime('%Y-%m-%d %H:%M'))
    say('research grid %s .. %s, %d sessions; walk-forward by year; unseen halves 2018-21 and 2022-26; $ a micro after cost' % (M.dates.min().date(), M.dates.max().date(), M.n))
    g = grid_cols(); assert len(g) == M.n * ND, (len(g), M.n * ND); dc, c_now, c_lag, counts = day_cols(M)
    say('checks: same-day VIX change vs the session return %+.2f (must be below -0.30), the "change into the prior close" column %+.2f (must be within 0.15); '
        'events a year 2013-25: %s' % (c_now, c_lag, ', '.join('%s %d-%d' % (k, v[0], v[1]) for k, v in counts.items())))
    say()
    out, sel = trades_part(g, dc, M); d0, d1, pl, ok = day_part(g, dc, M)
    say('4 trials; run %.0f s' % (time.time() - t0))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
