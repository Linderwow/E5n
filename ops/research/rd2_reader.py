import os, sys, time, ctypes
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5n_paths as PATHS
import e5n_band as B
import e5b_lab as L
import e5c_fast as C
import e5u_bandml as UB
import rd_reader as RD
from e5b_lab import G
X = L.X; ND = L.ND; U = L.U
OUT = os.path.join(HERE, 'RD2_RESULTS.txt'); LINES = []; HALVES = RD.HALVES; SHIFTS = RD.SHIFTS; BAR_R, BAR_D = 0.60, 0.65; SEED = 20261213
GROUPS = {'stocks': ['bk_r5', 'bk_r15', 'bk_ro', 'up5', 'up15', 'disp5', 'upv5', 'upv15'],
          'funds': ['vx_r5', 'vx_r15', 'vx_ro', 'tlt_r15', 'hyg_r15', 'uup_r15', 'smh_r5', 'smh_r15', 'smh_ro', 'lev15', 'levo', 'qsz5'],
          'vol': ['vix', 'vix9', 'vix3', 'vvix', 'vxn', 'dvix1', 'dvix5'], 'events': ['fomc', 'bls', 'ism', 'auc', 'dow', 'opex', 'earn', 'earn_prev'],
          'pos': ['gexr', 'gexn', 'dgex5', 'dix', 'dixr']}
HGB = dict(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False)
DBASE = ['side', 'brk', 'dvw', 'dema', 'half', 'dec', 'df5', 'df15', 'df30', 'df60', 'dr5', 'dr15', 'dr30', 'dr60', 'dropen', 'dgap', 'dq']


def say(s=''):
    print(s, flush=True); LINES.append(s)


def positioning(M):
    v = pd.read_csv(os.path.join(PATHS.WEB, 'spx_gex_dix.csv')); t = pd.to_datetime(v.date).values.astype('datetime64[D]'); assert (np.diff(t.astype('int64')) > 0).all() and len(v) >= 3800
    gexr = v.gex.rolling(252, min_periods=126).rank(pct=True).values; dixr = v.dix.rolling(252, min_periods=126).rank(pct=True).values
    ret = np.r_[np.nan, v.price.values[1:] / v.price.values[:-1] - 1]; days = M.dates.values.astype('datetime64[D]')
    b = lambda c, back=0: RD.before(t, np.asarray(c, float), days, back)
    out = pd.DataFrame({'gexr': b(gexr), 'gexn': b((v.gex.values < 0).astype(float)), 'dgex5': b(gexr) - b(gexr, 5), 'dix': b(v.dix.values), 'dixr': b(dixr)})
    j = np.clip(np.searchsorted(t, days), 0, len(t) - 1); same = np.where(t[j] == days, ret[j], np.nan); prior = b(ret); sess = M.exit / M.o930 - 1
    m = np.isfinite(same) & np.isfinite(prior) & np.isfinite(sess); c_now = float(np.corrcoef(same[m], sess[m])[0, 1]); c_lag = float(np.corrcoef(prior[m], sess[m])[0, 1])
    assert c_now > 0.5 and abs(c_lag) < 0.15, ('positioning file alignment', c_now, c_lag)
    return out, c_now, c_lag, int(np.isfinite(out.gexr.values).sum())


def feat(r, gi, d):
    D = G.diag; FE = G.T[X.F.FEATS].values[r * ND + gi].astype(float); F = pd.DataFrame(FE, columns=list(X.F.FEATS))
    c = D['close'][r, gi]; ub = D['ub'][r, gi]; lb = D['lb'][r, gi]; atr = D['atr'][r, gi]; edge = np.where(d > 0, ub, lb)
    out = pd.DataFrame({'side': d, 'brk': d * (c - edge) / atr, 'dvw': d * (c - D['vw'][r, gi]) / atr, 'dema': d * (c - D['ema'][r, gi]) / atr, 'half': (ub - lb) / 2 / atr, 'dec': G.dec[gi].astype(float),
                        'df5': d * G.f5[r, gi], 'df15': d * G.f15[r, gi], 'df30': d * G.f30[r, gi], 'df60': d * G.f60[r, gi]})
    for k, src in (('dr5', 'r5'), ('dr15', 'r15'), ('dr30', 'r30'), ('dr60', 'r60'), ('dropen', 'ropen'), ('dgap', 'gap')): out[k] = d * F[src].values
    out['dq'] = d * D['q'][r, gi]
    return pd.concat([out, F], axis=1)


def candidates(M):
    D = G.diag; cl, ub, lb, vw, at = (D[k] for k in ('close', 'ub', 'lb', 'vw', 'atr')); c1 = X.SIDE(2.35) * U; R = []; GI = []; DD = []; US = []
    for r in range(M.n):
        for gi in range(3, 70):
            c = cl[r, gi]; a = at[r, gi]
            if not (c == c and ub[r, gi] == ub[r, gi] and a == a and a > 0): continue
            d = 1.0 if c > ub[r, gi] else (-1.0 if c < lb[r, gi] else 0.0)
            if d == 0: continue
            ext = c; viol = 0; pe = M.exit[r]
            for i in range(gi + 1, ND):
                cc = cl[r, i]
                if cc != cc: continue
                ext = max(ext, cc) if d > 0 else min(ext, cc)
                if (d > 0 and cc < ext - B.CH * at[r, i]) or (d < 0 and cc > ext + B.CH * at[r, i]): pe = M.px[r, 5 * i + 10]; break
                if ub[r, i] == ub[r, i]:
                    bad = cc < max(ub[r, i], vw[r, i]) if d > 0 else cc > min(lb[r, i], vw[r, i]); viol = viol + 1 if bad else 0
                    if viol >= B.GATE: pe = M.px[r, 5 * i + 10]; break
            R.append(r); GI.append(gi); DD.append(d); US.append(d * (pe - M.px[r, 5 * gi + 10]) / M.o930[r] * U - 2 * c1)
    return np.array(R), np.array(GI), np.array(DD), np.array(US)


def score(T, p, sk, M):
    yr = T.date.dt.year.values; res = []
    for a, b in HALVES:
        m = (yr >= a) & (yr <= b) & np.isfinite(p); y = T.usd.values[m]; q = p[m]; s = sk[m]
        days = M.keep & (M.dates.year.values >= a) & (M.dates.year.values <= b)
        dlt = np.bincount(T.r.values[m][s].astype(int), weights=-y[s], minlength=M.n)[days]; sd = dlt.std(ddof=1)
        res.append(dict(n=int(m.sum()), auc=RD.auc(y > 0, q), cor=float(np.corrcoef(q, y)[0, 1]), skip=int(s.sum()), sk_avg=float(y[s].mean()) if s.any() else 0.0,
                        keep_avg=float(y[~s].mean()) if (~s).any() else 0.0, saved=float(dlt.mean() * 252), t=float(dlt.mean() / sd * np.sqrt(len(dlt))) if sd > 0 else 0.0))
    return res


def years(yr_te):
    return range(2013, int(yr_te.max()) + 1)


def dense_walk(Xd, yd, usd_d, w, Xt, yt):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pred = np.full(len(yt), np.nan)
    for y in years(yt):
        tr = yd < y; te = yt == y
        if te.sum() == 0 or tr.sum() < 200: continue
        use = np.isfinite(Xd[tr]).sum(0) >= 50
        m = HistGradientBoostingRegressor(**HGB).fit(Xd[tr][:, use], np.clip(usd_d[tr], -1500, 1500), sample_weight=w[tr]); pred[te] = m.predict(Xt[te][:, use])
    return pred


def clf_walk(T, cols):
    from sklearn.ensemble import HistGradientBoostingClassifier
    yr = T.date.dt.year.values; Xa = T[cols].values.astype(float); win = (T.usd.values > 0).astype(int); p = np.full(len(T), np.nan); thr = np.full(len(T), np.nan)
    for y in years(yr):
        tr = yr < y; te = yr == y
        if te.sum() == 0 or tr.sum() < 200: continue
        use = np.isfinite(Xa[tr]).sum(0) >= 50; m = HistGradientBoostingClassifier(**HGB).fit(Xa[tr][:, use], win[tr])
        p[te] = m.predict_proba(Xa[te][:, use])[:, 1]; thr[te] = np.quantile(m.predict_proba(Xa[tr][:, use])[:, 1], 0.2)
    return p, p < thr


def bag_walk(T, cols, members=25):
    from sklearn.ensemble import HistGradientBoostingRegressor
    yr = T.date.dt.year.values; Xa = T[cols].values.astype(float); usd = np.clip(T.usd.values, -1500, 1500); pred = np.full(len(T), np.nan); rng = np.random.default_rng(SEED)
    for y in years(yr):
        tr = np.flatnonzero(yr < y); te = yr == y
        if te.sum() == 0 or len(tr) < 200: continue
        use = np.flatnonzero(np.isfinite(Xa[tr]).sum(0) >= 50); acc = np.zeros(int(te.sum()))
        for k in range(members):
            rows = tr[rng.integers(0, len(tr), len(tr))]; cs = rng.choice(use, len(use) // 2, replace=False)
            acc += HistGradientBoostingRegressor(**HGB).fit(Xa[rows][:, cs], usd[rows]).predict(Xa[te][:, cs])
        pred[te] = acc / members
    return pred


def cell(x):
    return '%5.3f  %+5.3f  %7d  %+11.0f  %+8.0f  %+10.0f  %+5.2f' % (x['auc'], x['cor'], x['skip'], x['sk_avg'], x['keep_avg'], x['saved'], x['t'])


def trade_part(g, dc, M):
    T = UB.trades().reset_index(drop=True); r = T.r.values.astype(int); gi = (T.j0.values.astype(int) - 10) // 5; d = T.d.values; yr = T.date.dt.year.values
    ALL = UB.COMPACT + [f for f in X.F.FEATS if f not in UB.COMPACT]; assert len(T) == 3153, len(T)
    FT = feat(r, gi, d); assert np.nanmax(np.abs(FT.brk.values - T.brk.values)) < 1e-9 and (T.brk.values > 0).mean() >= 0.99, ((T.brk.values > 0).mean())
    TS = {s: pd.concat([T, RD.new_block(g, dc, r, gi, d, s)], axis=1) for s in (0,) + SHIFTS}
    say('R  WHICH BAND BREAKOUTS WILL PAY (%d band trades; %d in 2018-21, %d in 2022-26; $ a micro after cost)' % (len(T), ((yr >= 2018) & (yr <= 2021)).sum(), (yr >= 2022).sum()))
    say('   trial                                             | 2018-21: AUC   corr  skipped  skipped avg  kept avg  saved $/yr     t | 2022-26: AUC   corr  skipped  skipped avg  kept avg  saved $/yr     t | placebo AUC 2018-21 / 2022-26')
    out = {}

    def line(code, name, sc, pl=None):
        ptxt = ('%.3f..%.3f / %.3f..%.3f' % (min(p[0] for p in pl), max(p[0] for p in pl), min(p[1] for p in pl), max(p[1] for p in pl))) if pl else '-'
        say('   %-49s |          %s |          %s | %s' % (name, cell(sc[0]), cell(sc[1]), ptxt)); out[code] = (sc, pl)
    p_u1, _ = UB.walk(T, ALL, 'hgb'); line('R1', 'R1 reference: U1 as it is', score(T, p_u1, p_u1 < 0, M))
    INFO = (('P1', 'P1 U1 full set + positioning (5)', ALL, GROUPS['pos']), ('P2', 'P2 compact 25 + positioning (5)', UB.COMPACT, GROUPS['pos']),
            ('P3', 'P3 compact 25 + stocks (8)', UB.COMPACT, GROUPS['stocks']), ('P4', 'P4 compact 25 + funds (12)', UB.COMPACT, GROUPS['funds']),
            ('P5', 'P5 compact 25 + volatility (7)', UB.COMPACT, GROUPS['vol']), ('P6', 'P6 compact 25 + events (8)', UB.COMPACT, GROUPS['events']),
            ('P7', 'P7 compact 25 + all 40', UB.COMPACT, sum(GROUPS.values(), [])))
    for code, name, base, grp in INFO:
        cols = base + ['n_' + c for c in grp]; p, _ = UB.walk(TS[0], cols, 'hgb'); pl = []
        for s in SHIFTS:
            pp, _ = UB.walk(TS[s], cols, 'hgb'); pl.append([x['auc'] for x in score(T, pp, pp < 0, M)])
        line(code, name, score(T, p, p < 0, M), pl)
    cr, cg, cd, cu = candidates(M); key = {(int(a), int(b), float(c)): k for k, (a, b, c) in enumerate(zip(cr, cg, cd))}
    hit = np.array([key.get((int(a), int(b), float(c)), -1) for a, b, c in zip(r, gi, d)]); share = float((hit >= 0).mean()); assert share >= 0.97, share
    simc = float(np.corrcoef(cu[hit[hit >= 0]], T.usd.values[hit >= 0])[0, 1]); assert simc >= 0.90, simc
    FD = feat(cr, cg, cd); DC = DBASE + [f for f in X.F.FEATS]; Xd = FD[DC].values.astype(float); Xt = FT[DC].values.astype(float); yd = M.dates.year.values[cr]
    ds = cr * 2 + (cd > 0); cnt = np.bincount(ds, minlength=M.n * 2)[ds].astype(float)
    p_s1 = dense_walk(Xd, yd, cu, 1.0 / cnt, Xt, yr); line('S1', 'S1 dense candidates, each day-side counts once', score(T, p_s1, p_s1 < 0, M))
    p_s2 = dense_walk(Xd, yd, cu, np.ones(len(cu)), Xt, yr); line('S2', 'S2 dense candidates, each row counts once', score(T, p_s2, p_s2 < 0, M))
    p_l1, sk_l1 = clf_walk(T, ALL); line('L1', 'L1 win / loss classifier, U1 full set', score(T, p_l1, sk_l1, M))
    p_l2 = bag_walk(T, ALL); line('L2', 'L2 bag of 25, U1 full set', score(T, p_l2, p_l2 < 0, M))
    p_e1 = (p_u1 + p_s1 + p_l2) / 3; line('E1', 'E1 average of U1, S1 and L2', score(T, p_e1, p_e1 < 0, M))
    say('   dense candidates: %d rows on %d day-sides (%.1f a day-side), average $%+.1f; %.1f%% of the real trades are candidates; simulated vs real result on their entry bars: correlation %.3f'
        % (len(cu), len(np.unique(ds)), len(cu) / len(np.unique(ds)), cu.mean(), 100 * share, simc))
    say()
    sel = []
    for k, (sc, pl) in out.items():
        if k == 'R1': continue
        if min(sc[0]['auc'], sc[1]['auc']) >= BAR_R and sc[0]['saved'] > 0 and sc[0]['t'] >= 2.0 and (not pl or (sc[0]['auc'] > max(p[0] for p in pl) and sc[1]['auc'] > max(p[1] for p in pl))): sel.append(k)
    say('   SELECTION (AUC >= %.2f in both halves, above all five placebos where they exist, $ saved on 2018-21 with paired t >= 2.0): %s' % (BAR_R, ', '.join(sel) if sel else 'nothing selected'))
    bar = 2.0 if len(sel) == 1 else 2.4
    for k in sel:
        sc = out[k][0]; say('   CONFIRMATION on 2022-26 %s: paired t %+.2f (bar %.1f) -> %s' % (k, sc[1]['t'], bar, 'CONFIRMED - to the engine gate, the gauntlet and the forward ledger' if sc[1]['t'] >= bar else 'DEAD'))
    tr = [k for k in out if k != 'R1']; b1 = max(tr, key=lambda k: min(out[k][0][0]['auc'], out[k][0][1]['auc'])); b2 = max(tr, key=lambda k: max(out[k][0][0]['auc'], out[k][0][1]['auc']))
    say('   best AUC held in both halves: %s %.3f; best single half: %s %.3f; bar %.2f; reference U1 %.3f / %.3f'
        % (b1, min(out[b1][0][0]['auc'], out[b1][0][1]['auc']), b2, max(out[b2][0][0]['auc'], out[b2][0][1]['auc']), BAR_R, out['R1'][0][0]['auc'], out['R1'][0][1]['auc']))
    above = [k for k in tr if out[k][1] and out[k][0][0]['auc'] > max(p[0] for p in out[k][1]) and out[k][0][1]['auc'] > max(p[1] for p in out[k][1])]
    say('   information trials above all five placebos in both halves: %s' % (', '.join(above) if above else 'none'))
    say()
    return out, sel


def day_part(g, dc, M):
    j = 55; gi = 9; assert M.dec[j] == 60 and G.dec[gi] == 60
    path = np.c_[M.px[:, j:], M.exit]; span = path.max(1) - path.min(1)
    with np.errstate(invalid='ignore', divide='ignore'): ye = np.where(span > 0, np.abs(path[:, -1] - path[:, 0]) / span, np.nan)
    yr = M.dates.year.values; med = float(np.nanmedian(ye[yr <= 2017])); y = np.where(np.isfinite(ye), (ye >= med).astype(float), np.nan)
    r = np.arange(M.n); F0 = G.T[X.F.FEATS].values[r * ND + gi].astype(float); one = np.ones(M.n); gg = np.full(M.n, gi)
    blk = {s: RD.new_block(g, dc, r, gg, one, s) for s in (0,) + SHIFTS}

    def halves(p):
        res = []
        for a, b in HALVES:
            m = (yr >= a) & (yr <= b) & np.isfinite(p) & np.isfinite(y); res.append((RD.auc(y[m], p[m]), float(((p[m] >= 0.5) == (y[m] > 0)).mean()), int(m.sum()), float(y[m].mean())))
        return res
    say('D  WILL THE REST OF THE DAY TREND? (the 10:30 call; label = efficiency of the 10:30 -> 16:00 path at or above its 2010-17 median %.3f)' % med)
    say('   trial                                             | 2018-21: AUC  right  sessions  trend days | 2022-26: AUC  right  sessions  trend days | placebo AUC 2018-21 / 2022-26')
    c = lambda x: '%5.3f  %4.0f%%  %8d  %9.0f%%' % (x[0], 100 * x[1], x[2], 100 * x[3])
    d0 = halves(RD.day_walk(F0, y, yr)); say('   %-49s |          %s |          %s | -' % ('D0 reference: the 83 model indicators', c(d0[0]), c(d0[1]))); res = {}
    for code, name, grp in (('D2', 'D2 83 indicators + positioning (5)', GROUPS['pos']), ('D3', 'D3 83 + positioning + volatility + events (20)', GROUPS['pos'] + GROUPS['vol'] + GROUPS['events'])):
        cols = ['n_' + k for k in grp]; d1 = halves(RD.day_walk(np.c_[F0, blk[0][cols].values.astype(float)], y, yr)); pl = [halves(RD.day_walk(np.c_[F0, blk[s][cols].values.astype(float)], y, yr)) for s in SHIFTS]
        ok = min(d1[0][0], d1[1][0]) >= BAR_D and d1[0][0] > max(p[0][0] for p in pl) and d1[1][0] > max(p[1][0] for p in pl); res[code] = (d1, pl, ok)
        say('   %-49s |          %s |          %s | %.3f..%.3f / %.3f..%.3f  -> %s' % (name, c(d1[0]), c(d1[1]), min(p[0][0] for p in pl), max(p[0][0] for p in pl), min(p[1][0] for p in pl), max(p[1][0] for p in pl),
                                                                                    'PASS' if ok else 'DEAD'))
    say('   bar: AUC >= %.2f in both halves and above all five placebos' % BAR_D)
    say()
    return d0, res


def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    t0 = time.time(); C.load(); M = C.M
    say('RD2  EVERYTHING LEFT ON THIS PC TO REACH 0.60  rd2_reader.py  %s  (RD2_PLAN.txt, written first)' % time.strftime('%Y-%m-%d %H:%M'))
    say('research grid %s .. %s, %d sessions; walk-forward by year; unseen halves 2018-21 and 2022-26' % (M.dates.min().date(), M.dates.max().date(), M.n))
    g = RD.grid_cols(); assert len(g) == M.n * ND; dc, v_now, v_lag, counts = RD.day_cols(M); pos, c_now, c_lag, npos = positioning(M); dc = pd.concat([dc, pos], axis=1)
    say('checks: positioning file - its price change on the session date vs the session return %+.2f (must be above +0.50), the change into the prior close %+.2f (within 0.15), %d sessions with a value; '
        'volatility files %+.2f / %+.2f' % (c_now, c_lag, npos, v_now, v_lag))
    say()
    trade_part(g, dc, M); day_part(g, dc, M)
    say('14 trials; run %.0f s' % (time.time() - t0))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
