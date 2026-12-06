r"""U1P (DB_PLAN.txt amendment 7): the band-entry filter trained on Nasdaq + S&P band trades, applied to Nasdaq trades only.
    python u1p_pooled.py
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
import e5u_bandml as UB
import e5n_band as B
import red_rules as RR
from e5b_lab import say
X = L.X; U = L.U; TK = 3.01
RDIR = os.path.join(os.path.dirname(OPS), 'data', 'research')
BANDF = ['side', 'brk', 'dvw', 'dema', 'half', 'dec', 'nprev', 'lastsign']


def sp_trades(name, grid):
    d = RR.load(name)
    m1 = pd.DataFrame({'end': (d['t'] + 1).astype('datetime64[m]').astype('datetime64[ns]'), 'o': d['o'], 'h': d['h'], 'l': d['l'], 'c': d['c'], 'v': d['v']})
    marks = []; B.run(B.five(m1), live=True, warmup=B.LOOK, bars=marks); mk = pd.concat(marks, ignore_index=True)
    mk['date'] = mk.time.dt.normalize(); mk['dec'] = mk.time.dt.hour * 60 + mk.time.dt.minute - 570
    g = pd.read_parquet(os.path.join(RDIR, grid)); g['date'] = pd.to_datetime(g.date)
    feats = list(X.F.FEATS); gi = g.set_index(['date', 'dec'])
    c1 = X.SIDE(TK) * U; rows = []
    for day, w in mk[(mk.dec >= 15) & (mk.dec <= 385)].groupby('date', sort=True):
        if (day, 15) not in gi.index: continue
        gd = g[g.date == day].set_index('dec'); p = w.target.values; decs = w.dec.values; ch = np.flatnonzero(np.diff(np.r_[0.0, p]) != 0)
        nprev = 0; last = 0.0; o930 = float(gd.open930.iloc[0]); exitp = float(gd.exitp.iloc[-1])
        for a_, j in enumerate(ch):
            if p[j] == 0: continue
            dj = int(decs[j]); dd = float(np.sign(p[j]))
            if dj not in gd.index: continue
            j1 = int(ch[a_ + 1]) if a_ + 1 < len(ch) else None
            pin = float(gd.entry.loc[dj]); pe = float(gd.entry.loc[int(decs[j1])]) if j1 is not None and int(decs[j1]) in gd.index else exitp
            usd = dd * (pe - pin) / o930 * U - 2 * c1
            r = w.iloc[j]; edge = r.ub if dd > 0 else r.lb; atr = r.atr
            band = [dd, dd * (r.close - edge) / atr, dd * (r.close - r.vw) / atr, dd * (r.close - r.ema) / atr, (r.ub - r.lb) / 2 / atr, dj, nprev, last]
            rows.append([day, usd] + band + list(gd.loc[dj, feats].values.astype(float))); nprev += 1; last = float(np.sign(usd))
    return pd.DataFrame(rows, columns=['date', 'usd'] + BANDF + feats)


def walk_pooled(T, S, cols, seed=0, shuffle=False):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(seed); pred = np.full(len(T), np.nan); yT = T.date.dt.year.values; yS = S.date.dt.year.values
    for y in range(2013, int(yT.max()) + 1):
        te = yT == y
        if not te.any(): continue
        Xtr = np.vstack([T.loc[yT < y, cols].values.astype(float), S.loc[yS < y, cols].values.astype(float)])
        ytr = np.clip(np.r_[T.usd.values[yT < y], S.usd.values[yS < y]], -1500, 1500)
        if shuffle: ytr = rng.permutation(ytr)
        use = np.isfinite(Xtr).sum(0) >= 50
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False).fit(Xtr[:, use], ytr)
        pred[te] = m.predict(T.loc[te, cols].values.astype(float)[:, use])
    return pred


def main():
    t0 = time.time(); C.load(); M = C.M; L.OUT = os.path.join(HERE, 'DB_RESULTS.txt')
    T = UB.trades(); T['usd'] = T.usd + 2 * X.SIDE(2.35) * U - 2 * X.SIDE(TK) * U
    S = pd.concat([sp_trades('es', 'es.parquet'), sp_trades('mes', 'mes.parquet')], ignore_index=True)
    cols = BANDF + list(X.F.FEATS)
    say(); say("=" * 160); say(f"U1P  BAND-ENTRY FILTER ON POOLED TRADES  u1p_pooled.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  band leg alone, 1 micro, {TK} ticks a side"); say("=" * 160)
    say(f"   Nasdaq band trades {len(T):,} (avg ${T.usd.mean():+.1f}); S&P band trades {len(S):,} (avg ${S.usd.mean():+.1f}), by year: " + ", ".join(f"{y}: {n}" for y, n in S.date.dt.year.value_counts().sort_index().items()))
    keep = np.asarray(M.keep); isA = np.asarray(L.G.isA); A_ = keep & isA; B_ = keep & ~isA
    shp = lambda q: q.mean() / q.std() * np.sqrt(252) if q.std() > 0 else 0.0
    base, _ = C.simm(M.band, TK); bA = base[A_[keep]] if len(base) == keep.sum() else None
    bs = pd.Series(base.values, index=base.index); Ai = (bs.index >= '2013-01-01') & (bs.index <= L.JOIN); Bi = bs.index > L.JOIN
    pred = walk_pooled(T, S, cols); skip = np.where(np.isnan(pred), False, pred < 0)
    x, _ = C.simm(UB.path_with(T, np.where(skip, 0.0, 1.0)), TK)
    tA = (T.date >= '2013-01-01') & (T.date <= L.JOIN); tB = T.date > L.JOIN; ok_ = ~np.isnan(pred)
    cA = np.corrcoef(pred[tA.values & ok_], T.usd[tA.values & ok_])[0, 1]; cB = np.corrcoef(pred[tB.values & ok_], T.usd[tB.values & ok_])[0, 1]
    say(f"   baseline band 2013-19 Sharpe {shp(bs[Ai]):.2f} ${bs[Ai].mean() * 252:,.0f}/yr DD ${L.mdd(bs[Ai]):,.0f} | 2019-26 Sharpe {shp(bs[Bi]):.2f} ${bs[Bi].mean() * 252:,.0f}/yr DD ${L.mdd(bs[Bi]):,.0f}")
    say(f"   U1P: skips 2013-19 {int((skip & tA.values).sum())} (avg ${T.usd[skip & tA.values].mean():+.1f} vs kept ${T.usd[~skip & tA.values].mean():+.1f}), 2019-26 {int((skip & tB.values).sum())} "
        f"(avg ${T.usd[skip & tB.values].mean():+.1f} vs kept ${T.usd[~skip & tB.values].mean():+.1f}); forecast vs result correlation {cA:+.3f} / {cB:+.3f}")
    sel = shp(x[Ai]) >= shp(bs[Ai]) + 0.05
    say(f"   2013-19 Sharpe {shp(x[Ai]):.2f} ({shp(x[Ai]) - shp(bs[Ai]):+.2f}) ${x[Ai].mean() * 252:,.0f}/yr DD ${L.mdd(x[Ai]):,.0f} -> {'SELECTED' if sel else 'not selected'} | 2019-26 Sharpe {shp(x[Bi]):.2f} "
        f"({shp(x[Bi]) - shp(bs[Bi]):+.2f}) {(x[Bi] - bs[Bi]).mean() * 252:+,.0f}/yr DD ${L.mdd(x[Bi]):,.0f}")
    if sel:
        dl = (x[Bi] - bs[Bi]).values; t = dl.mean() / dl.std() * np.sqrt(len(dl)) if dl.std() > 0 else 0.0
        pl = []
        for sd_ in range(1, 6):
            pp = walk_pooled(T, S, cols, seed=sd_, shuffle=True); xp, _ = C.simm(UB.path_with(T, np.where(np.where(np.isnan(pp), False, pp < 0), 0.0, 1.0)), TK); pl.append((shp(xp[Ai]), shp(xp[Bi])))
        beat = shp(x[Ai]) > max(p[0] for p in pl) and shp(x[Bi]) > max(p[1] for p in pl)
        d = x - bs; yr = d[d.index >= '2013-01-01'].groupby(d.index[d.index >= '2013-01-01'].year).sum(); dB = d[Bi]; k3 = dB.drop(dB.nlargest(5).index).sum() > 0
        conf = shp(x[Bi]) > shp(bs[Bi]) and t >= 2.0 and beat and (yr > 0).sum() >= 8 and k3
        say(f"   confirm 2019-26: paired t {t:+.2f}; placebos 2013-19 {min(p[0] for p in pl):.2f}..{max(p[0] for p in pl):.2f}, 2019-26 {min(p[1] for p in pl):.2f}..{max(p[1] for p in pl):.2f} "
            f"-> beats placebos {'yes' if beat else 'no'}; years positive {(yr > 0).sum()}/{len(yr)}; without 5 best days ${dB.drop(dB.nlargest(5).index).sum():+,.0f} -> {'CONFIRMED' if conf else 'DEAD'}")
        say("   $ by year vs baseline: " + ", ".join(f"{y}: {v:+,.0f}" for y, v in yr.items()))
    say(f"1 trial; run {time.time() - t0:.0f} s"); L.flush()


if __name__ == '__main__':
    main()
