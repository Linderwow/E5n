r"""GX forum scout rules (DB_PLAN amendment 10g) -> GX_RESULTS.txt
    python gx_forum.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import gx_grid as G, gx_pro as P, gx_audit as A, e5n_paths as PATHS

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; ERA = {'nq': 'NQ 2010-19', 'mnqx': 'MNQ 2019-26'}; WEB = os.path.join(os.path.dirname(PATHS.MARKET), 'web')
R0, R1 = G.RTH0, G.RTH1 - 1


def say(s=''):
    print(s, flush=True); LINES.append(s)


def load(nm):
    D = {k: np.load(os.path.join(G.GX, f'{nm}_{k}.npy')) for k in ('O', 'H', 'L', 'C', 'V', 'raw', 'valid', 'thin')}; D['dates'] = pd.DatetimeIndex(np.load(os.path.join(G.GX, f'{nm}_dates.npy')))
    D['vi'] = np.flatnonzero(D['valid']); D['sc'] = 2 * G.PREF / D['raw']; return D


def adx(h, l, c):
    atr = G.wilder(G.true_range(h, l, c), 14); um = h - G.lag(h); dm = G.lag(l) - l
    pdm = np.nan_to_num(np.where((um > dm) & (um > 0), um, 0.0)); mdm = np.nan_to_num(np.where((dm > um) & (dm > 0), dm, 0.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        pdi = G.wilder(pdm, 14) / atr; mdi = G.wilder(mdm, 14) / atr; return G.wilder(np.nan_to_num(100 * np.abs(pdi - mdi) / (pdi + mdi)), 14), atr


def third_friday(d): return d.weekday() == 4 and 15 <= d.day <= 21


def f1(D):
    ok = D['valid'] | D['thin']; idx = [i for i in np.flatnonzero(ok) if third_friday(D['dates'][i])]
    u = np.array([(D['O'][i, R0] - D['O'][i, 1]) * D['sc'][i] - 2 * G.SIDE for i in idx]); return u, len(u), D['dates'][idx]


def f2(D):
    vi = D['vi']; r = D['C'][:, R1] - D['O'][:, 258]; prev = np.r_[0.0, r[:-1]]; u = -np.sign(prev[vi]) * r[vi] * D['sc'][vi] - 2 * G.SIDE * (prev[vi] != 0); return u, int((prev[vi] != 0).sum()), D['dates'][vi]


def f6(D, m):
    nd = len(D['dates']); N = nd * G.NS; o, h, l, c, v = G.agg(D, m); ax, _ = adx(h, l, c)
    with np.errstate(invalid='ignore', divide='ignore'):
        vw = lambda n: G.rsum(c * v, n) / G.rsum(v, n); f, s = vw(13), vw(26); vm = (f / s) ** 2; tti = f * vm - s / vm; sig = G.sma(tti, 9)
        cross = (tti > sig) & (G.lag(tti) <= G.lag(sig)); vp = vw(25) > G.sma(c, 25)
    ev = np.where(~np.nan_to_num(vp).astype(bool), -1, np.where(cross & (ax > 30), 1, 0)); pos = (G.state_of(ev) > 0).astype(np.int8)
    tg = G.expand(pos, m, N).reshape(nd, G.NS)[D['vi'], R0:R1] > 0; R = G.returns(D, R0, R1)[D['vi']]; u, sides = A.pnl(tg, R); return u, int(sides.sum() / 2), D['dates'][D['vi']]


def f9(D):
    nd = len(D['dates']); N = nd * G.NS; o, h, l, c, v = (D[k].reshape(N) for k in 'OHLCV'); w = np.arange(9, dtype=float) - 4.0
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v); ps = G.wconv(c, w); osl = G.wconv(obv, w); s50 = G.sma(c, 50); sd = pd.Series(c).rolling(50).std().to_numpy()
    _, atr = adx(h, l, c); q80 = pd.Series(atr).rolling(100).quantile(0.8).to_numpy(); c60 = G.agg(D, 12)[3]; s60 = G.expand(G.sma(c60, 50), 12, N)
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.abs((c - s50) / sd) <= 1.5; hot = atr > q80; dl = (ps < 0) & (osl > 0); ds = (ps > 0) & (osl < 0)
        lg = dl & np.r_[False, dl[:-1]] & (c > s50) & (c > s60) & z & hot; sh = ds & np.r_[False, ds[:-1]] & (c < s50) & (c < s60) & z & hot
    sig = (lg.astype(int) - sh.astype(int)).reshape(nd, G.NS); A2 = atr.reshape(nd, G.NS); out = []; ntr = 0
    for d in D['vi']:
        O, C = D['O'][d], D['C'][d]; pos = 0; pnl = 0.0; e = a0 = 0.0; held = 0
        for j in range(R0, R1):
            if pos:
                held += 1; mv = pos * (C[j] - e)
                if mv <= -a0 or mv >= 1.5 * a0 or held >= 8: pnl += pos * (O[j + 1] - e) * D['sc'][d] - 2 * G.SIDE; pos = 0; ntr += 1
            elif sig[d, j] != 0: pos = int(sig[d, j]); e = O[j + 1]; a0 = A2[d, j]; held = 0
        if pos: pnl += pos * (C[R1] - e) * D['sc'][d] - 2 * G.SIDE; ntr += 1
        out.append(pnl)
    return np.array(out), ntr, D['dates'][D['vi']]


def f11(D, which):
    vi = D['vi']; O = D['O']; a = -(O[vi, 216] - O[vi, 204]) * D['sc'][vi] - 2 * G.SIDE; b = (O[vi, 240] - O[vi, 216]) * D['sc'][vi] - 2 * G.SIDE
    u = a if which == 'a' else b if which == 'b' else a + b + 0.0; return u, len(vi) * (2 if which == 'c' else 1), D['dates'][vi]


def f12(nm):
    S = P.rth(nm); n = S['n']; h, l, c, v = (S[k].reshape(-1) for k in 'HLCV'); tr = G.true_range(h, l, c); atr = G.wilder(tr, 14)
    with np.errstate(invalid='ignore', divide='ignore'): ci = 100 * np.log10(G.rsum(tr, 14) / (G.rmax(h, 14) - G.rmin(l, 14))) / math.log10(14)
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v); up = obv > G.sma(obv, 10); dn = obv < G.sma(obv, 10); calm = np.nan_to_num(ci, nan=100.0) < 60
    sig = (np.where(calm & up, 1, 0) - np.where(calm & dn, 1, 0)).reshape(n, P.NM).tolist(); A2 = atr.reshape(n, P.NM).tolist(); OO = S['O'].tolist(); CC = S['C'].tolist(); sc = 2 * G.PREF / S['raw']; out = []; ntr = 0
    for d in range(n):
        O, C, sg, at = OO[d], CC[d], sig[d], A2[d]; pos = 0; pts = 0.0; e = a0 = 0.0; k = 0
        for j in range(15, P.NM - 1):
            if pos:
                mv = pos * (C[j] - e)
                if mv <= -1.5 * a0 or mv >= 1.5 * a0: pts += pos * (O[j + 1] - e); pos = 0; k += 1
            elif sg[j]: pos = sg[j]; e = O[j + 1]; a0 = at[j]
        if pos: pts += pos * (C[-1] - e); k += 1
        out.append(pts * sc[d] - 2 * G.SIDE * k); ntr += k
    return np.array(out), ntr, S['dates']


def f13(D, gate):
    nd = len(D['dates']); N = nd * G.NS; tp = (D['H'] + D['L'] + D['C']) / 3; j = np.arange(G.NS)[None, :]; w = np.where(j >= R0, D['V'], 0.0)
    with np.errstate(invalid='ignore', divide='ignore'): vw = np.cumsum(w * tp, 1) / np.cumsum(w, 1)
    o, h, l, c, v = G.agg(D, 3); a15 = G.expand(G.wilder(G.true_range(h, l, c), 14), 3, N).reshape(nd, G.NS); ok = np.ones(nd, bool)
    if gate:
        rd = lambda f: pd.read_csv(os.path.join(WEB, f), parse_dates=[0], index_col=0)['CLOSE']
        ratio = (rd('VIX_History.csv') / rd('VIX3M_History.csv')).dropna().sort_index(); y = ratio.reindex(D['dates'] - pd.Timedelta(days=1), method='ffill').to_numpy()
        fomc = set(pd.to_datetime([x.split()[0] for x in open(os.path.join(WEB, 'fomc_dates.txt')).read().split('\n') if x.strip() and x[0].isdigit()]).normalize())
        ok = (y < 0.98) & ~np.array([d in fomc for d in D['dates']])
    out = []; ntr = 0
    for d in D['vi']:
        O, C = D['O'][d], D['C'][d]; pnl = 0.0
        if ok[d] and C[227] > vw[d, 227]:
            e = O[228]; x = O[R1]; st = 2 * a15[d, 227]
            for q in range(228, R1 - 1):
                if C[q] <= e - st: x = O[q + 1]; break
            pnl = (x - e) * D['sc'][d] - 2 * G.SIDE; ntr += 1
        out.append(pnl)
    return np.array(out), ntr, D['dates'][D['vi']]


def stat(u, n, dates):
    yr = dates.year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= (6 if len(u) < 400 else 60)]; yrs = max(1e-9, (dates[-1] - dates[0]).days / 365.25)
    return dict(t=A.tstat(u), yr=u.sum() / yrs, n=n, py=float(np.mean([u[yr == y].sum() > 0 for y in ys])), each=u.sum() / max(1, n))


def main():
    t0 = time.time(); D = {nm: load(nm) for nm in ERA}
    T = [('F1 third-Friday eve, long 18:05 -> 09:30', lambda nm: f1(D[nm])), ('F2 last half-hour against yesterday\'s', lambda nm: f2(D[nm])),
         ('F6a Dormeier ADX + TTI + VPCI, 5-minute', lambda nm: f6(D[nm], 1)), ('F6b Dormeier ADX + TTI + VPCI, 15-minute', lambda nm: f6(D[nm], 3)),
         ('F9 OBV / price slope divergence with the trend', lambda nm: f9(D[nm])), ('F11a lunch: short 11:00 -> 12:00', lambda nm: f11(D[nm], 'a')),
         ('F11b lunch: long 12:00 -> 14:00', lambda nm: f11(D[nm], 'b')), ('F11c lunch: both', lambda nm: f11(D[nm], 'c')), ('F12 Choppiness + OBV, 1-minute', f12),
         ('F13a 13:00 long above the average price, VIX gate', lambda nm: f13(D[nm], True)), ('F13b the same without the gate', lambda nm: f13(D[nm], False))]
    say(); say("=" * 150); say(f"GX FORUM SCOUT RULES (amendment 10g)  gx_forum.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  1 micro, 2.35 ticks + $0.94 a side; bar: t >= 3.0 on NQ 2010-19 AND t >= 2.0 on MNQ 2019-26"); say("=" * 150)
    say("   rule                                              | NQ 2010-19: trades | $/yr   | $ a trade |   t   | yrs + | MNQ 2019-26: trades | $/yr   | $ a trade |   t   | yrs + | verdict"); npass = 0
    for lab, fn in T:
        r = {nm: stat(*fn(nm)) for nm in ERA}; ok = r['nq']['t'] >= 3.0 and r['mnqx']['t'] >= 2.0; npass += ok
        say(f"   {lab:49s} | {r['nq']['n']:18,d} | {r['nq']['yr']:+6,.0f} | {r['nq']['each']:+9.2f} | {r['nq']['t']:+5.2f} | {r['nq']['py']:5.0%} | {r['mnqx']['n']:19,d} | {r['mnqx']['yr']:+6,.0f} | {r['mnqx']['each']:+9.2f} | "
            f"{r['mnqx']['t']:+5.2f} | {r['mnqx']['py']:5.0%} | {'PASS -> gauntlet' if ok else 'DEAD'}")
    say(f"PASSED THE BAR: {npass} of {len(T)}"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
