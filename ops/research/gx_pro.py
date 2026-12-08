r"""GX part B: rules published by institutions and by traders with a third-party record (DB_PLAN amendments 10b / 10c) -> GX_RESULTS.txt
    python gx_pro.py [P1a P2 ...]
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5n_calendar as CAL
import gx_grid as G

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; PREF = G.PREF; SIDE = G.SIDE; TICK = 0.25; NM = 390; ERA = {'nq': 'NQ 2010-19', 'mnqx': 'MNQ 2019-26'}


def say(s=''):
    print(s, flush=True); LINES.append(s)


def rth(nm):
    t, iid, o, h, l, c, v, raw = G.load_minutes(nm); day = t.astype('datetime64[D]'); mins = (t - day.astype('datetime64[m]')).astype(np.int64)
    k = (mins >= 570) & (mins < 960); days, di = np.unique(day[k], return_inverse=True); key = di.astype(np.int64) * NM + (mins[k] - 570); nd = len(days); N = nd * NM
    f = pd.DataFrame({'k': key, 'o': o[k], 'h': h[k], 'l': l[k], 'c': c[k], 'v': v[k], 'raw': raw[k]})
    g = f.groupby('k', sort=True).agg(o=('o', 'first'), h=('h', 'max'), l=('l', 'min'), c=('c', 'last'), v=('v', 'sum'), raw=('raw', 'first')); idx = g.index.to_numpy()
    def dense(col, fill=np.nan):
        a = np.full(N, fill); a[idx] = g[col].to_numpy(); return a
    C = pd.Series(dense('c')).ffill().bfill().to_numpy(); have = np.zeros(N, bool); have[idx] = True
    O = np.where(have, dense('o'), C); H = np.where(have, dense('h'), C); L = np.where(have, dense('l'), C); V = dense('v', 0.0); RAW = pd.Series(dense('raw')).ffill().bfill().to_numpy()
    sh = lambda a: a.reshape(nd, NM); dates = pd.DatetimeIndex(days); ok = np.array([CAL.full_session(d.date()) for d in dates]) & (have.reshape(nd, NM).sum(1) >= 380)
    S = dict(dates=dates[ok], O=sh(O)[ok], H=sh(H)[ok], L=sh(L)[ok], C=sh(C)[ok], V=sh(V)[ok], raw=sh(RAW)[ok][:, 0])
    S['dO'] = S['O'][:, 0]; S['dH'] = S['H'].max(1); S['dL'] = S['L'].min(1); S['dC'] = S['C'][:, -1]; S['n'] = int(ok.sum()); return S


def bars(S, m):
    n = S['n']; k = NM // m; r = lambda a: a.reshape(n, k, m)
    return r(S['O'])[:, :, 0], r(S['H']).max(2), r(S['L']).min(2), r(S['C'])[:, :, -1], r(S['V']).sum(2)


def first(mask, start=0):
    if start >= len(mask): return -1
    i = int(np.argmax(mask[start:])); return start + i if mask[start + i] else -1


def stop_trade(S, d, up=None, dn=None, start=0):
    H, L, O, C = S['H'][d], S['L'][d], S['O'][d], S['C'][d]
    iu = first(H >= up, start) if up is not None else -1; idn = first(L <= dn, start) if dn is not None else -1
    if iu < 0 and idn < 0: return 0.0, 0, 0
    if iu >= 0 and (idn < 0 or iu <= idn):
        e = max(up, O[iu]) if iu > start or O[iu] >= up else up
        if dn is None: return C[-1] - e, 2, 1
        k = first(L <= dn, iu)
        return ((min(dn, O[k]) if k > iu else dn) - e if k >= 0 else C[-1] - e), 2, 1
    e = min(dn, O[idn])
    if up is None: return e - C[-1], 2, -1
    k = first(H >= up, idn)
    return (e - (max(up, O[k]) if k > idn else up) if k >= 0 else e - C[-1]), 2, -1


def crabel(S, flt):
    n = S['n']; dO, dH, dL, dC = S['dO'], S['dH'], S['dL'], S['dC']; r = dH - dL; x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    st = pd.Series(np.minimum(dH - dO, dO - dL)).rolling(10).mean().shift(1).to_numpy()
    r2 = np.r_[np.nan, np.maximum(dH[1:], dH[:-1]) - np.minimum(dL[1:], dL[:-1])]
    for d in range(25, n):
        p = d - 1; lo = hi = True
        if flt == 'b' and not r[p] < r[p - 3:p].min(): continue
        if flt == 'c' and not r[p] < r[p - 6:p].min(): continue
        if flt == 'd' and not (r[p] < r[p - 3:p].min() and dH[p] < dH[p - 1] and dL[p] > dL[p - 1]): continue
        if flt == 'e' and not r2[p] < r2[p - 20:p].min(): continue
        if flt == 'f':
            bull = dO[p] > dH[p - 1] and dC[p] < dC[p - 1] and r[p] < r[p - 1]; bear = dO[p] < dL[p - 1] and dC[p] > dC[p - 1] and r[p] < r[p - 1]
            if not (bull or bear): continue
            lo, hi = bull, bear
        if not st[d] > 0: continue
        up = dO[d] + st[d]; dn = dO[d] - st[d]
        if lo and hi: pts, s, side = stop_trade(S, d, up, dn)
        elif lo:
            iu = first(S['H'][d] >= up)
            if iu < 0: continue
            e = max(up, S['O'][d][iu]); k = first(S['L'][d] <= dn, iu); pts = ((min(dn, S['O'][d][k]) if k > iu else dn) - e) if k >= 0 else S['C'][d][-1] - e; s, side = 2, 1
        else:
            i_ = first(S['L'][d] <= dn)
            if i_ < 0: continue
            e = min(dn, S['O'][d][i_]); k = first(S['H'][d] >= up, i_); pts = (e - (max(up, S['O'][d][k]) if k > i_ else up)) if k >= 0 else e - S['C'][d][-1]; s, side = 2, -1
        x[d] = pts; sd[d] = s; ls[d] = side
    return x, sd, ls


def gsv(S):
    n = S['n']; dO, dH, dL, dC = S['dO'], S['dH'], S['dL'], S['dC']; x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    swing = np.where(dC > dO, dO - dL, np.where(dC < dO, dH - dO, np.minimum(dO - dL, dH - dO))); g = pd.Series(swing).rolling(4).mean().shift(1).to_numpy() * 1.8
    for d in range(10, n):
        if not g[d] > 0: continue
        if dC[d - 1] > dC[d - 6]: pts, s, side = stop_trade(S, d, up=dO[d] + g[d])
        elif dC[d - 1] < dC[d - 6]: pts, s, side = stop_trade(S, d, dn=dO[d] - g[d])
        else: continue
        x[d] = pts; sd[d] = s; ls[d] = side
    return x, sd, ls


def false_break(S):
    n = S['n']; O5, H5, L5, C5, _ = bars(S, 5); x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    for d in range(2, n):
        yh = S['dH'][d - 1]; yl = S['dL'][d - 1]; c = C5[d]; pts = 0.0; s = 0; side = 0
        i = first(c > yh)
        if i >= 0:
            j = first(c < yh, i + 1)
            if 0 <= j < 77: pts += O5[d][j + 1] - c[-1]; s += 2; side -= 1
        i = first(c < yl)
        if i >= 0:
            j = first(c > yl, i + 1)
            if 0 <= j < 77: pts += c[-1] - O5[d][j + 1]; s += 2; side += 1
        x[d] = pts; sd[d] = s; ls[d] = side
    return x, sd, ls


def turtle_soup(S):
    n = S['n']; dH, dL = S['dH'], S['dL']; x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    for d in range(21, n):
        H, L, O, C = S['H'][d], S['L'][d], S['O'][d], S['C'][d]; pts = 0.0; s = 0; side = 0
        w = dL[d - 20:d]; lo = w.min(); age = 20 - int(np.argmin(w))
        if age >= 4:
            i = first(L < lo)
            if i >= 0:
                lvl = lo + 5 * TICK; j = first(H >= lvl, i + 1)
                if j >= 0:
                    e = max(lvl, O[j]); stp = L[:j + 1].min() - TICK; k = first(L <= stp, j + 1); pts += ((min(stp, O[k]) - e) if k >= 0 else C[-1] - e); s += 2; side += 1
        w = dH[d - 20:d]; hi = w.max(); age = 20 - int(np.argmax(w))
        if age >= 4:
            i = first(H > hi)
            if i >= 0:
                lvl = hi - 5 * TICK; j = first(L <= lvl, i + 1)
                if j >= 0:
                    e = min(lvl, O[j]); stp = H[:j + 1].max() + TICK; k = first(H >= stp, j + 1); pts += ((e - max(stp, O[k])) if k >= 0 else e - C[-1]); s += 2; side -= 1
        x[d] = pts; sd[d] = s; ls[d] = side
    return x, sd, ls


def anti(S, m):
    n = S['n']; O, H, L, C, _ = bars(S, m); nb = O.shape[1]; f = lambda a: a.reshape(-1)
    hh = G.rmax(f(H), 7); ll = G.rmin(f(L), 7)
    with np.errstate(invalid='ignore', divide='ignore'): raw = 100 * (f(C) - ll) / (hh - ll)
    K = G.sma(np.nan_to_num(raw, nan=50.0), 4); Dd = G.sma(K, 10); K = K.reshape(n, nb); Dd = Dd.reshape(n, nb); x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    Kf = f(K); Df = f(Dd)
    for d in range(2, n):
        b = d * nb; t = 2
        while t < nb - 1:
            i = b + t; up = Df[i] > Df[i - 1] and Kf[i - 1] < Kf[i - 2] and Kf[i] > Kf[i - 1]; dn = Df[i] < Df[i - 1] and Kf[i - 1] > Kf[i - 2] and Kf[i] < Kf[i - 1]
            if not (up or dn): t += 1; continue
            e = O[d, t + 1]; last = min(t + 3, nb - 1); ex = C[d, last]; q = last
            for u in range(t + 1, last + 1):
                if up and L[d, u] <= L[d, t]: ex = min(L[d, t], O[d, u]); q = u; break
                if dn and H[d, u] >= H[d, t]: ex = max(H[d, t], O[d, u]); q = u; break
            x[d] += (ex - e) if up else (e - ex); sd[d] += 2; ls[d] += 1 if up else -1; t = q + 1
    return x, sd, ls


def holy_grail(S, m):
    n = S['n']; O, H, L, C, _ = bars(S, m); nb = O.shape[1]; f = lambda a: a.reshape(-1); h, l, c = f(H), f(L), f(C)
    tr = G.true_range(h, l, c); atr = G.wilder(tr, 14); um = h - G.lag(h); dm = G.lag(l) - l
    pdm = np.nan_to_num(np.where((um > dm) & (um > 0), um, 0.0)); mdm = np.nan_to_num(np.where((dm > um) & (dm > 0), dm, 0.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        pdi = G.wilder(pdm, 14) / atr; mdi = G.wilder(mdm, 14) / atr; adx = G.wilder(np.nan_to_num(100 * np.abs(pdi - mdi) / (pdi + mdi)), 14)
    e20 = G.ema(c, 20); h20 = G.lag(G.rmax(h, 20)); l20 = G.lag(G.rmin(l, 20)); x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    for d in range(3, n):
        b = d * nb; t = 1
        while t < nb - 1:
            i = b + t; strong = adx[i] > 30 and adx[i] > adx[i - 1]
            up = strong and pdi[i] > mdi[i] and l[i] <= e20[i]; dn = strong and mdi[i] > pdi[i] and h[i] >= e20[i]
            if not (up or dn): t += 1; continue
            u = t + 1; q = u
            if up and H[d, u] >= h[i] and h20[i] > h[i]:
                e = max(h[i], O[d, u]); stp = l[i]; tgt = h20[i]; ex = None
                if L[d, u] <= stp: ex = stp
                else:
                    for w in range(u, nb):
                        if w > u and L[d, w] <= stp: ex = min(stp, O[d, w]); q = w; break
                        if H[d, w] >= tgt: ex = max(tgt, O[d, w]) if w > u else tgt; q = w; break
                    if ex is None: ex = C[d, nb - 1]; q = nb - 1
                x[d] += ex - e; sd[d] += 2; ls[d] += 1
            elif dn and L[d, u] <= l[i] and l20[i] < l[i]:
                e = min(l[i], O[d, u]); stp = h[i]; tgt = l20[i]; ex = None
                if H[d, u] >= stp: ex = stp
                else:
                    for w in range(u, nb):
                        if w > u and H[d, w] >= stp: ex = max(stp, O[d, w]); q = w; break
                        if L[d, w] <= tgt: ex = min(tgt, O[d, w]) if w > u else tgt; q = w; break
                    if ex is None: ex = C[d, nb - 1]; q = nb - 1
                x[d] += e - ex; sd[d] += 2; ls[d] -= 1
            t = q + 1
    return x, sd, ls


def td_clop(S):
    n = S['n']; dO, dC = S['dO'], S['dC']; x = np.zeros(n); sd = np.zeros(n); ls = np.zeros(n)
    for d in range(2, n):
        hi = max(dO[d - 1], dC[d - 1]); lo = min(dO[d - 1], dC[d - 1])
        if dO[d] < lo: pts, s, side = stop_trade(S, d, up=hi)
        elif dO[d] > hi: pts, s, side = stop_trade(S, d, dn=lo)
        else: continue
        x[d] = pts; sd[d] = s; ls[d] = side
    return x, sd, ls


RULES = {'P1a': ('Crabel stretch breakout, every day', lambda S: crabel(S, 'a')), 'P1b': ('Crabel stretch breakout after NR4', lambda S: crabel(S, 'b')),
         'P1c': ('Crabel stretch breakout after NR7', lambda S: crabel(S, 'c')), 'P1d': ('Crabel stretch breakout after inside day + NR4', lambda S: crabel(S, 'd')),
         'P1e': ('Crabel stretch breakout after 2-bar narrow range', lambda S: crabel(S, 'e')), 'P1f': ('Crabel stretch breakout after a hook day', lambda S: crabel(S, 'f')),
         'P2': ('Williams greatest-swing-value breakout, exit at the close', gsv), 'P4': ("Unger false break of yesterday's high / low (5-minute closes)", false_break),
         'P5': ('Turtle Soup, same-day form', turtle_soup), 'P6a': ('Raschke Anti, 5-minute', lambda S: anti(S, 5)), 'P6b': ('Raschke Anti, 15-minute', lambda S: anti(S, 15)),
         'P7a': ('Raschke Holy Grail, 5-minute', lambda S: holy_grail(S, 5)), 'P7b': ('Raschke Holy Grail, 15-minute', lambda S: holy_grail(S, 15)),
         'P8': ('DeMark TD Clop, intraday trigger', td_clop)}


def usd(S, x, sd): return x / S['raw'] * 2 * PREF - sd * SIDE


def tstat(u): return float(u.mean() / u.std() * math.sqrt(len(u))) if u.std() > 0 else 0.0


def line(S, x, sd, ls):
    u = usd(S, x, sd); yr = S['dates'].year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= 60]; py = np.mean([u[yr == y].sum() > 0 for y in ys])
    o = np.argsort(u); d5 = u.copy(); d5[o[-5:]] = 0.0; g = x / S['raw'] * 2 * PREF; nt = int((sd > 0).sum())
    return dict(t=tstat(u), yr=u.mean() * 252, py=py, n=int(sd.sum() / 2), d5=tstat(d5), gross=g.mean() * 252, per=(u.sum() / max(1, sd.sum() / 2)), days=nt, long=u[ls > 0].sum() / len(u) * 252, short=u[ls < 0].sum() / len(u) * 252, u=u)


def main(which=None):
    t0 = time.time(); SS = {nm: rth(nm) for nm in ('nq', 'mnqx')}
    say(); say("=" * 170); say(f"GX PART B  RULES PUBLISHED BY INSTITUTIONS AND PROVEN TRADERS  gx_pro.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  1 micro, 2.35 ticks + $0.94 a side, $ at MNQ {PREF:,.0f}; "
        f"sessions NQ {SS['nq']['n']:,} / MNQ {SS['mnqx']['n']:,}; bar: t >= 3.0 on NQ 2010-19 AND t >= 2.0 on MNQ 2019-26"); say("=" * 170)
    say("   rule | era         | trades | $/yr net | $/yr before cost | $ a trade | t      | t without 5 best days | years + | long $/yr | short $/yr | verdict")
    for key, (title, fn) in RULES.items():
        if which and key not in which: continue
        R = {nm: line(SS[nm], *fn(SS[nm])) for nm in ('nq', 'mnqx')}; ok = R['nq']['t'] >= 3.0 and R['mnqx']['t'] >= 2.0
        say(f"   {key} {title}")
        for nm in ('nq', 'mnqx'):
            r = R[nm]; say(f"        | {ERA[nm]:11s} | {r['n']:6,d} | {r['yr']:+8,.0f} | {r['gross']:+16,.0f} | {r['per']:+9.2f} | {r['t']:+6.2f} | {r['d5']:+21.2f} | {r['py']:7.0%} | {r['long']:+9,.0f} | {r['short']:+10,.0f} | "
                         + ('' if nm == 'nq' else ('PASSES THE BAR -> gauntlet' if ok else 'DEAD')))
    say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
