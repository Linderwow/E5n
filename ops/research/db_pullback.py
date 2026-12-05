r"""DB family PB (DB_PLAN.txt amendment 3): band-leg entries / exits on the first counter / favourable 5-minute bar.
    python db_pullback.py run
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
from e5b_lab import G, say

TK = 4.5


def overlay(B, close, exits):
    n, m = B.shape; out = np.zeros_like(B)
    for r in range(n):
        a = 0.0; wd = 0.0; st = -1
        for j in range(m):
            w = B[r, j]; mv = close[r, j] - close[r, j - 1] if j > 0 and np.isfinite(close[r, j]) and np.isfinite(close[r, j - 1]) else 0.0
            if a != 0:
                if w == a: pass
                elif not exits or mv * a > 0:
                    a = 0.0
                    if w != 0: wd, st = w, j
            elif w != 0:
                if wd != w: wd, st = w, j
                elif j > st and mv * w < 0: a = w; wd = 0.0
            else:
                wd = 0.0
            out[r, j] = a
    return out


def expand(P):
    M = C.M; gi = (M.dec - 15) // 5
    return np.where((M.dec >= 15)[None, :], P[:, np.clip(gi, 0, 74)], 0.0)


def run():
    t0 = time.time(); C.load(); M = C.M; L.OUT = os.path.join(HERE, 'DB_RESULTS.txt')
    say(); say("=" * 160); say(f"DB family PB  PULLBACK EXECUTION OF THE BAND LEG  db_pullback.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  exact book 1 + 1, {TK} ticks"); say("=" * 160)
    model = C.path(M.g5, M.g15, 'set', M.grid); close = G.diag['close']
    same = overlay(G.band, close, False); chk = float(np.abs(expand(G.band) - M.band).max())
    say(f"   check: band path re-expanded == the book's band path: max |diff| {chk:.0f}")
    base, tb = C.simm(model + M.band, TK)
    A_ = (base.index >= '2013-01-01') & (base.index <= L.JOIN); B_ = base.index > L.JOIN
    shp = lambda q: q.mean() / q.std() * np.sqrt(252) if q.std() > 0 else 0.0
    say(f"   baseline 2013-19 Sharpe {shp(base[A_]):.2f} ${base[A_].mean() * 252:,.0f}/yr DD ${L.mdd(base[A_]):,.0f} | 2019-26 Sharpe {shp(base[B_]):.2f} ${base[B_].mean() * 252:,.0f}/yr DD ${L.mdd(base[B_]):,.0f}")
    bl, _ = C.simm(M.band, TK); res = {}
    for nm, ex in (('PB1 enter on the first counter bar', False), ('PB2 PB1 + exit on the first favourable bar', True)):
        P = expand(overlay(G.band, close, ex)); s, tr = C.simm(model + P, TK); bo, _ = C.simm(P, TK)
        ents = int(((np.diff(np.c_[np.zeros(G.n), overlay(G.band, close, ex)], axis=1) != 0) & (overlay(G.band, close, ex) != 0)).sum())
        sel = shp(s[A_]) > shp(base[A_]) and L.mdd(s[A_]) <= L.mdd(base[A_]); res[nm] = (s, sel)
        say(f"   {nm:44s} entries {ents:5,d} | band alone 2013-19 ${bo[A_].mean() * 252:,.0f}/yr vs ${bl[A_].mean() * 252:,.0f} | book 2013-19 Sh {shp(s[A_]):.2f} ({shp(s[A_]) - shp(base[A_]):+.2f}) "
            f"DD ${L.mdd(s[A_]):,.0f} {'SEL' if sel else '   '}| 2019-26 Sh {shp(s[B_]):.2f} ({shp(s[B_]) - shp(base[B_]):+.2f}) {(s[B_] - base[B_]).mean() * 252:+,.0f}/yr DD ${L.mdd(s[B_]):,.0f}")
    sel = [k for k, v in res.items() if v[1]]; bar = 2.0 if len(sel) == 1 else 2.4
    say(f"   CONFIRMATION on 2019-26 for {len(sel)} selected (bar paired t >= {bar}):" if sel else "   CONFIRMATION: nothing selected.")
    for nm in sel:
        s = res[nm][0]; d = (s[B_] - base[B_]).values; t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else 0.0
        ok = shp(s[B_]) > shp(base[B_]) and L.mdd(s[B_]) <= L.mdd(base[B_]) and t >= bar
        yrs = (s - base)[s.index >= '2013-01-01'].groupby(s.index[s.index >= '2013-01-01'].year).sum()
        say(f"   {nm}: paired t {t:+.2f} -> {'CONFIRMED' if ok else 'DEAD'} | $ by year: " + ", ".join(f"{y}: {v:+,.0f}" for y, v in yrs.items()))
    say(f"2 trials; run {time.time() - t0:.0f} s"); L.flush()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'run': run()
    else: print(__doc__)
