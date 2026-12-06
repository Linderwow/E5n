r"""CX F1 (quiet-day band filter: gap in its middle third AND vol120 in its low third) re-tested with the filter INSIDE the band engine
(B.run gate: a blocked check leaves the leg flat and a later check the same day may still enter), as it would be deployed.
Code review 2026-12-06 finding 3 (path_with deletes whole trades). Same cut-offs as cx_confirm.py; not a new trial.
    python cx_gate.py
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
import db_pullback as PB
from e5b_lab import G, say

GAP = (-0.00077, 0.00197); VOL = 0.00028; TK = 4.5


def main():
    t0 = time.time(); C.load(); M = C.M; L.OUT = os.path.join(HERE, 'CX_RESULTS.txt')
    T = G.T[['date', 'dec', 'gap', 'vol120']].copy(); T['date'] = pd.to_datetime(T.date)
    blk = (T.gap > GAP[0]) & (T.gap <= GAP[1]) & (T.vol120 <= VOL)
    key = set(zip(T.date[blk].dt.normalize(), T.dec[blk].astype(int)))

    def gate(date, minute, new, regular):
        return (pd.Timestamp(date).normalize(), int(minute) - 570) not in key
    bp = L.band_path(gate=gate); band = PB.expand(bp)
    model = C.path(M.g5, M.g15, 'set', M.grid)
    base, _ = C.simm(model + M.band, TK); x, _ = C.simm(model + band, TK); bb, _ = C.simm(M.band, TK); bx, _ = C.simm(band, TK)
    A_ = (base.index >= '2013-01-01') & (base.index <= L.JOIN); B_ = base.index > L.JOIN
    shp = lambda q: q.mean() / q.std() * np.sqrt(252) if q.std() > 0 else 0.0
    tt = lambda d: d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else 0.0
    say(); say("=" * 150); say(f"CX F1 WITH THE FILTER INSIDE THE BAND ENGINE  cx_gate.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  exact book 1 + 1 and band alone, {TK} ticks; blocked checks {int(blk.sum()):,}"); say("=" * 150)
    for lab, b0, b1 in (('book 1 + 1', base, x), ('band leg alone', bb, bx)):
        d = (b1[B_] - b0[B_]).values
        say(f"   {lab:15s}: 2013-19 Sharpe {shp(b1[A_]):.2f} vs {shp(b0[A_]):.2f}, DD ${L.mdd(b1[A_]):,.0f} vs ${L.mdd(b0[A_]):,.0f} | 2019-26 Sharpe {shp(b1[B_]):.2f} vs {shp(b0[B_]):.2f}, "
            f"{d.mean() * 252:+,.0f}/yr, paired t {tt(d):+.2f}, DD ${L.mdd(b1[B_]):,.0f} vs ${L.mdd(b0[B_]):,.0f}")
    say(f"   (as run on 2026-11-17 with whole trades deleted: book 2019-26 +$106/yr, paired t +1.14)  run {time.time() - t0:.0f} s"); L.flush()


if __name__ == '__main__':
    main()
