r"""REL (REL_PLAN.txt): no band entry at the 10:00 check on ISM release days.
    python rel_test.py run
"""
import os, sys, time, datetime as dt
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
import e5u_bandml as UB
import e5n_calendar as CAL
from e5b_lab import G, say

TK = 4.5


def holidays(y):
    out = set()
    for d in (dt.date(y, 1, 1), dt.date(y, 7, 4)):
        out.add(CAL._observed(d))
    out.add(CAL._nth_weekday(y, 9, 0, 1))
    return out


def nth_business(y, m, n):
    d = dt.date(y, m, 1); k = 0
    while True:
        if d.weekday() < 5 and d not in holidays(y):
            k += 1
            if k == n: return d
        d += dt.timedelta(days=1)


def release_days(y0, y1):
    mfg, svc = set(), set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            mfg.add(nth_business(y, m, 1)); svc.add(nth_business(y, m, 3))
    return mfg, svc


def tstat(x):
    x = np.asarray(x, float); return x.mean() / x.std(ddof=1) * np.sqrt(len(x)) if len(x) > 1 and x.std() > 0 else 0.0


def run():
    t0 = time.time(); C.load(); M = C.M; L.OUT = os.path.join(HERE, 'REL_RESULTS.txt')
    say(); say("=" * 150); say(f"REL  BAND ENTRIES INTO A 10:00 RELEASE  rel_test.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  exact book 1 + 1, {TK} ticks a side"); say("=" * 150)
    model = C.path(M.g5, M.g15, 'set', M.grid); band = M.band; BT = UB.trades()
    bdec = BT.j0.values + 5; day = pd.DatetimeIndex(BT.date).date
    mfg, svc = release_days(2010, 2026)
    is_m = np.array([d in mfg for d in day]); is_s = np.array([d in svc for d in day]); at10 = bdec == 30
    sd = pd.DatetimeIndex(M.dates).date; nm_ = sum(d in mfg for d in sd); ns_ = sum(d in svc for d in sd)
    say(f"   sessions: {len(sd):,}, ISM manufacturing days among them {nm_}, services days {ns_}; band trades {len(BT):,}, entered at 10:00 {int(at10.sum()):,}")
    A_ = np.asarray(BT.date <= L.JOIN) & np.asarray(BT.date >= '2013-01-01'); B_ = np.asarray(BT.date > L.JOIN)
    for lab, w in (('10:00 entries on ISM manufacturing days', at10 & is_m), ('10:00 entries on ISM services days', at10 & is_s),
                   ('10:00 entries on other days', at10 & ~is_m & ~is_s), ('all band entries', np.ones(len(BT), bool))):
        u = BT.usd.values
        say(f"   {lab:42s} n {int(w.sum()):5d} ${u[w].mean():7.1f} a trade (t {tstat(u[w]):+.2f}) | 2013-19 n {int((w & A_).sum()):4d} ${u[w & A_].mean() if (w & A_).any() else 0:7.1f} "
            f"| 2019-26 n {int((w & B_).sum()):4d} ${u[w & B_].mean() if (w & B_).any() else 0:7.1f}   (2.35 ticks)")
    V = {'R1 no 10:00 band entry on ISM manufacturing days': at10 & is_m, 'R2 no 10:00 band entry on ISM manufacturing or services days': at10 & (is_m | is_s)}
    base, _ = C.simm(model + band, TK)
    sel_w = (base.index >= '2013-01-01') & (base.index <= L.JOIN); Bw = base.index > L.JOIN
    shp = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0.0
    say(f"   baseline 2013-19: Sharpe {shp(base[sel_w]):.2f} ${base[sel_w].mean() * 252:,.0f}/yr DD ${L.mdd(base[sel_w]):,.0f} | 2019-26: Sharpe {shp(base[Bw]):.2f} "
        f"${base[Bw].mean() * 252:,.0f}/yr DD ${L.mdd(base[Bw]):,.0f}")
    res = {}
    for nm, skip in V.items():
        s, _ = C.simm(model + UB.path_with(BT, np.where(skip, 0.0, 1.0)), TK)
        sel = shp(s[sel_w]) > shp(base[sel_w]) and L.mdd(s[sel_w]) <= L.mdd(base[sel_w]); res[nm] = (s, sel)
        say(f"   {nm:62s} skips {int(skip.sum()):4d} | 2013-19 Sh {shp(s[sel_w]):.2f} ({shp(s[sel_w]) - shp(base[sel_w]):+.2f}) DD ${L.mdd(s[sel_w]):,.0f} {'SEL' if sel else '   '}| "
            f"2019-26 Sh {shp(s[Bw]):.2f} ({shp(s[Bw]) - shp(base[Bw]):+.2f}) {(s[Bw] - base[Bw]).mean() * 252:+,.0f}/yr DD ${L.mdd(s[Bw]):,.0f}")
    selected = [nm for nm, (_, sel) in res.items() if sel]; bar = 2.0 if len(selected) == 1 else 2.4
    say(); say(f"   CONFIRMATION on 2019-26 for {len(selected)} selected (bar paired t >= {bar}):" if selected else "   CONFIRMATION: nothing selected.")
    for nm in selected:
        s = res[nm][0]; d = (s[Bw] - base[Bw]).values; t = tstat(d)
        ok = shp(s[Bw]) > shp(base[Bw]) and L.mdd(s[Bw]) <= L.mdd(base[Bw]) and t >= bar
        yrs = (s - base)[s.index >= '2013-01-01'].groupby(s.index[s.index >= '2013-01-01'].year).sum()
        say(f"   {nm}: paired t {t:+.2f} -> {'CONFIRMED' if ok else 'DEAD'} | $ by year vs baseline: " + ", ".join(f"{y}: {v:+,.0f}" for y, v in yrs.items()))
    say(f"2 trials; run {time.time() - t0:.0f} s"); L.flush()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'run': run()
    else: print(__doc__)
