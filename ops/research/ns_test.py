r"""DB family NS (DB_PLAN.txt amendment 1): does the DIRECTION of megacap news predict Nasdaq futures?
    python ns_test.py sleeves    NS1 / NS2 / NS5 stand-alone trades (NQ to 2019-05, MNQ after; ES / MES check)
    python ns_test.py band       NS3 band-leg filter in the exact book
    python ns_test.py columns    NS4 sentiment as model columns vs placebos (E5S method)
"""
import os, sys, math, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import red_rules as RR
import db_events as EV

WEB = EV.WEB; SENT = os.path.join(WEB, 'news_sent.parquet'); RES = os.path.join(HERE, 'DB_RESULTS.txt'); LINES = []
W = {'AAPL': 3, 'MSFT': 3, 'NVDA': 3, 'QQQ': 3, 'AMZN': 2, 'GOOGL': 2, 'GOOG': 2, 'META': 2, 'FB': 2, 'AVGO': 1, 'TSLA': 1}
DISC = ('2016-01-01', '2020-12-31'); HOLD = ('2021-01-01', '2026-10-15'); JOIN = pd.Timestamp('2019-05-06')


def say(s=''):
    print(s, flush=True); LINES.append(s)


def flush():
    with open(RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")
    LINES.clear()


def news():
    a = pd.read_parquet(SENT)
    w = a.symbols.fillna('').map(lambda s: max([W.get(x, 0) for x in s.split(',')] + [0])).astype(float)
    a = a[w > 0].copy(); a['w'] = w[w > 0] * a.score
    t = a.m.values.astype('datetime64[s]').astype(np.int64); o = np.argsort(t, kind='stable')
    return t[o], np.r_[0.0, np.cumsum(a.w.values[o])]


def S(nt, cum, at, mins):
    hi = np.searchsorted(nt, at, side='left'); lo = np.searchsorted(nt, at - mins * 60, side='left')
    return cum[hi] - cum[lo]


def minute_ts(day, md):
    return (np.int64(day) * 1440 + np.int64(md)) * 60


def sleeves_for(name, nt, cum):
    d = RR.load(name); ix, day = EV.index(d); days = np.unique(day[(d['md'] >= 570) & (d['md'] < 960)]); out = {'NS1': [], 'NS2': [], 'NS5': []}
    lo_, hi_ = EV.dnum('2016-01-01'), EV.dnum('2026-10-15')
    for dy in days:
        if not lo_ <= dy <= hi_: continue
        for md in range(600, 931, 30):
            s = S(nt, cum, minute_ts(dy, md), 60)
            if abs(s) < 2: continue
            side = 1 if s > 0 else -1; o_in = EV.px(d, ix, dy, md, 'o')
            for k, ex in (('NS1', md + 30), ('NS2', 955)):
                o_out = EV.px(d, ix, dy, ex, 'o')
                if o_in is not None and o_out is not None: out[k].append((dy, side * (o_out - o_in) / EV.px(d, ix, dy, md, 'raw_o') * RR.NUSD))
        t1 = minute_ts(dy, 569); t0 = minute_ts(dy - 1, 960); s = S(nt, cum, t1 + 60, (t1 + 60 - t0) // 60)
        if s != 0:
            o_in, o_out = EV.px(d, ix, dy, 575, 'o'), EV.px(d, ix, dy, 955, 'o')
            if o_in is not None and o_out is not None: out['NS5'].append((dy, (1 if s > 0 else -1) * (o_out - o_in) / EV.px(d, ix, dy, 575, 'raw_o') * RR.NUSD))
    return out


def window(tr, a, b):
    a, b = EV.dnum(a), EV.dnum(b); return [x for x in tr if a <= x[0] <= b]


def sleeves():
    t0 = time.time(); nt, cum = news()
    say(); say("=" * 160); say(f"DB family NS  NEWS DIRECTION SLEEVES  ns_test.py sleeves  {pd.Timestamp.now():%Y-%m-%d %H:%M}  FinBERT on {len(nt):,} weighted headlines; 1 micro, ${EV.C235:.2f} / ${EV.C45:.2f} a round trip"); say("=" * 160)
    nq = sleeves_for('nq', nt, cum); mnq = sleeves_for('mnqx', nt, cum); j = EV.dnum(JOIN)
    disc = {k: [x for x in nq[k] if x[0] < j] + [x for x in mnq[k] if x[0] >= j] for k in nq}
    surv = []
    for k, tr in disc.items():
        g = EV.grade(window(tr, *DISC), EV.C235); ok = g['t'] >= 2.6 and g['lose'] <= g['ny'] / 2 and g['td5'] >= 2.0
        say(f"   {k} discovery 2016-20: {g['n']:5d} trades ${g['per']:+7.1f} a trade t {g['t']:+6.2f} (zero cost {g['t0']:+6.2f}) drop-5 {g['td5']:+6.2f} ${g['usd']:+7,.0f}/yr "
            f"years against {g['lose']}/{g['ny']} -> {'PASSES DISCOVERY' if ok else 'dead'}")
        if ok: surv.append(k)
    if not surv: say("   HOLDOUT not opened - nothing passed discovery.")
    for k in surv:
        g = EV.grade(window(disc[k], *HOLD), EV.C235); g4 = EV.grade(window(disc[k], *HOLD), EV.C45)
        say(f"   {k} HOLDOUT 2021-26 MNQ: {g['n']:5d} trades ${g['per']:+7.1f} t {g['t']:+6.2f} (4.5 ticks {g4['t']:+6.2f}) years against {g['lose']}/{g['ny']}")
        es = sleeves_for('es', nt, cum); mes = sleeves_for('mes', nt, cum)
        ge = EV.grade(window([x for x in es[k] if x[0] < j] + [x for x in mes[k] if x[0] >= j], '2016-01-01', '2026-10-15'), EV.C235)
        say(f"   {k} ES/MES 2016-26: t {ge['t']:+6.2f} ${ge['per']:+7.1f} a trade")
    say(f"3 trials; run {time.time() - t0:.0f} s"); flush()


def band():
    import e5b_lab as L, e5c_fast as C, e5u_bandml as UB
    t0 = time.time(); C.load(); M = C.M; L.OUT = RES; nt, cum = news()
    say(); say("=" * 160); say(f"DB family NS  NS3 BAND-LEG NEWS FILTER  ns_test.py band  {pd.Timestamp.now():%Y-%m-%d %H:%M}  exact book 1 + 1, 4.5 ticks"); say("=" * 160)
    model = C.path(M.g5, M.g15, 'set', M.grid); BT = UB.trades(); bdec = BT.j0.values + 5
    ts = (pd.DatetimeIndex(BT.date).values.astype('datetime64[m]').astype(np.int64) + 570 + bdec) * 60
    s = S(nt, cum, ts, 60); skip = (np.abs(s) >= 2) & (np.sign(s) != BT.d.values) & (pd.DatetimeIndex(BT.date) >= '2016-01-01')
    u = BT.usd.values; agree = (np.abs(s) >= 2) & (np.sign(s) == BT.d.values)
    say(f"   band trades since 2016 {int((pd.DatetimeIndex(BT.date) >= '2016-01-01').sum())}: news against {int(skip.sum())} (${u[skip].mean():+.1f} a trade), news with {int(agree.sum())} (${u[agree].mean():+.1f}), "
        f"no strong news ${u[(np.abs(s) < 2) & (pd.DatetimeIndex(BT.date) >= '2016-01-01').values].mean():+.1f}  (2.35 ticks)")
    base, _ = C.simm(model + M.band, 4.5); x, _ = C.simm(model + UB.path_with(BT, np.where(skip, 0.0, 1.0)), 4.5)
    A_ = (base.index >= DISC[0]) & (base.index <= DISC[1]); B_ = base.index >= HOLD[0]
    shp = lambda q: q.mean() / q.std() * np.sqrt(252) if q.std() > 0 else 0.0
    sel = shp(x[A_]) > shp(base[A_]) and L.mdd(x[A_]) <= L.mdd(base[A_]); d = (x[B_] - base[B_]).values; t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else 0.0
    say(f"   select 2016-20: Sharpe {shp(x[A_]):.2f} vs {shp(base[A_]):.2f}, DD ${L.mdd(x[A_]):,.0f} vs ${L.mdd(base[A_]):,.0f} -> {'SELECTED' if sel else 'not selected'}")
    if sel: say(f"   confirm 2021-26: Sharpe {shp(x[B_]):.2f} vs {shp(base[B_]):.2f}, {(x[B_] - base[B_]).mean() * 252:+,.0f}/yr, paired t {t:+.2f} -> {'CONFIRMED' if t >= 2.0 and L.mdd(x[B_]) <= L.mdd(base[B_]) else 'DEAD'}")
    say(f"1 trial; run {time.time() - t0:.0f} s"); flush()


def columns():
    import e5b_lab as L, e5s_lab as ES
    ES.OUT = RES; L.setup(band=False); now, opn = ES.times(); nt, cum = news(); w = now.astype('datetime64[s]').astype(np.int64)
    yr = L.G.T.date.dt.year.values; ok = yr >= 2016
    fx = pd.DataFrame({f's{m}': np.where(ok, S(nt, cum, w, m), np.nan) for m in (15, 60, 240)})
    L.say(f"NS4 news direction columns from {len(nt):,} FinBERT-scored headlines; share of decisions with |S(60)| >= 2 since 2018: {np.mean(np.abs(fx.s60[yr >= 2018]) >= 2):.0%}")
    ES.run('NS4', 'news direction: FinBERT net sentiment of megacap / QQQ headlines over 15 / 60 / 240 minutes - 3 columns', fx, first=2018, split=2022)


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'sleeves': sleeves()
    elif c == 'band': band()
    elif c == 'columns': columns()
    else: print(__doc__)
