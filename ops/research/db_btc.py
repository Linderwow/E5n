r"""DB family BX (DB_PLAN.txt amendment 2): bitcoin's move while the stock market is closed -> next Nasdaq futures session.
    python db_btc.py run
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import red_rules as RR
import db_events as EV

BTC = os.path.join(EV.WEB, 'btc_usd_hourly_coinbase.csv')
WIN = {'nq': ('2015-08-01', '2019-05-03'), 'mnqx': ('2019-05-06', '2026-10-15'), 'es': ('2015-08-01', '2019-05-03'), 'mes': ('2019-05-06', '2026-10-15')}


def btc():
    b = pd.read_csv(BTC); t = pd.to_datetime(b.time_utc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    return pd.Series(b.close.values, index=t + pd.Timedelta(hours=1)).sort_index()


def at(s, ts):
    i = s.index.searchsorted(ts, side='right') - 1
    return None if i < 0 or (ts - s.index[i]) > pd.Timedelta(hours=2) else float(s.iat[i])


def trades(name, bx):
    d = RR.load(name); ix, day = EV.index(d); a, b = (EV.dnum(x) for x in WIN[name]); out = {'BX1': [], 'BX2': [], 'BX3': []}
    days = np.unique(day[(d['md'] >= 570) & (d['md'] < 960)])
    for dy in days:
        if not a <= dy <= b: continue
        D = pd.Timestamp(0) + pd.Timedelta(days=int(dy))
        if D.weekday() == 0:
            p0, p1 = at(bx, D - pd.Timedelta(days=3) + pd.Timedelta(hours=16)), at(bx, D - pd.Timedelta(days=1) + pd.Timedelta(hours=17))
            if p0 and p1 and p1 != p0:
                s = 1 if p1 > p0 else -1
                o_in, o_out = EV.px(d, ix, dy - 1, 1080, 'o'), EV.px(d, ix, dy, 565, 'o')
                if o_in is not None and o_out is not None: out['BX1'].append((dy, s * (o_out - o_in) / EV.px(d, ix, dy - 1, 1080, 'raw_o') * RR.NUSD))
                o_in, o_out = EV.px(d, ix, dy, 575, 'o'), EV.px(d, ix, dy, 955, 'o')
                if o_in is not None and o_out is not None: out['BX2'].append((dy, s * (o_out - o_in) / EV.px(d, ix, dy, 575, 'raw_o') * RR.NUSD))
        else:
            p0, p1 = at(bx, D - pd.Timedelta(days=1) + pd.Timedelta(hours=16)), at(bx, D + pd.Timedelta(hours=9))
            if p0 and p1 and p1 != p0:
                s = 1 if p1 > p0 else -1; o_in, o_out = EV.px(d, ix, dy, 575, 'o'), EV.px(d, ix, dy, 955, 'o')
                if o_in is not None and o_out is not None: out['BX3'].append((dy, s * (o_out - o_in) / EV.px(d, ix, dy, 575, 'raw_o') * RR.NUSD))
    return out


def run():
    t0 = time.time(); bx = btc(); EV.RES = os.path.join(HERE, 'DB_RESULTS.txt')
    EV.say(); EV.say("=" * 160); EV.say(f"DB family BX  BITCOIN WHILE STOCKS SLEEP  db_btc.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  BTC hourly {bx.index.min():%Y-%m-%d} .. {bx.index.max():%Y-%m-%d}; cost ${EV.C235:.2f}"); EV.say("=" * 160)
    disc = trades('nq', bx); surv = []
    for k, tr in disc.items():
        g = EV.grade(tr, EV.C235); ok = abs(g['t']) >= 2.6 and g['t'] > 0 and g['lose'] <= g['ny'] / 2 and g['td5'] >= 2.0
        EV.say(f"   {k} NQ 2015-19: {g['n']:4d} trades ${g['per']:+7.1f} a trade t {g['t']:+6.2f} (zero cost {g['t0']:+6.2f}) drop-5 {g['td5']:+6.2f} years against {g['lose']}/{g['ny']} -> {'PASSES DISCOVERY' if ok else 'dead'}")
        if ok: surv.append(k)
    if not surv: EV.say("   HOLDOUT not opened - nothing passed discovery.")
    for m in ('mnqx', 'es', 'mes') if surv else ():
        o2 = trades(m, bx)
        for k in surv:
            g = EV.grade(o2[k], EV.C235); g4 = EV.grade(o2[k], EV.C45)
            EV.say(f"   {k} {m:5s}: {g['n']:4d} trades ${g['per']:+7.1f} t {g['t']:+6.2f} (4.5 ticks {g4['t']:+6.2f}) years against {g['lose']}/{g['ny']}")
    EV.say(f"3 trials; run {time.time() - t0:.0f} s")
    with open(EV.RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(EV.LINES) + "\n")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'run': run()
    else: print(__doc__)
