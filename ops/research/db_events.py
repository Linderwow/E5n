r"""DB family EV (DB_PLAN.txt): drift after scheduled releases on NQ / MNQ / ES / MES 1-minute bars.
    python db_events.py run
"""
import os, sys, json, math, time, datetime as dt
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import red_rules as RR
import e5n_calendar as CAL

WEB = os.path.join(os.path.dirname(OPS), 'data', 'web'); RES = os.path.join(HERE, 'DB_RESULTS.txt'); LINES = []
NUSD = RR.NUSD; C235 = RR.COST; C45 = 2 * (4.5 * 0.5 + 0.61)
WIN = RR.WIN


def say(s=''):
    print(s, flush=True); LINES.append(s)


def dnum(d):
    return int(pd.Timestamp(d).value // 86_400_000_000_000)


def calendars():
    j = json.load(open(os.path.join(WEB, 'bls_release_dates.json'), encoding='utf-8'))
    bls = {dnum(x) for k in ('cpi', 'ppi', 'empsit') for x in j[k]}
    fomc = {dnum(x.strip()) for x in open(os.path.join(WEB, 'fomc_dates.txt'), encoding='utf-8') if x.strip() and not x.startswith('#')}
    a = json.load(open(os.path.join(WEB, 'treasury_auctions_10y30y.json'), encoding='utf-8'))['data']
    auc = {dnum(x['auction_date']) for x in a if x['closing_time_comp'] == '01:00 PM' and x['inflation_index_security'] == 'No'}
    hol = lambda y: {CAL._observed(dt.date(y, 1, 1)), CAL._observed(dt.date(y, 7, 4)), CAL._nth_weekday(y, 9, 0, 1)}
    ism = set()
    for y in range(2010, 2027):
        for m in range(1, 13):
            d = dt.date(y, m, 1)
            while d.weekday() >= 5 or d in hol(y): d += dt.timedelta(days=1)
            ism.add(dnum(d))
    full = lambda s: {x for x in s if CAL.full_session((pd.Timestamp(0) + pd.Timedelta(days=x)).date())}
    return dict(bls=full(bls), fomc=full(fomc), auc=full(auc), ism=full(ism))


def index(d):
    day = d['t'] // 1440
    return {(int(a), int(b)): i for i, (a, b) in enumerate(zip(day, d['md']))}, day


def px(d, ix, day, md, field):
    i = ix.get((day, md))
    if i is None: return None
    return d['o'][i] - d['sh'][i] if field == 'raw_o' else d[field][i]


SPECS = {
    'EV1': ('bls', 509, 514, 515, 575), 'EV2': ('bls', 509, 514, 515, 630), 'EV3': ('bls', 509, 514, 515, 955),
    'EV4': ('fomc', 839, 844, 845, 955), 'EV5': ('fomc', 839, 884, 885, 955), 'EV6': ('ism', 599, 604, 605, 660),
}


def trades(name, cal):
    d = RR.load(name); ix, day = index(d); a, b = (dnum(x) for x in WIN[name]); out = {}
    for code, (kind, pre, last, ent, ex) in SPECS.items():
        for sgn, tag in ((1, 'CONT'), (-1, 'REV')):
            tr = []
            for dy in sorted(cal[kind]):
                if not a <= dy <= b: continue
                c0, c1, o_in, o_out = px(d, ix, dy, pre, 'c'), px(d, ix, dy, last, 'c'), px(d, ix, dy, ent, 'o'), px(d, ix, dy, ex, 'o')
                if None in (c0, c1, o_in, o_out) or c1 == c0: continue
                side = sgn * (1 if c1 > c0 else -1)
                tr.append((dy, side * (o_out - o_in) / px(d, ix, dy, ent, 'raw_o') * NUSD))
            out[f'{code} {tag}'] = tr
    tr = []
    for dy in sorted(cal['auc']):
        if not a <= dy <= b: continue
        o_in, o_out = px(d, ix, dy, 781, 'o'), px(d, ix, dy, 955, 'o')
        if None in (o_in, o_out): continue
        tr.append((dy, (o_out - o_in) / px(d, ix, dy, 781, 'raw_o') * NUSD))
    out['EV7 LONG'] = tr
    return out


def grade(tr, cost):
    if len(tr) < 5: return dict(n=len(tr), t=0.0, t0=0.0, usd=0.0, per=0.0, lose=0, ny=0, td5=0.0)
    u = np.array([x for _, x in tr]); w = u - cost; yrs = pd.to_datetime(np.array([x for x, _ in tr]) * 86400, unit='s').year
    tt = lambda y: float(y.mean() / y.std(ddof=1) * math.sqrt(len(y))) if y.std() > 0 else 0.0
    yy = pd.Series(w).groupby(yrs).sum(); srt = np.sort(w); top = srt[:-5] if w.mean() > 0 else srt[5:]
    return dict(n=len(tr), t=tt(w), t0=tt(u), usd=float(w.sum() / max(len(set(yrs)), 1)), per=float(w.mean()), lose=int((np.sign(yy) != np.sign(w.mean())).sum()), ny=len(yy), td5=tt(top))


def run():
    t0 = time.time(); cal = calendars()
    say(); say("=" * 160); say(f"DB family EV  DRIFT AFTER SCHEDULED RELEASES  db_events.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  1 micro at MNQ 27,875; cost ${C235:.2f} (2.35 ticks) / ${C45:.2f} (4.5 ticks) a round trip"); say("=" * 160)
    say("   calendar days (full sessions): " + ", ".join(f"{k} {len(v)}" for k, v in cal.items()))
    disc = trades('nq', cal); surv = []
    for k, tr in disc.items():
        g = grade(tr, C235); ok = abs(g['t']) >= 3.0 and g['lose'] <= g['ny'] / 2 and abs(g['td5']) >= 2.0 and g['t'] > 0
        say(f"   {k:10s} NQ 2010-19: {g['n']:4d} trades  ${g['per']:+7.1f} a trade  t {g['t']:+6.2f} (zero cost {g['t0']:+6.2f})  drop-5 t {g['td5']:+6.2f}  "
            f"${g['usd']:+7,.0f}/yr  years against {g['lose']}/{g['ny']} -> {'PASSES DISCOVERY' if ok else 'dead'}")
        if ok: surv.append(k)
    if not surv: say("   HOLDOUT not opened - nothing passed discovery.")
    for m in ('mnqx', 'es', 'mes') if surv else ():
        o2 = trades(m, cal)
        for k in surv:
            g = grade(o2[k], C235); g4 = grade(o2[k], C45)
            say(f"   {k:10s} {m:5s}: {g['n']:4d} trades  ${g['per']:+7.1f} a trade  t {g['t']:+6.2f} (4.5 ticks {g4['t']:+6.2f}, zero cost {g['t0']:+6.2f})  ${g['usd']:+7,.0f}/yr  years against {g['lose']}/{g['ny']}")
    say(f"13 trials; run {time.time() - t0:.0f} s")
    with open(RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'run': run()
    else: print(__doc__)
