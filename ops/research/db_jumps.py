r"""DB family JN (DB_PLAN.txt amendment 4): 15-minute price jumps on Nasdaq futures with / without a megacap headline.
    python db_jumps.py run
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import red_rules as RR
import db_events as EV

NEWS = os.path.join(EV.WEB, 'news_times.parquet'); JOIN = EV.dnum('2019-05-06')
DISC = ('2016-01-01', '2020-12-31'); HOLD = ('2021-01-01', '2026-10-15')


def news_secs():
    t = pd.read_parquet(NEWS).m.values.astype('datetime64[s]').astype(np.int64); return np.sort(t)


def has_news(nt, a, b):
    return np.searchsorted(nt, b, side='right') - np.searchsorted(nt, a, side='right') > 0


def sessions(name):
    d = RR.load(name); day = d['t'] // 1440; md = d['md']; rth = (md >= 570) & (md < 960)
    out = {}
    for dy in np.unique(day[rth]):
        w = np.flatnonzero((day == dy) & rth)
        c = np.full(390, np.nan); o = np.full(390, np.nan); sh = np.full(390, np.nan); c[md[w] - 570] = d['c'][w]; o[md[w] - 570] = d['o'][w]; sh[md[w] - 570] = d['sh'][w]
        if np.isnan(c).sum() > 60: continue
        out[int(dy)] = (pd.Series(c).ffill().values, o, sh)
    return out


def events(name, nt, cal):
    S = sessions(name); days = sorted(S); r15 = {}; ev = []
    for dy in days:
        c = S[dy][0]; r = np.full(390, np.nan); r[15:] = c[15:] / c[:-15] - 1; r15[dy] = r
    for i, dy in enumerate(days):
        if i < 20: continue
        hist = np.concatenate([r15[x][15:] for x in days[i - 20:i]]); sg = np.nanstd(hist)
        if not sg > 0: continue
        r = r15[dy]; c, o, sh = S[dy]
        for k in range(15, 361):
            if not np.isfinite(r[k]) or abs(r[k]) < 3 * sg: continue
            lo, hi = k - 14 + 570, k + 1 + 570
            sched = (dy in cal['ism'] and lo <= 600 <= hi) or (dy in cal['fomc'] and (lo <= 840 <= hi or lo <= 870 <= hi))
            if sched: break
            base = dy * 86400
            nw = has_news(nt, base + lo * 60, base + hi * 60)
            j7 = days[i - 7]; pl = has_news(nt, j7 * 86400 + lo * 60, j7 * 86400 + hi * 60)
            side = 1 if r[k] > 0 else -1; ein = o[k + 1] if k + 1 < 390 else np.nan
            e60, eod = o[min(k + 61, 385)], o[385]
            if np.isfinite(ein) and np.isfinite(e60) and np.isfinite(eod):
                ev.append((dy, nw, pl, side * (e60 - ein) / (ein - sh[k + 1]) * RR.NUSD, side * (eod - ein) / (ein - sh[k + 1]) * RR.NUSD))
            break
    return pd.DataFrame(ev, columns=['day', 'news', 'placebo', 'u60', 'ueod'])


def joined(a, b):
    return pd.concat([a[a.day < JOIN], b[b.day >= JOIN]], ignore_index=True)


def win(E, w):
    a, b = EV.dnum(w[0]), EV.dnum(w[1]); return E[(E.day >= a) & (E.day <= b)]


def tr(E, flag, col):
    x = E[E[flag]]; return list(zip(x.day.values, x[col].values))


def run():
    t0 = time.time(); nt = news_secs(); cal = EV.calendars(); EV.RES = os.path.join(HERE, 'DB_RESULTS.txt')
    EV.say(); EV.say("=" * 160); EV.say(f"DB family JN  JUMPS WITH NEWS  db_jumps.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  {len(nt):,} headline times; cost ${EV.C235:.2f} a round trip"); EV.say("=" * 160)
    E = joined(events('nq', nt, cal), events('mnqx', nt, cal)); E['year'] = pd.to_datetime(E.day * 86400, unit='s').dt.year
    yc = E[E.year >= 2016].groupby('year').agg(jumps=('day', 'size'), news=('news', 'sum'))
    EV.say("   first jumps a year (news): " + ", ".join(f"{y}: {int(r.jumps)} ({int(r.news)})" for y, r in yc.iterrows()))
    D = win(E, DISC); surv = []
    for code, col in (('JN1', 'u60'), ('JN2', 'ueod')):
        g = EV.grade(tr(D, 'news', col), EV.C235); gp = EV.grade(tr(D, 'placebo', col), EV.C235)
        gn = EV.grade(list(zip(D[~D.news].day.values, D[~D.news][col].values)), EV.C235)
        ok = g['t'] >= 2.6 and g['td5'] >= 2.0 and g['lose'] <= g['ny'] / 2
        EV.say(f"   {code} news jumps 2016-20: {g['n']:4d} ${g['per']:+7.1f} a trade t {g['t']:+6.2f} (zero cost {g['t0']:+6.2f}) drop-5 {g['td5']:+6.2f} years against {g['lose']}/{g['ny']} "
               f"| placebo flag t {gp['t']:+5.2f} (n {gp['n']}) | jumps without news t {gn['t']:+5.2f} (n {gn['n']}) -> {'PASSES DISCOVERY' if ok and gp['t'] < 2.0 else 'dead'}")
        if ok and gp['t'] < 2.0: surv.append((code, col))
    if not surv: EV.say("   HOLDOUT not opened - nothing passed discovery.")
    for code, col in surv:
        H = win(E, HOLD); g = EV.grade(tr(H, 'news', col), EV.C235); g4 = EV.grade(tr(H, 'news', col), EV.C45)
        EV.say(f"   {code} HOLDOUT 2021-26 MNQ: {g['n']:4d} ${g['per']:+7.1f} t {g['t']:+6.2f} (4.5 ticks {g4['t']:+6.2f}) years against {g['lose']}/{g['ny']}")
        X = joined(events('es', nt, cal), events('mes', nt, cal)); gx = EV.grade(tr(win(X, ('2016-01-01', '2026-10-15')), 'news', col), EV.C235)
        EV.say(f"   {code} ES / MES 2016-26: {gx['n']} trades t {gx['t']:+6.2f}")
    EV.say(f"2 trials; run {time.time() - t0:.0f} s")
    with open(EV.RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(EV.LINES) + "\n")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'run': run()
    else: print(__doc__)
