import os, sys, time, ctypes, warnings, multiprocessing as mp
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5n_band as B, e5n_band_test as BT, e5n_paths as PATHS, e5p_farm as F, ddm_levers as DDM

OUT = os.path.join(HERE, 'EE_RESULTS.txt'); CACHE = os.path.join(PATHS.CACHE, 'ee_grid.npz'); LINES = []; W = {}
SEED = 20261214; NRAND = 4000; NREF = 40; NW = 12; TBAR = 2.0; DDLIM = 2500.0
ERAS = (('NQ', '2013-01-01'), ('MNQ', '2019-05-06')); PERIODS = ((2013, 2017), (2018, 2021), (2022, 2026)); HALVES = PERIODS[1:]
WIDTH = (1.0, 0.75, 1.25, 1.5); CLOCK = (30, 15, 5); FIRST = (600, 630); LAST = (930, 870); TRAIL = (3.0, 2.0, 4.0, 1e18); GATE = (4, 2, 6)
STOP = ((0.0, False), (1.5, False), (1.5, True), (2.0, False), (2.0, True)); TARGET = ((0, 0.0), (2, 2.0), (1, 4.0), (1, 6.0))
DIMS = (4, 3, 2, 4, 2, 2, 2, 4, 3, 5, 4, 2, 2)
WORDS = (('band x 0.75', 'band x 1.25', 'band x 1.5'), ('checks every 15 min', 'checks every 5 min'), ('entries allowed 12:00-13:00',),
         ('EMA 50-200 only', 'EMA 20 only', 'no trend confirmation'), ('first check 10:30',), ('last check 14:30',), ('1 entry a session',),
         ('trail 2 ATR', 'trail 4 ATR', 'no trail'), ('2 closes inside', '6 closes inside'),
         ('stop 1.5 ATR', 'stop 1.5 ATR + done', 'stop 2 ATR', 'stop 2 ATR + done'), ('target 2 half-widths', 'target 4 ATR', 'target 6 ATR'),
         ('breakeven after 1 ATR',), ('out of a loser after 60 min',))
BASE = (0,) * 13


def say(s=''):
    print(s, flush=True); LINES.append(s)


def idle():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)


def name(c):
    return ', '.join(WORDS[k][v - 1] for k, v in enumerate(c) if v) or 'the rules as they are'


def lev(c):
    wi, ci, li, cf, fi, la, me, tr, ga, sp, tg, be, ts = c; d = {}
    if wi: d['width'] = WIDTH[wi]
    if ci: d['checks'] = frozenset(range(600, 931, CLOCK[ci]))
    d['lunch'] = frozenset(range(720, 781, 5)) if li == 0 else frozenset()
    if cf: d['conf'] = cf
    if fi: d['first'] = FIRST[fi]
    if la: d['last'] = LAST[la]
    if me: d['max_entries'] = 1
    if tr: d['ch'] = TRAIL[tr]
    if ga: d['gate'] = GATE[ga]
    if sp: d['stop'] = STOP[sp][0]; d['stop_done'] = STOP[sp][1]
    if tg: d['targetw' if TARGET[tg][0] == 2 else 'target'] = TARGET[tg][1]
    if be: d['be'] = 1.0
    if ts: d['tstop'] = 60
    return d


def prep(df5, lo):
    df = df5.sort_values('time').reset_index(drop=True); t = pd.DatetimeIndex(df.time); n = len(df); lo = pd.Timestamp(lo)
    etmin = (t.hour * 60 + t.minute).values.astype(int)
    o, h, l, c, v = (df[x].values.astype(float) for x in ('open', 'high', 'low', 'close', 'volume'))
    tr = np.empty(n); tr[0] = h[0] - l[0]; tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    atr = np.empty(n); atr[0] = tr[0]
    for i in range(1, n): atr[i] = (13 * atr[i - 1] + tr[i]) / 14 if i >= 14 else tr[:i + 1].mean()
    s_ = pd.Series(c); q = np.sign(s_.ewm(span=50, adjust=False).mean() - s_.ewm(span=200, adjust=False).mean()).to_numpy()
    rth = (etmin > 570) & (etmin <= 960); idx = np.flatnonzero(rth); dd = t.normalize().values[idx]
    brk = np.r_[0, np.flatnonzero(dd[1:] != dd[:-1]) + 1, len(idx)]
    hist = []; pc = np.nan; e20 = None; k = 0; S = []; dates = []; o0 = []
    for a, b in zip(brk[:-1], brk[1:]):
        ii = idx[a:b]; M = etmin[ii]; nb = len(ii); date = pd.Timestamp(dd[a])
        if M[0] != 575: continue
        O, H, L, C, Vv, A = o[ii], h[ii], l[ii], c[ii], v[ii], atr[ii]; slot = (M - 575) // 5
        E = np.empty(nb); e = e20
        for i in range(nb):
            e = C[i] if e is None else e + B.A20 * (C[i] - e); E[i] = e
        if k >= B.LOOK and pc == pc and not B.is_short(date) and date >= lo:
            blk = np.array(hist[-B.LOOK:]); cnt = (~np.isnan(blk)).sum(axis=0)
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore'); mu = np.nanmean(blk, axis=0)
            mu[cnt < max(1, (B.LOOK + 1) // 2)] = np.nan; sg0 = mu[slot]; valid = sg0 == sg0
            vw = np.cumsum((H + L + C) / 3 * Vv) / np.maximum(np.cumsum(Vv), 1)
            hi, lw = max(O[0], pc), min(O[0], pc); nx = np.where(ii + 1 < n, o[np.minimum(ii + 1, n - 1)], C); per = []
            for w in WIDTH:
                sg = sg0 * 1.0 * w; ub = hi * (1 + sg); lb = lw * (1 - sg)
                with np.errstate(invalid='ignore'):
                    sig = np.where(C > ub, 1, np.where(C < lb, -1, 0)); bl = C < np.maximum(ub, vw); bs = C > np.minimum(lb, vw)
                cand = [(int(i), int(M[i]), int(sig[i]), bool(C[i] > E[i]) if sig[i] > 0 else bool(C[i] < E[i]), bool(q[ii[i]] == sig[i]))
                        for i in np.flatnonzero(valid & (sig != 0) & (M >= 600) & (M <= 930))]
                per.append((cand, bytes(bl.astype(np.uint8)), bytes(bs.astype(np.uint8))))
            S.append((nb, M.tolist(), C.tolist(), A.tolist(), nx.tolist(), bytes(valid.astype(np.uint8)), sg0.tolist(), float(hi), float(lw), tuple(per)))
            dates.append(date); o0.append(float(O[0]))
        if nb >= 30:
            mv = np.full(B.NS, np.nan); mv[slot] = np.abs(C / O[0] - 1); hist.append(mv); pc = C[-1]; e20 = e; k += 1
    return S, pd.DatetimeIndex(dates), np.array(o0)


def sim(S, c, log=None):
    wi, ci, li, cf, fi, la, me, tr, ga, sp, tg, bei, tsi = c
    width = WIDTH[wi]; step = CLOCK[ci]; lunch = li == 0; first = FIRST[fi]; last = LAST[la]; one = me == 1; ch = TRAIL[tr]; ng = GATE[ga]
    ks, sd = STOP[sp]; tk, tv = TARGET[tg]; be = 1.0 if bei else 0.0; tstop = 60 if tsi else 0; needE = cf in (0, 2); needQ = cf in (0, 1)
    pts = np.zeros(len(S)); sides = np.zeros(len(S), np.int64)
    for n, (nb, M, C, A, NX, V, MU, hi, lw, per) in enumerate(S):
        cand, BL, BS = per[wi]
        if not cand: continue
        p = 0.0; vol = 0; i0 = 0; done = False
        for i, m, d, okE, okQ in cand:
            if i < i0 or m % step or m < first or m > last: continue
            if lunch and 720 <= m <= 780: continue
            if (needE and not okE) or (needQ and not okQ): continue
            e1 = NX[i]; a1 = A[i]; ext = e1; armed = False; viol = 0; bad = BL if d > 0 else BS; vol += 1
            if tk == 2:
                sg = MU[i] * 1.0 * width; ub = hi * (1 + sg); lb = lw * (1 - sg); w1 = (ub - lb) / 2
            if log is not None: log.append((n, m, d))
            for j in range(i + 1, nb):
                if M[j] >= 960:
                    x = C[j]; i0 = nb; break
                cc = C[j]
                if d > 0:
                    if cc > ext: ext = cc
                    fav = cc - e1; out = cc < ext - ch * A[j]
                else:
                    if cc < ext: ext = cc
                    fav = e1 - cc; out = cc > ext + ch * A[j]
                hard = ks > 0 and fav <= -ks * a1
                if be > 0:
                    if fav >= be * a1: armed = True
                    elif armed and fav <= 0: out = True
                if tstop and M[j] == m + tstop and fav < 0: out = True
                if tk == 1:
                    if fav >= tv * a1: out = True
                elif tk == 2:
                    if fav >= tv * w1: out = True
                if out or hard:
                    x = NX[j]; i0 = j + 1
                    if hard and sd: done = True
                    break
                if V[j]:
                    if bad[j]:
                        viol += 1
                        if viol >= ng:
                            x = NX[j]; i0 = j + 1; break
                    else: viol = 0
            else:
                x = NX[nb - 1]; i0 = nb
            p += d * (x - e1); vol += 1
            if done or one: break
        pts[n] = p; sides[n] = vol
    return pts, sides


def init(S):
    idle(); W['S'] = S


def job(cs):
    return [sim(W['S'], c) for c in cs]


def refjob(a):
    nm, lo, c = a
    if nm not in W: W[nm] = BT.load(nm)
    r = DDM.days(W[nm], 0, lev(c)); r = r[r.index >= lo]
    return r.points.values, r.sides.values.astype(np.int64), r.index.values


def mdd(u):
    c = np.cumsum(u); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())


def st(u):
    s = u.std(ddof=1); return float(u.sum() / (len(u) / 252)), float(u.mean() / s * 252 ** 0.5) if s > 0 else 0.0, mdd(u)


def tt(a, b):
    d = a - b; s = d.std(ddof=1); return float(d.mean() / (s / len(d) ** 0.5)) if s > 0 else 0.0


def many(U):
    c = np.cumsum(U, axis=1); dd = (np.maximum.accumulate(np.maximum(c, 0), axis=1) - c).max(axis=1); s = U.std(axis=1, ddof=1)
    return U.sum(axis=1) / (U.shape[1] / 252), np.where(s > 0, U.mean(axis=1) / np.where(s > 0, s, 1) * 252 ** 0.5, 0.0), dd


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind='stable')] = np.arange(len(x)); return r


def spear(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def firsts(log, n):
    f = np.full(n, 10 ** 6)
    for k, m, d in log:
        if m < f[k]: f[k] = m
    return f


def main():
    t0 = time.time(); D = DDM.load(); S = []; dates = []; ro = []; span = {}
    for (nm, lo), era in zip(ERAS, D):
        s, dt, o0 = prep(D[era]['df'], lo); pl = D[era]['plain']
        assert len(dt) == len(pl) and (dt == pl.index).all(), f"{nm}: sessions differ from the rule engine's"
        span[nm] = (len(S), len(S) + len(s)); S += s; dates.append(dt); ro.append(pl.open930.values.astype(float))
    dates = dates[0].append(dates[1]); ro = np.concatenate(ro); yr = dates.year.values; N = len(S)
    assert (np.diff(dates.values.astype('int64')) > 0).all()
    one = [tuple(v if j == k else 0 for j in range(13)) for k in range(13) for v in range(1, DIMS[k])]
    rng = np.random.default_rng(SEED); seen = {BASE, *one}; rnd = []
    while len(rnd) < NRAND:
        c = tuple(int(rng.integers(0, d)) for d in DIMS)
        if c not in seen: seen.add(c); rnd.append(c)
    combos = [BASE] + one + rnd; NC = len(combos); total = int(np.prod(DIMS))
    say("=" * 200)
    say(f"EE  ENTRIES AND EXITS OF THE BAND RULES, ALL SETTINGS TOGETHER  ee_grid.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  (EE_PLAN.txt)  $ a micro at MNQ {F.PREF:,.0f}, 2.35 ticks + $0.94 a side, activity 0")
    say(f"   {N:,} sessions {dates[0]:%Y-%m-%d} .. {dates[-1]:%Y-%m-%d}; grid {total:,} combinations, run: the rules as they are + {len(one)} one-lever changes + {NRAND:,} drawn at random (seed {SEED}) = {NC:,}")
    say("=" * 200)
    with mp.Pool(NW, initializer=init, initargs=(S,)) as pool:
        chunks = [combos[i:i + 8] for i in range(0, NC, 8)]; res = [r for part in pool.imap(job, chunks) for r in part]
        say(f"   grid run {time.time() - t0:.0f} s")
        refs = [BASE] + one + rnd[:NREF]; jobs = [(nm, lo, c) for c in refs for nm, lo in ERAS]; rr = pool.map(refjob, jobs, chunksize=1)
    assert len(res) == NC and all(len(p) == N and np.isfinite(p).all() for p, _ in res)
    PTS = np.array([p for p, _ in res]); SID = np.array([s for _, s in res]); U = PTS / ro * 2 * F.PREF - SID * F.SIDE
    say(); say("CHECKS")
    worst = 0.0; nbad = 0
    for (nm, lo, c), (p, s, dt) in zip(jobs, rr):
        a, b = span[nm]; k = combos.index(c); assert (dt == dates.values[a:b]).all()
        dif = float(np.abs(PTS[k, a:b] - p).max()); worst = max(worst, dif); nbad += int(dif > 1e-9 or (SID[k, a:b] != s).any())
    say(f"   (a) fast simulator == the rule engine (ddm_levers.days), points and number of orders, every session, both bar files: {len(refs)} settings "
        f"(the rules as they are, {len(one)} one-lever changes, {NREF} random combinations) - {len(jobs) - nbad} of {len(jobs)} runs identical, largest difference {worst:.1e} points -> {'PASS' if nbad == 0 else 'FAIL'}")
    assert nbad == 0
    u0 = F.usd(pd.concat([D[e]['plain'] for e in D]))[0]; d0 = float(np.abs(U[0] - u0).max())
    say(f"       the rules as they are in $ == the stored band series (e5p_farm.band_days): largest difference ${d0:.1e} -> {'PASS' if d0 < 1e-6 else 'FAIL'}"); assert d0 < 1e-6
    fl = {}
    for tag, c in (('30', BASE), ('15', (0, 1) + (0,) * 11), ('5', (0, 2) + (0,) * 11), ('5w', (0, 2, 0, 0, 1, 1) + (0,) * 7), ('5n', (0, 2, 1) + (0,) * 10),
                   ('q', (0, 0, 0, 1) + (0,) * 9), ('e', (0, 0, 0, 2) + (0,) * 9), ('none', (0, 0, 0, 3) + (0,) * 9)):
        lg = []; sim(S, c, lg); fl[tag] = (lg, firsts(lg, N))
    okb = all(m % 15 == 0 and 600 <= m <= 930 and not 720 <= m <= 780 for _, m, _ in fl['15'][0]) and all(m % 5 == 0 and 600 <= m <= 930 and not 720 <= m <= 780 for _, m, _ in fl['5'][0]) \
        and all(630 <= m <= 870 and not 720 <= m <= 780 for _, m, _ in fl['5w'][0]) and any(720 <= m <= 780 for _, m, _ in fl['5n'][0]) and all(m % 30 == 0 for _, m, _ in fl['30'][0]) \
        and (fl['5'][1] <= fl['15'][1]).all() and (fl['15'][1] <= fl['30'][1]).all()
    say(f"   (b) entries sit on their clock, inside the first / last checks, outside 12:00-13:00 when blocked; first entry of a session never later on a faster clock "
        f"({len(fl['30'][0]):,} / {len(fl['15'][0]):,} / {len(fl['5'][0]):,} entries at 30 / 15 / 5 minutes) -> {'PASS' if okb else 'FAIL'}"); assert okb
    okc = (fl['none'][1] <= fl['q'][1]).all() and (fl['none'][1] <= fl['e'][1]).all() and (fl['q'][1] <= fl['30'][1]).all() and (fl['e'][1] <= fl['30'][1]).all()
    say(f"   (c) dropping a confirmation never delays or removes the first entry of a session ({len(fl['30'][0]):,} entries with both, {len(fl['q'][0]):,} EMA 50-200 only, "
        f"{len(fl['e'][0]):,} EMA 20 only, {len(fl['none'][0]):,} none) -> {'PASS' if okc else 'FAIL'}"); assert okc
    say(f"   (d) every one of the {NC:,} combinations returned all {N:,} sessions, no missing value -> PASS")
    np.savez_compressed(CACHE, U=U.astype(np.float32), SID=SID.astype(np.uint8), combos=np.array(combos, np.int8), dates=dates.values.astype('datetime64[D]').astype(str), ro=ro)
    PM = [(a, b, (yr >= a) & (yr <= b)) for a, b in PERIODS]; base = U[0]; allm = np.ones(N, bool)

    def row(u, s=None):
        out = []
        for a, b, m in PM:
            d, sh, dd = st(u[m]); out.append(f"{d:+9,.0f} {sh:5.2f} {dd:7,.0f} {tt(u[m], base[m]):+6.2f}" + (f" {s[m].sum() / 2 / (m.sum() / 252):5.0f}" if s is not None else ''))
        return ' | '.join(out)

    say(); say("1. THE RULES AS THEY ARE (yardstick)")
    for nm, (a, b) in span.items():
        d, sh, dd = st(base[a:b]); say(f"   {nm} file {dates[a]:%Y-%m-%d} .. {dates[b - 1]:%Y-%m-%d}: {b - a:,} sessions, ${d:+,.0f} a year, Sharpe {sh:.2f}, max drawdown ${dd:,.0f}")
    d, sh, dd = st(base); say(f"   all {N:,} sessions: ${d:+,.0f} a year, Sharpe {sh:.2f}, max drawdown ${dd:,.0f}")
    HEAD = "   " + ' ' * 62 + " | ".join(f"{a}-{str(b)[2:]}: $/yr Sharpe  max DD  t dif  tr/y" for a, b, _ in PM)
    say(); say("2. ONE-LEVER MAP (not judged again; t dif = paired t of the daily difference to the rules as they are; tr/y = round trips a year)"); say(HEAD)
    say(f"   {'the rules as they are':<62}{row(base, SID[0])}")
    for k in range(1, 1 + len(one)): say(f"   {name(combos[k]):<62}{row(U[k], SID[k])}")
    PA = [many(U[:, m]) for _, _, m in PM]
    both = np.ones(NC, bool)
    for dq, _, ddq in PA: both &= (dq > dq[0]) & (ddq < ddq[0])
    say(f"   one-lever changes with more $ AND a smaller drawdown than the rules in all three periods: {int(both[1:1 + len(one)].sum())} of {len(one)}"
        + ''.join(f"; {name(combos[k])}" for k in range(1, 1 + len(one)) if both[k]))

    say(); say("3. THE FOUR TUNERS, WALK-FORWARD (each year from 2016: every combination scored on all earlier days from 2013, the pick traded that year)")
    WN = ('W1 most $', 'W2 most $ per $ of drawdown', 'W3 highest Sharpe', 'W4 most $ at half the drawdown or less'); wf = np.zeros((4, N)); picks = [[] for _ in range(4)]
    for Y in range(2016, 2027):
        trm = yr < Y; tem = yr == Y
        if not tem.any(): continue
        assert dates[trm].max() < pd.Timestamp(f"{Y}-01-01") <= dates[tem].min()
        dq, shq, ddq = many(U[:, trm]); ok = ddq <= 0.5 * ddq[0]
        pk = (int(np.argmax(dq)), int(np.argmax(dq / np.maximum(ddq, 1.0))), int(np.argmax(shq)), int(np.flatnonzero(ok)[np.argmax(dq[ok])]) if ok.any() else 0)
        for w, k in enumerate(pk):
            wf[w, tem] = U[k, tem]; picks[w].append((Y, k, dq[k], ddq[k], float(U[k, tem].sum()), float(base[tem].sum())))
    say("   (e) a tuner's pick for a year saw only days before that year (dates asserted for every year) -> PASS")
    for w in range(4):
        say(); say(f"   {WN[w]} - the pick each year (on the past: $ a year, max drawdown) -> that year's $ against the rules' $")
        for Y, k, dq_, dd_, got, b0 in picks[w]:
            say(f"      {Y}  on the past {dq_:+8,.0f} / {dd_:6,.0f}  ->  {got:+8,.0f} (rules {b0:+8,.0f})   {name(combos[k])[:150]}")
        say(f"      distinct picks in 11 years: {len({k for _, k, *_ in picks[w]})}; years the pick beat the rules: {sum(g > b for *_, g, b in picks[w])} of {len(picks[w])}")
    say(); say("   RESULT ON THE YEARS AFTER THE PICK                         " + " | ".join(f"{a}-{str(b)[2:]}: $/yr Sharpe  max DD  t vs rules" for a, b in HALVES))
    HM = [(a, b, (yr >= a) & (yr <= b)) for a, b in HALVES]; verdict = []

    def half(u):
        out = []; ok = True; tg = True
        for a, b, m in HM:
            d, sh, dd = st(u[m]); d0_, _, dd0 = st(base[m]); t = tt(u[m], base[m]); out.append(f"{d:+9,.0f} {sh:5.2f} {dd:7,.0f} {t:+6.2f}")
            ok &= d > d0_ and t >= TBAR and dd <= dd0; tg &= d >= 2 * d0_ and dd <= DDLIM
        return ' | '.join(out), ok, tg

    say(f"   {'the rules as they are':<58}{half(base)[0]}")
    for w in range(4):
        txt, ok, tg = half(wf[w]); verdict.append((ok, tg)); say(f"   {WN[w]:<58}{txt}   bar: {'PASS' if ok else 'DEAD'}; his target: {'REACHED' if tg else 'not reached'}")
    say(f"   bar = more $ a year than the rules with paired t >= {TBAR:.1f} and a drawdown not larger, in BOTH periods; his target as I read it = at least twice the rules' $ at a drawdown of ${DDLIM:,.0f} or less in both.")
    say(f"   CLEARED THE BAR: {', '.join(WN[w] for w in range(4) if verdict[w][0]) or 'NONE - ALL 4 DEAD'}.   REACHED HIS TARGET: {', '.join(WN[w] for w in range(4) if verdict[w][1]) or 'NONE'}.")
    for w in range(4):
        say(f"   {WN[w]} by year, pick minus rules: " + ', '.join(f"{Y} {g - b:+,.0f}" for Y, _, _, _, g, b in picks[w]))

    say(); say("4. WHAT A TUNED BACKTEST SHOWS (hindsight: the combination picked on ALL of 2013-26; map only, nothing is chosen from it)")
    dqa, sha, dda = many(U); say(HEAD); say(f"   {'the rules as they are':<62}{row(base, SID[0])}")
    for lab, k in (('most $', int(np.argmax(dqa))), ('most $ per $ of drawdown', int(np.argmax(dqa / np.maximum(dda, 1.0)))), ('highest Sharpe', int(np.argmax(sha))),
                   ('smallest drawdown with at least the rules $', int(np.flatnonzero(dqa >= dqa[0])[np.argmin(dda[dqa >= dqa[0]])]))):
        say(f"   {('hindsight ' + lab)[:61]:<62}{row(U[k], SID[k])}"); say(f"      = {name(combos[k])}   (2013-26: ${dqa[k]:+,.0f} a year, max drawdown ${dda[k]:,.0f}; the rules ${dqa[0]:+,.0f} / ${dda[0]:,.0f})")
    barh = np.ones(NC, bool); tgh = np.ones(NC, bool); TH = np.zeros((2, NC))
    for q, (a, b, m) in enumerate(HM):
        dq, _, ddq = many(U[:, m]); D_ = U[:, m] - base[m]; sd = D_.std(axis=1, ddof=1); TH[q] = np.where(sd > 0, D_.mean(axis=1) / np.where(sd > 0, sd, 1) * m.sum() ** 0.5, 0.0)
        barh &= (dq > dq[0]) & (TH[q] >= TBAR) & (ddq <= ddq[0]); tgh &= (dq >= 2 * dq[0]) & (ddq <= DDLIM)
    say(f"   with hindsight, of {NC:,} combinations: {int(barh.sum())} clear the bar in both periods, {int(tgh.sum())} reach his target in both periods, "
        f"{int(both.sum())} have more $ and a smaller drawdown than the rules in all three periods")
    for k in np.flatnonzero(barh)[:10]: say(f"      clears the bar with hindsight: {name(combos[k])}   {row(U[k], SID[k])}")

    say(); say("5. DOES THE PAST PICK THE FUTURE? (2013-19 against 2020-26, all combinations)")
    A = yr <= 2019; Bm = yr >= 2020; da, sa, dda_ = many(U[:, A]); db, sb, ddb = many(U[:, Bm]); ra = da / np.maximum(dda_, 1.0); rb = db / np.maximum(ddb, 1.0)
    say(f"   rank correlation 2013-19 -> 2020-26: $ a year {spear(da, db):+.2f}, max drawdown {spear(dda_, ddb):+.2f}, $ per $ of drawdown {spear(ra, rb):+.2f}, Sharpe {spear(sa, sb):+.2f}")
    say(f"   2020-26: the rules ${db[0]:+,.0f} a year, max drawdown ${ddb[0]:,.0f}; the average combination ${db.mean():+,.0f} / ${ddb.mean():,.0f}; median ${np.median(db):+,.0f} / ${np.median(ddb):,.0f}")
    for lab, key in (('$ a year', da), ('$ per $ of drawdown', ra), ('Sharpe', sa), ('smallest drawdown', -dda_)):
        top = np.argsort(-key)[:20]
        say(f"   the 20 best of 2013-19 by {lab:<20}: there ${da[top].mean():+,.0f} a year / drawdown ${dda_[top].mean():,.0f} -> 2020-26 ${db[top].mean():+,.0f} / ${ddb[top].mean():,.0f}; "
            f"beat the rules' $ in 2020-26: {int((db[top] > db[0]).sum())} of 20, smaller drawdown: {int((ddb[top] < ddb[0]).sum())} of 20, both: {int(((db[top] > db[0]) & (ddb[top] < ddb[0])).sum())} of 20")

    say(); say("6. WHERE THE RULES AS THEY ARE STAND AMONG ALL COMBINATIONS (place 1 = best)")
    for (a, b, m), (dq, shq, ddq) in zip(PM, PA):
        say(f"   {a}-{str(b)[2:]}: by $ a year place {int((dq > dq[0]).sum()) + 1:,} of {NC:,}; by smallest drawdown {int((ddq < ddq[0]).sum()) + 1:,}; by $ per $ of drawdown "
            f"{int((dq / np.maximum(ddq, 1) > dq[0] / max(ddq[0], 1)).sum()) + 1:,}; by Sharpe {int((shq > shq[0]).sum()) + 1:,}; combinations with a drawdown of ${DDLIM:,.0f} or less: {int((ddq <= DDLIM).sum()):,}, "
            f"their average ${dq[ddq <= DDLIM].mean() if (ddq <= DDLIM).any() else 0:+,.0f} a year (the rules ${dq[0]:+,.0f} / ${ddq[0]:,.0f})")
    say(); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as f: f.write('\n'.join(LINES) + '\n')


def halves(u, base, yr):
    out = []; ok = True; tg = True
    for a, b in HALVES:
        m = (yr >= a) & (yr <= b); d, sh, dd = st(u[m]); d0, _, dd0 = st(base[m]); t = tt(u[m], base[m]); out.append(f"{d:+9,.0f} {sh:5.2f} {dd:7,.0f} {t:+6.2f}")
        ok &= d > d0 and t >= TBAR and dd <= dd0; tg &= d >= 2 * d0 and dd <= DDLIM
    return ' | '.join(out), ok, tg


def lever():
    t0 = time.time(); z = np.load(CACHE); U = z['U'].astype(float); combos = [tuple(int(x) for x in r) for r in z['combos']]; dates = pd.DatetimeIndex(z['dates']); ro = z['ro']
    yr = dates.year.values; N = len(dates); NC = len(combos); S = []
    for nm, lo in ERAS: S += prep(BT.load(nm), lo)[0]
    assert len(S) == N
    done = {}

    def usd(c):
        if c not in done:
            p, s = sim(S, c); done[c] = p / ro * 2 * F.PREF - s * F.SIDE
        return done[c]

    base = usd(BASE); dif = float(np.abs(base - U[0]).max()); assert dif < 0.01, dif
    n1 = 1 + sum(d - 1 for d in DIMS); R = np.arange(n1, NC); C = np.array(combos)[R]; UR = U[R]
    say(); say("=" * 200); say(f"EE AMENDMENT 1  ee_grid.py lever  {pd.Timestamp.now():%Y-%m-%d %H:%M}  lever-by-lever tuners on the {len(R):,} random combinations; rules as they are re-simulated == the stored run (largest difference ${dif:.1e})"); say("=" * 200)
    WN = ('W5 lever by lever, most $', 'W6 lever by lever, most $ per $ of drawdown'); wf = np.zeros((2, N)); picks = [[], []]
    for Y in range(2016, 2027):
        trm = yr < Y; tem = yr == Y
        if not tem.any(): continue
        assert dates[trm].max() < pd.Timestamp(f"{Y}-01-01") <= dates[tem].min()
        dq, _, ddq = many(UR[:, trm]); ca = []; cb = []
        for L in range(13):
            a = np.array([dq[C[:, L] == v].mean() for v in range(DIMS[L])]); b = np.array([ddq[C[:, L] == v].mean() for v in range(DIMS[L])])
            ca.append(int(np.argmax(a))); cb.append(int(np.argmax(a / b)))
        for w, c in enumerate((tuple(ca), tuple(cb))):
            u = usd(c); wf[w, tem] = u[tem]; picks[w].append((Y, c, float(u[tem].sum()), float(base[tem].sum())))
    say("7. LEVER-BY-LEVER TUNERS, WALK-FORWARD (each year: for each lever the setting whose combinations averaged best on all earlier days; the composed rule traded that year)")
    for w in range(2):
        say(); say(f"   {WN[w]} - the composed rule each year -> that year's $ against the rules' $")
        for Y, c, got, b0 in picks[w]: say(f"      {Y}  {got:+8,.0f} (rules {b0:+8,.0f})   {name(c)[:170]}")
        say(f"      distinct rules in 11 years: {len({c for _, c, *_ in picks[w]})}; years it beat the rules: {sum(g > b for *_, g, b in picks[w])} of {len(picks[w])}")
    say(); say("   RESULT ON THE YEARS AFTER THE PICK                         " + " | ".join(f"{a}-{str(b)[2:]}: $/yr Sharpe  max DD  t vs rules" for a, b in HALVES))
    say(f"   {'the rules as they are':<58}{halves(base, base, yr)[0]}"); ver = []
    for w in range(2):
        txt, ok, tg = halves(wf[w], base, yr); ver.append((ok, tg)); say(f"   {WN[w]:<58}{txt}   bar: {'PASS' if ok else 'DEAD'}; his target: {'REACHED' if tg else 'not reached'}")
    say(f"   CLEARED THE BAR: {', '.join(WN[w] for w in range(2) if ver[w][0]) or 'NONE - BOTH DEAD'}.   REACHED HIS TARGET: {', '.join(WN[w] for w in range(2) if ver[w][1]) or 'NONE'}.")
    say(); say("8. MAP ONLY, POST HOC (hindsight on all of 2013-26; nothing is chosen from these lines)")
    PM = [(a, b, (yr >= a) & (yr <= b)) for a, b in PERIODS]; PA = [many(U[:, m]) for _, _, m in PM]; both = np.ones(NC, bool); small = np.ones(NC, bool)
    for dq, _, ddq in PA: both &= (dq > dq[0]) & (ddq < ddq[0]); small &= ddq <= DDLIM
    for k in np.flatnonzero(both):
        say(f"   more $ and a smaller drawdown than the rules in all three periods ({int(both.sum())} of {NC:,}): {name(combos[k])}")
        say("      " + ' | '.join(f"{a}-{str(b)[2:]} ${dq[k]:+,.0f} a year, drawdown ${ddq[k]:,.0f} (rules ${dq[0]:+,.0f} / ${ddq[0]:,.0f}), t {tt(U[k][m], U[0][m]):+.2f}" for (a, b, m), (dq, _, ddq) in zip(PM, PA)))
    dqa, sha, dda = many(U); say(f"   drawdown of ${DDLIM:,.0f} or less in each of the three periods: {int(small.sum()):,} of {NC:,} combinations; over the whole 2013-26 path: {int((dda <= DDLIM).sum()):,}")
    if small.any():
        ks = np.flatnonzero(small); say(f"      they earn on average ${dqa[ks].mean():+,.0f} a year over 2013-26 (the rules ${dqa[0]:+,.0f}); more than the rules: {int((dqa[ks] > dqa[0]).sum())}")
        for k in ks[np.argsort(-dqa[ks])][:3]:
            say(f"      best of them: {name(combos[k])}"); say("         " + ' | '.join(f"{a}-{str(b)[2:]} ${dq[k]:+,.0f} a year, drawdown ${ddq[k]:,.0f}" for (a, b, m), (dq, _, ddq) in zip(PM, PA)) + f" | 2013-26 ${dqa[k]:+,.0f}, drawdown ${dda[k]:,.0f}")
    say("   combinations with a smaller drawdown than the rules, by period: " + ', '.join(f"{a}-{str(b)[2:]} {int((ddq < ddq[0]).sum()):,}" for (a, b, m), (dq, _, ddq) in zip(PM, PA)))
    say(f"   lever settings, average over the random combinations that have them, 2013-26 ($ a year / max drawdown; first = the rules' setting):")
    for L in range(13):
        say("      " + ' | '.join(f"{(WORDS[L][v - 1] if v else 'as now'):<28}{dqa[R][C[:, L] == v].mean():+7,.0f} / {dda[R][C[:, L] == v].mean():6,.0f}" for v in range(DIMS[L])))
    say(); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as f: f.write('\n'.join(LINES) + '\n')


def roll():
    t0 = time.time(); z = np.load(CACHE); U = z['U'].astype(float); combos = [tuple(int(x) for x in r) for r in z['combos']]; dates = pd.DatetimeIndex(z['dates']); ro = z['ro']
    yr = dates.year.values; N = len(dates); NC = len(combos); S = []
    for nm, lo in ERAS: S += prep(BT.load(nm), lo)[0]
    assert len(S) == N
    done = {}

    def usd(c):
        if c not in done:
            p, s = sim(S, c); done[c] = p / ro * 2 * F.PREF - s * F.SIDE
        return done[c]

    base = usd(BASE); assert float(np.abs(base - U[0]).max()) < 0.01
    n1 = 1 + sum(d - 1 for d in DIMS); R = np.arange(n1, NC); C = np.array(combos)[R]
    say(); say("=" * 200); say(f"EE AMENDMENT 2  ee_grid.py roll  {pd.Timestamp.now():%Y-%m-%d %H:%M}  tuners that see only the three calendar years before the year they trade"); say("=" * 200)
    WN = ('W7 latest 3 years, most $', 'W8 latest 3 years, most $ per $ of drawdown', 'W9 latest 3 years, lever by lever, most $'); wf = np.zeros((3, N)); picks = [[], [], []]
    for Y in range(2016, 2027):
        trm = (yr >= Y - 3) & (yr < Y); tem = yr == Y
        if not tem.any(): continue
        assert dates[trm].max() < pd.Timestamp(f"{Y}-01-01") <= dates[tem].min() and dates[trm].min() >= pd.Timestamp(f"{Y - 3}-01-01")
        dq, _, ddq = many(U[:, trm]); ca = tuple(int(np.argmax([dq[R][C[:, L] == v].mean() for v in range(DIMS[L])])) for L in range(13))
        for w, c in enumerate((combos[int(np.argmax(dq))], combos[int(np.argmax(dq / np.maximum(ddq, 1.0)))], ca)):
            u = usd(c); wf[w, tem] = u[tem]; picks[w].append((Y, c, float(u[tem].sum()), float(base[tem].sum())))
    say("9. ROLLING-WINDOW TUNERS, WALK-FORWARD")
    for w in range(3):
        say(); say(f"   {WN[w]} - the pick each year -> that year's $ against the rules' $")
        for Y, c, got, b0 in picks[w]: say(f"      {Y}  {got:+8,.0f} (rules {b0:+8,.0f})   {name(c)[:170]}")
        say(f"      distinct picks in 11 years: {len({c for _, c, *_ in picks[w]})}; years it beat the rules: {sum(g > b for *_, g, b in picks[w])} of {len(picks[w])}")
    say(); say("   RESULT ON THE YEARS AFTER THE PICK                         " + " | ".join(f"{a}-{str(b)[2:]}: $/yr Sharpe  max DD  t vs rules" for a, b in HALVES))
    say(f"   {'the rules as they are':<58}{halves(base, base, yr)[0]}"); ver = []
    for w in range(3):
        txt, ok, tg = halves(wf[w], base, yr); ver.append((ok, tg)); say(f"   {WN[w]:<58}{txt}   bar: {'PASS' if ok else 'DEAD'}; his target: {'REACHED' if tg else 'not reached'}")
    say(f"   CLEARED THE BAR: {', '.join(WN[w] for w in range(3) if ver[w][0]) or 'NONE - ALL 3 DEAD'}.   REACHED HIS TARGET: {', '.join(WN[w] for w in range(3) if ver[w][1]) or 'NONE'}.")
    say(); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as f: f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    idle(); {'lever': lever, 'roll': roll}.get(sys.argv[1] if len(sys.argv) > 1 else '', main)()
