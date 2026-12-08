r"""SD (SD_PLAN.txt): supply and demand zones (base + departure) on 1 / 2 / 5 / 15 / 30 / 60 / 240-minute and daily bars, traded on the
first and later returns by limit, rejection and sweep triggers, every combination graded at live cost.
    python sd_zones.py test            hand-made-bar checks
    python sd_zones.py discover        NQ 2010-07 .. 2019-05, all 44,640 cells -> SD_RESULTS.txt + data\research\sd_cells_nq.csv
    python sd_zones.py holdout         route A / B cells on MNQ 2019-26, ES 2010-19, MES 2019-26
    python sd_zones.py model           M1 / M2 zone scorer, walk-forward by year on NQ
    python sd_zones.py filter          F1: zones as a filter on the band rules
"""
import os, sys, time, math, ctypes
from multiprocessing import Pool
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5n_paths as PATHS
import bz_zones as BZ

RES = os.path.join(HERE, 'SD_RESULTS.txt'); TICK = 0.25; PREF = 27875.0; NUSD = 2 * PREF; COMM = 0.94; SLIP = 2.35 * 0.5
TFS = (1, 2, 5, 15, 30, 60, 240, 1440); TFNAME = BZ.TFNAME; WINDOWS = BZ.WINDOWS; LIFE = 500; VISIT = 6; NPROC = 8; THROUGH = 0.0 if os.environ.get('SD_TOUCH') else TICK
TRIG = ('T1 limit proximal', 'T1m limit midline', 'T2 reject', 'T3 sweep', 'T4 break'); EXITS = ('1R', '2R', '3R', 'no target', 'opposite zone')
CTX = ('all', 'with 60m trend', 'against 60m trend', 'nested'); SIDES = ('long', 'short', 'both'); STR = ('S>=1', 'S>=2')
PAT = ('all patterns', 'reversal', 'continuation'); FRESH = ('first return', 'return 2-3'); FRESH4 = ('failed on the first visit', 'failed after a return held')
LINES = []


def say(s=''):
    print(s, flush=True); LINES.append(s)


def flush():
    with open(RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")
    LINES.clear()


def idle():
    try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000040)
    except Exception: pass


def execs(tf):
    return (1, 2) if tf in (1, 2) else (1, 5)


def higher(tf):
    return {60: (240, 1440), 240: (1440,), 1440: ()}.get(tf, (60, 240, 1440))


class Z:
    pass


def sh(x, k):
    return np.r_[np.full(k, np.nan), x[:-k]]


def zones(d, b):
    o, h, l, c = b.o, b.h, b.l, b.c; n = b.n; body = c - o; ab = np.abs(body); rng = h - l; A = np.r_[np.nan, b.atr[:-1]]
    with np.errstate(invalid='ignore'):
        n1 = sh(ab, 1) <= 0.5 * A; n2 = n1 & (sh(ab, 2) <= 0.5 * A); n3 = n2 & (sh(ab, 3) <= 0.5 * A)
        nb = n1.astype(int) + n2 + n3; ix = np.clip(nb - 1, 0, 2); top = np.maximum(o, c); bot = np.minimum(o, c)
        T = [sh(top, 1)]; B_ = [sh(bot, 1)]; Lo = [sh(l, 1)]; Hi = [sh(h, 1)]
        for k in (2, 3):
            T.append(np.maximum(T[-1], sh(top, k))); B_.append(np.minimum(B_[-1], sh(bot, k))); Lo.append(np.minimum(Lo[-1], sh(l, k))); Hi.append(np.maximum(Hi[-1], sh(h, k)))
        btop, bbot, blo, bhi = (np.choose(ix, X) for X in (T, B_, Lo, Hi)); lib = np.choose(ix, [sh(body, 2), sh(body, 3), sh(body, 4)])
        lin = np.where(lib >= 0.5 * A, 1, np.where(lib <= -0.5 * A, -1, 0))
        dep = (ab >= A) & (rng > 0) & (ab >= 0.6 * rng) & (nb >= 1); side = np.sign(body).astype(int)
        P = np.where(side > 0, btop, bbot); Dd = np.where(side > 0, np.minimum(blo, l), np.maximum(bhi, h)); th = side * (P - Dd)
        keep = dep & (th >= 2 * TICK - 1e-9) & (th <= 1.5 * A) & (side * (c - P) >= 0.5 * A)
    j = np.flatnonzero(keep); z = Z(); z.j = j; z.side = side[j]; z.P = P[j]; z.D = Dd[j]; z.th = th[j]; z.A = A[j]; z.sv = ab[j] / A[j]; z.nb = nb[j]
    z.pat = np.where(lin[j] == -side[j], 1, np.where(lin[j] == side[j], 2, 0)); z.share = ab[j] / rng[j]; z.dep = side[j] * (c[j] - P[j]) / A[j]
    z.f = np.searchsorted(d.t, b.tend[j], side='left'); jx = j + 1 + LIFE
    z.fx = np.where(jx < n, np.searchsorted(d.t, b.tstart[np.minimum(jx, n - 1)], side='left'), d.n); z.n = len(j)
    return z


def lifecycle(d, z, e, events=True):
    st, en, H, L, C, O = BZ.exec_bars(d, e); nbx = len(st); Cp = np.r_[np.nan, C[:-1]]
    arr = {1: (L, C, Cp, d.l, d.o), -1: (-H, -C, -Cp, -d.h, -d.o)}
    a = np.searchsorted(st, z.f, side='left'); hz = np.minimum(np.searchsorted(st, z.fx, side='left'), nbx); end = z.fx.copy().astype(np.int64)
    zi, tg, rq, kk, tb, en_, sp_, fl = [], [], [], [], [], [], [], []
    def add(i, t, q, k, b_, ent, stp, flip=1):
        zi.append(i); tg.append(t); rq.append(q); kk.append(k); tb.append(b_); en_.append(ent); sp_.append(stp); fl.append(flip)
    for i in range(z.n):
        a_, h_ = int(a[i]), int(hz[i])
        if h_ <= a_: end[i] = z.f[i]; continue
        s = int(z.side[i]); Lm, Cm, Cpm, lmn, omn = arr[s]; P = s * z.P[i]; Dq = s * z.D[i]; Mid = 0.5 * (P + Dq)
        Ls = Lm[a_:h_]; Cs = Cm[a_:h_]; bad = Cs < Dq; g = int(bad.argmax()); n_ = h_ - a_
        if not bad[g]: g = n_
        else: end[i] = en[a_ + g] + 1
        if not events: continue
        m = min(g + 1, n_); rt = np.flatnonzero((Ls[:m] <= P) & (Cpm[a_:a_ + m] > P))
        if g < n_ and en[a_ + g] + 1 < d.n:
            k = int(en[a_ + g]) + 1; add(i, 4, 1 if len(rt) >= 2 else 0, k, int(st[a_ + g]), omn[k], P + TICK, -1)
        rt = rt[:3]
        for q, rb in enumerate(rt):
            rb = int(rb); x = a_ + rb; w1 = min(rb + VISIT, m)
            if Ls[rb] < P:
                k = int(st[x]) if e == 1 else int(st[x]) + int(np.argmax(lmn[st[x]:en[x] + 1] < P))
                add(i, 0, q, k, k, min(P, omn[k]), Dq - TICK)
            wl = Ls[rb:w1] < Mid
            if wl.any():
                jm = int(wl.argmax())
                if jm == 0 or not (Cs[rb:rb + jm] > P).any():
                    x2 = x + jm; k = int(st[x2]) if e == 1 else int(st[x2]) + int(np.argmax(lmn[st[x2]:en[x2] + 1] < Mid))
                    add(i, 1, q, k, k, min(Mid, omn[k]), Dq - TICK)
            wc = Cs[rb:w1] > P
            if wc.any():
                j2 = int(wc.argmax()); vlow = float(Ls[rb:rb + j2 + 1].min()); x2 = x + j2; k = int(en[x2]) + 1
                if k < d.n:
                    if vlow >= Dq: add(i, 2, q, k, int(st[x2]), omn[k], Dq - TICK)
                    else: add(i, 3, q, k, int(st[x2]), omn[k], vlow - TICK)
    if not events: return None, end
    zi = np.array(zi, np.int64); s = z.side[zi].astype(float) if len(zi) else np.zeros(0)
    ev = dict(zi=zi, trig=np.array(tg, np.int8), q=np.array(rq, np.int8), k=np.array(kk, np.int64), tb=np.array(tb, np.int64), side=(s * np.array(fl, float)).astype(np.int8),
              entry=s * np.array(en_, float), stop=s * np.array(sp_, float))
    return ev, end


def eligible(d, ev, e, win):
    k, tb = ev['k'], ev['tb']; s = ev['side'].astype(float)
    return (d.rth[k] & (d.md[k] >= 570) & (d.md[k] <= 945) & (d.send[k] >= k) & (d.tday[k] >= win[0]) & (d.tday[k] <= win[1]) & (s * (ev['entry'] - ev['stop']) >= 2 * TICK - 1e-9)
            & d.rth[tb] & (d.tday[tb] == d.tday[k]) & ((d.t[k] - d.t[tb]) <= e + 5))


def nested_flags(k, side, entry, HT):
    flag = np.zeros(len(k), bool)
    for zh, endh in HT:
        lo = np.minimum(zh.P, zh.D) - 0.5 * zh.th; hi = np.maximum(zh.P, zh.D) + 0.5 * zh.th
        a = np.searchsorted(k, zh.f, side='left'); b_ = np.searchsorted(k, endh, side='left')
        for i in np.flatnonzero(b_ > a):
            sl = slice(int(a[i]), int(b_[i])); m = (side[sl] == zh.side[i]) & (entry[sl] >= lo[i]) & (entry[sl] <= hi[i])
            if m.any(): flag[sl] |= m
    return flag


def opp_targets(z, end, k, side, entry, R):
    out = np.full(len(k), np.nan); lo_i = np.searchsorted(z.fx, k, side='right'); hi_i = np.searchsorted(z.f, k, side='right'); zs = z.side; zp = z.P
    for n_ in range(len(k)):
        a, b_ = int(lo_i[n_]), int(hi_i[n_])
        if b_ <= a: continue
        s = int(side[n_]); m = (zs[a:b_] == -s) & (end[a:b_] > k[n_])
        if not m.any(): continue
        pp = zp[a:b_][m]; need = entry[n_] + s * R[n_]; cand = pp[(pp - need) * s >= 0]
        if len(cand): out[n_] = cand.min() if s > 0 else cand.max()
    return out


def outcomes(d, k, side, entry, stop, lim, tgs):
    n = len(k); nx = len(tgs); res = np.zeros((n, nx)); xi = np.zeros((n, nx), np.int64); mk = np.ones((n, nx), np.int8)
    if n == 0: return res, xi, mk
    se = d.send[k]; span = int((se - k).max()) + 1; CH = 4000; sa = side.astype(float)
    for a in range(0, n, CH):
        sl = slice(a, min(n, a + CH)); kk = k[sl]; m = len(kk); idx = kk[:, None] + np.arange(span)[None, :]; valid = idx <= se[sl][:, None]
        idx = np.minimum(idx, d.n - 1); sd = sa[sl][:, None]; hh, ll, oo = d.h[idx], d.l[idx], d.o[idx]
        adv = np.where(sd > 0, ll, -hh); fav = np.where(sd > 0, hh, -ll); so = np.where(sd > 0, oo, -oo); e_ = sd[:, 0] * entry[sl]; s_ = sd[:, 0] * stop[sl]
        hit_s = valid & (adv <= s_[:, None]); fs = np.where(hit_s.any(1), hit_s.argmax(1), span); last = se[sl] - kk; cl = sd[:, 0] * d.c[se[sl]]; rows = np.arange(m); l0 = lim[sl]
        for x, tg in enumerate(tgs):
            t_ = sd[:, 0] * tg[sl]; t_ = np.where(np.isfinite(t_), t_, np.inf); hit_t = valid & (fav >= (t_ + THROUGH)[:, None]); hit_t[:, 0] &= ~l0
            ft = np.where(hit_t.any(1), hit_t.argmax(1), span); stop_first = fs <= ft; none = (fs >= span) & (ft >= span)
            j = np.where(none, last, np.where(stop_first, fs, ft)); jj = np.clip(j, 0, span - 1); o_at = so[rows, jj]; tf_ = np.where(np.isfinite(t_), t_, 0.0)
            px = np.where(none, cl, np.where(stop_first, np.minimum(o_at, s_), np.maximum(o_at, tf_)))
            px = np.where(~none & (jj == 0), np.where(stop_first, s_, tf_), px)
            res[sl, x] = px - e_; xi[sl, x] = kk + j; mk[sl, x] = np.where(none | stop_first, 1, 0)
    return res, xi, mk


def tstat(x):
    s = x.std(); return float(x.mean() / s * math.sqrt(len(x))) if s > 0 else 0.0


def grade(ev, usd, usd0, xi, days, tfn, e, trigs=(0, 1, 2, 3)):
    n = len(ev['k']); nd = len(days); yrs = nd / 252.0; dayix = np.searchsorted(days, ev['day']); ones = np.ones(n, bool)
    yv = pd.to_datetime(days * 86400, unit='s').year.values; yix = yv - yv.min(); ny = int(yix.max()) + 1
    mS = (ones, ev['strong2']); mP = (ones, ev['pat'] == 1, ev['pat'] == 2); mF = (ev['q'] == 0, ev['q'] >= 1)
    mC = (ones, ev['ctx'] == 1, ev['ctx'] == -1, ev['nested']); mD = (ev['side'] == 1, ev['side'] == -1, ones); kk = ev['k']; rows = []
    for ti in trigs:
        mt = ev['trig'] == ti
        for si in range(2):
            for pi in range(3):
                for fi in range(2):
                    base = mt & mS[si] & mP[pi] & mF[fi]
                    for ci in range(4):
                        bc = base & mC[ci]
                        for di in range(3):
                            ix = np.flatnonzero(bc & mD[di]); kl = kk[ix].tolist()
                            for x in range(5):
                                take = []; free = -1
                                for p, (k_, x_) in enumerate(zip(kl, xi[ix, x].tolist())):
                                    if k_ > free: take.append(p); free = x_
                                tk = ix[take]
                                if len(tk):
                                    dl = np.bincount(dayix[tk], weights=usd[tk, x], minlength=nd); d0 = np.bincount(dayix[tk], weights=usd0[tk, x], minlength=nd)
                                    yy = np.bincount(yix, weights=dl, minlength=ny); d5 = dl.copy(); d5[np.argpartition(dl, -5)[-5:]] = 0.0
                                    st_ = (tstat(dl), tstat(d0), float(dl.mean() * 252), int((yy < 0).sum()), tstat(d5), float((usd[tk, x] > 0).mean()))
                                else: st_ = (0.0, 0.0, 0.0, 0, 0.0, 0.0)
                                cid = f"{tfn} | {STR[si]} | {PAT[pi]} | {(FRESH4 if ti == 4 else FRESH)[fi]} | {e}m {TRIG[ti]} | {CTX[ci]} | {SIDES[di]} | {EXITS[x]}"
                                rows.append((cid, tfn, e, si, pi, fi, ti, ci, di, x, len(tk) / yrs, st_[2], st_[0], st_[1], st_[3], ny, st_[4], st_[5]))
    return rows


COLS = ['cell', 'tf', 'exe', 'str', 'pat', 'fresh', 'trig', 'ctx', 'side', 'exit', 'trades_yr', 'usd_yr', 't', 't0', 'losing', 'years', 'drop5', 'win']


def build(d, tf, e, win, b60=None):
    b60 = b60 or BZ.zbars(d, 60); e50 = BZ.ema(b60.c, 50); e200 = BZ.ema(b60.c, 200)
    trend = np.where(b60.ci >= 0, np.sign(e50 - e200)[np.clip(b60.ci, 0, None)], 0.0)
    b = b60 if tf == 60 else BZ.zbars(d, tf); z = zones(d, b); ev, end = lifecycle(d, z, e); ok = eligible(d, ev, e, win)
    ev = {k_: v[ok] for k_, v in ev.items()}; o = np.argsort(ev['k'], kind='stable'); ev = {k_: v[o] for k_, v in ev.items()}
    k = ev['k']; s = ev['side'].astype(float); zi = ev['zi']; assert (k >= z.f[zi]).all(), 'an event before its zone was known'
    HT = []
    for hf in higher(tf):
        zh = zones(d, b60 if hf == 60 else BZ.zbars(d, hf)); _, eh = lifecycle(d, zh, 1, events=False); HT.append((zh, eh))
    ev['nested'] = nested_flags(k, ev['side'], ev['entry'], HT); ev['ctx'] = (trend[k] * s).astype(np.int8); ev['day'] = d.tday[k]; ev['q'] = np.minimum(ev['q'], 2)
    ev['strong2'] = z.sv[zi] >= 2.0; ev['pat'] = z.pat[zi]; R = s * (ev['entry'] - ev['stop']); ev['R'] = R
    opp = opp_targets(z, end, k, ev['side'], ev['entry'], R); nan = np.full(len(k), np.nan)
    tgs = [ev['entry'] + s * R, ev['entry'] + s * 2 * R, ev['entry'] + s * 3 * R, nan, opp]; lim = ev['trig'] <= 1
    res, xi, mk = outcomes(d, k, ev['side'], ev['entry'], ev['stop'], lim, tgs); raw = ev['entry'] - d.shift[k]
    usd0 = res / raw[:, None] * NUSD; usd = usd0 - 2 * COMM - SLIP * ((~lim).astype(float)[:, None] + mk)
    ev['raw'] = raw; ev['has_opp'] = np.isfinite(opp)
    return z, ev, usd, usd0, xi


def worker(args):
    name, tf, e, want, trigs = args; idle(); t0 = time.time(); d = BZ.load(name); win = [int(pd.Timestamp(x).value // 10 ** 9 // 86400) for x in WINDOWS[name]]
    days = np.unique(d.tday[d.rth & (d.tday >= win[0]) & (d.tday <= win[1])]); z, ev, usd, usd0, xi = build(d, tf, e, win)
    rows = grade(ev, usd, usd0, xi, days, TFNAME[tf], e, trigs)
    info = dict(tf=tf, e=e, zones=z.n, strong2=int((z.sv >= 2).sum()), rev=int((z.pat == 1).sum()), cont=int((z.pat == 2).sum()), demand=int((z.side > 0).sum()),
                events=[int((ev['trig'] == t).sum()) for t in range(5)], fresh=int((ev['q'] == 0).sum()), nested=int(ev['nested'].sum()), opp=float(ev['has_opp'].mean()) if len(ev['k']) else 0.0,
                secs=time.time() - t0)
    frame = None
    if want:
        tsel = 0 if e == 1 else 2; m = ev['trig'] == tsel; zi = ev['zi'][m]; k = ev['k'][m]
        frame = pd.DataFrame(dict(k=k, x=xi[m, 1], day=ev['day'][m], usd=usd[m, 1].astype(np.float32), tf=float(tf), sv=z.sv[zi], nb=z.nb[zi], thA=z.th[zi] / z.A[zi], pat=z.pat[zi],
                                  share=z.share[zi], dep=z.dep[zi], age=np.log1p((k - z.f[zi]) / float(tf)), q=ev['q'][m], mod=d.md[k], ctx=ev['ctx'][m], nested=ev['nested'][m].astype(np.int8),
                                  side=ev['side'][m], rpct=ev['R'][m] / ev['raw'][m] * 1e4, model=1 if e == 1 else 2))
    return rows, info, days, frame


def run(name, want=False, only=None, trigs=(0, 1, 2, 3)):
    jobs = [(name, tf, e, want, trigs) for tf in TFS for e in execs(tf) if only is None or (tf, e) in only]
    with Pool(min(NPROC, len(jobs))) as p: outs = p.map(worker, jobs, chunksize=1)
    T = pd.DataFrame([r for o in outs for r in o[0]], columns=COLS); T = T[~((T.tf == 'daily') & (T.ctx == 3))].reset_index(drop=True)
    return T, [o[1] for o in outs], outs[0][2], [o[3] for o in outs if o[3] is not None]


def pick(T, bar):
    A = T[T.t >= bar].sort_values('t', ascending=False).drop_duplicates(['tf', 'trig']).head(10).assign(route='A')
    Bq = T[(T.trades_yr >= 20) & (T.drop5 >= 2.0)].sort_values('t', ascending=False).drop_duplicates(['tf', 'trig']).head(10).assign(route='B')
    return A, Bq


def paired(T, col, a, b):
    keys = [c for c in ('tf', 'exe', 'str', 'pat', 'fresh', 'trig', 'ctx', 'side', 'exit') if c != col]
    m = T[T[col] == a].merge(T[T[col] == b], on=keys, suffixes=('_a', '_b')); m = m[(m.trades_yr_a >= 5) & (m.trades_yr_b >= 5)]
    return len(m), float((m.t0_a - m.t0_b).median()) if len(m) else 0.0, float((m.t0_a > m.t0_b).mean()) if len(m) else 0.0


def discover():
    from scipy.stats import norm
    idle(); t0 = time.time(); T, infos, days, frames = run('nq', want=True); K = len(T); assert K == 44640, K; bar = float(norm.ppf(1 - 0.025 / K))
    T.to_csv(os.path.join(PATHS.CACHE, 'sd_cells_nq.csv'), index=False); pd.concat(frames, ignore_index=True).to_pickle(os.path.join(PATHS.CACHE, 'sd_events_nq.pkl'))
    say(); say("=" * 190)
    say(f"SD  SUPPLY AND DEMAND ZONES, EVERY TIMEFRAME AND COMBINATION  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  (SD_PLAN.txt)  DISCOVERY NQ 2010-07 .. 2019-05, {len(days):,} sessions; 1 micro, "
        f"$ at MNQ {PREF:,.0f}; cost ${COMM:.2f} a side + ${SLIP:.3f} on every market / stop fill")
    say("=" * 190)
    say("ZONES AND EVENTS (events = tradable returns 09:30-15:45 in the window; T1 / T1m / T2 / T3):")
    for i in infos:
        assert i['zones'] > 0 and sum(i['events']) > 0, f"no zones or events on {i['tf']} / {i['e']}"
        say(f"   {TFNAME[i['tf']]:6s} exec {i['e']}m: {i['zones']:8,} zones ({i['demand'] / i['zones']:.0%} demand, {i['strong2'] / i['zones']:.0%} explosive, {i['rev'] / i['zones']:.0%} reversal, "
            f"{i['cont'] / i['zones']:.0%} continuation) | events {i['events'][0]:8,} / {i['events'][1]:8,} / {i['events'][2]:8,} / {i['events'][3]:7,} | first returns {i['fresh']:8,} | nested {i['nested']:7,} | "
            f"with an opposite zone {i['opp']:.0%} | {i['secs']:.0f} s")
    V = T[T.trades_yr >= 5]
    say(); say(f"{K:,} cells; Bonferroni bar |t| >= {bar:.2f}. Cells beyond |t| 3: {int((T.t.abs() >= 3).sum())} (+{int((T.t >= 3).sum())} / -{int((T.t <= -3).sum())}; chance alone about {K * 0.0027:.0f} if independent); "
               f"beyond |t| 2: +{int((T.t >= 2).sum())} / -{int((T.t <= -2).sum())} (chance {K * 0.0455 / 2:.0f} each side)")
    say(f"cells with >= 5 trades a year: {len(V):,}; positive at live cost {(V.t > 0).mean():.0%}; positive at ZERO cost {(V.t0 > 0).mean():.0%}; median t {V.t.median():+.2f}, median zero-cost t {V.t0.median():+.2f}; "
        f"median trades a year {V.trades_yr.median():.0f}; median $ a year {V.usd_yr.median():+,.0f}; highest t {T.t.max():+.2f}" + ("  <-- ABOVE 8: TREAT AS A BUG" if T.t.max() > 8 else ""))
    say(); say("BEST CELL OF EACH ZONE TIMEFRAME (by t at live cost):")
    for tfn, g in T.groupby('tf', sort=False):
        r = g.loc[g.t.idxmax()]; gv = g[g.trades_yr >= 5]
        say(f"   {tfn:6s} t {r.t:+5.2f} (zero cost {r.t0:+5.2f}) ${r.usd_yr:+8,.0f}/yr {r.trades_yr:6.0f} trades/yr win {r.win:.0%} losing yrs {r.losing}/{r.years} drop-5 t {r.drop5:+.2f}  {r.cell.split(' | ', 1)[1]}"
            f"  || timeframe median t {gv.t.median():+.2f}, zero cost {gv.t0.median():+.2f}")
    say(); say("BY LEVER (cells with >= 5 trades a year: median t at live cost | median zero-cost t | share positive at zero cost | cells):")
    for col, names in (('str', STR), ('pat', PAT), ('fresh', FRESH), ('trig', TRIG), ('exit', EXITS), ('ctx', CTX), ('side', SIDES), ('exe', None)):
        for v, g in V.groupby(col):
            say(f"   {(names[v] if names else f'{v}-minute execution'):22s} {g.t.median():+.2f} | {g.t0.median():+.2f} | {(g.t0 > 0).mean():.0%} | {len(g):,}")
    say(); say("THE THEORY'S OWN PREDICTIONS (same cell, one lever changed; zero-cost t; pairs with >= 5 trades a year on both sides):")
    for lab, col, a, b in (('fresh beats tested', 'fresh', 0, 1), ('explosive beats strong', 'str', 1, 0), ('nested beats all', 'ctx', 3, 0), ('reversal beats continuation', 'pat', 1, 2),
                           ('with-trend beats against', 'ctx', 1, 2)):
        n_, md, shr = paired(T, col, a, b); say(f"   {lab:30s} median difference {md:+.2f}, better in {shr:.0%} of {n_:,} pairs")
    say(); say("TOP 15 CELLS:")
    for _, r in T.sort_values('t', ascending=False).head(15).iterrows():
        say(f"   t {r.t:+5.2f} (zero cost {r.t0:+5.2f}) ${r.usd_yr:+8,.0f}/yr {r.trades_yr:6.0f}/yr win {r.win:.0%} losing yrs {r.losing}/{r.years} drop-5 {r.drop5:+.2f}  {r.cell}")
    say("BOTTOM 5 CELLS (the zone breaks instead of holding):")
    for _, r in T.sort_values('t').head(5).iterrows(): say(f"   t {r.t:+5.2f} (zero cost {r.t0:+5.2f}) ${r.usd_yr:+8,.0f}/yr {r.trades_yr:6.0f}/yr  {r.cell}")
    A, Bq = pick(T, bar); S = pd.concat([A, Bq[~Bq.cell.isin(A.cell)]], ignore_index=True); S.to_csv(os.path.join(PATHS.CACHE, 'sd_survivors_nq.csv'), index=False)
    say(); say(f"ROUTE A (t >= {bar:.2f}): {int((T.t >= bar).sum())} cells" + ("" if len(A) else " -> none"))
    for _, r in A.iterrows(): say(f"   A  t {r.t:+.2f}  {r.cell}")
    say(f"ROUTE B (10 best with >= 20 trades a year and drop-5 t >= 2.0, one per timeframe x trigger): {len(Bq)} cells" + ("" if len(Bq) else " -> none; the holdout stays unopened"))
    for _, r in Bq.iterrows(): say(f"   B  t {r.t:+.2f} (zero cost {r.t0:+.2f}) ${r.usd_yr:+,.0f}/yr {r.trades_yr:.0f}/yr losing yrs {r.losing}/{r.years} drop-5 {r.drop5:+.2f}  {r.cell}")
    say(f"run {time.time() - t0:.0f} s"); flush()


def brk():
    from scipy.stats import norm
    idle(); t0 = time.time(); T, infos, days, _ = run('nq', trigs=(4,)); K = len(T); assert K == 11160, K; bar = float(norm.ppf(1 - 0.025 / (K + 44640))); V = T[T.trades_yr >= 5]
    T.to_csv(os.path.join(PATHS.CACHE, 'sd_cells_break_nq.csv'), index=False)
    say(); say("=" * 190); say(f"SD AMENDMENT 2  T4 BREAK: TRADE THE FAILURE OF THE ZONE  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  DISCOVERY NQ 2010-07 .. 2019-05, {len(days):,} sessions; live cost, market entry"); say("=" * 190)
    say("First run of this amendment mislabelled freshness (a zone entered and broken in ONE visit counted as 'failed after a return held'); fixed, this is the re-run. The first run had no cell on either route; the corrected run has one on route B (below).")
    say("break events by timeframe / execution: " + ", ".join(f"{TFNAME[i['tf']]} {i['e']}m {i['events'][4]:,}" for i in infos))
    say(f"{K:,} cells; bar over all 55,800 SD cells |t| >= {bar:.2f}. Beyond |t| 3: +{int((T.t >= 3).sum())} / -{int((T.t <= -3).sum())}; beyond |t| 2: +{int((T.t >= 2).sum())} / -{int((T.t <= -2).sum())}; highest t {T.t.max():+.2f}"
        + ("  <-- ABOVE 8: TREAT AS A BUG" if T.t.max() > 8 else ""))
    say(f"cells with >= 5 trades a year: {len(V):,}; positive at live cost {(V.t > 0).mean():.0%}; positive at ZERO cost {(V.t0 > 0).mean():.0%}; median t {V.t.median():+.2f}, median zero-cost t {V.t0.median():+.2f}")
    say("BY TIMEFRAME (median t at live cost | median zero-cost t | share positive at zero cost | best live t):")
    for tfn, g in V.groupby('tf', sort=False): say(f"   {tfn:6s} {g.t.median():+.2f} | {g.t0.median():+.2f} | {(g.t0 > 0).mean():.0%} | {g.t.max():+.2f}")
    say("BY LEVER (median t at live cost | median zero-cost t | share positive at zero cost):")
    for col, names in (('str', STR), ('pat', PAT), ('fresh', FRESH4), ('exit', EXITS), ('ctx', CTX), ('side', SIDES)):
        for v, g in V.groupby(col): say(f"   {names[v]:28s} {g.t.median():+.2f} | {g.t0.median():+.2f} | {(g.t0 > 0).mean():.0%}")
    say("TOP 10 CELLS:")
    for _, r in T.sort_values('t', ascending=False).head(10).iterrows():
        say(f"   t {r.t:+5.2f} (zero cost {r.t0:+5.2f}) ${r.usd_yr:+8,.0f}/yr {r.trades_yr:6.0f}/yr win {r.win:.0%} losing yrs {r.losing}/{r.years} drop-5 {r.drop5:+.2f}  {r.cell}")
    A, Bq = pick(T, bar); S = pd.concat([A, Bq[~Bq.cell.isin(A.cell)]], ignore_index=True); S.to_csv(os.path.join(PATHS.CACHE, 'sd_survivors_break_nq.csv'), index=False)
    say(f"ROUTE A (t >= {bar:.2f}): {len(A)} cells. ROUTE B (10 best with >= 20 trades a year and drop-5 t >= 2.0, one per timeframe): {len(Bq)} cells" + ("" if len(S) else " -> none; the holdout stays unopened"))
    for _, r in S.iterrows(): say(f"   {r.route}  t {r.t:+.2f} (zero cost {r.t0:+.2f}) ${r.usd_yr:+,.0f}/yr {r.trades_yr:.0f}/yr losing yrs {r.losing}/{r.years} drop-5 {r.drop5:+.2f}  {r.cell}")
    say(f"run {time.time() - t0:.0f} s"); flush()


def touch():
    assert THROUGH == 0.0, 'run with SD_TOUCH=1'
    idle(); t0 = time.time(); T, infos, days, _ = run('nq'); V = T[T.trades_yr >= 5]; tn = ('T1', 'T1m', 'T2', 'T3')
    say(); say("=" * 190); say(f"SD AMENDMENT 1 (diagnostic, nothing selected)  TARGETS FILLED ON A TOUCH, ZERO COST  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  NQ 2010-07 .. 2019-05; cells with >= 5 trades a year"); say("=" * 190)
    say(f"all cells: positive at zero cost {(V.t0 > 0).mean():.0%}, median zero-cost t {V.t0.median():+.2f}, highest zero-cost t {V.t0.max():+.2f}; beyond +3: {int((T.t0 >= 3).sum())}, beyond -3: {int((T.t0 <= -3).sum())}")
    say("by zone timeframe and trigger: median zero-cost t, share positive, best zero-cost t")
    for tfn, g in V.groupby('tf', sort=False):
        say(f"   {tfn:6s} " + " | ".join(f"{tn[ti]:3s} {h.t0.median():+5.2f} {(h.t0 > 0).mean():4.0%} {h.t0.max():+5.2f}" for ti, h in g.groupby('trig')))
    say(f"run {time.time() - t0:.0f} s"); flush()


def holdout(tag=''):
    idle(); S = pd.read_csv(os.path.join(PATHS.CACHE, f'sd_survivors{tag}_nq.csv')); trigs = (4,) if tag else (0, 1, 2, 3)
    say(); say("=" * 190); say(f"SD HOLDOUT{' (amendment 2, T4 break)' if tag else ''}  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  the route A / B cells on data not used for selection: MNQ 2019-05 .. 2026-10, ES 2010-19, MES 2019-26; live cost, daily P&L"); say("=" * 190)
    if not len(S): say("nothing qualified on discovery; the holdout stays unopened."); flush(); return
    inv = {v: k for k, v in TFNAME.items()}; only = {(inv[r.tf], int(r.exe)) for _, r in S.iterrows()}; R = {}
    for name in ('mnqx', 'es', 'mes'):
        T, _, days, _ = run(name, only=only, trigs=trigs); R[name] = T.set_index('cell'); say(f"   {name}: {len(days):,} sessions")
    passed = []
    for _, r in S.iterrows():
        a, b, c = R['mnqx'].loc[r.cell], R['es'].loc[r.cell], R['mes'].loc[r.cell]; bar = 2.0 if r.route == 'A' else 2.81
        ok = a.t >= bar and b.t > 0 and c.t > 0 and a.losing <= 1 and a.drop5 >= 2.0; passed += [r.cell] if ok else []
        say(f"   {r.route} discovery t {r.t:+5.2f} | MNQ t {a.t:+5.2f} (bar {bar:.2f}; zero cost {a.t0:+5.2f}) ${a.usd_yr:+8,.0f}/yr {a.trades_yr:5.0f}/yr losing yrs {a.losing}/{a.years} drop-5 {a.drop5:+.2f} | ES t {b.t:+5.2f} | "
            f"MES t {c.t:+5.2f} -> {'CANDIDATE' if ok else 'dead'}  {r.cell}")
    say(f"   {len(passed)} of {len(S)} pass. " + ("Next: account simulation and a forward shadow; nothing is built." if passed else "SD is closed."))
    flush()


FEATS = ['tf', 'sv', 'nb', 'thA', 'pat', 'share', 'dep', 'age', 'q', 'mod', 'ctx', 'nested', 'side', 'rpct']


def greedy(F):
    F = F.sort_values('k', kind='stable'); take = []; free = -1
    for p, (k_, x_) in enumerate(zip(F.k.tolist(), F.x.tolist())):
        if k_ > free: take.append(p); free = x_
    return F.iloc[take]


def model():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    idle(); t0 = time.time(); E = pd.read_pickle(os.path.join(PATHS.CACHE, 'sd_events_nq.pkl')); E['tf'] = np.log(E.tf); E['yr'] = pd.to_datetime(E.day * 86400, unit='s').dt.year
    d = BZ.load('nq'); win = [int(pd.Timestamp(x).value // 10 ** 9 // 86400) for x in WINDOWS['nq']]; alld = np.unique(d.tday[d.rth & (d.tday >= win[0]) & (d.tday <= win[1])])
    days = alld[alld >= int(pd.Timestamp('2014-01-01').value // 10 ** 9 // 86400)]
    say(); say("=" * 190); say(f"SD MODEL  ZONE-QUALITY SCORER  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  walk-forward by year 2014 .. 2019 on NQ, exit 2 R, trade when the predicted net $ is above 0; {len(days):,} sessions"); say("=" * 190)
    out = {}
    for code, lab in ((1, 'M1 T1 limit at proximal, 1-minute execution'), (2, 'M2 T2 rejection, 5-minute execution')):
        G = E[E.model == code]; preds = []
        for y in range(2014, 2020):
            tr = G[G.yr < y]; te = G[G.yr == y]
            if not len(te): continue
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(tr[FEATS].values, tr.usd.values)
            preds.append(te.assign(pred=m.predict(te[FEATS].values)))
        Pp = pd.concat(preds, ignore_index=True); ic = float(spearmanr(Pp.pred, Pp.usd).statistic)
        def daily(F):
            F = greedy(F); return np.bincount(np.searchsorted(days, F.day.values), weights=F.usd.values, minlength=len(days)), len(F)
        dm, nm = daily(Pp[Pp.pred > 0]); da, na = daily(Pp); top = Pp[Pp.pred >= Pp.pred.quantile(0.9)]; dt, nt = daily(top)
        out[code] = tstat(dm)
        say(f"   {lab}: {len(G):,} events ({len(Pp):,} in the test years), mean net ${Pp.usd.mean():+.2f} a trade; rank correlation of prediction and result {ic:+.3f}")
        say(f"      take all, one at a time ......... t {tstat(da):+5.2f} ${da.mean() * 252:+9,.0f}/yr {na / (len(days) / 252):6.0f} trades/yr")
        say(f"      prediction > 0 (THE TRIAL) ...... t {tstat(dm):+5.2f} ${dm.mean() * 252:+9,.0f}/yr {nm / (len(days) / 252):6.0f} trades/yr  share predicted positive {float((Pp.pred > 0).mean()):.1%}  bar 2.5 -> "
            f"{'TO THE HOLDOUT' if tstat(dm) >= 2.5 else 'dead'}")
        say(f"      best tenth by prediction (info) . t {tstat(dt):+5.2f} ${dt.mean() * 252:+9,.0f}/yr {nt / (len(days) / 252):6.0f} trades/yr, mean net ${top.usd.mean():+.2f} a trade")
    say(f"run {time.time() - t0:.0f} s"); flush(); return out


def htf_zones(d):
    b60 = BZ.zbars(d, 60); out = []
    for hf in (60, 240, 1440):
        zh = zones(d, b60 if hf == 60 else BZ.zbars(d, hf)); _, eh = lifecycle(d, zh, 1, events=False); out.append((zh, eh))
    return out


def filt():
    import ddm_levers as DDM, e5n_band as B, e5p_farm as F
    idle(); t0 = time.time(); Dd = DDM.load(); sh_ = lambda u: float(u.mean() / u.std() * np.sqrt(252)) if u.std() > 0 else 0.0; res = {}
    say(); say("=" * 190); say(f"SD F1  ZONES AS A FILTER ON THE BAND RULES  sd_zones.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  Activity 0, 1 micro, live cost; skip an entry that buys into live supply or sells into live demand "
                             f"(60 / 240 / daily)"); say("=" * 190)
    for (nm, era, lo), name in zip(DDM.ERAS, ('nq', 'mnqx')):
        d = BZ.load(name); HT = htf_zones(d); dd = Dd[era]; block = set(); nchk = 0
        base = DDM.days(dd['df'], 0, None, dd['off']); dates = base.index[base.index >= lo]
        for dt in dates:
            m0 = int(dt.value // 10 ** 9 // 60)
            for M in B.CHECKS:
                j = int(np.searchsorted(d.t, m0 + M - 1, side='right')) - 1
                if j < 0 or m0 + M - 1 - d.t[j] > 5: continue
                pc = d.c[j]; nchk += 1
                for zh, eh in HT:
                    live = (zh.f <= j + 1) & (eh > j)
                    if ((zh.side[live] < 0) & (pc >= zh.P[live] - zh.th[live]) & (pc <= zh.D[live])).any(): block.add((dt, int(M), 1))
                    if ((zh.side[live] > 0) & (pc <= zh.P[live] + zh.th[live]) & (pc >= zh.D[live])).any(): block.add((dt, int(M), -1))
        fl = DDM.days(dd['df'], 0, dict(block=block), dd['off'])
        ub = F.usd(F.raw_open(base[base.index >= lo], dd['raw']))[0]; uf = F.usd(F.raw_open(fl[fl.index >= lo], dd['raw']))[0]; dif = uf - ub
        tb_ = F.raw_open(base[base.index >= lo], dd['raw']).sides.sum() / 2; tf_ = F.raw_open(fl[fl.index >= lo], dd['raw']).sides.sum() / 2
        res[era] = (sh_(ub), sh_(uf), float(dif.mean() * 252), float(dif.mean() / dif.std() * np.sqrt(len(dif))) if dif.std() > 0 else 0.0)
        say(f"   {era} ({nm}): decisions checked {nchk:,}, blocked sides {len(block):,} | baseline Sharpe {sh_(ub):.2f} ${ub.mean() * 252:+,.0f}/yr {tb_:.0f} trades | F1 Sharpe {sh_(uf):.2f} ${uf.mean() * 252:+,.0f}/yr "
            f"{tf_:.0f} trades | difference ${dif.mean() * 252:+,.0f}/yr paired t {res[era][3]:+.2f}")
    a = res['2013-19']; b = res['2019-26']; sel = a[1] >= a[0] + 0.05
    say(f"   -> {'SELECTED on 2013-19' if sel else 'not selected on 2013-19 (needs Sharpe +0.05)'}" + (f"; confirmation 2019-26 paired t {b[3]:+.2f} (bar 2.0) -> {'CONFIRMED' if b[3] >= 2.0 and b[1] > b[0] else 'not confirmed'}" if sel else '')
        + ("" if sel else f"; 2019-26 shown for information only (paired t {b[3]:+.2f})"))
    say(f"run {time.time() - t0:.0f} s"); flush()


def test():
    bars = [(110, 110.25, 109.75, 110)] * 4 + [(110, 110.25, 107.9, 108.1), (108.1, 108.75, 107.5, 108.5), (108.5, 112.25, 108.25, 112), (112, 112.75, 111.75, 112.5), (112.5, 112.5, 110.75, 111),
            (111, 111, 108.25, 109), (109, 110.5, 108.75, 110.25), (110.25, 111.75, 110, 111.5), (111.5, 112, 111.25, 111.75), (111.75, 111.75, 107.25, 108), (108, 109.75, 107.9, 109.5),
            (109.5, 110.9, 109.4, 110.75), (110.75, 110.75, 106.75, 107), (107, 109.25, 106.9, 109), (109, 109, 107.75, 108), (108, 111.75, 108, 109.9)] + [(110, 110.25, 109.75, 110)] * 20
    a = np.array(bars, float); n = len(a); d = BZ.D(); d.t = np.arange(n, dtype=np.int64) + 1440 * 20000 + 600; d.shift = np.zeros(n); d.o, d.h, d.l, d.c = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    d.md = d.t % 1440; d.tday = (d.t + 360) // 1440; d.rth = (d.md >= 570) & (d.md < 960); d.n = n; d.send = np.full(n, n - 1)
    b = BZ.zbars(d, 1); b.atr = np.full(n, 2.0); z = zones(d, b); ev, end = lifecycle(d, z, 1); ok = eligible(d, ev, 1, (0, 10 ** 9)); ev = {k: v[ok] for k, v in ev.items()}
    got = {(int(z.j[i]), int(t), int(q), int(k), float(e_), float(s_)) for i, t, q, k, e_, s_ in zip(ev['zi'], ev['trig'], ev['q'], ev['k'], ev['entry'], ev['stop'])}
    want = {(6, 0, 0, 9, 108.5, 107.25), (6, 2, 0, 10, 109.0, 107.25), (6, 0, 1, 13, 108.5, 107.25), (6, 1, 1, 13, 108.0, 107.25), (6, 3, 1, 15, 109.5, 107.0), (6, 0, 2, 16, 108.5, 107.25),
            (6, 1, 2, 16, 108.0, 107.25), (13, 0, 0, 19, 111.5, 112.25), (13, 2, 0, 20, 110.0, 112.25), (6, 4, 1, 17, 107.0, 108.75)}
    ok1 = list(z.j) == [6, 13] and list(z.side) == [1, -1] and list(z.P) == [108.5, 111.5] and list(z.D) == [107.5, 112.0] and list(z.pat) == [1, 1] and list(z.f) == [7, 14]
    ok2 = got == want and int(ev['side'][ev['trig'] == 4][0]) == -1; ok3 = int(end[0]) == 17 and (ev['k'] >= z.f[ev['zi']]).all()
    s = ev['side'].astype(float); R = s * (ev['entry'] - ev['stop']); lim = ev['trig'] <= 1
    res, xi, mk = outcomes(d, ev['k'], ev['side'], ev['entry'], ev['stop'], lim, [ev['entry'] + s * R, np.full(len(R), np.nan)])
    def at(t, q, zj): return int(np.flatnonzero((ev['trig'] == t) & (ev['q'] == q) & (z.j[ev['zi']] == zj))[0])
    i1, i2, i3, i4 = at(0, 0, 6), at(2, 0, 6), at(0, 1, 6), at(0, 0, 13)
    ok4 = abs(res[i1, 0] - 1.25) < 1e-9 and xi[i1, 0] == 10 and mk[i1, 0] == 0
    ok5 = abs(res[i2, 0] - 1.75) < 1e-9 and xi[i2, 0] == 11
    ok6 = abs(res[i3, 0] + 1.25) < 1e-9 and xi[i3, 0] == 13 and mk[i3, 0] == 1
    ok7 = abs(res[i4, 1] - 1.5) < 1e-9 and xi[i4, 1] == n - 1 and mk[i4, 1] == 1
    nf = nested_flags(np.array([9, 9, 30]), np.array([1, -1, 1]), np.array([108.5, 108.5, 108.5]), [(z, end)])
    ok8 = list(nf) == [True, False, False]
    op = opp_targets(z, end, np.array([15, 15]), np.array([1, 1]), np.array([109.5, 109.5]), np.array([1.0, 2.5]))
    ok9 = op[0] == 111.5 and np.isnan(op[1])
    for nm, okk in (('zones: lines, pattern, known only after the departure bar closes', ok1), ('events: limit / midline / rejection / sweep on returns 1-3, the break trade against the failed zone, none after', ok2),
                    ('zone ends at the close beyond the distal line; no event before the zone is known', ok3), ('limit entry: target not credited in the fill minute, filled the next', ok4),
                    ('rejection entry at the next open reaches 1 R', ok5), ('limit entry stopped in its own fill minute', ok6), ('short with no target leaves at the session end', ok7),
                    ('nested flag: same side, inside a live higher zone only', ok8), ('opposite-zone target: nearest live zone at least 1 R away', ok9)):
        print(f"{'PASS' if okk else 'FAIL'}  {nm}")
    if not ok2: print('   got ', sorted(got)); print('   want', sorted(want))
    return all((ok1, ok2, ok3, ok4, ok5, ok6, ok7, ok8, ok9))


if __name__ == '__main__':
    a = sys.argv[1] if len(sys.argv) > 1 else ''
    if a == 'test': sys.exit(0 if test() else 1)
    elif a == 'discover': discover()
    elif a == 'holdout': holdout('_break' if 'break' in sys.argv[2:] else '')
    elif a == 'break': brk()
    elif a == 'model': model()
    elif a == 'filter': filt()
    elif a == 'touch': touch()
    else: print(__doc__)
