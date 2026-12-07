r"""FARM (DB_PLAN.txt amendments 9 and 9a): the band leg run through Bulenox accounts at the user's prices - up to five 50K Option 2
Masters refilled with $20 evaluations, rules as re-read 2026-12-07 (BULENOX_RULES_20261207.txt). An account policy, not a trial.
    python e5p_farm.py [K]        the plan; K = sessions without a trade before the fallback (3 = ACT1, 2 = ACT3)
    python e5p_farm.py check      writes farm_check_paths.npz and farm_check_mine.npz for the independent rebuild
"""
import os, sys, time, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5n_band as B
import e5n_band_test as BT

EVAL, ACT, Q_EVAL, ND, WIN, N_PATHS, SEED, BLOCK = 20.0, 150.0, 7, 504, 21, 20000, 20261207, 21
P = dict(dd=2500.0, dll=1100.0, target=3000.0, cap=1500.0, reserve=2600.0, minpay=1000.0, days=10, cons=0.4, split=0.9, idle=5)
SIDE = 2.35 * 0.5 + 0.94; PREF = 27875.0
OUT = os.path.join(HERE, 'E5P_FARM.txt'); LINES = []
CP = (('6 months', 126), ('12 months', 252), ('24 months', 504))
POLICIES = (('M1 fixed 1', lambda cu, lk, npay: np.full(cu.shape, 1.0)),
            ('M2 fixed 2', lambda cu, lk, npay: np.full(cu.shape, 2.0)),
            ('M3 fixed 3', lambda cu, lk, npay: np.full(cu.shape, 3.0)),
            ('MC 1 per $2,500 cushion, max 4', lambda cu, lk, npay: np.clip(np.floor(cu / 2500), 1, 4)),
            ('MA 3 until the lock, then 1', lambda cu, lk, npay: np.where(lk, 1.0, 3.0)),
            ('MB 2 until the first payout, then 1', lambda cu, lk, npay: np.where(npay > 0, 1.0, 2.0)),
            ('MD 1 until the lock, then cushion max 4', lambda cu, lk, npay: np.where(lk, np.clip(np.floor(cu / 2500), 1, 4), 1.0)))


def say(s=''):
    print(s, flush=True); LINES.append(s)


def band_days(df5, K=0, V=1.0, look=B.LOOK):
    df = df5.sort_values('time').reset_index(drop=True); t = pd.DatetimeIndex(df.time); n = len(df)
    etmin = (t.hour * 60 + t.minute).values.astype(int)
    o, h, l, c, v = (df[x].values.astype(float) for x in ('open', 'high', 'low', 'close', 'volume'))
    tr = np.empty(n); tr[0] = h[0] - l[0]; tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    atr = np.empty(n); atr[0] = tr[0]
    for i in range(1, n): atr[i] = (13 * atr[i - 1] + tr[i]) / 14 if i >= 14 else tr[:i + 1].mean()
    s_ = pd.Series(c); q = np.sign(s_.ewm(span=50, adjust=False).mean() - s_.ewm(span=200, adjust=False).mean()).to_numpy()
    rth = (etmin > 570) & (etmin <= 960); idx = np.flatnonzero(rth); dd = t.normalize().values[idx]
    brk = np.r_[0, np.flatnonzero(dd[1:] != dd[:-1]) + 1, len(idx)]
    hist = []; pc = np.nan; e20 = None; k = 0; rows = []; dry = 0
    for a, b in zip(brk[:-1], brk[1:]):
        ii = idx[a:b]; M = etmin[ii]; nb = len(ii); date = pd.Timestamp(dd[a])
        if M[0] != 575: continue
        O, H, L, C, Vv, A = o[ii], h[ii], l[ii], c[ii], v[ii], atr[ii]; slot = (M - 575) // 5
        E = np.empty(nb); e = e20
        for i in range(nb):
            e = C[i] if e is None else e + B.A20 * (C[i] - e); E[i] = e
        trade = k >= look and pc == pc and not B.is_short(date)
        mult = V if (K > 0 and dry >= K) else 1.0
        if trade:
            blk = np.array(hist[-look:]); cnt = (~np.isnan(blk)).sum(axis=0)
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore'); mu = np.nanmean(blk, axis=0)
            mu[cnt < max(1, (look + 1) // 2)] = np.nan; sg = mu[slot] * mult
            vw = np.cumsum((H + L + C) / 3 * Vv) / np.maximum(np.cumsum(Vv), 1)
            hi, lo = max(O[0], pc), min(O[0], pc)
            st = dict(s=0.0, ref=0.0, p=0.0, vol=0.0, d=0, ext=0.0, worst=0.0); viol = 0

            def fill(target, px):
                nd = int(np.sign(target)); st['p'] += st['s'] * (px - st['ref']); st['vol'] += abs(target - st['s']); st['s'] = target; st['ref'] = px
                if nd != 0 and nd != st['d']: st['ext'] = px
                st['d'] = nd; st['worst'] = min(st['worst'], st['p'])
            for i in range(nb):
                if st['s'] != 0: st['worst'] = min(st['worst'], st['p'] + st['s'] * ((L[i] if st['s'] > 0 else H[i]) - st['ref']))
                if M[i] >= 960:
                    if st['s'] != 0: fill(0.0, C[i])
                    break
                nxt = o[ii[i] + 1] if ii[i] + 1 < n else C[i]; cc = C[i]; d = st['d']
                ub = hi * (1 + sg[i]) if sg[i] == sg[i] else np.nan; lb = lo * (1 - sg[i]) if sg[i] == sg[i] else np.nan
                if d != 0:
                    st['ext'] = max(st['ext'], cc) if d > 0 else min(st['ext'], cc)
                    if (d > 0 and cc < st['ext'] - B.CH * A[i]) or (d < 0 and cc > st['ext'] + B.CH * A[i]):
                        fill(0.0, nxt); viol = 0; continue
                if d != 0 and sg[i] == sg[i]:
                    bad = (cc < max(ub, vw[i])) if d > 0 else (cc > min(lb, vw[i]))
                    viol = viol + 1 if bad else 0
                    if viol >= B.GATE: fill(0.0, nxt); viol = 0; continue
                if not (sg[i] == sg[i] and M[i] in B.CHECKS): continue
                new = (1 if cc > ub else (-1 if cc < lb else 0)) if d == 0 else d
                if d == 0 and M[i] in B.LUNCH: new = 0
                if new != 0 and new != d:
                    if (new == 1 and not cc > E[i]) or (new == -1 and not cc < E[i]): new = 0
                if new != 0 and new != d and q[ii[i]] != new: new = 0
                if new != d: fill(float(new), nxt)
            else:
                if st['s'] != 0: fill(0.0, o[ii[-1] + 1] if ii[-1] + 1 < n else C[-1])
            rows.append((date, st['p'], st['vol'], O[0], mult, st['worst']))
            dry = 0 if st['vol'] > 0 else dry + 1
        if nb >= 30:
            mv = np.full(B.NS, np.nan); mv[slot] = np.abs(C / O[0] - 1); hist.append(mv); pc = C[-1]; e20 = e; k += 1
    return pd.DataFrame(rows, columns=['date', 'points', 'sides', 'open930', 'mult', 'worst']).set_index('date')


def usd(R):
    u = R.points / R.open930 * 2 * PREF - R.sides * SIDE
    w = np.minimum(np.minimum(R.worst / R.open930 * 2 * PREF - R.sides * SIDE, u), 0.0)
    return u.values, w.values, (R.sides.values > 0).astype(float)


def boot(n_days, x, seed=SEED, n_paths=N_PATHS):
    rng = np.random.default_rng(seed); nb = -(-n_days // BLOCK); starts = rng.integers(0, len(x[0]) - BLOCK, (n_paths, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(n_paths, -1)[:, :n_days]
    return [a[idx] for a in x]


def day(x, w, dll):
    hit = w <= -dll
    return np.where(hit, -dll, x), np.maximum(w, -dll)


class Master:
    def __init__(self, n, rule, strict, three):
        self.rule, self.strict, self.three = rule, strict, three; z = lambda dt=float: np.zeros(n, dt)
        self.alive = z(bool); self.bal = z(); self.hi = z(); self.thr = np.full(n, -P['dd']); self.ptot = z(); self.pbest = z(); self.locked = z(bool)
        self.n_pay = z(int); self.days = z(int); self.idle = z(int); self.req = z(bool); self.amt = z(); self.wait = z(int)
        self.moved = z(bool); self.end = np.zeros(n, int)

    def start(self, m):
        for a, v in ((self.bal, 0.0), (self.hi, 0.0), (self.thr, -P['dd']), (self.ptot, 0.0), (self.pbest, 0.0), (self.amt, 0.0)): a[m] = v
        for a in (self.n_pay, self.days, self.idle, self.wait): a[m] = 0
        self.locked[m] = False; self.req[m] = False; self.alive |= m

    def step(self, x1, w1, nt, wd):
        q = self.rule(self.bal - self.thr, self.locked, self.n_pay)
        x, w = day(x1 * q, w1 * q, np.where(self.locked, np.inf, P['dll']))
        a0 = self.alive.copy(); x = np.where(a0, x, 0.0); w = np.where(a0, w, 0.0)
        br = a0 & (self.bal + w < self.thr); self.alive &= ~br; self.end[br] = 1; self.bal = np.where(self.alive, self.bal + x, self.bal)
        self.idle = np.where(nt > 0, 0, self.idle + 1)
        if self.strict:
            dead = self.alive & (self.idle >= P['idle']); self.alive &= ~dead; self.end[dead] = 2
        self.hi = np.where(self.alive, np.maximum(self.hi, self.bal), self.hi)
        up = self.alive & ~self.locked; self.thr = np.where(up, np.maximum(self.thr, self.hi - P['dd']), self.thr)
        lk = up & (self.thr >= 100); self.thr[lk] = 100.0; self.locked |= lk
        self.req &= self.alive; cnt = self.alive & ~self.req
        self.days += (cnt & (nt > 0)).astype(int); self.ptot = np.where(cnt, self.ptot + x, self.ptot); self.pbest = np.where(cnt, np.maximum(self.pbest, x), self.pbest)
        pay = np.zeros(len(x1))
        due = self.req & (self.wait == 0)
        if due.any():
            a2 = np.minimum(self.amt, self.bal - P['reserve']); ok = due & (a2 >= P['minpay'])
            self.bal[ok] -= a2[ok]; pay[ok] = P['split'] * a2[ok]; self.n_pay[ok] += 1
            self.days[ok] = 0; self.ptot[ok] = 0.0; self.pbest[ok] = 0.0; self.req[due] = False
            if self.three:
                mv = ok & (self.n_pay >= 3); self.alive &= ~mv; self.moved |= mv; self.end[mv] = 3
        self.wait[self.req] -= 1
        if wd == 4:
            amt = np.minimum(np.where(self.n_pay < 3, P['cap'], 0.5 * self.bal - 1), self.bal - P['reserve'])
            el = self.alive & ~self.req & (self.days >= P['days']) & (self.ptot > 0) & (self.pbest <= P['cons'] * self.ptot) & (amt >= P['minpay'])
            self.req |= el; self.amt[el] = amt[el]; self.wait[el] = 2
        return pay


class Evaluation:
    def __init__(self, n):
        self.active = np.zeros(n, bool); self.bal = np.zeros(n); self.hi = np.zeros(n); self.t = np.zeros(n, int)

    def start(self, m): self.active |= m; self.bal[m] = 0.0; self.hi[m] = 0.0; self.t[m] = 0

    def step(self, x1, w1):
        x, w = day(x1 * Q_EVAL, w1 * Q_EVAL, P['dll']); a = self.active
        br = a & (self.bal + w < self.hi - P['dd']); self.bal = np.where(a & ~br, self.bal + x, self.bal); self.active = a & ~br
        self.hi = np.where(self.active, np.maximum(self.hi, self.bal), self.hi)
        hit = self.active & (self.bal >= P['target']); self.active &= ~hit
        self.t[a] += 1; self.active &= ~(self.active & (self.t >= WIN))
        return hit


def farm(EV, MA, rule, cap, strict, three, parallel=True):
    X, W = EV; XM, WM, NTM = MA; n = X.shape[0]
    ms = [Master(n, rule, strict, three) for _ in range(cap)]; ev = Evaluation(n); pend = np.zeros(n, int); k_att = np.zeros(n, int); stop = np.zeros(n, bool)
    fees = np.zeros(n); pays = np.zeros(n); cash_min = np.zeros(n); acts = np.zeros(n); evs = np.zeros(n); open_sum = np.zeros(n); snap = {}
    for t in range(ND):
        for m in ms:
            go = (pend > 0) & ~m.alive & ~m.moved & ~stop
            if go.any(): m.start(go); fees[go] += ACT; pend[go] -= 1; acts += go
        n_open = sum(m.alive.astype(int) for m in ms); n_free = sum((~m.alive & ~m.moved).astype(int) for m in ms)
        new = ~ev.active & (pend == 0) & (n_free > 0) & ~stop
        if new.any():
            k_att[new] = n_free[new] if parallel else 1
            ev.start(new); fees[new] += EVAL * k_att[new]; evs[new] += k_att[new]
        for m in ms: pays += m.step(XM[:, t], WM[:, t], NTM[:, t], t % 5)
        if three: stop |= np.any([m.moved for m in ms], axis=0)
        hit = ev.step(X[:, t], W[:, t]); pend[hit] = k_att[hit]; ev.active &= ~stop; pend[stop] = 0
        open_now = sum(m.alive.astype(int) for m in ms); open_sum += open_now; cash_min = np.minimum(cash_min, pays - fees)
        if t + 1 in (126, 252, 504):
            snap[t + 1] = dict(pay=pays.copy(), fees=fees.copy(), net=pays - fees, oop=-cash_min.copy(), act=acts.copy(), evs=evs.copy(), avg_open=open_sum / (t + 1),
                               moved=sum(m.moved.astype(int) for m in ms))
    return snap


def one_master(MA, rule, strict, three):
    XM, WM, NTM = MA; n = XM.shape[0]; m = Master(n, rule, strict, three); m.start(np.ones(n, bool)); pay = np.zeros((n, ND)); third = np.full(n, -1)
    for t in range(ND):
        pay[:, t] = m.step(XM[:, t], WM[:, t], NTM[:, t], t % 5); hit = (m.n_pay >= 3) & (third < 0); third[hit] = t + 1
    return pay, m.end.copy(), third, m.n_pay.copy()


def one_eval(EV):
    X, W = EV; n = X.shape[0]; e = Evaluation(n); e.start(np.ones(n, bool)); ok = np.zeros(n, bool); when = np.full(n, -1)
    for t in range(WIN):
        h = e.step(X[:, t], W[:, t]); when[h] = t + 1; ok |= h
    return ok, when


def haircut(u, w, nt, k, mu):
    cut = mu * k * (nt > 0); u2 = u - cut
    return u2, np.minimum(np.minimum(w - cut, u2), 0.0), nt


def line(lab, d):
    return (f"   {lab:44s} | ${d['pay'].mean():>8,.0f} | ${d['fees'].mean():>6,.0f} | ${d['net'].mean():>8,.0f} | ${np.median(d['net']):>8,.0f} | ${np.percentile(d['net'], 10):>8,.0f} | "
            f"${np.percentile(d['net'], 90):>8,.0f} | {np.mean(d['net'] > 0):6.0%} | ${np.median(d['oop']):>5,.0f} / ${np.percentile(d['oop'], 90):>5,.0f} | {d['avg_open'].mean():4.2f} | {d['evs'].mean():5.1f} | {d['act'].mean():4.1f} | {d['moved'].mean():4.2f}")


HEAD = "   plan                                         |  payouts |   fees | net mean |   median |     10th |     90th |  ahead | out of pocket med / 90th | open | evals | activ. | moved to Funded"


def raw_open(R, raw):
    off = (R.open930 - raw.reindex(R.index)).ffill().bfill(); R = R.copy(); R['open930'] = R.open930 - off
    return R


def series(K=3):
    sys.path.insert(0, HERE)
    import e5c_fast as C
    C.load(); raw = pd.Series(C.M.o930, index=C.M.dates); out = {}
    for nm, era, lo in (('NQ', '2013-19', '2013-01-01'), ('MNQ', '2019-26', '2019-05-06')):
        df = BT.load(nm); ref = B.run(df, live=True); base = band_days(df); act = band_days(df, K, 0.0)
        j = ref.join(base, rsuffix='_c'); same = bool((np.abs(j.points - j.points_c) < 1e-9).all() and (j.sides == j.sides_c).all() and len(ref) == len(base))
        assert same, f"band parity failed on {nm}"
        base = base[base.index >= lo]; act = act[act.index >= lo]; assert (base.index == act.index).all()
        same_days = act.mult == 1; assert (np.abs(base.points[same_days] - act.points[same_days]) < 1e-9).all()
        out[era] = (raw_open(base, raw), raw_open(act, raw))
    return out


def runs(tr):
    out = []; c = 0
    for x in tr:
        if x:
            if c: out.append(c)
            c = 0
        else: c += 1
    if c: out.append(c)
    return np.array(out) if out else np.array([0])


def crosscheck(S):
    sys.path.insert(0, HERE)
    import e5c_fast as C, e5p_band_now as E
    C.load(); M = C.M; E.X.SIDE = lambda t: E.ORIG(t - 2.35 + 3.01)
    for era, sel in (('2013-19', M.keep & E.G_isA()), ('2019-26', M.keep & ~E.G_isA())):
        u2, w2 = E.arrays(M.band, sel); d2 = pd.Series(u2, index=M.dates[sel]); wq = pd.Series(w2, index=M.dates[sel])
        u, w, nt = usd(S[era][0]); d1 = pd.Series(u, index=S[era][0].index); w1 = pd.Series(w, index=S[era][0].index)
        j = pd.concat([d1, d2, w1, wq], axis=1, keys=['live', 'fast', 'wl', 'wf'], sort=True).dropna()
        say(f"   cross-check {era}: live-rule engine vs the e5c_fast series on {len(j)} common sessions - $/yr {j.live.mean() * 252:,.0f} vs {j.fast.mean() * 252:,.0f}, "
            f"daily correlation {j.live.corr(j.fast):.4f}, same sign and within $5 on {np.mean(np.abs(j.live - j.fast) < 5):.1%} of sessions; worst point mean ${j.wl.mean():,.1f} vs ${j.wf.mean():,.1f}, "
            f"correlation {j.wl.corr(j.wf):.4f}")
    E.X.SIDE = E.ORIG


def check():
    S = series(); base, act = S['2019-26']; u, w, nt = usd(base); X, W, NT = boot(ND, (u, w, nt), n_paths=3000)
    np.savez_compressed(os.path.join(HERE, 'farm_check_paths.npz'), X=X, W=W, NT=NT)
    out = {}
    for lab, three in (('L', True), ('C', False)):
        pay, end, third, npay = one_master((X, W, NT), POLICIES[0][1], True, three); out[f'pay_{lab}'] = pay; out[f'end_{lab}'] = end; out[f'npay_{lab}'] = npay
    ok, when = one_eval((X, W)); out['eval_ok'] = ok; out['eval_when'] = when
    np.savez_compressed(os.path.join(HERE, 'farm_check_mine.npz'), **out)
    print('saved', X.shape, {k: (float(np.sum(v)) if v.dtype != bool else int(v.sum())) for k, v in out.items()})


def main(K=3):
    t0 = time.time(); S = series(K)
    say(); say("=" * 190); say(f"FARM (DB_PLAN amendments 9 + 9a)  e5p_farm.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  band leg (live rules), 50K Option 2, 2.35 ticks + $0.94, $ at MNQ {PREF:,.0f}; evaluation ${EVAL:.0f} at {Q_EVAL} micros "
        f"(no resets), activation ${ACT:.0f}; {N_PATHS:,} paths x {ND} sessions; rules as re-read 2026-12-07; fallback after {K} sessions without a trade"); say("=" * 190)
    say("audit: research copy of the band engine == e5n_band.run (live rules) on every session of both files; fallback sessions are the only ones that differ from the plain leg; "
        "$ = points / RAW 09:30 price x today's price (the 5-minute files are back-adjusted: their own open would understate 2019-26 by 22%)")
    crosscheck(S); res = {}; pick = {}
    for era in ('2013-19', '2019-26'):
        base, act = S[era]; u0, w0, nt0 = usd(base); ua, wa, nta = usd(act); mu = u0[nt0 > 0].mean(); yrs = len(u0) / 252
        r0 = runs(nt0 > 0); ra = runs(nta > 0)
        say(); say(f"##### sessions {era}: plain band leg ${u0.mean() * 252:,.0f}/yr a micro, traded {nt0.mean():.0%} of sessions, runs of >= 5 sessions without a trade {np.sum(r0 >= 5) / yrs:.1f} a year (longest {r0.max()}) | "
            f"with the activity fallback ${ua.mean() * 252:,.0f}/yr, traded {nta.mean():.0%}, such runs {np.sum(ra >= 5) / yrs:.1f} a year (longest {ra.max()})")
        act_strict = bool(ra.max() >= 5)
        for elab, k in (('full edge', 0.0), ('half edge', 0.5), ('no edge', 1.0)):
            pl = haircut(u0, w0, nt0, k, mu); ac = haircut(ua, wa, nta, k, mu)
            X, W, NT = boot(ND, pl); XA, WA, NTA = boot(ND, ac); EV = (X, W); SER = {'plain leg': ((X, W, NT), True), 'with fallback': ((XA, WA, NTA), act_strict)}
            say(); say(f"=== {era}, {elab}: plain ${pl[0].mean() * 252:,.0f}/yr a micro ===")
            ok, when = one_eval(EV); say(f"EVALUATION at {Q_EVAL} micros: passes {ok.mean():.0%} per ${EVAL:.0f} evaluation, median {np.median(when[ok]):.0f} sessions; cost per funded account ${EVAL / ok.mean() + ACT:,.0f}")
            say("ONE MASTER at 1 micro, 24 months                 | any payout | payouts mean / median | reaches 3 payouts (median session) | ends: threshold / inactivity / still open")
            for sl, (MA, strict) in SER.items():
                for bl, three in (('three payouts then Funded', True), ('stays a Master', False)):
                    pay, end, third, npay = one_master(MA, POLICIES[0][1], strict, three); tot = pay.sum(1); g3 = third > 0
                    say(f"   {sl:14s} {bl:27s} | {np.mean(tot > 0):9.0%} | ${tot.mean():>7,.0f} / ${np.median(tot):>7,.0f}     | {g3.mean():4.0%} ({np.median(third[g3]) if g3.any() else float('nan'):.0f})                        | "
                        f"{np.mean(end == 1):4.0%} / {np.mean(end == 2):4.0%} / {np.mean(end == 0):4.0%}")
            say("A. SLOTS (M1 fixed 1 micro; a Master leaves after its third payout, the Funded stage is not valued)"); say(HEAD)
            for sl, (MA, strict) in SER.items():
                for cap in (1, 3, 5):
                    sn = farm(EV, MA, POLICIES[0][1], cap, strict, True)
                    for lab, t in CP: say(line(f"{sl}, {cap} slot(s), {lab}", sn[t]))
                    if cap == 5: res[(era, elab, sl, 'M1 fixed 1')] = sn[504]
            if elab == 'full edge':
                better = np.median(res[(era, elab, 'with fallback', 'M1 fixed 1')]['net']) > np.median(res[(era, elab, 'plain leg', 'M1 fixed 1')]['net']); pick[era] = better
        say()
    use = 'with fallback' if all(pick.values()) else 'plain leg'
    say(f"SERIES FOR THE MASTER (amendment 9a): the fallback beats the plain leg on median net in both eras: {pick} -> {use}")
    for era in ('2013-19', '2019-26'):
        base, act = S[era]; u0, w0, nt0 = usd(base); ua, wa, nta = usd(act); mu = u0[nt0 > 0].mean(); act_strict = bool(runs(nta > 0).max() >= 5)
        for elab, k in (('full edge', 0.0), ('half edge', 0.5)):
            pl = haircut(u0, w0, nt0, k, mu); ac = haircut(ua, wa, nta, k, mu); X, W, NT = boot(ND, pl); EV = (X, W)
            MA, strict = (boot(ND, ac), act_strict) if use == 'with fallback' else ((X, W, NT), True)
            say(); say(f"B. MASTER SIZE - {era}, {elab}, {use}, 5 slots, 24 months"); say(HEAD)
            for nm, rule in POLICIES:
                d = res[(era, elab, use, nm)] if nm == 'M1 fixed 1' else farm(EV, MA, rule, 5, strict, True)[504]; res[(era, elab, use, nm)] = d; say(line(nm, d))
            d = farm(EV, MA, POLICIES[0][1], 5, strict, False)[504]; say(line('M1, if every Master stays a Master (branch C)', d))
    say(); say("DECISION (amendment 9, on the three-payout branch)")
    g = lambda era, elab, nm='M1 fixed 1': res[(era, elab, use, nm)]
    ah = {(era, elab): np.mean(g(era, elab)['net'] > 0) for era in ('2013-19', '2019-26') for elab in ('full edge', 'half edge')}
    oop = max(np.percentile(g(era, elab)['oop'], 90) for era in ('2013-19', '2019-26') for elab in ('full edge', 'half edge'))
    go = all(ah[(e, 'full edge')] >= 0.80 for e in ('2013-19', '2019-26')) and all(ah[(e, 'half edge')] >= 0.60 for e in ('2013-19', '2019-26')) and oop <= 2500
    say("   M1, 5 slots, 24 months, chance ahead: " + ', '.join(f"{e} {l} {v:.0%}" for (e, l), v in ah.items()) + f"; worst 90th-percentile out of pocket ${oop:,.0f}  ->  {'GO' if go else 'NO GO'}")
    best = None
    for nm, _ in POLICIES[1:]:
        ok = True; why = []
        for era in ('2013-19', '2019-26'):
            for elab in ('full edge', 'half edge'):
                a, b = g(era, elab, nm), g(era, elab)
                dm = np.median(a['net']) - np.median(b['net']); da = (np.mean(a['net'] > 0) - np.mean(b['net'] > 0)) * 100; o = np.percentile(a['oop'], 90)
                ok &= bool(dm > 0 and da >= -2.0 and o <= 2500); why.append(f"{era} {elab[:4]}: median {dm:+,.0f}, ahead {da:+.1f}, out of pocket ${o:,.0f}")
        say(f"   {nm:40s} {'ELIGIBLE' if ok else 'no      '}  " + ' | '.join(why))
        if ok:
            v = np.median(g('2013-19', 'half edge', nm)['net'])
            if best is None or v > best[0]: best = (v, nm)
    say(f"   -> Master size: {best[1] if best else 'M1 fixed 1 micro stays'}"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


if __name__ == '__main__':
    check() if len(sys.argv) > 1 and sys.argv[1] == 'check' else main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
