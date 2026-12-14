r"""DDM (DDM_PLAN.txt): drawdown levers on the band leg alone, judged on the 1-micro Bulenox 50K Master -> DDM_RESULTS.txt
    python ddm_levers.py           every registered lever on both eras, selection, confirmation
    python ddm_levers.py check     engine and line-simulator parity only
"""
import os, sys, time, ctypes, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
if '-h' in sys.argv or '--help' in sys.argv: print(__doc__); sys.exit(0)
import numpy as np, pandas as pd
import e5n_band as B, e5n_band_test as BT, e5p_farm as F

OUT = os.path.join(HERE, 'DDM_RESULTS.txt'); LINES = []; K_ACT = 2; POL = F.POLICIES[0][1]; ERAS = (('NQ', '2013-19', '2013-01-01'), ('MNQ', '2019-26', '2019-05-06'))
EDGES = (('full', 0.0), ('half', 0.5)); N_OUTER = 300; OUTER_PATHS = 2000
LEV = [('T1', 'hard stop 1 ATR', dict(stop=1.0)), ('T2', 'hard stop 1.5 ATR', dict(stop=1.5)), ('T3', 'hard stop 2 ATR', dict(stop=2.0)), ('T4', 'hard stop 2.5 ATR', dict(stop=2.5)),
       ('T5', 'hard stop 3 ATR', dict(stop=3.0)), ('T6', 'stop 1 ATR, done after a stop', dict(stop=1.0, stop_done=True)), ('T7', 'stop 1.5 ATR, done after a stop', dict(stop=1.5, stop_done=True)),
       ('T8', 'stop 2 ATR, done after a stop', dict(stop=2.0, stop_done=True)), ('T9', '$ stop 100', dict(usd_stop=100.0)), ('T10', '$ stop 150', dict(usd_stop=150.0)),
       ('T11', '$ stop 250', dict(usd_stop=250.0)), ('T12', 'trail 2 ATR', dict(ch=2.0)), ('T13', 'trail 2.5 ATR', dict(ch=2.5)), ('T14', 'exit gate 2 closes', dict(gate=2)),
       ('T15', 'breakeven after 1 ATR', dict(be=1.0)), ('T16', 'breakeven after 2 ATR', dict(be=2.0)), ('T17', 'time stop 30 min', dict(tstop=30)), ('T18', 'time stop 60 min', dict(tstop=60)),
       ('T19', 'target 4 ATR', dict(target=4.0)), ('T20', 'target 6 ATR', dict(target=6.0)),
       ('D1', 'max 1 entry a session', dict(max_entries=1)), ('D2', 'max 2 entries a session', dict(max_entries=2)), ('D3', 'no entry after a losing trade', dict(after_loss=True)),
       ('D4', 'no opposite-side entry', dict(no_flip=True)), ('D5', 'session stop $100', dict(day_stop=100.0)), ('D6', 'session stop $150', dict(day_stop=150.0)),
       ('D7', 'session stop $200', dict(day_stop=200.0)), ('D8', 'session stop $300', dict(day_stop=300.0)), ('D9', 'session lock $300', dict(day_lock=300.0)),
       ('D10', 'session lock $500', dict(day_lock=500.0)), ('D11', 'last entry check 14:30', dict(last=870)), ('D12', 'last entry check 13:30', dict(last=810)),
       ('D13', 'first entry check 10:30', dict(first=630)), ('D14', 'flat at 15:30', dict(flat_at=930)), ('D15', 'flat at 15:00', dict(flat_at=900)),
       ('S1', 'longs only', dict(side=1)), ('S2', 'shorts only', dict(side=-1)), ('W1', 'band width x 1.25', dict(width=1.25)), ('W2', 'band width x 1.5', dict(width=1.5)),
       ('R1', 'no entry, quietest third', dict(quiet=1 / 3)), ('R2', 'no entry, quietest half', dict(quiet=0.5))]
POLICY = [('E1', 'T7 until the threshold locks', 'T7', lambda m: ~m.locked), ('E2', 'T7 while the cushion is under $1,000', 'T7', lambda m: (m.bal - m.thr) < 1000.0),
          ('E3', 'D6 until the threshold locks', 'D6', lambda m: ~m.locked), ('E4', 'D6 while the cushion is under $1,000', 'D6', lambda m: (m.bal - m.thr) < 1000.0)]


def say(s=''):
    print(s, flush=True); LINES.append(s)


def days(df5, K=0, lev=None, off=None):
    g = (lev or {}).get
    k_stop, stop_done, usd_stop, ch, ng, be, tstop, tgt = g('stop'), g('stop_done', False), g('usd_stop'), g('ch', B.CH), g('gate', B.GATE), g('be'), g('tstop'), g('target')
    max_e, after_loss, no_flip, day_stop, day_lock = g('max_entries'), g('after_loss', False), g('no_flip', False), g('day_stop'), g('day_lock')
    first, last, flat_at, side, width, quiet = g('first', 0), g('last', 10 ** 6), g('flat_at'), g('side', 0), g('width', 1.0), g('quiet'); block = g('block'); zexit = g('zexit')
    ck, lun, conf, tw = g('checks', B.CHECKS), g('lunch', B.LUNCH), g('conf', 0), g('targetw')
    watch = day_stop is not None or day_lock is not None or flat_at is not None
    df = df5.sort_values('time').reset_index(drop=True); t = pd.DatetimeIndex(df.time); n = len(df)
    etmin = (t.hour * 60 + t.minute).values.astype(int)
    o, h, l, c, v = (df[x].values.astype(float) for x in ('open', 'high', 'low', 'close', 'volume'))
    tr = np.empty(n); tr[0] = h[0] - l[0]; tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    atr = np.empty(n); atr[0] = tr[0]
    for i in range(1, n): atr[i] = (13 * atr[i - 1] + tr[i]) / 14 if i >= 14 else tr[:i + 1].mean()
    s_ = pd.Series(c); q = np.sign(s_.ewm(span=50, adjust=False).mean() - s_.ewm(span=200, adjust=False).mean()).to_numpy()
    rth = (etmin > 570) & (etmin <= 960); idx = np.flatnonzero(rth); dd = t.normalize().values[idx]
    brk = np.r_[0, np.flatnonzero(dd[1:] != dd[:-1]) + 1, len(idx)]
    hist = []; pc = np.nan; e20 = None; k = 0; rows = []; dry = 0; lv = []
    for a, b in zip(brk[:-1], brk[1:]):
        ii = idx[a:b]; M = etmin[ii]; nb = len(ii); date = pd.Timestamp(dd[a])
        if M[0] != 575: continue
        O, H, L, C, Vv, A = o[ii], h[ii], l[ii], c[ii], v[ii], atr[ii]; slot = (M - 575) // 5
        E = np.empty(nb); e = e20
        for i in range(nb):
            e = C[i] if e is None else e + B.A20 * (C[i] - e); E[i] = e
        trade = k >= B.LOOK and pc == pc and not B.is_short(date)
        fb = K > 0 and dry >= K; mult = 0.0 if fb else 1.0
        if trade:
            blk = np.array(hist[-B.LOOK:]); cnt = (~np.isnan(blk)).sum(axis=0)
            with np.errstate(invalid='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore'); mu = np.nanmean(blk, axis=0); level = float(np.nanmean(mu))
            mu[cnt < max(1, (B.LOOK + 1) // 2)] = np.nan; sg = mu[slot] * mult * width
            calm = bool(quiet is not None and not fb and len(lv) >= 60 and level == level and np.mean(np.array(lv[-252:]) < level) < quiet)
            if level == level: lv.append(level)
            vw = np.cumsum((H + L + C) / 3 * Vv) / np.maximum(np.cumsum(Vv), 1)
            hi, lo = max(O[0], pc), min(O[0], pc); f = 2 * F.PREF / (O[0] - (off.get(date, 0.0) if off is not None else 0.0))
            st = dict(s=0.0, ref=0.0, p=0.0, vol=0.0, d=0, ext=0.0, worst=0.0, e1=0.0, a1=0.0, m1=0, tp0=0.0, armed=False, lost=False, w1=0.0)
            viol = 0; done = False; n_ent = 0; seen_l = False; seen_s = False

            def fill(target, px):
                nd = int(np.sign(target)); st['p'] += st['s'] * (px - st['ref']); st['vol'] += abs(target - st['s']); st['s'] = target; st['ref'] = px
                if nd != 0 and nd != st['d']: st['ext'] = px
                st['d'] = nd; st['worst'] = min(st['worst'], st['p'])

            def close(px):
                fill(0.0, px)
                if st['p'] - st['tp0'] < 0: st['lost'] = True

            for i in range(nb):
                if st['s'] != 0: st['worst'] = min(st['worst'], st['p'] + st['s'] * ((L[i] if st['s'] > 0 else H[i]) - st['ref']))
                if M[i] >= 960:
                    if st['s'] != 0: fill(0.0, C[i])
                    break
                nxt = o[ii[i] + 1] if ii[i] + 1 < n else C[i]; cc = C[i]; d = st['d']
                ub = hi * (1 + sg[i]) if sg[i] == sg[i] else np.nan; lb = lo * (1 - sg[i]) if sg[i] == sg[i] else np.nan
                if watch:
                    now = (st['p'] + st['s'] * (cc - st['ref'])) * f - st['vol'] * F.SIDE
                    if (day_stop is not None and now <= -day_stop) or (day_lock is not None and now >= day_lock) or (flat_at is not None and M[i] >= flat_at): done = True
                if d != 0:
                    st['ext'] = max(st['ext'], cc) if d > 0 else min(st['ext'], cc); fav = d * (cc - st['e1'])
                    out = (d > 0 and cc < st['ext'] - ch * A[i]) or (d < 0 and cc > st['ext'] + ch * A[i])
                    hard = (k_stop is not None and fav <= -k_stop * st['a1']) or (usd_stop is not None and fav * f <= -usd_stop)
                    if be is not None:
                        if fav >= be * st['a1']: st['armed'] = True
                        elif st['armed'] and fav <= 0: out = True
                    if tstop is not None and M[i] == st['m1'] + tstop and fav < 0: out = True
                    if tgt is not None and fav >= tgt * st['a1']: out = True
                    if tw is not None and fav >= tw * st['w1']: out = True
                    if zexit is not None and (date, int(M[i]), d) in zexit: out = True
                    if out or hard or done:
                        close(nxt); viol = 0
                        if hard and stop_done: done = True
                        continue
                if d != 0 and sg[i] == sg[i]:
                    bad = (cc < max(ub, vw[i])) if d > 0 else (cc > min(lb, vw[i]))
                    viol = viol + 1 if bad else 0
                    if viol >= ng: close(nxt); viol = 0; continue
                if not (sg[i] == sg[i] and M[i] in ck): continue
                new = (1 if cc > ub else (-1 if cc < lb else 0)) if d == 0 else d
                if d == 0 and M[i] in lun: new = 0
                if new != 0 and new != d and conf in (0, 2):
                    if (new == 1 and not cc > E[i]) or (new == -1 and not cc < E[i]): new = 0
                if new != 0 and new != d and conf in (0, 1) and q[ii[i]] != new: new = 0
                if new != 0 and new != d:
                    if (done or calm or M[i] < first or M[i] > last or (side != 0 and new != side) or (max_e is not None and n_ent >= max_e) or (after_loss and st['lost'])
                            or (no_flip and ((new == 1 and seen_s) or (new == -1 and seen_l)))
                            or (block is not None and (date, int(M[i]), new) in block)): new = 0
                if new != d:
                    fill(float(new), nxt)
                    if new != 0:
                        st['e1'] = nxt; st['a1'] = A[i]; st['m1'] = int(M[i]); st['tp0'] = st['p']; st['armed'] = False; st['w1'] = (ub - lb) / 2; n_ent += 1
                        seen_l |= new == 1; seen_s |= new == -1
            else:
                if st['s'] != 0: fill(0.0, o[ii[-1] + 1] if ii[-1] + 1 < n else C[-1])
            rows.append((date, st['p'], st['vol'], O[0], mult, st['worst']))
            dry = 0 if st['vol'] > 0 else dry + 1
        if nb >= 30:
            mv = np.full(B.NS, np.nan); mv[slot] = np.abs(C / O[0] - 1); hist.append(mv); pc = C[-1]; e20 = e; k += 1
    return pd.DataFrame(rows, columns=['date', 'points', 'sides', 'open930', 'mult', 'worst']).set_index('date')


def same(a, b):
    return bool(len(a) == len(b) and (a.index == b.index).all() and (np.abs(a.points - b.points) < 1e-9).all() and (a.sides == b.sides).all()
                and (np.abs(a.worst - b.worst) < 1e-9).all() and (a.mult == b.mult).all())


def line(EV, MA, MD=None, cond=None, strict=False):
    X, W = EV; XM, WM, NTM = MA; n = X.shape[0]; m = F.Master(n, POL, strict, True); ev = F.Evaluation(n)
    pend = np.zeros(n, int); stop = np.zeros(n, bool); fees = np.zeros(n); pays = np.zeros(n); low = np.zeros(n)
    for t in range(F.ND):
        go = (pend > 0) & ~m.alive & ~m.moved & ~stop
        if go.any(): m.start(go); fees[go] += F.ACT; pend[go] -= 1
        new = ~ev.active & (pend == 0) & ~m.alive & ~m.moved & ~stop
        if new.any(): ev.start(new); fees[new] += F.EVAL
        if MD is None: x, w = XM[:, t], WM[:, t]
        else:
            use = cond(m); x = np.where(use, MD[0][:, t], XM[:, t]); w = np.where(use, MD[1][:, t], WM[:, t])
        pays += m.step(x, w, NTM[:, t], t % 5); stop |= m.moved
        hit = ev.step(X[:, t], W[:, t]); pend[hit] = 1; ev.active &= ~stop; pend[stop] = 0; low = np.minimum(low, pays - fees)
    return dict(net=pays - fees, oop=-low)


def master(MA, MD=None, cond=None, strict=False):
    XM, WM, NTM = MA; n = XM.shape[0]; m = F.Master(n, POL, strict, True); m.start(np.ones(n, bool)); tot = np.zeros(n)
    for t in range(F.ND):
        if MD is None: x, w = XM[:, t], WM[:, t]
        else:
            use = cond(m); x = np.where(use, MD[0][:, t], XM[:, t]); w = np.where(use, MD[1][:, t], WM[:, t])
        tot += m.step(x, w, NTM[:, t], t % 5)
    return tot, m.end.copy(), m.n_pay.copy()


def mdd(u):
    c = np.cumsum(u); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())


def load():
    sys.path.insert(0, HERE)
    import e5c_fast as C
    C.load(); raw = pd.Series(C.M.o930, index=C.M.dates); D = {}
    for nm, era, lo in ERAS:
        df = BT.load(nm); r0 = F.band_days(df); r2 = F.band_days(df, K_ACT, 0.0); m0 = days(df); m2 = days(df, K_ACT)
        assert same(r0, m0) and same(r2, m2), f"lever engine differs from band_days on {nm}"
        offs = (r0.open930 - raw.reindex(r0.index)).ffill().bfill(); off = dict(zip(offs.index, offs.values))
        assert same(r2, days(df, K_ACT, None, off))
        D[era] = dict(df=df, lo=lo, raw=raw, off=off, plain=F.raw_open(r0[r0.index >= lo], raw), base=F.raw_open(r2[r2.index >= lo], raw), sessions=len(r0), all_same=True)
    return D


def series(d, lev):
    r = days(d['df'], K_ACT, lev, d['off']); r = F.raw_open(r[r.index >= d['lo']], d['raw']); assert (r.index == d['base'].index).all(); return r


def measure(d, R, MD_R=None, cond=None):
    u0, w0, n0 = F.usd(d['plain']); ub, wb, nb_ = F.usd(d['base']); u, w, nt = F.usd(R); mu = u0[n0 > 0].mean(); yrs = len(u) / 252; dif = u - ub
    out = dict(usd=u.mean() * 252, dd=mdd(u), worst=float(u.min()), trades=R.sides.sum() / 2 / yrs, t=float(dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)))) if dif.std() > 0 else 0.0,
               strict=bool(F.runs(nt > 0).max() >= 5), traded=float(nt.mean()))
    for lab, kk in EDGES:
        EV = F.boot(F.ND, F.haircut(u0, w0, n0, kk, mu))[:2]; MA = F.boot(F.ND, F.haircut(u, w, nt, kk, mu)); MD = None
        if MD_R is not None:
            ud, wd, nd = F.usd(MD_R); assert (nd == nt).all(); MD = F.boot(F.ND, F.haircut(ud, wd, nd, kk, mu))
        tot, end, npay = master(MA, MD, cond, out['strict']); ln = line(EV, MA, MD, cond, out['strict'])
        out[lab] = dict(A=float(np.mean(end == 1)), idle=float(np.mean(end == 2)), anyp=float(np.mean(tot > 0)), three=float(np.mean(npay >= 3)), B=float(np.median(ln['net'])),
                        ahead=float(np.mean(ln['net'] > 0)), oop=float(np.percentile(ln['oop'], 90)), mean=float(ln['net'].mean()))
    return out


def passes(m, b):
    return all(m[e]['A'] <= b[e]['A'] - 0.03 and m[e]['B'] >= b[e]['B'] for e, _ in EDGES)


def row(tag, name, m, b, flag=''):
    f = m['full']; h = m['half']
    return (f"   {tag:3s} {name:36s} | ${m['usd']:>6,.0f} | ${m['dd']:>5,.0f} | ${m['worst']:>6,.0f} | {m['trades']:4.0f} | {m['t']:+5.2f} | "
            f"{f['A']:4.0%} ({(f['A'] - b['full']['A']) * 100:+4.0f}) {f['anyp']:4.0%} {f['three']:4.0%} ${f['B']:>+6,.0f} ({f['B'] - b['full']['B']:+6,.0f}) {f['ahead']:4.0%} | "
            f"{h['A']:4.0%} ({(h['A'] - b['half']['A']) * 100:+4.0f}) {h['anyp']:4.0%} ${h['B']:>+6,.0f} ({h['B'] - b['half']['B']:+6,.0f}) {h['ahead']:4.0%} | {flag}")


HEAD = ("   rule                                     | $/yr    | max DD | worst  | tr/y | t dif | FULL EDGE: Master lost to drawdown (vs base), any payout, 3 payouts, line net median (vs base), ahead | "
        "HALF EDGE: lost (vs base), any payout, line median (vs base), ahead | ")


def outer(d, R, MD_R=None, cond=None, seed=20261208):
    u0, w0, n0 = F.usd(d['plain']); ub, wb, nb_ = F.usd(d['base']); u, w, nt = F.usd(R); mu = u0[n0 > 0].mean(); n = len(u); k = -(-n // F.BLOCK)
    sb = bool(F.runs(nb_ > 0).max() >= 5); sr = bool(F.runs(nt > 0).max() >= 5); rng = np.random.default_rng(seed); dA = np.empty(N_OUTER); dP = np.empty(N_OUTER)
    D3 = F.usd(MD_R) if MD_R is not None else None
    for j in range(N_OUTER):
        ix = (rng.integers(0, n - F.BLOCK, k)[:, None] + np.arange(F.BLOCK)).ravel()[:n]
        XB = F.boot(F.ND, (ub[ix], wb[ix], nb_[ix]), seed=j + 1, n_paths=OUTER_PATHS); XR = F.boot(F.ND, (u[ix], w[ix], nt[ix]), seed=j + 1, n_paths=OUTER_PATHS)
        XD = F.boot(F.ND, tuple(a[ix] for a in D3), seed=j + 1, n_paths=OUTER_PATHS) if D3 is not None else None
        tb, eb, _ = master(XB, None, None, sb); tr_, er, _ = master(XR, XD, cond, sr)
        dA[j] = np.mean(er == 1) - np.mean(eb == 1); dP[j] = np.median(tr_) - np.median(tb)
    return dA, dP


def check():
    t0 = time.time(); D = load()
    for era, d in D.items():
        u0, w0, n0 = F.usd(d['plain']); ua, wa, na = F.usd(d['base']); EV = F.boot(F.ND, (u0, w0, n0))[:2]; MA = F.boot(F.ND, (ua, wa, na)); strict = bool(F.runs(na > 0).max() >= 5)
        mine = line(EV, MA, strict=strict); ref = F.farm(EV, MA, POL, 1, strict, True)[504]; pay, end, third, npay = F.one_master(MA, POL, strict, True); tot, e2, n2 = master(MA, strict=strict)
        ok = bool(np.array_equal(mine['net'], ref['net']) and np.array_equal(mine['oop'], ref['oop']) and np.array_equal(end, e2) and np.array_equal(npay, n2) and np.allclose(pay.sum(1), tot))
        print(f"{era}: lever engine == band_days at fallback 0 and {K_ACT} on {d['sessions']:,} sessions; line and Master simulators == e5p_farm on {len(tot):,} paths -> {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok
    print(f"run {time.time() - t0:.0f} s")


def main():
    t0 = time.time(); D = load(); res = {}; ser = {}
    say(); say("=" * 200); say(f"DDM  DRAWDOWN LEVERS ON THE 1-MICRO MASTER  ddm_levers.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  band leg alone, fallback after {K_ACT} quiet sessions, 2.35 ticks + $0.94, $ at MNQ {F.PREF:,.0f}; "
        f"Bulenox 50K Option 2 as in e5p_farm.py; {F.N_PATHS:,} paths x {F.ND} sessions, the same paths for every rule"); say("=" * 200)
    say("audit: lever engine with no lever == e5p_farm.band_days on every session of both files at fallback 0 and 2; every lever decides on a completed 5-minute bar and fills at the next open")
    for era, d in D.items():
        ser[(era, 'B0')] = d['base']; res[(era, 'B0')] = measure(d, d['base'])
        for tag, name, lev in LEV:
            ser[(era, tag)] = series(d, lev); res[(era, tag)] = measure(d, ser[(era, tag)])
            print(f"   {era} {tag} done {time.time() - t0:.0f} s", flush=True)
        for tag, name, dtag, cond in POLICY: res[(era, tag)] = measure(d, d['base'], ser[(era, dtag)], cond)
    names = {tag: name for tag, name, _ in LEV}; names.update({tag: name for tag, name, _, _ in POLICY}); a, b = '2013-19', '2019-26'
    sel = [tag for tag in names if passes(res[(a, tag)], res[(a, 'B0')])]
    bt = [x for x in sel if x[0] == 'T']; bd = [x for x in sel if x[0] == 'D']
    if bt and bd:
        t1 = max(bt, key=lambda x: res[(a, x)]['half']['B']); d1 = max(bd, key=lambda x: res[(a, x)]['half']['B']); lev = dict(dict(LEV_D[t1]), **LEV_D[d1]); names['C1'] = f"{t1} + {d1}"
        for era, d in D.items(): ser[(era, 'C1')] = series(d, lev); res[(era, 'C1')] = measure(d, ser[(era, 'C1')])
        if passes(res[(a, 'C1')], res[(a, 'B0')]): sel.append('C1')
    else: say("C1 not run: no selected T rule together with a selected D rule")
    for era in (a, b):
        say(); say(f"##### {era}"); say(HEAD); say(row('B0', 'baseline (the leg as it is)', res[(era, 'B0')], res[(era, 'B0')]))
        for tag in names:
            flag = ('SELECTED' if tag in sel else '') if era == a else ('selected' if tag in sel else '')
            say(row(tag, names[tag], res[(era, tag)], res[(era, 'B0')], flag))
    say(); say(f"SELECTED on {a} (Master lost to the drawdown at least 3 points lower AND line median not lower, at full and half edge): {', '.join(sel) if sel else 'none'}")
    conf = []
    for tag in sel:
        ok4 = passes(res[(b, tag)], res[(b, 'B0')]); okdd = all(res[(e, tag)]['dd'] <= res[(e, 'B0')]['dd'] for e in (a, b)); txt = f"   {tag} {names[tag]}: 2019-26 four conditions {'pass' if ok4 else 'FAIL'}, max drawdown not above the baseline in both eras {'pass' if okdd else 'FAIL'}"
        if ok4 and okdd:
            pol = {t_: (dt, c) for t_, _, dt, c in POLICY}.get(tag); R = D[b]['base'] if pol else ser[(b, tag)]; dA, dP = outer(D[b], R, ser[(b, pol[0])] if pol else None, pol[1] if pol else None)
            share = float(np.mean(dA < 0)); txt += f", resampled histories: lost-to-drawdown falls in {share:.0%} of {N_OUTER} (median change {np.median(dA) * 100:+.1f} points, 5th..95th {np.percentile(dA, 5) * 100:+.1f}..{np.percentile(dA, 95) * 100:+.1f}); Master payouts median change ${np.median(dP):+,.0f}"
            if share >= 0.95: conf.append(tag); txt += " -> CONFIRMED"
            else: txt += " -> not confirmed"
        else: txt += " -> not confirmed"
        say(txt)
    say(f"CONFIRMED: {', '.join(conf) if conf else 'none'}"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


LEV_D = {tag: lev for tag, _, lev in LEV}

if __name__ == '__main__':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    check() if len(sys.argv) > 1 and sys.argv[1] == 'check' else main()
