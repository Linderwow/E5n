import os, sys, time
import multiprocessing as mp
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np
from rd3_two_ways import idle
OUT = os.path.join(HERE, 'CL_RESULTS.txt'); LINES = []; SEED = 20261214; WORKERS = 10; ND = 75; NS = 5; CUTS = (0, 9, 27, 45, 63, 75); COST = 0.5 * 2.35 + 0.94
PERIODS = ((2013, 2017), (2018, 2021), (2022, 2026)); TBAR = 2.0; DDLIM = 2500.0; W = {}
HP = dict(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False)
NAMES = ('BAND', 'MOMO', 'ORB', 'VWT', 'EMT', 'DON', 'MACD', 'GAPL', 'GAPS', 'PDB', 'LATE', 'VWL', 'VWS', 'GAPF', 'OPF', 'RSIF', 'BBF', 'VWF', 'RNGF', 'PDF', 'BURC', 'BURF', 'M15C', 'M15F')
KIND = dict(zip(NAMES, ['trend'] * 13 + ['fade'] * 7 + ['minutes'] * 4)); NM = len(NAMES)


def say(s=''):
    print(s, flush=True); LINES.append(s)


def hold(sig, steps, n, leave=None, once=False, first=0):
    pos = np.zeros(n); ttl = np.zeros(n); done = np.zeros(n, bool); out = np.zeros((n, ND))
    for j in range(ND):
        ttl = ttl - 1; pos = np.where(ttl <= 0, 0.0, pos)
        if leave is not None:
            with np.errstate(invalid='ignore'): pos = np.where((pos != 0) & leave(j, pos), 0.0, pos)
        if j >= first:
            s = np.nan_to_num(sig[:, j]); new = (pos == 0) & (s != 0) & ~done; pos = np.where(new, s, pos); ttl = np.where(new, float(steps), ttl)
            if once: done |= new
        out[:, j] = pos
    return out


def state(sig, every, first, n):
    pos = np.zeros(n); out = np.zeros((n, ND))
    for j in range(ND):
        if j >= first and (j - first) % every == 0: pos = np.where(np.isfinite(sig[:, j]), sig[:, j], pos)
        out[:, j] = pos
    return out


def playbook(F, band, n):
    def at(j, v):
        m = np.zeros((n, ND)); m[:, j] = np.nan_to_num(v); return m
    P = {'BAND': band}; sg = np.sign; fin = np.isfinite
    with np.errstate(invalid='ignore'):
        ro = F['ropen']; vd = F['vwapd']; g = F['gap'][:, 0]; bb = F['bbb15']; vz = F['vwz']; rp = F['rngpos']; r5 = F['r5']; rz = F['r15z']
        P['MOMO'] = hold(at(3, sg(ro[:, 3])), 999, n); P['ORB'] = hold(F['orbrk'], 999, n, once=True, first=3); P['VWT'] = state(sg(vd), 6, 3, n)
        P['EMT'] = state(np.where((F['e2015'] > 0) & (F['e5015'] > 0), 1.0, np.where((F['e2015'] < 0) & (F['e5015'] < 0), -1.0, 0.0)), 3, 0, n)
        P['DON'] = hold(np.where(F['don30'] >= 0.95, 1.0, np.where(F['don30'] <= 0.05, -1.0, 0.0)), 999, n, once=True, first=9); P['MACD'] = state(sg(F['macd30']), 6, 9, n)
        P['GAPL'] = hold(at(0, np.where(g > 0, 1.0, 0.0)), 999, n); P['GAPS'] = hold(at(0, np.where(g < 0, -1.0, 0.0)), 999, n)
        pb = np.where(F['pdh'] > 0, 1.0, np.where(F['pdl'] < 0, -1.0, 0.0)); P['PDB'] = hold(pb, 999, n, once=True); P['LATE'] = hold(at(69, sg(ro[:, 69])), 999, n)
        P['VWL'] = state(np.where(fin(vd), (vd > 0) * 1.0, np.nan), 6, 3, n); P['VWS'] = state(np.where(fin(vd), (vd < 0) * -1.0, np.nan), 6, 3, n)
        P['GAPF'] = hold(at(0, -sg(g)), 15, n); P['OPF'] = hold(at(3, -sg(ro[:, 3])), 12, n)
        P['RSIF'] = hold(np.where(F['rsi5'] > 70, -1.0, np.where(F['rsi5'] < 30, 1.0, 0.0)), 6, n)
        P['BBF'] = hold(np.where(bb > 1, -1.0, np.where(bb < 0, 1.0, 0.0)), 12, n, leave=lambda j, p: ((p > 0) & (bb[:, j] >= 0.5)) | ((p < 0) & (bb[:, j] <= 0.5)))
        P['VWF'] = hold(np.where(vz > 2, -1.0, np.where(vz < -2, 1.0, 0.0)), 12, n, leave=lambda j, p: ((p > 0) & (vz[:, j] >= 0)) | ((p < 0) & (vz[:, j] <= 0)))
        P['RNGF'] = hold(np.where(F['adx15'] < 20, np.where(rp > 0.9, -1.0, np.where(rp < 0.1, 1.0, 0.0)), 0.0), 12, n, first=9,
                         leave=lambda j, p: ((p > 0) & (rp[:, j] >= 0.5)) | ((p < 0) & (rp[:, j] <= 0.5)))
        P['PDF'] = hold(-pb, 6, n, once=True); bu = np.where(np.abs(r5) > 2 * F['vol30'] * np.sqrt(5), sg(r5), 0.0); P['BURC'] = hold(bu, 1, n); P['BURF'] = hold(-bu, 1, n)
        m15 = np.where(np.abs(rz) > 2, sg(rz), 0.0); P['M15C'] = hold(m15, 3, n); P['M15F'] = hold(-m15, 3, n)
    return P


def usd(net, dpx, o930, U, cost=COST):
    n = len(net); sides = np.abs(np.diff(np.c_[np.zeros(n), net, np.zeros(n)], axis=1)).sum(1)
    return (net * dpx).sum(1) / o930 * U - sides * cost, sides


def init(Xs, Y, yr):
    idle(); W.update(Xs); W['Y'] = Y; W['yr'] = yr


def job(a):
    from sklearn.ensemble import HistGradientBoostingRegressor
    v, m, y = a; X = W[v]; yr = W['yr']; tr = yr < y; te = yr == y; Xt = X[tr]; fin = np.isfinite(Xt)
    use = (fin.sum(0) >= 50) & (np.where(fin, Xt, -np.inf).max(0) > np.where(fin, Xt, np.inf).min(0))
    return v, m, y, HistGradientBoostingRegressor(**HP).fit(Xt[:, use], np.clip(W['Y'][m][tr], -1500, 1500)).predict(X[te][:, use])


def main():
    idle(); t0 = time.time()
    import pandas as pd
    import e5b_lab as L
    import e5c_fast as C
    import rd_reader as RD
    import rd2_reader as R2
    C.load(); M = C.M; G = L.G; n = G.n; U = L.U; FEATS = list(L.X.F.FEATS); assert len(FEATS) == 83 and G.px.shape == (n, ND) and (G.dec == 15 + 5 * np.arange(ND)).all()
    FE = G.T[FEATS].values.astype(float).reshape(n, ND, len(FEATS)); F = {f: FE[:, :, i] for i, f in enumerate(FEATS)}; yrd = G.dates.year.values; keep = np.asarray(G.keep); ymax = int(yrd.max())
    P = playbook(F, G.band, n); PA = np.stack([P[k] for k in NAMES]); idx = {k: i for i, k in enumerate(NAMES)}; cut = np.array(CUTS[:NS]); rows = np.arange(n)
    mine, _ = usd(G.band, G.dpx, G.o930, U, 0.5 * 2.35 + 0.61); same = float(np.abs(mine[keep] - L.sim(net=G.band).values).max()); assert same < 1e-6, same
    rng = np.random.default_rng(SEED)
    for j0 in (5, 20, 40, 60):
        F2 = {k: v.copy() for k, v in F.items()}
        for k in F2: F2[k][:, j0 + 1:] = rng.normal(0, 50, (n, ND - j0 - 1))
        P2 = playbook(F2, G.band, n); assert all(np.array_equal(P2[k][:, :j0 + 1], P[k][:, :j0 + 1]) for k in NAMES), j0
    del F2, P2
    Y = np.zeros((NM, n, NS)); D = np.zeros((NM, n)); DS = np.zeros((NM, n))
    for m in range(NM):
        D[m], DS[m] = usd(PA[m], G.dpx, G.o930, U)
        for s in range(NS): Y[m, :, s] = usd(PA[m][:, CUTS[s]:CUTS[s + 1]], G.dpx[:, CUTS[s]:CUTS[s + 1]], G.o930, U)[0]
    rr = np.repeat(rows, NS); gg = np.tile(cut, n); yr_rows = yrd[rr]; Xa = np.ascontiguousarray(FE[rr, gg])
    g = RD.grid_cols(); assert len(g) == n * ND, len(g); dc, v_now, v_lag, _ = RD.day_cols(M); pos, c_now, c_lag, _ = R2.positioning(M); dc2 = pd.concat([dc, pos], axis=1)
    NB = RD.new_block(g, dc2, rr, gg, np.ones(len(rr)), 0); assert NB.shape[1] == 40, NB.shape; Xb = np.ascontiguousarray(np.c_[Xa, NB.values.astype(float)])
    Xz = np.ascontiguousarray(FE[np.clip(rr - 5, 0, None), gg]); Xz[rr < 5] = np.nan
    jobs = [(v, m, y) for v in 'abz' for m in range(NM) for y in range(2013, ymax + 1)]; FC = {v: np.full((NM, n * NS), np.nan) for v in 'abz'}
    with mp.Pool(WORKERS, initializer=init, initargs=(dict(a=Xa, b=Xb, z=Xz), Y.reshape(NM, n * NS), yr_rows)) as pool:
        for v, m, y, p in pool.imap_unordered(job, jobs, chunksize=2): FC[v][m][yr_rows == y] = p
    t1 = time.time()

    def pick(fc):
        f = np.where(np.isfinite(fc), fc, -np.inf).reshape(NM, n, NS); return np.where(f.max(0) > 0, f.argmax(0), -1)

    def stitch(ch):
        path = np.zeros((n, ND))
        for s in range(NS):
            c = ch[:, s]; ok = c >= 0; path[ok, CUTS[s]:CUTS[s + 1]] = PA[c[ok], rows[ok], CUTS[s]:CUTS[s + 1]]
        return path
    CH = {'C1': pick(FC['a']), 'C2': pick(FC['b']), 'Z1': pick(FC['z'])}
    with np.errstate(invalid='ignore'):
        adx = F['adx30'][:, cut]; CH['C3'] = np.where(adx >= 25, idx['EMT'], np.where(adx < 20, idx['VWF'], np.where(np.isfinite(adx), idx['BAND'], -1)))
        pdc = F['pdc'][:, cut]; ob = F['orbrk'][:, cut]; CH['C4'] = np.where((pdc > 0) & (ob == 1), idx['VWL'], np.where((pdc < 0) & (ob == -1), idx['VWS'], np.where(ob == 0, idx['RNGF'], -1)))
    c5 = np.full((n, NS), -1); v30 = F['vol30'][:, cut]; gap = F['gap'][:, 0]; gs = (gap > 0).astype(int); vix = dc['vix'].values; c7 = np.full(n, -1); p8 = np.zeros((n, ND)); bs = np.full(n, -1)
    for y in range(2013, ymax + 1):
        tr = yrd < y; te = yrd == y
        for s in range(NS):
            ok = np.isfinite(adx[:, s]) & np.isfinite(v30[:, s]) & np.isfinite(gap)
            cell = np.digitize(adx[:, s], np.percentile(adx[tr & ok, s], [100 / 3, 200 / 3])) * 6 + np.digitize(v30[:, s], np.percentile(v30[tr & ok, s], [100 / 3, 200 / 3])) * 2 + gs
            for c in range(18):
                mtr = tr & ok & (cell == c); mte = te & ok & (cell == c)
                if mtr.sum() < 30 or not mte.any(): continue
                yy = Y[:, mtr, s]; sd = yy.std(1, ddof=1); t = np.where(sd > 0, yy.mean(1) / np.where(sd > 0, sd, 1.0) * np.sqrt(mtr.sum()), 0.0); b = int(t.argmax())
                if t[b] >= 2.0: c5[mte, s] = b
        okv = np.isfinite(vix); cl = np.digitize(vix, np.percentile(vix[tr & okv], [100 / 3, 200 / 3]))
        for c in range(3):
            mtr = tr & okv & (cl == c); mte = te & okv & (cl == c)
            if mtr.sum() < 30 or not mte.any(): continue
            mu = D[:, mtr].mean(1); b = int(mu.argmax())
            if mu[b] > 0: c7[mte] = b
        good = D[:, tr].sum(1) > 0
        if good.any(): p8[te] = PA[good][:, te].mean(0)
        sd = D[:, tr].std(1, ddof=1); sh = np.where(sd > 0, D[:, tr].mean(1) / np.where(sd > 0, sd, 1.0), -np.inf); b = int(sh.argmax())
        if sh[b] > 0: bs[te] = b
    cs = np.cumsum(np.c_[np.zeros((NM, 1)), D], axis=1); t60 = np.full((NM, n), -np.inf); t60[:, 60:] = cs[:, 60:n] - cs[:, :n - 60]
    rep = lambda c: np.repeat(c[:, None], NS, 1); CH['C5'] = c5; CH['C6'] = rep(np.where(t60.max(0) > 0, t60.argmax(0), -1)); CH['C7'] = rep(c7); CH['BEST'] = rep(bs)
    CH['ORACLE'] = np.where(Y.max(0) > 0, Y.argmax(0), -1); PATH = {k: stitch(v) for k, v in CH.items()}; PATH['C8'] = p8; PATH['BAND'] = G.band
    R = {k: usd(v, G.dpx, G.o930, U) for k, v in PATH.items()}; band_d = R['BAND'][0]; win = lambda a, b: keep & (yrd >= a) & (yrd <= b)

    def st(d, sides, a, b):
        x = d[win(a, b)]; sd = x.std(ddof=1); return x.mean() * 252, (x.mean() / sd * np.sqrt(252) if sd > 0 else 0.0), L.mdd(x), sides[win(a, b)].mean() / 2 * 252

    def tt(d, a, b):
        x = (d - band_d)[win(a, b)]; sd = x.std(ddof=1); return float(x.mean() / sd * np.sqrt(len(x))) if sd > 0 else 0.0
    say('CL  THE CLUSTER: 24 DAY-TRADING STRATEGIES AND 8 MECHANISMS THAT SWITCH BETWEEN THEM  cl_cluster.py  %s  (CL_PLAN.txt, written first)' % time.strftime('%Y-%m-%d %H:%M'))
    say('%d sessions %s .. %s (%d from 2013), %d decisions a session 09:45 .. 15:55, flat 16:00; $ a micro at today\'s price, 2.35 ticks + $0.94 a side on every position change; '
        'the day is cut at 09:45, 10:30, 12:00, 13:30, 15:00' % (n, G.dates.min().date(), G.dates.max().date(), int(keep.sum()), ND))
    say('checks: band rules through this simulator at $0.61 == the lab\'s band series (largest difference $%.1e); every strategy\'s positions up to a decision unchanged with all later state columns '
        'replaced by garbage (4 cut points); volatility files %+.2f same day / %+.2f prior close; positioning file %+.2f / %+.2f; %d learner fits' % (same, v_now, v_lag, c_now, c_lag, len(jobs)))
    say()
    say('1  THE PLAYBOOK, EACH STRATEGY ALONE, EVERY DAY  ($ a year a micro after cost)')
    say('   strategy  kind     | 2013-17  2018-21  2022-26 | Sharpe 2013-26 | round trips a year | in a position, % of decisions')
    for m, k in enumerate(NAMES):
        a = [st(D[m], DS[m], *p)[0] for p in PERIODS]; al = st(D[m], DS[m], 2013, ymax)
        say('   %-8s  %-7s  | %+7.0f  %+7.0f  %+7.0f | %14.2f | %18.0f | %10.0f' % ((k, KIND[k]) + tuple(a) + (al[1], al[3], 100 * (PA[m][keep] != 0).mean())))
    pos_yr = [int(sum(st(D[m], DS[m], *p)[0] > 0 for p in PERIODS) == 3) for m in range(NM)]
    say('   strategies with a profit after cost in all three periods: %d of %d (%s)' % (sum(pos_yr), NM, ', '.join(k for k, v in zip(NAMES, pos_yr) if v) or 'none'))
    say()
    say('2  THE SWITCH MECHANISMS  (bar: more $ a year than the band rules with paired t >= %.1f on daily differences and no larger drawdown, in BOTH 2018-21 and 2022-26;' % TBAR)
    say('   his target as I read it: at least twice the band rules\' $ a year with a drawdown of $%.0f or less in both)' % DDLIM)
    say('   mechanism                                          | 2013-17: $/yr Sharpe  max DD | 2018-21: $/yr Sharpe  max DD  t vs band | 2022-26: $/yr Sharpe  max DD  t vs band | trips/yr | bar     | target')
    LAB = (('BAND', 'yardstick: the band rules alone'), ('BEST', 'the best single strategy so far, every day'), ('C1', 'C1 learned picker, 83 state columns'),
           ('C2', 'C2 learned picker, 123 columns'), ('C3', 'C3 trend-or-range rule (30-min ADX)'), ('C4', 'C4 market-structure rule'), ('C5', 'C5 state table (90 cells)'),
           ('C6', 'C6 follow the winner of the last 60 sessions'), ('C7', 'C7 volatility regime (VIX thirds)'), ('C8', 'C8 no switch: all strategies in profit so far'),
           ('Z1', 'control: C1 on the state of 5 sessions earlier'), ('ORACLE', 'ORACLE: best strategy of each part, with hindsight'))
    S = {}; passed = []; reached = []
    for k, name in LAB:
        d, sd = R[k]; s = [st(d, sd, *p) for p in PERIODS]; t = [tt(d, *p) for p in PERIODS[1:]]; b = [st(band_d, R['BAND'][1], *p) for p in PERIODS[1:]]; S[k] = (s, t)
        bar = all(s[i + 1][0] > b[i][0] and t[i] >= TBAR and s[i + 1][2] <= b[i][2] for i in range(2)); tgt = all(s[i + 1][0] >= 2 * b[i][0] and s[i + 1][2] <= DDLIM for i in range(2))
        trial = k[0] == 'C'; passed += [k] if trial and bar else []; reached += [k] if trial and tgt else []
        say('   %-50s | %+12.0f %6.2f %7.0f | %+12.0f %6.2f %7.0f %+10.2f | %+12.0f %6.2f %7.0f %+10.2f | %8.0f | %-7s | %s'
            % (name, s[0][0], s[0][1], s[0][2], s[1][0], s[1][1], s[1][2], t[0], s[2][0], s[2][1], s[2][2], t[1], st(d, sd, 2018, ymax)[3],
               ('PASS' if bar else 'DEAD') if trial else '', ('REACHED' if tgt else 'NOT REACHED') if trial or k == 'ORACLE' else ''))
    say()
    say('3  HOW THE PICKERS CHOSE  (unseen 2018-26; a pick = one part of a day given to one strategy)')
    m26 = win(2018, ymax)
    for k, name in (('C1', 'C1 learned picker'), ('C2', 'C2 with the newer columns'), ('Z1', 'control (state of 5 sessions earlier)'), ('C5', 'C5 state table'), ('ORACLE', 'ORACLE')):
        ch = CH[k][m26]; yy = np.transpose(Y[:, m26, :], (1, 2, 0)); on = ch >= 0; got = np.take_along_axis(yy, np.clip(ch, 0, None)[:, :, None], 2)[:, :, 0][on]
        traded = got != 0; cnt = np.bincount(ch[on], minlength=NM); top = np.argsort(-cnt)[:5]
        say('   %-38s parts given to a strategy %5.1f%%; of those it traded in %5.1f%%; traded picks that made money %5.1f%%, average $%+7.1f a pick; most picked: %s'
            % (name, 100 * on.mean(), 100 * traded.mean() if on.any() else 0.0, 100 * (got[traded] > 0).mean() if traded.any() else 0.0, got[traded].mean() if traded.any() else 0.0,
               ', '.join('%s %.0f%%' % (NAMES[i], 100 * cnt[i] / max(1, on.sum())) for i in top if cnt[i])))
    allp = np.transpose(Y[:, m26, :], (1, 2, 0)); tr_ = allp != 0
    say('   any strategy, any part (no choosing): traded picks that made money %5.1f%%, average $%+7.1f a pick' % (100 * (allp[tr_] > 0).mean(), allp[tr_].mean()))
    say()
    say('4  POST HOC (amendment 1; not trials)')
    for k, name in (('BAND', 'band rules'), ('C1', 'C1 learned picker'), ('C2', 'C2 with the newer columns')):
        say('   $ by year, %-26s ' % name + '  '.join('%d %+6.0f' % (y, R[k][0][keep & (yrd == y)].sum()) for y in range(2013, ymax + 1)))
    yy = np.transpose(Y, (1, 2, 0)); wm = yy > 0; lm = yy < 0; hw = wm.any(2); hl = lm.any(2); bb_ = st(band_d, R['BAND'][1], 2018, ymax); rs = np.random.default_rng(SEED + 7)
    say('   HOW OFTEN A SWITCH MUST BE RIGHT, 2018-26 (100 simulated switches a row; right = it names a strategy that made money in that part of the day; band rules alone: $%+.0f a year, Sharpe %.2f, '
        'max DD $%.0f)' % (bb_[0], bb_[1], bb_[2]))
    say('   right, %% of parts | traded picks that made money | $ a year  Sharpe  max DD (medians) | switches with more $ than the band rules | switches at his target (2 x band $, DD <= $%.0f)' % DDLIM)
    for q in (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.65, 0.70):
        o = []
        for _ in range(100):
            right = rs.random((n, NS)) < q; cw = np.where(wm, rs.random((n, NS, NM)), -1.0).argmax(2); cl_ = np.where(lm, rs.random((n, NS, NM)), -1.0).argmax(2)
            ch = np.where(right, np.where(hw, cw, -1), np.where(hl, cl_, -1)); d, sd = usd(stitch(ch), G.dpx, G.o930, U); s = st(d, sd, 2018, ymax)
            got = np.take_along_axis(yy[m26], np.clip(ch[m26], 0, None)[:, :, None], 2)[:, :, 0][ch[m26] >= 0]; o.append(s[:3] + (float((got > 0).mean()),))
        o = np.array(o)
        say('   %17.0f | %28.1f | %+9.0f  %6.2f  %6.0f           | %38.0f%% | %20.0f%%'
            % (100 * q, 100 * np.median(o[:, 3]), np.median(o[:, 0]), np.median(o[:, 1]), np.median(o[:, 2]), 100 * (o[:, 0] > bb_[0]).mean(), 100 * ((o[:, 0] >= 2 * bb_[0]) & (o[:, 2] <= DDLIM)).mean()))
    say()
    say('trials: 8; cleared the bar: %s; reached his target: %s; run %.0f s (the fits %.0f s)' % (', '.join(passed) or 'NONE', ', '.join(reached) or 'NONE', time.time() - t0, t1 - t0))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
