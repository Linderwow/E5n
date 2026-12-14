import os, sys, time
import multiprocessing as mp
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np
from rd3_two_ways import U1, HALVES, BAR, idle, auc, saved, shuffled
OUT = os.path.join(HERE, 'RD4_RESULTS.txt'); LINES = []; SEED = 20261214; WORKERS = 10; LAST = 1000; HALF = 500; GATE_N = 250; GATE = 0.55; MIN_TR = 200; W = {}
MEM = ('last trade $', 'last 5 $', 'last 20 $', 'winners in last 20', 'last 5 same side $', 'sessions since a trade', 'sessions since a winner', 'losses in a row')
TRIALS = (('P1', 'P1 every session, all earlier trades'), ('P2', 'P2 every session, latest 1,000 trades'), ('P3', 'P3 every session, recent trades weigh more'),
          ('P4', 'P4 every session + 8 memory columns'), ('P5', 'P5 self-grading (P1 while its last 250 calls >= 0.55)'))


def say(s=''):
    print(s, flush=True); LINES.append(s)


def init(Xs, tgt, r):
    idle(); W.update(Xs); W['tgt'] = tgt; W['r'] = r


def job(a):
    from sklearn.ensemble import HistGradientBoostingRegressor
    code, xk, mode, lo, hi, cut = a; X = W[xk]; r = W['r']; tgt = W['tgt']; tr = np.flatnonzero(r < cut); te = np.flatnonzero((r >= lo) & (r <= hi))
    if len(tr) < MIN_TR or len(te) == 0: return code, te, None
    assert r[tr].max() < r[te].min()
    w = None
    if mode == 'last': tr = tr[-LAST:]
    if mode == 'weight': w = 0.5 ** ((len(tr) - 1 - np.arange(len(tr))) / HALF)
    use = np.isfinite(X[tr]).sum(0) >= 50
    return code, te, HistGradientBoostingRegressor(**U1).fit(X[tr][:, use], tgt[tr], sample_weight=w).predict(X[te][:, use])


def memory(r, usd, d):
    n = len(r); out = np.full((n, len(MEM)), np.nan); win = usd > 0; c = np.clip(usd, -1500, 1500); first = np.searchsorted(r, r, side='left')
    for i in range(n):
        k = int(first[i])
        if k == 0: continue
        same = np.flatnonzero(d[:k] == d[i])[-5:]; wi = np.flatnonzero(win[:k]); run = 0; j = k - 1
        while j >= 0 and not win[j]: run += 1; j -= 1
        out[i] = (c[k - 1], c[max(0, k - 5):k].mean(), c[max(0, k - 20):k].mean(), win[max(0, k - 20):k].mean(), c[same].mean() if len(same) else np.nan,
                  r[i] - r[k - 1], r[i] - r[wi[-1]] if len(wi) else np.nan, run)
    return out


def gated(p, usd, r):
    first = np.searchsorted(r, r, side='left'); out = np.full(len(p), np.nan); on = np.zeros(len(p), bool); ok = np.isfinite(p)
    for i in np.flatnonzero(ok):
        idx = np.flatnonzero(ok[:first[i]])[-GATE_N:]; out[i] = 0.0
        if len(idx) == GATE_N and auc(usd[idx] > 0, p[idx]) >= GATE: on[i] = True; out[i] = p[i]
    return out, on


def run(jobs, Xs, tgt, r, nt):
    P = {}
    with mp.Pool(WORKERS, initializer=init, initargs=(Xs, tgt, r)) as pool:
        for code, te, p in pool.imap_unordered(job, jobs, chunksize=16):
            if p is not None: P.setdefault(code, np.full(nt, np.nan))[te] = p
    return P


def main():
    idle(); t0 = time.time()
    import e5b_lab as L
    import e5c_fast as C
    import e5u_bandml as UB
    C.load(); M = C.M; T = UB.trades().reset_index(drop=True); assert len(T) == 3153, len(T)
    ALL = UB.COMPACT + [f for f in L.X.F.FEATS if f not in UB.COMPACT]; assert len(ALL) == 101 and len(set(ALL)) == 101, len(ALL)
    Xa = np.ascontiguousarray(T[ALL].values.astype(float)); usd = T.usd.values.astype(float); yr = T.date.dt.year.values; r = T.r.values.astype(int); d = T.d.values.astype(float)
    nt = len(usd); n = M.n; dy = M.dates.year.values; keep = np.asarray(M.keep); tgt = np.clip(usd, -1500, 1500); assert (np.diff(r) >= 0).all() and (np.diff(yr) >= 0).all()
    win = lambda a, b: (yr >= a) & (yr <= b); days = lambda a, b: keep & (dy >= a) & (dy <= b); assert int(win(2018, 2026).sum()) == 1686, int(win(2018, 2026).sum())
    ref, _ = UB.walk(T, ALL, 'hgb'); mem = memory(r, usd, d); memz = memory(r, shuffled(usd, yr, 1), d); Xs = dict(u=Xa, m=np.c_[Xa, mem], z=np.c_[Xa, memz])
    ses = np.unique(r[yr >= 2013]); jobs = []
    for y in range(2013, int(yr.max()) + 1):
        lo = int(r[yr == y].min()); jobs.append(('Y', 'u', 'all', lo, int(r[yr == y].max()), lo))
    for s in ses:
        s = int(s); jobs += [('P1', 'u', 'all', s, s, s), ('P2', 'u', 'last', s, s, s), ('P3', 'u', 'weight', s, s, s), ('P4', 'm', 'all', s, s, s), ('Z4', 'z', 'all', s, s, s)]
    P = run(jobs, Xs, tgt, r, nt); t1 = time.time()
    same = float(np.nanmax(np.abs(P['Y'] - ref))); assert same < 1e-9 and (np.isfinite(P['Y']) == np.isfinite(ref)).all(), same
    k = int((yr <= 2018).sum()); m18 = yr == 2018; cut = [('P1', 'u', 'all', int(s), int(s), int(s)) for s in np.unique(r[m18])] + [('P4', 'm', 'all', int(s), int(s), int(s)) for s in np.unique(r[m18])]
    memk = memory(r[:k], usd[:k], d[:k]); assert np.array_equal(memk, mem[:k], equal_nan=True)
    Pk = run(cut, dict(u=Xa[:k], m=np.c_[Xa[:k], memk]), tgt[:k], r[:k], k); blind = max(float(np.nanmax(np.abs(Pk[c][m18[:k]] - P[c][m18]))) for c in ('P1', 'P4')); assert blind < 1e-9, blind
    P['P5'], on = gated(P['P1'], usd, r); m26 = win(2018, 2026)
    for c in ('Y', 'P1', 'P2', 'P3', 'P4', 'Z4', 'P5'): assert np.isfinite(P[c][m26]).all(), c
    say('RD4  THE READER THAT NEVER STOPS LEARNING  rd4_persistent.py  %s  (RD4_PLAN.txt, written first)' % time.strftime('%Y-%m-%d %H:%M'))
    say('%d band trades %s .. %s, $ a micro after cost; U1\'s %d columns and learner; AUC = the forecast ranks winners above losers (0.50 = no skill, bar %.2f in both halves)'
        % (nt, T.date.min().date(), T.date.max().date(), len(ALL), BAR))
    say('every-session readers: %d sessions with a trade 2013-26, one fit before each (%d fits a reader); trained only on trades of earlier sessions' % (len(ses), len(ses)))
    say('checks: once-a-year cut in this engine == U1 (largest difference %.1e); 2018 forecasts of P1 and P4 with every later trade deleted identical (%.1e); memory columns identical after the cut; '
        '%d trades scored 2018-26, all with a forecast' % (same, blind, int(m26.sum())))
    say()
    say('   reader                                                 | 2018-21: AUC  skips  saved $/yr       t | 2022-26: AUC  skips  saved $/yr       t | verdict')
    res = {}
    for code, name in (('Y', 'reference: U1 refit once a year'),) + TRIALS + (('Z4', 'control: P4 with memory of shuffled results'),):
        p = P[code]; row = []
        for a, b in HALVES:
            mm = win(a, b) & np.isfinite(p); s_, t_, k_ = saved(r, usd, p, mm, days(a, b), n); row.append((auc(usd[mm] > 0, p[mm]), k_, s_, t_))
        res[code] = row; v = '' if code in ('Y', 'Z4') else ('PASS' if min(row[0][0], row[1][0]) >= BAR else 'DEAD')
        say('   %-54s |          %5.3f  %5d  %+10.0f  %+6.2f |          %5.3f  %5d  %+10.0f  %+6.2f | %s' % ((name,) + row[0] + row[1] + (v,)))
    say('   P5: the reader had an opinion on %d of %d trades in 2018-21 and %d of %d in 2022-26 (its own last 250 calls at %.2f or more)'
        % (int((on & win(2018, 2021)).sum()), int(win(2018, 2021).sum()), int((on & win(2022, 2026)).sum()), int(win(2022, 2026).sum()), GATE))
    say()
    rng = np.random.default_rng(SEED); su = np.unique(r[m26]); idx = {int(s): np.flatnonzero(r == s) for s in su}; base = auc(usd[m26] > 0, P['P1'][m26]) - auc(usd[m26] > 0, P['Y'][m26]); bs = []
    for _ in range(2000):
        ii = np.concatenate([idx[int(s)] for s in rng.choice(su, len(su))]); bs.append(auc(usd[ii] > 0, P['P1'][ii]) - auc(usd[ii] > 0, P['Y'][ii]))
    lo, hi = np.percentile(bs, [5, 95])
    say('every session against once a year, 2018-26: AUC %.3f against %.3f, difference %+.3f (90%% interval %+.3f .. %+.3f, %d sessions resampled 2,000 times); forecasts correlate %+.2f'
        % (auc(usd[m26] > 0, P['P1'][m26]), auc(usd[m26] > 0, P['Y'][m26]), base, lo, hi, len(su), float(np.corrcoef(P['P1'][m26], P['Y'][m26])[0, 1])))
    say('by year, AUC  once a year / every session: ' + '; '.join('%d %.3f / %.3f' % (y, auc(usd[yr == y] > 0, P['Y'][yr == y]), auc(usd[yr == y] > 0, P['P1'][yr == y])) for y in range(2018, int(yr.max()) + 1)))
    best = max(min(res[c][0][0], res[c][1][0]) for c, _ in TRIALS)
    say('best AUC held in both halves by an every-session reader: %.3f (once a year %.3f); bar %.2f -> %s'
        % (best, min(res['Y'][0][0], res['Y'][1][0]), BAR, 'PASS' if best >= BAR else 'ALL 5 DEAD'))
    say()
    say('trials: 5; fits %d; run %.0f s (the fits %.0f s)' % (len(jobs) + len(cut), time.time() - t0, t1 - t0))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
