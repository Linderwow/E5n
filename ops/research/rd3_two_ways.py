import os, sys, time, ctypes
import multiprocessing as mp
sys.dont_write_bytecode = True
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np
OUT = os.path.join(HERE, 'RD3_RESULTS.txt'); LINES = []; SEED = 20261214; NFIT = 1000; MAXB = 10; WORKERS = 10; BAR = 0.60
HALVES = ((2018, 2021), (2022, 2026)); SEARCH = (2018, 2023); LOCK = (2024, 2026); WINS = (SEARCH, LOCK) + HALVES
U1 = dict(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False)
BIG = dict(max_depth=6, max_iter=600, learning_rate=0.1, min_samples_leaf=5, l2_regularization=0.0, random_state=0, early_stopping=False)
GROUPS = ('all trades', 'longs', 'shorts', 'entries 10:00-11:30', 'entries 13:30-15:30'); W = {}


def say(s=''):
    print(s, flush=True); LINES.append(s)


def idle():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)


def init(Xa, usd, yr):
    idle(); W['X'] = Xa; W['usd'] = usd; W['yr'] = yr


def walk(Xa, usd, yr, hp, y0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pred = np.full(len(usd), np.nan); tgt = np.clip(usd, -1500, 1500)
    for y in range(y0, int(yr.max()) + 1):
        tr = yr < y; te = yr == y
        if te.sum() == 0 or tr.sum() < 200: continue
        use = np.isfinite(Xa[tr]).sum(0) >= 50
        if not use.any(): continue
        pred[te] = HistGradientBoostingRegressor(**hp).fit(Xa[tr][:, use], tgt[tr]).predict(Xa[te][:, use])
    return pred


def fitted(Xa, usd, hp):
    from sklearn.ensemble import HistGradientBoostingRegressor
    use = np.isfinite(Xa).sum(0) >= 50
    return HistGradientBoostingRegressor(**hp).fit(Xa[:, use], np.clip(usd, -1500, 1500)).predict(Xa[:, use])


def shuffled(usd, yr, k):
    rng = np.random.default_rng(SEED + 100000 + k); out = usd.copy()
    for y in np.unique(yr):
        m = np.flatnonzero(yr == y); out[m] = usd[rng.permutation(m)]
    return out


def job(a):
    k, cols, hp, scramble = a; usd = shuffled(W['usd'], W['yr'], k) if scramble else W['usd']
    return k, scramble, walk(W['X'][:, cols], usd, W['yr'], hp, SEARCH[0])


def draw(rng, ncol):
    cols = np.sort(rng.choice(ncol, int(rng.integers(4, 21)), replace=False))
    hp = dict(max_depth=int(rng.choice([2, 3, 4])), max_iter=int(rng.choice([50, 100, 150, 300])), learning_rate=float(rng.choice([0.03, 0.1])),
              min_samples_leaf=int(rng.choice([20, 40, 80])), l2_regularization=1.0, random_state=0, early_stopping=False)
    return cols, hp


def auc(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def saved(r, usd, p, m, days, n):
    sk = m & np.isfinite(p) & (np.nan_to_num(p) < 0); dlt = np.bincount(r[sk], weights=-usd[sk], minlength=n)[days]; sd = dlt.std(ddof=1)
    return float(dlt.mean() * 252), (float(dlt.mean() / sd * np.sqrt(len(dlt))) if sd > 0 else 0.0), int(sk.sum())


def build():
    import pandas as pd
    import e5b_lab as L
    import e5c_fast as C
    import e5u_bandml as UB
    import rd_reader as RD
    import rd2_reader as R2
    C.load(); M = C.M; T = UB.trades().reset_index(drop=True); assert len(T) == 3153, len(T)
    r = T.r.values.astype(int); gi = (T.j0.values.astype(int) - 10) // 5; d = T.d.values
    g = RD.grid_cols(); assert len(g) == M.n * L.ND; dc, v_now, v_lag, _ = RD.day_cols(M); pos, c_now, c_lag, _ = R2.positioning(M); dc = pd.concat([dc, pos], axis=1)
    NB = RD.new_block(g, dc, r, gi, d, 0); ALL = UB.COMPACT + [f for f in L.X.F.FEATS if f not in UB.COMPACT]; names = ALL + list(NB.columns)
    assert len(ALL) == 101 and len(set(ALL)) == 101 and NB.shape[1] == 40, (len(ALL), NB.shape)
    Xa = np.ascontiguousarray(np.c_[T[ALL].values.astype(float), NB.values.astype(float)]); ref, _ = UB.walk(T, ALL, 'hgb')
    return M, T, Xa, names, ref, (v_now, v_lag, c_now, c_lag), len(ALL)


def batch(pool, spec, k0, usd, yr, G5, wins):
    nf = len(spec); nt = len(usd); P = {False: np.full((nf, nt), np.nan), True: np.full((nf, nt), np.nan)}
    jobs = [(k0 + i, c, h, s) for s in (False, True) for i, (c, h) in enumerate(spec)]
    for k, s, p in pool.imap_unordered(job, jobs, chunksize=8): P[s][k - k0] = p
    S = np.full((2, nf, 5, len(wins)), np.nan); cors = []
    for si, s in enumerate((False, True)):
        for i in range(nf):
            u = shuffled(usd, yr, k0 + i) if s else usd; p = P[s][i]
            if s:
                cors.append(float(np.corrcoef(u, usd)[0, 1]))
                if i < 2: assert all(np.array_equal(np.sort(u[yr == y]), np.sort(usd[yr == y])) for y in np.unique(yr))
            for g_, gm in enumerate(G5):
                for wi, wm in enumerate(wins):
                    mm = gm & wm & np.isfinite(p); S[si, i, g_, wi] = auc(u[mm] > 0, p[mm])
    assert abs(np.mean(cors)) < 0.02, np.mean(cors)
    return S, P[False], float(np.max(np.abs(cors)))


def main():
    idle(); t0 = time.time(); M, T, Xa, names, ref, al, nu = build()
    from sklearn.metrics import roc_auc_score
    usd = T.usd.values.astype(float); yr = T.date.dt.year.values; r = T.r.values.astype(int); n = M.n; dy = M.dates.year.values; keep = np.asarray(M.keep)
    win = lambda a, b: (yr >= a) & (yr <= b); days = lambda a, b: keep & (dy >= a) & (dy <= b); nt = len(usd); lab = lambda w: '%d-%02d' % (w[0], w[1] % 100)
    say('RD3  THE TWO WAYS TO A 0.60 THAT IS NOT REAL, RUN AS NAMED  rd3_two_ways.py  %s  (RD3_PLAN.txt + amendment 1)' % time.strftime('%Y-%m-%d %H:%M'))
    say('a demonstration: nothing here can be adopted. %d band trades %s .. %s, $ a micro after cost; AUC = the forecast ranks winners above losers (0.50 = no skill, bar 0.60)'
        % (nt, T.date.min().date(), T.date.max().date()))
    p_u1 = walk(Xa[:, :nu], usd, yr, U1, 2013); same = float(np.nanmax(np.abs(p_u1 - ref))); assert same < 1e-9 and (np.isfinite(p_u1) == np.isfinite(ref)).all(), same
    m = win(2018, 2026); a_me = auc(usd[m] > 0, p_u1[m]); a_sk = float(roc_auc_score(usd[m] > 0, p_u1[m])); assert abs(a_me - a_sk) < 1e-12, (a_me, a_sk)
    say('checks: walk-forward here == U1\'s (largest difference %.1e); rank AUC == sklearn\'s (%.6f); volatility files %+.2f same day / %+.2f prior close; positioning file %+.2f / %+.2f'
        % (same, a_me, al[0], al[1], al[2], al[3]))
    say()
    say('A  SCORED ON DAYS ALREADY SEEN  (SEEN = fitted once on all %d trades 2010-26, then scored on those same trades; UNSEEN = the same learner trained only on earlier years; %d columns)' % (nt, nu))
    say('   learner                              | SEEN all trades AUC | SEEN 2018-21: AUC  skips  saved $/yr       t | SEEN 2022-26: AUC  skips  saved $/yr       t | '
        'UNSEEN 2018-21: AUC  skips  saved $/yr       t | UNSEEN 2022-26: AUC  skips  saved $/yr       t')
    cell = lambda x: '%5.3f  %5d  %+10.0f  %+6.2f' % x; A = {}
    for code, name, hp in (('A1', 'A1 U1 as it is (depth 3, 150 trees)', U1), ('A2', 'A2 U1 turned up (depth 6, 600 trees)', BIG)):
        fit = fitted(Xa[:, :nu], usd, hp); wf = p_u1 if code == 'A1' else walk(Xa[:, :nu], usd, yr, hp, 2013); row = []
        for p in (fit, wf):
            for a, b in HALVES:
                mm = win(a, b) & np.isfinite(p); s, t, k = saved(r, usd, p, mm, days(a, b), n); row.append((auc(usd[mm] > 0, p[mm]), k, s, t))
        A[code] = (auc(usd > 0, fit), row)
        say('   %-36s |               %5.3f |               %s |               %s |                 %s |                 %s' % (name, A[code][0], cell(row[0]), cell(row[1]), cell(row[2]), cell(row[3])))
    a2 = A['A2'][1]; say('   A2 unseen against the bar (AUC >= %.2f in both halves): %s' % (BAR, 'PASS' if min(a2[2][0], a2[3][0]) >= BAR else 'DEAD'))
    say()
    d = T.d.values; dec = T.dec.values; G5 = (np.ones(nt, bool), d > 0, d < 0, dec <= 120, dec >= 240); wins = [win(*w) for w in WINS]
    cnt = [[int((gm & wm).sum()) for wm in wins] for gm in G5]; assert all(c[0] >= 200 and c[1] >= 80 and c[2] >= 200 and c[3] >= 200 for c in cnt), cnt
    rng = np.random.default_rng(SEED); spec = []; SS = []; PR = {}; worst = 0.0; trail = []
    with mp.Pool(WORKERS, initializer=init, initargs=(Xa, usd, yr)) as pool:
        for b in range(MAXB):
            sp = [draw(rng, Xa.shape[1]) for _ in range(NFIT)]; S, P, mc = batch(pool, sp, b * NFIT, usd, yr, G5, wins); spec += sp; SS.append(S); worst = max(worst, mc); assert np.isfinite(S).all()
            hit = (S[0, :, :, 0] >= BAR) | ((S[0, :, :, 2] >= BAR) & (b == 0))
            for i in np.flatnonzero(hit.any(1)): PR[b * NFIT + int(i)] = P[i]
            trail.append((b + 1, float(S[0, :, :, 0].max()), int((S[0, :, :, 0] >= BAR).sum()), float(S[1, :, :, 0].max()), int((S[1, :, :, 0] >= BAR).sum())))
            print('   batch %d: best real %.3f, crossed %d; scrambled best %.3f, crossed %d; %.0f s' % (trail[-1] + (time.time() - t0,)), flush=True)
            if (S[0, :, :, 0] >= BAR).any(): break
    S = np.concatenate(SS, axis=1); R = S[0]; Z = S[1]; R1 = R[:NFIT]; Z1 = Z[:NFIT]; nb = len(SS)

    def table(Ra, Za, wa, wb):
        say('   trade group          trades %s / %s | REAL %s AUC: median   best  crossed | %s AUC: median  share >= 0.60 | correlation of the two | SCRAMBLED %s AUC: median   best  crossed'
            % (lab(WINS[wa]), lab(WINS[wb]), lab(WINS[wa]), lab(WINS[wb]), lab(WINS[wa])))
        for g_, name in enumerate(GROUPS):
            say('   %-20s %14d / %7d |                   %5.3f  %5.3f  %7d |              %5.3f  %12.1f%% |                  %+5.2f |                        %5.3f  %5.3f  %7d'
                % (name, cnt[g_][wa], cnt[g_][wb], np.median(Ra[:, g_, wa]), Ra[:, g_, wa].max(), (Ra[:, g_, wa] >= BAR).sum(), np.median(Ra[:, g_, wb]), 100 * (Ra[:, g_, wb] >= BAR).mean(),
                   np.corrcoef(Ra[:, g_, wa], Ra[:, g_, wb])[0, 1], np.median(Za[:, g_, wa]), Za[:, g_, wa].max(), (Za[:, g_, wa] >= BAR).sum()))

    def detail(tag, k, g_, wa, wb):
        cols, hp = spec[k]; p = PR[k]; o = [saved(r, usd, p, G5[g_] & wins[w] & np.isfinite(p), days(*WINS[w]), n) for w in (wa, wb)]
        say('   %s: try %d (fit %d, %s; depth %d, %d trees, rate %.2f, leaf %d; %d columns: %s)' % (tag, k * 5 + g_ + 1, k + 1, GROUPS[g_], hp['max_depth'], hp['max_iter'], hp['learning_rate'],
                                                                                                    hp['min_samples_leaf'], len(cols), ', '.join(names[c] for c in cols)))
        say('      %s: AUC %.3f, skips %d, saved $%+.0f a year (t %+.2f)  ->  %s: AUC %.3f, skips %d, saved $%+.0f a year (t %+.2f)'
            % (lab(WINS[wa]), R[k, g_, wa], o[0][2], o[0][0], o[0][1], lab(WINS[wb]), R[k, g_, wb], o[1][2], o[1][0], o[1][1]))

    def crossers(Ra, wa, wb):
        kk, gg = np.nonzero(Ra[:, :, wa] >= BAR); nc = len(kk)
        if nc == 0:
            say('   NO VARIANT CROSSED %.2f on %s in %d tries; best %.3f' % (BAR, lab(WINS[wa]), Ra.shape[0] * 5, Ra[:, :, wa].max())); return
        cs = Ra[kk, gg, wa]; cl = Ra[kk, gg, wb]; base = float(np.mean([Ra[:, g_, wb].mean() for g_ in gg])); share = float(np.mean([(Ra[:, g_, wb] >= BAR).mean() for g_ in gg])); us = []; ul = []
        for k, g_ in zip(kk, gg):
            p = PR[int(k)]; us.append(saved(r, usd, p, G5[g_] & wins[wa] & np.isfinite(p), days(*WINS[wa]), n)[0]); ul.append(saved(r, usd, p, G5[g_] & wins[wb] & np.isfinite(p), days(*WINS[wb]), n)[0])
        say('   THE %d CROSSER(S) of %d tries: %s AUC average %.3f (%.3f .. %.3f)  ->  %s AUC average %.3f (%.3f .. %.3f); any variant of the same trade groups on %s: %.3f'
            % (nc, Ra.shape[0] * 5, lab(WINS[wa]), cs.mean(), cs.min(), cs.max(), lab(WINS[wb]), cl.mean(), cl.min(), cl.max(), lab(WINS[wb]), base))
        say('   still at %.2f or more on %s: %d of %d; share of ALL variants of the same trade groups at %.2f or more there: %.1f%%; below 0.50 there: %d of %d; by trade group: %s'
            % (BAR, lab(WINS[wb]), int((cl >= BAR).sum()), nc, BAR, 100 * share, int((cl < 0.5).sum()), nc, ', '.join('%s %d' % (GROUPS[g_], int((gg == g_).sum())) for g_ in range(5) if (gg == g_).any())))
        say('   skip rule on the crossers, $ saved a year a micro: %s average %+.0f  ->  %s average %+.0f (better than no filter there in %d of %d)'
            % (lab(WINS[wa]), np.mean(us), lab(WINS[wb]), np.mean(ul), int((np.array(ul) > 0).sum()), nc))
        detail('FIRST TO CROSS', int(kk[0]), int(gg[0]), wa, wb); b_ = int(np.argmax(cs))
        if nc > 1: detail('BEST OF ALL', int(kk[b_]), int(gg[b_]), wa, wb)
        if nc > 2: say('   the best on %s (-> %s): ' % (lab(WINS[wa]), lab(WINS[wb])) + '; '.join('%s %.3f -> %.3f' % (GROUPS[gg[i]], cs[i], cl[i]) for i in np.argsort(-cs)[:10]))
        real = nc >= 5 and cl.mean() >= 0.58 and cl.mean() - base >= 0.03
        say('   BAR (5 or more crossers, their %s average >= 0.58 and >= 0.03 above any variant of the same groups): %.3f against %.3f -> %s'
            % (lab(WINS[wb]), cl.mean(), base, 'CHOOSING IS REAL - the frozen top variant goes to the forward ledger only' if real else 'THE CROSSINGS WERE LUCK - no variant kept'))
    ref_u1 = [auc(usd[wm & np.isfinite(p_u1)] > 0, p_u1[wm & np.isfinite(p_u1)]) for wm in wins]
    say('B  KEEP TRYING UNTIL ONE CROSSES, AS REGISTERED  (%d random fits x 5 trade groups = %d variants; each fit 4-20 of the %d columns, random tree settings, trained only on earlier years;'
        % (NFIT, NFIT * 5, Xa.shape[1]))
    say('   SEARCH = AUC on unseen %s, "crossed" = %.2f or more; LOCKBOX = %s, never used to choose; SCRAMBLED = the same fits on results shuffled within each year - nothing to find)'
        % (lab(SEARCH), BAR, lab(LOCK)))
    table(R1, Z1, 0, 1); crossers(R1, 0, 1)
    say('   reference, U1 as it is (all %d columns): %s %.3f, %s %.3f, %s %.3f, %s %.3f' % (nu, lab(WINS[0]), ref_u1[0], lab(WINS[1]), ref_u1[1], lab(WINS[2]), ref_u1[2], lab(WINS[3]), ref_u1[3]))
    say()
    say('B2 THE SAME SEARCH CONTINUED UNTIL ONE CROSSES  (amendment 1, POST HOC; further batches of %d fits from the same random stream, stop at the first batch with a crosser, cap %d batches)' % (NFIT, MAXB))
    for b_, br, cr, bz, cz in trail: say('   batch %2d (tries %6d .. %6d): best REAL %s AUC %.3f, crossed %d | SCRAMBLED best %.3f, crossed %d' % (b_, (b_ - 1) * NFIT * 5 + 1, b_ * NFIT * 5, lab(SEARCH), br, cr, bz, cz))
    say('   %d tries in all; scrambled twin crossed %d times over the same tries; largest correlation of a scrambled result with the real one %.3f' % (nb * NFIT * 5, int((Z[:, :, 0] >= BAR).sum()), worst))
    crossers(R, 0, 1)
    say()
    say('B3 THE FIRST %d VARIANTS CHOSEN THE WAY RD CHOSE  (amendment 1, POST HOC; search %s, check %s; no new fits)' % (NFIT * 5, lab(WINS[2]), lab(WINS[3])))
    table(R1, Z1, 2, 3); crossers(R1, 2, 3)
    say()
    say('trials: 1 (A2 unseen) + %d (B) + %d (B3) + %d (B2 beyond the first batch); run %.0f s' % (NFIT * 5, NFIT * 5, (nb - 1) * NFIT * 5, time.time() - t0))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES) + '\n')


def year_part():
    idle(); t0 = time.time(); M, T, Xa, names, ref, al, nu = build()
    usd = T.usd.values.astype(float); yr = T.date.dt.year.values; r = T.r.values.astype(int); n = M.n; dy = M.dates.year.values; keep = np.asarray(M.keep); nt = len(usd)
    d = T.d.values; dec = T.dec.values; G5 = (np.ones(nt, bool), d > 0, d < 0, dec <= 120, dec >= 240); YS = list(range(SEARCH[0], int(yr.max()) + 1))
    wins = [yr == y for y in YS] + [(yr >= SEARCH[0]) & (yr <= SEARCH[1])]; cnt = np.array([[int((gm & wm).sum()) for wm in wins] for gm in G5]); dd = lambda y: keep & (dy == y)
    rng = np.random.default_rng(SEED); spec = [draw(rng, Xa.shape[1]) for _ in range(NFIT)]
    with mp.Pool(WORKERS, initializer=init, initargs=(Xa, usd, yr)) as pool: S, P, mc = batch(pool, spec, 0, usd, yr, G5, wins)
    R = S[0]; Z = S[1]; best = float(R[:, :, -1].max()); assert abs(best - 0.597) < 0.0006 and not (R[:, :, -1] >= BAR).any(), best
    say('B4 THE FIRST %d VARIANTS JUDGED ON ONE CALENDAR YEAR AT A TIME  (amendment 2, POST HOC; no new fits - the first batch reproduced, best %s AUC %.3f;' % (NFIT * 5, '%d-%02d' % (SEARCH[0], SEARCH[1] % 100), best))
    say('   "crossed" = AUC %.2f or more on one year\'s trades of a trade group; check = the same variant on the FOLLOWING year; trade groups with 60+ trades in both years)' % BAR)
    say('   search year  groups  trades a group | REAL crossed  of variants | their AUC that year -> next year | any variant next year | still >= 0.60 next year | all variants >= 0.60 next year | '
        'skip rule saved $/yr: that year -> next year | SCRAMBLED crossed')
    tot = dict(nc=0, nv=0, zc=0, cs=[], cl=[], base=[], share=[], us=[], ul=[]); top = None
    for yi, y in enumerate(YS[:-1]):
        gs = [g_ for g_ in range(5) if cnt[g_, yi] >= 60 and cnt[g_, yi + 1] >= 60]; row = dict(nc=0, zc=0, cs=[], cl=[], base=[], share=[], us=[], ul=[])
        for g_ in gs:
            assert np.isfinite(R[:, g_, yi]).all() and np.isfinite(R[:, g_, yi + 1]).all() and np.isfinite(Z[:, g_, yi]).all()
            kk = np.flatnonzero(R[:, g_, yi] >= BAR); row['zc'] += int((Z[:, g_, yi] >= BAR).sum()); row['nc'] += len(kk)
            for k in kk:
                p = P[k]; row['cs'].append(R[k, g_, yi]); row['cl'].append(R[k, g_, yi + 1]); row['base'].append(R[:, g_, yi + 1].mean()); row['share'].append((R[:, g_, yi + 1] >= BAR).mean())
                row['us'].append(saved(r, usd, p, G5[g_] & wins[yi] & np.isfinite(p), dd(y), n)[0]); row['ul'].append(saved(r, usd, p, G5[g_] & wins[yi + 1] & np.isfinite(p), dd(y + 1), n)[0])
                if top is None or R[k, g_, yi] > top[0]: top = (float(R[k, g_, yi]), float(R[k, g_, yi + 1]), y, g_, int(k))
        nv = len(gs) * NFIT; tot['nv'] += nv
        for key in ('nc', 'zc'): tot[key] += row[key]
        for key in ('cs', 'cl', 'base', 'share', 'us', 'ul'): tot[key] += row[key]
        line = lambda q, v: '   %-11s  %6s  %14s | %12d  %11d | %19.3f -> %9.3f | %21.3f | %22.1f%% | %29.1f%% | %+31.0f -> %+9.0f | %17d' % (
            q, v[0], v[1], v[2]['nc'], v[3], np.mean(v[2]['cs']), np.mean(v[2]['cl']), np.mean(v[2]['base']), 100 * np.mean(np.array(v[2]['cl']) >= BAR), 100 * np.mean(v[2]['share']),
            np.mean(v[2]['us']), np.mean(v[2]['ul']), v[2]['zc'])
        if row['nc']: say(line(str(y), (len(gs), '%d..%d' % (min(cnt[g_, yi] for g_ in gs), max(cnt[g_, yi] for g_ in gs)), row, nv)))
        else: say('   %-11s  %6d  no variant crossed; scrambled %d' % (y, len(gs), row['zc']))
    say(line('all years', ('', '', tot, tot['nv'])))
    cl = np.array(tot['cl']); base = float(np.mean(tot['base'])); real = cl.mean() >= 0.58 and cl.mean() - base >= 0.03
    say('   %d of %d variant-years crossed (%.1f%%); scrambled twin %d (%.1f%%); below 0.50 the following year: %d of %d (%.0f%%); following year better than no filter in %d of %d'
        % (tot['nc'], tot['nv'], 100 * tot['nc'] / tot['nv'], tot['zc'], 100 * tot['zc'] / tot['nv'], int((cl < 0.5).sum()), len(cl), 100 * (cl < 0.5).mean(), int((np.array(tot['ul']) > 0).sum()), len(cl)))
    cols, hp = spec[top[4]]
    say('   BEST SINGLE YEAR OF ALL: %s in %d, AUC %.3f (fit %d; depth %d, %d trees; %d columns: %s)  ->  %d: AUC %.3f'
        % (GROUPS[top[3]], top[2], top[0], top[4] + 1, hp['max_depth'], hp['max_iter'], len(cols), ', '.join(names[c] for c in cols), top[2] + 1, top[1]))
    say('   BAR (crossers\' following-year average >= 0.58 and >= 0.03 above any variant of the same groups): %.3f against %.3f -> %s'
        % (cl.mean(), base, 'CHOOSING IS REAL - the frozen top variant goes to the forward ledger only' if real else 'THE CROSSINGS WERE LUCK - no variant kept'))
    say('B4: %d looks (the %d variants x %d search years); run %.0f s' % (NFIT * 5 * (len(YS) - 1), NFIT * 5, len(YS) - 1, time.time() - t0))
    with open(OUT, 'a', encoding='utf-8', newline='\n') as f: f.write('\n' + '\n'.join(LINES) + '\n')


if __name__ == '__main__':
    year_part() if sys.argv[1:] == ['year'] else main()
