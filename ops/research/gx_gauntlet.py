r"""GX gauntlet for the confirmed grid rules (DB_PLAN amendments 10 / 10d) -> GX_RESULTS.txt
    python gx_gauntlet.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import gx_grid as G, gx_select as S

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; STRESS = 4.5 * 0.5 + 0.94; TF = ('5m', '15m', '30m', '60m')


def say(s=''):
    print(s, flush=True); LINES.append(s)


def tstat(u): return float(u.mean() / u.std() * math.sqrt(len(u))) if u.std() > 0 else 0.0


def alpha_t(y, x):
    X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    cov = (e @ e) / (len(y) - 2) * np.linalg.inv(X.T @ X); return float(b[0] / math.sqrt(cov[0, 0])), float(b[1]), float(b[0])


def mdd(u):
    c = np.cumsum(u); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())


def vectors(L, q):
    i_d, i_f, i_h, im, iw, r = q; _, a, b = G.WINDOWS[iw]; vi = L['vi']; Dw = np.asarray(L['D'][i_d][vi, a:b])
    X, T = G.daily6(G.target(Dw, G.agree(L, i_f, i_h, Dw, a, b, vi), im), L['R'][iw]); ctrl = L['R'][iw].sum(1) - 2 * G.SIDE
    gapup = np.asarray(L['Hf'][list(L['hn']).index('gap')][vi, G.RTH0 + 1]) > 0
    return X[r].astype(float), T[r].astype(float), ctrl.astype(float), gapup


def neighbours(L, q):
    i_d, i_f, i_h, im, iw, r = q; out = [(i_d, i_f, i_h, 1 - im, iw, r)]; nm = str(L['dn'][i_d]); names = list(L['dn'])
    if nm.split(' ')[0] in TF:
        k = TF.index(nm.split(' ')[0]); base = nm.split(' ', 1)[1]
        for kk in (k - 1, k + 1):
            if 0 <= kk < len(TF): out.append((names.index(f'{TF[kk]} {base}'), i_f, i_h, im, iw, r))
    if i_h != 0: out.append((i_d, i_f, 0, im, iw, r))
    if i_f != 0: out.append((i_d, 0, i_h, im, iw, r))
    fn = str(L['fn'][i_f]); fns = list(L['fn'])
    for a_, b_ in (('5m ', '15m '), ('15m ', '5m '), ('adx25', 'adx20'), ('adx20', 'adx25')):
        alt = fn.replace(a_, b_, 1) if a_ in fn else None
        if alt and alt != fn and alt in fns: out.append((i_d, fns.index(alt), i_h, im, iw, r))
    return list(dict.fromkeys(out))


def main():
    t0 = time.time(); conf = np.load(os.path.join(G.GX, 'confirmed.npy')); qs = list(dict.fromkeys(tuple(int(x) for x in row[1:]) for row in conf))
    res = {nm: np.load(os.path.join(G.GX, f'{nm}_res.npy')) for nm in ('nq', 'mnqx')}; V = {}; names = {}; dates = {}
    for nm in ('nq', 'mnqx', 'es', 'mes'):
        G.init(nm); L = G.LIB; dates[nm] = pd.DatetimeIndex(L['dates'])[L['vi']]
        for q in qs:
            V[(nm, q)] = vectors(L, q) + (L['band'][L['vi']].astype(float),); names[q] = S.name(L, q)
            if nm == 'nq': V[('nb', q)] = neighbours(L, q)
        if nm == 'nq':
            rng = np.random.default_rng(7); worst = max(float(np.abs(G.fast(L, *q) - G.slow(L, *q)).max()) for q in qs)
            say(); say("=" * 170); say(f"GX GAUNTLET  gx_gauntlet.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  {len(qs)} distinct confirmed rules; bar-by-bar simulator vs grid engine on these rules: largest daily difference ${worst:.4f}"); say("=" * 170)
    passed = []
    for q in qs:
        say(); say(f"RULE  {names[q]}")
        u = {nm: V[(nm, q)][0] for nm in ('nq', 'mnqx', 'es', 'mes')}; T = {nm: V[(nm, q)][1] for nm in ('nq', 'mnqx')}; fails = []
        for nm in ('nq', 'mnqx'):
            x = u[nm]; yr = dates[nm].year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= 60]; lose = np.mean([x[yr == y].sum() <= 0 for y in ys]); d5 = x.copy(); d5[np.argsort(x)[-5:]] = 0.0
            say(f"   {S.ERA[nm]}: ${x.mean() * 252:+,.0f}/yr, t {tstat(x):+.2f}, {T[nm].sum() / (len(x) / 252):.0f} trades/yr, ${x.sum() / max(1, T[nm].sum()):+.2f} a trade, traded days {int((T[nm] > 0).sum()):,} of {len(x):,}, "
                f"t without the 5 best days {tstat(d5):+.2f}, losing years {lose:.0%}, max DD ${mdd(x):,.0f}; by year " + ' '.join(f"{y % 100:02d}:{x[yr == y].sum():+,.0f}" for y in ys))
            if tstat(d5) < 2: fails.append(f"drop-5 {S.ERA[nm]}")
            if lose > 1 / 3 + 1e-9: fails.append(f"losing years {S.ERA[nm]}")
        say(f"   S&P cross-check: ES 2010-19 ${u['es'].mean() * 252:+,.0f}/yr (t {tstat(u['es']):+.2f}), MES 2019-26 ${u['mes'].mean() * 252:+,.0f}/yr (t {tstat(u['mes']):+.2f})")
        if not (u['es'].mean() > 0 and u['mes'].mean() > 0): fails.append('S&P sign')
        pool = np.r_[u['nq'], u['mnqx']]; tp = np.r_[T['nq'], T['mnqx']]; st = pool - 2 * (STRESS - G.SIDE) * tp
        say(f"   pooled 2010-26: ${pool.mean() * 252:+,.0f}/yr, t {tstat(pool):+.2f}, max DD ${mdd(pool):,.0f} (his limit $2,500), worst day ${pool.min():,.0f}; at 4.5 ticks a side ${st.mean() * 252:+,.0f}/yr, t {tstat(st):+.2f}")
        if tstat(st) < 2: fails.append('cost stress')
        band = np.r_[V[('nq', q)][4], V[('mnqx', q)][4]]; ctrl = np.r_[V[('nq', q)][2], V[('mnqx', q)][2]]; gu = np.r_[V[('nq', q)][3], V[('mnqx', q)][3]]
        ab, bb, a0 = alpha_t(pool, band); ac, bc, a1 = alpha_t(pool, ctrl); cg = ctrl * gu; ag, bg, a2 = alpha_t(pool, cg)
        say(f"   vs the band leg: correlation {np.corrcoef(pool, band)[0, 1]:+.2f}, alpha ${a0 * 252:+,.0f}/yr, alpha t {ab:+.2f} | vs long the whole window every day (control ${ctrl.mean() * 252:+,.0f}/yr, t {tstat(ctrl):+.2f}): beta {bc:+.2f}, "
            f"alpha ${a1 * 252:+,.0f}/yr, alpha t {ac:+.2f} | vs long the whole window on gap-up days only (${cg.mean() * 252:+,.0f}/yr, t {tstat(cg):+.2f}; not a kill): beta {bg:+.2f}, alpha t {ag:+.2f}")
        if ab < 2: fails.append('adds nothing to the band leg')
        if ac < 2: fails.append('drift control')
        nb = V[('nb', q)]; okn = [(res['nq'][n][0] > 0) and (res['mnqx'][n][0] > 0) for n in nb]
        say(f"   neighbours (one step: other mode, adjacent timeframe, no higher-timeframe filter, no volume filter, sibling filter): {sum(okn)} of {len(nb)} positive in both eras; t NQ / MNQ: "
            + ', '.join(f"{res['nq'][n][1]:+.1f}/{res['mnqx'][n][1]:+.1f}" for n in nb))
        if sum(okn) < len(nb) / 2: fails.append('neighbours')
        if mdd(pool) > 2500: say(f"   NOTE: max drawdown ${mdd(pool):,.0f} at 1 micro is above his $2,500 limit")
        say("   VERDICT: " + ('PASSES THE GAUNTLET' if not fails else 'FAILS: ' + '; '.join(fails)))
        if not fails: passed.append(q)
    np.save(os.path.join(G.GX, 'passed.npy'), np.array(passed, dtype=np.int64).reshape(-1, 6))
    say(); say(f"PASSED THE GAUNTLET: {len(passed)} of {len(qs)}"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
