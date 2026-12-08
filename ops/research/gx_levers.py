r"""GX levers and portfolio for the audited rules (DB_PLAN amendment 10e, parts X and P) -> GX_RESULTS.txt
    python gx_levers.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import gx_grid as G, gx_select as S, gx_audit as A

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []
slot = lambda hh, mm: (hh * 60 + mm - 18 * 60 + 24 * 60) % (24 * 60) // 5
VARS = [('as found', {})]
VARS += [(f'stop {k} ATR, new entry allowed', dict(stop=k)) for k in (1, 2, 3)] + [(f'stop {k} ATR, done for the day', dict(stop=k, done=True)) for k in (1, 2, 3)]
VARS += [(f'trail {k} ATR', dict(trail=k)) for k in (2, 3, 4)] + [(f'target {k} ATR', dict(target=k)) for k in (3, 6)]
VARS += [('flat at 15:30', dict(flat=slot(15, 30))), ('flat at 15:55', dict(flat=slot(15, 55)))]
VARS += [(f'first entry from {h}:{m:02d}', dict(first=slot(h, m))) for h, m in ((9, 45), (10, 0), (10, 30))] + [(f'no new entry after {h}:00', dict(last=slot(h, 0))) for h in (14, 15)]
VARS += [('one entry a day', dict(one=True)), ('gap at least 0.10%', dict(gmin=0.001)), ('gap at least 0.25%', dict(gmin=0.0025)), ('gap at most 1%', dict(gmax=0.01))]
VARS += [(f'day loss stop ${x}', dict(dls=x)) for x in (150, 250, 400)]
VARS += [('60m EMA 50 > 200', dict(hf='60m xo50_200')), ('daily close above 50-day average', dict(hf='daily sma50')), ('yesterday up', dict(hf='yesterday'))]
VARS += [('skip Mondays', dict(skip=0)), ('skip Fridays', dict(skip=4))]


def say(s=''):
    print(s, flush=True); LINES.append(s)


def mdd(u):
    c = np.cumsum(u); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())


def setup(nm):
    G.init(nm); L = dict(G.LIB); vi = L['vi']; H = np.load(os.path.join(G.GX, f'{nm}_H.npy')); Lo = np.load(os.path.join(G.GX, f'{nm}_L.npy')); O = L['O']; C = L['C']
    atr = G.wilder(G.true_range(H.reshape(-1), Lo.reshape(-1), C.reshape(-1)), 14).reshape(C.shape)
    cd = C[:, G.RTH1 - 1]; pcd = np.r_[np.nan, cd[:-1]]; gap = (O[:, G.RTH0] - pcd) / pcd; dates = pd.DatetimeIndex(L['dates'])
    return dict(L=L, vi=vi, O=O[vi], C=C[vi], Lo=Lo[vi], atr=atr[vi], gap=gap[vi], raw=L['raw'][vi], dates=dates[vi], wd=dates[vi].weekday.to_numpy(), band=L['band'][vi].astype(float), nm=nm)


def sim(E, q, base, opt):
    _, a, b = G.WINDOWS[q[4]]; n = base.shape[0]; O, C, Lo, atr = E['O'], E['C'], E['Lo'], E['atr']; sc = 2 * G.PREF / E['raw']; L = E['L']
    dayok = np.ones(n, bool)
    if 'gmin' in opt: dayok &= E['gap'] >= opt['gmin']
    if 'gmax' in opt: dayok &= E['gap'] <= opt['gmax']
    if 'skip' in opt: dayok &= E['wd'] != opt['skip']
    hf = np.asarray(L['Hf'][list(L['hn']).index(opt['hf'])][E['vi'], a:b]) > 0 if 'hf' in opt else None
    pos = np.zeros(n, bool); entry = np.zeros(n); best = np.zeros(n); blocked = np.zeros(n, bool); dead = np.zeros(n, bool); cnt = np.zeros(n, int)
    cum = np.zeros(n); worst = np.zeros(n); sides = np.zeros(n)
    for j in range(a, b):
        k = j - a; bs = base[:, k] & dayok; blocked &= bs
        if pos.any():
            best = np.where(pos, np.maximum(best, C[:, j]), best); out = np.zeros(n, bool)
            if 'stop' in opt:
                h = pos & (C[:, j] <= entry - opt['stop'] * atr[:, j]); out |= h
                if opt.get('done'): dead |= h
            if 'trail' in opt: out |= pos & (C[:, j] <= best - opt['trail'] * atr[:, j])
            if 'target' in opt: out |= pos & (C[:, j] >= entry + opt['target'] * atr[:, j])
            blocked |= out
        if 'dls' in opt: dead |= cum - pos * (O[:, j + 1] - C[:, j]) * sc <= -opt['dls']
        want = bs & ~blocked & ~dead
        new = want & ~pos
        if 'first' in opt: new &= j >= opt['first']
        if 'last' in opt: new &= j <= opt['last']
        if 'one' in opt: new &= cnt == 0
        if hf is not None: new &= hf[:, k]
        nxt = (pos & want) | new
        if 'flat' in opt and j + 1 >= opt['flat']: nxt[:] = False
        cnt += new & nxt; ch = nxt != pos; sides += ch; cum -= G.SIDE * ch
        fill = O[:, j + 1]; entry = np.where(nxt & ~pos, fill, entry); best = np.where(nxt & ~pos, fill, best); pos = nxt
        if j < b - 1:
            worst = np.minimum(worst, cum + pos * (Lo[:, j + 1] - fill) * sc); cum += pos * (O[:, j + 2] - fill) * sc
        else:
            worst = np.minimum(worst, cum + pos * (Lo[:, b] - fill) * sc); cum += pos * (C[:, b] - fill) * sc
    cum -= G.SIDE * pos; sides += pos
    return cum, np.minimum(np.minimum(worst, cum), 0.0), sides


def stat(u):
    d = mdd(u); return u.mean() * 252, d, (u.mean() * 252 / d if d > 0 else 0.0), A.tstat(u)


def main():
    t0 = time.time(); qs = [tuple(int(x) for x in row) for row in np.load(os.path.join(G.GX, 'audited.npy'))]; E = {nm: setup(nm) for nm in ('nq', 'mnqx')}
    say(); say("=" * 170); say(f"GX LEVERS AND PORTFOLIO (amendment 10e parts X, P)  gx_levers.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  {len(qs)} audited rules x {len(VARS) - 1} variants; 1 micro, exits decided at a 5-minute close; "
        f"NOT RUN: 'size 2 when the band leg is long' (the band engine gives daily results only)"); say("=" * 170)
    base = {}; keep = {}; names = {}
    for q in qs:
        res = {}
        for nm in ('nq', 'mnqx'):
            tg, R = A.parts(E[nm]['L'], q, E[nm]['vi']); base[(nm, q)] = tg; names[q] = S.name(E[nm]['L'], q); ref, _ = A.pnl(tg, R)
            for lab, opt in VARS: res[(nm, lab)] = sim(E[nm], q, tg, opt)
            assert np.abs(res[(nm, 'as found')][0] - ref).max() < 0.05, 'the lever simulator does not reproduce the grid'
        say(); say(f"RULE  {names[q]}"); say("   variant                             | NQ 2010-19: $/yr | max DD | $ per $ DD |   t   | trades/yr | selected | MNQ 2019-26: $/yr | max DD | $ per $ DD |   t   | verdict")
        b0 = stat(res[('nq', 'as found')][0]); b1 = stat(res[('mnqx', 'as found')][0]); chosen = None
        for lab, opt in VARS:
            x0 = stat(res[('nq', lab)][0]); x1 = stat(res[('mnqx', lab)][0]); tr = res[('nq', lab)][2].sum() / 2 / (len(res[('nq', lab)][0]) / 252)
            sel = lab != 'as found' and x0[2] >= 1.10 * b0[2] and x0[1] < b0[1]; conf = sel and x1[2] > b1[2] and x1[1] < b1[1] and x1[0] >= 0.9 * b1[0]
            if conf and (chosen is None or x0[2] > chosen[1]): chosen = (lab, x0[2])
            say(f"   {lab:35s} | {x0[0]:+16,.0f} | {x0[1]:6,.0f} | {x0[2]:10.2f} | {x0[3]:+5.2f} | {tr:9.0f} | {'yes' if sel else '':8s} | {x1[0]:+17,.0f} | {x1[1]:6,.0f} | {x1[2]:10.2f} | {x1[3]:+5.2f} | "
                f"{'' if lab == 'as found' else ('CONFIRMED' if conf else ('not confirmed' if sel else ''))}")
        use = chosen[0] if chosen else 'as found'; keep[q] = {nm: res[(nm, use)] for nm in ('nq', 'mnqx')}; say(f"   -> used from here on: {use}")
    say(); say("PORTFOLIO (part P): one net position, 1 micro a leg; mix chosen on NQ 2010-19 by $ a year per $ of deepest drawdown")
    U = {nm: {f'R{i + 1}': keep[q][nm][0] for i, q in enumerate(qs)} for nm in ('nq', 'mnqx')}
    for nm in U: U[nm]['band'] = E[nm]['band']
    say("   daily correlations NQ 2010-19 / MNQ 2019-26: " + '; '.join(f"{a_}-{b_} {np.corrcoef(U['nq'][a_], U['nq'][b_])[0, 1]:+.2f}/{np.corrcoef(U['mnqx'][a_], U['mnqx'][b_])[0, 1]:+.2f}"
        for i, a_ in enumerate(list(U['nq'])) for b_ in list(U['nq'])[i + 1:]))
    rk = sorted((k for k in U['nq'] if k != 'band'), key=lambda k: np.corrcoef(U['nq'][k], U['nq']['band'])[0, 1])
    mixes = [('band',)] + [(k,) for k in U['nq'] if k != 'band'] + [('band', k) for k in U['nq'] if k != 'band'] + [('band', rk[0], rk[1]), tuple(U['nq'])]
    say("   mix                         | micros at most | NQ 2010-19: $/yr | max DD | $ per $ DD | worst day | MNQ 2019-26: $/yr | max DD | $ per $ DD | worst day | losing years 2010-26")
    best = None
    for m in mixes:
        r = {}
        for nm in ('nq', 'mnqx'):
            u = sum(U[nm][k] for k in m); yr = E[nm]['dates'].year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= 60]; r[nm] = stat(u) + (u.min(), sum(u[yr == y].sum() <= 0 for y in ys), len(ys))
        if best is None or r['nq'][2] > best[1]: best = (m, r['nq'][2])
        say(f"   {' + '.join(m):27s} | {len(m):14d} | {r['nq'][0]:+16,.0f} | {r['nq'][1]:6,.0f} | {r['nq'][2]:10.2f} | {r['nq'][4]:9,.0f} | {r['mnqx'][0]:+17,.0f} | {r['mnqx'][1]:6,.0f} | {r['mnqx'][2]:10.2f} | {r['mnqx'][4]:9,.0f} | "
            f"{r['nq'][5] + r['mnqx'][5]} of {r['nq'][6] + r['mnqx'][6]}")
    say(f"   -> mix chosen on NQ 2010-19: {' + '.join(best[0])}")
    for nm in ('nq', 'mnqx'):
        df = pd.DataFrame({'band': E[nm]['band']}, index=E[nm]['dates'])
        for i, q in enumerate(qs):
            u, w, sd = keep[q][nm]; df[f'R{i + 1}'] = u; df[f'R{i + 1}_w'] = w; df[f'R{i + 1}_n'] = sd
        df.index.name = 'date'; df.to_csv(os.path.join(G.GX, f'levers_daily_{nm}.csv'))
    with open(os.path.join(G.GX, 'mix.txt'), 'w') as fh: fh.write(','.join(best[0]) + '\n')
    say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
