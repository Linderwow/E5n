r"""GX selection, confirmation and gauntlet (DB_PLAN amendment 10, part A) -> GX_RESULTS.txt
    python gx_select.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import gx_grid as G

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; K = 50; T_DISC = 3.0; T_CONF = 3.29; ERA = {'nq': 'NQ 2010-19', 'mnqx': 'MNQ 2019-26', 'es': 'ES 2010-19', 'mes': 'MES 2019-26'}


def say(s=''):
    print(s, flush=True); LINES.append(s)


def name(L, q):
    i_d, i_f, i_h, im, iw, r = q
    return f"{L['dn'][i_d]} | {L['fn'][i_f]} | {L['hn'][i_h]} | {G.MODES[im]} | {G.WINDOWS[iw][0]} | {G.RULES[r]}"


def vec(L, q): return G.fast(L, *q)


def tstat(x): return float(x.mean() / x.std() * math.sqrt(len(x))) if x.std() > 0 else 0.0


def pick(disc):
    res = np.load(os.path.join(G.GX, f'{disc}_res.npy')); G.init(disc); L = dict(G.LIB)
    t = res[..., 1]; elig = (res[..., 3] * L['yrs'] >= 200) & (res[..., 2] >= 0.6) & (t >= T_DISC)
    idx = np.argwhere(elig); order = np.argsort(-t[elig]); kept = []; vs = []; tried = 0
    for o in order[:6000]:
        q = tuple(int(x) for x in idx[o]); v = vec(L, q); tried += 1; z = (v - v.mean()) / v.std()
        if all(abs(float(z @ w) / len(z)) < 0.8 for w in vs): kept.append(q); vs.append(z)
        if len(kept) == K: break
    return res, L, kept, int(elig.sum()), tried


def main():
    t0 = time.time(); R = {nm: np.load(os.path.join(G.GX, f'{nm}_res.npy')) for nm in ('nq', 'mnqx')}; n = R['nq'][..., 0].size
    say(); say("=" * 170); say(f"GX  EVERY TREND x VOLUME x HIGHER-TIMEFRAME COMBINATION  gx_grid.py / gx_select.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  "
        f"{n:,} rules per era, 1 micro, 2.35 ticks + $0.94 a side, $ at MNQ {G.PREF:,.0f}, decision at a 5-minute close, fill at the next open"); say("=" * 170)
    for nm in ('nq', 'mnqx'):
        r = R[nm]; t = r[..., 1]; act = r[..., 3] > 0; mu = r[..., 0]
        say(f"{ERA[nm]}: rules that trade {int(act.sum()):,}; positive after cost {(mu[act] > 0).mean():.1%}; median t {np.median(t[act]):+.2f}; t >= 2: {int((t >= 2).sum()):,}, "
            f"t >= 3: {int((t >= 3).sum()):,} (chance alone at zero mean would give {n * 0.00135:,.0f}), t >= 4: {int((t >= 4).sum()):,} (chance {n * 3.17e-5:,.0f}), best t {t.max():+.2f}; "
            f"median trades a year {np.median(r[..., 3][act]):,.0f}")
    both = (R['nq'][..., 3] * 7.85 >= 200) & (R['mnqx'][..., 3] * 6.5 >= 200); a = R['nq'][..., 1][both]; b = R['mnqx'][..., 1][both]
    rk = float(pd.Series(a).rank().corr(pd.Series(b).rank()))
    say(f"BETWEEN THE ERAS ({int(both.sum()):,} rules with 200+ trades in each): rank correlation of t {rk:+.3f}; positive after cost in both {((R['nq'][..., 0][both] > 0) & (R['mnqx'][..., 0][both] > 0)).mean():.2%}; "
        f"t >= 3 in both {int(((a >= 3) & (b >= 3)).sum()):,}; t >= 3.29 in both {int(((a >= 3.29) & (b >= 3.29)).sum()):,}")
    confirmed = []
    for disc, conf in (('nq', 'mnqx'), ('mnqx', 'nq')):
        res, L, kept, ne, tried = pick(disc); rc = R[conf]
        say(); say(f"DISCOVERY {ERA[disc]} -> CONFIRMATION {ERA[conf]}: eligible (200+ trades, 60%+ of years positive, t >= {T_DISC}) {ne:,}; {len(kept)} picks after removing look-alikes (first {tried:,} by t read)")
        say("   #  | discovery t | $/yr  | trades/yr | band corr | confirm t | confirm $/yr | confirm yrs + | verdict   | rule (trend | filter | higher timeframe | mode | window | side)")
        npass = 0; ct = []
        for k, q in enumerate(kept):
            d = res[q]; c = rc[q]; ok = c[1] >= T_CONF; npass += ok; ct.append(float(c[1]))
            if ok: confirmed.append((disc, conf, q))
            say(f"   {k + 1:2d} | {d[1]:+11.2f} | {d[0] * 252:5,.0f} | {d[3]:9,.0f} | {d[4]:+9.2f} | {c[1]:+9.2f} | {c[0] * 252:+12,.0f} | {c[2]:13.0%} | {'CONFIRMED' if ok else 'dead     '} | {name(L, q)}")
        say(f"   confirmed {npass} of {len(kept)}; picks' confirmation t: mean {np.mean(ct):+.2f}, median {np.median(ct):+.2f}, positive {np.mean(np.array(ct) > 0):.0%}, t >= 2: {int((np.array(ct) >= 2).sum())}")
    np.save(os.path.join(G.GX, 'confirmed.npy'), np.array([(0 if d == 'nq' else 1,) + q for d, c, q in confirmed], dtype=np.int64).reshape(-1, 7))
    say(); say(f"CONFIRMED BEFORE THE GAUNTLET: {len(confirmed)}"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
