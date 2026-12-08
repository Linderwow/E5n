r"""GX audit of the rules that passed the gauntlet (DB_PLAN amendment 10e, part E) -> GX_RESULTS.txt
    python gx_audit.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import gx_grid as G, gx_select as S

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; NCUT = 6; NSHUF = 2000


def say(s=''):
    print(s, flush=True); LINES.append(s)


def tstat(u): return float(u.mean() / u.std() * math.sqrt(len(u))) if u.std() > 0 else 0.0


def parts(L, q, idx):
    i_d, i_f, i_h, im, iw, r = q; assert r == 0; _, a, b = G.WINDOWS[iw]; Dw = np.asarray(L['D'][i_d][idx, a:b])
    tg = G.target(Dw, G.agree(L, i_f, i_h, Dw, a, b, idx), im) > 0
    R = G.returns(dict(dates=L['dates'], O=L['O'], C=L['C'], raw=L['raw']), a, b)[idx]
    return tg, R


def pnl(tg, R):
    z = np.zeros((tg.shape[0], 1), np.int8); sides = np.abs(np.diff(np.hstack([z, tg.astype(np.int8), z]), axis=1)).sum(1)
    return (R * tg).sum(1) - G.SIDE * sides, sides


def lookahead(nm, used):
    full = {k: np.load(os.path.join(G.GX, f'{nm}_{k}.npy')) for k in ('D', 'F', 'Hf', 'dates', 'valid', 'thin', 'dn', 'fn', 'hn')}
    rng = np.random.default_rng(1207 + len(nm)); vi = np.flatnonzero(full['valid']); vi = vi[(vi > 250) & (vi < 1300)]; bad = {}; cells = 0
    for _ in range(NCUT):
        d = int(rng.choice(vi)); s = int(rng.integers(190, 256)); cut = full['dates'][d].astype('datetime64[m]') - np.timedelta64(360, 'm') + np.timedelta64((s + 1) * 5, 'm')
        P = G.day_grid(nm, upto=cut); nd = len(P['dates']); assert nd == d + 1 and (P['dates'].values == full['dates'][:nd]).all()
        P['valid'] = full['valid'][:nd].copy(); P['thin'] = full['thin'][:nd].copy(); Dl, Fl, Hl = G.library(P)
        for key, lst, names in (('D', [a for _, a in Dl], full['dn']), ('F', [a for _, _, a in Fl], full['fn']), ('Hf', [np.zeros((nd, G.NS), np.int8) if a is None else a for _, a in Hl], full['hn'])):
            for i, a in enumerate(lst):
                x = np.asarray(a[d, :s + 1]).astype(np.int8); y = full[key][i, d, :s + 1]; cells += s + 1
                if (x != y).any(): bad[f"{key}:{names[i]}"] = bad.get(f"{key}:{names[i]}", 0) + int((x != y).sum())
    hit = sorted(k for k in bad if k in used)
    say(f"   E1 {S.ERA[nm]}: {NCUT} histories cut inside a regular session, {cells:,} signal values on the cut days compared with the full-history library: "
        f"{len(bad)} signals differ" + (f" ({', '.join(f'{k} x{v}' for k, v in sorted(bad.items())[:12])})" if bad else '') + f"; signals used by the surviving rules that differ: {hit if hit else 'none'}")
    return hit


def main():
    t0 = time.time(); qs = [tuple(int(x) for x in row) for row in np.load(os.path.join(G.GX, 'passed.npy'))]
    say(); say("=" * 170); say(f"GX AUDIT (amendment 10e part E)  gx_audit.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  {len(qs)} rules that passed the gauntlet; kill-only"); say("=" * 170)
    G.init('nq'); L0 = dict(G.LIB); used = set()
    for q in qs: used |= {f"D:{L0['dn'][q[0]]}", f"F:{L0['fn'][q[1]]}", f"Hf:{L0['hn'][q[2]]}"}
    void = {nm: lookahead(nm, used) for nm in ('nq', 'mnqx')}
    data = {}
    for nm in ('nq', 'mnqx'):
        G.init(nm); L = dict(G.LIB); L['thin'] = np.load(os.path.join(G.GX, f'{nm}_thin.npy')); vi = L['vi']; dates = pd.DatetimeIndex(L['dates'])
        ti = np.flatnonzero(L['thin'] & np.array([G.CAL.full_session(d.date()) for d in dates])); ti = ti[ti >= 30]
        gap = np.asarray(L['Hf'][list(L['hn']).index('gap')][:, G.RTH0 + 1])
        for q in qs:
            tg, R = parts(L, q, vi); tt, Rt = parts(L, q, ti); data[(nm, q)] = (tg, R, dates[vi], gap[vi], tt, Rt, S.name(L, q))
    rng = np.random.default_rng(20261207); keep = []
    for q in qs:
        nm0 = data[('nq', q)][6]; say(); say(f"RULE  {nm0}"); fails = []; act = 0.0; sh = np.zeros(NSHUF); pool = []; late = []; thin = []; nthin = 0
        if any(k in (f"D:{L0['dn'][q[0]]}", f"F:{L0['fn'][q[1]]}", f"Hf:{L0['hn'][q[2]]}") for nm in void for k in void[nm]): fails.append('E1 look-ahead')
        for nm in ('nq', 'mnqx'):
            tg, R, dts, gap, tt, Rt, _ = data[(nm, q)]; u, sides = pnl(tg, R); pool.append(u); act += u.sum(); yr = dts.year.to_numpy(); grp = yr * 10 + (gap > 0)
            cost = G.SIDE * sides; tgf = tg.astype(np.float32)
            for k in range(NSHUF):
                p = np.arange(len(u))
                for g in np.unique(grp):
                    m = np.flatnonzero(grp == g); p[m] = rng.permutation(m)
                sh[k] += float((R * tgf[p]).sum() - cost[p].sum())
            t2 = np.zeros_like(tg); t2[:, 1:] = tg[:, :-1]; u2, _ = pnl(t2, R); late.append(u2)
            h = len(u) // 2; a, b = u[:h].sum(), u[h:].sum()
            say(f"   E4 {S.ERA[nm]}: first half ${a:+,.0f} ({dts[0]:%Y-%m} .. {dts[h - 1]:%Y-%m}), second half ${b:+,.0f} ({dts[h]:%Y-%m} .. {dts[-1]:%Y-%m}); "
                f"in the market {tg.mean():.1%} of the window's bars, on {tg.any(1).mean():.0%} of sessions, gap-up sessions {np.mean(gap > 0):.0%}")
            if a <= 0 or b <= 0: fails.append(f'E4 half {S.ERA[nm]}')
            ut, _ = pnl(tt, Rt); thin.append(ut); nthin += len(ut)
        pool = np.concatenate(pool); late = np.concatenate(late); thin = np.concatenate(thin); yrs = len(pool) / 252; p99 = float(np.percentile(sh, 99)); pv = float(np.mean(sh >= act))
        say(f"   E2 exposure placebo: the rule ${act / yrs:+,.0f}/yr; its own position patterns moved to other sessions of the same year and gap sign: mean ${sh.mean() / yrs:+,.0f}/yr, "
            f"99th percentile ${p99 / yrs:+,.0f}/yr, best of {NSHUF:,} ${sh.max() / yrs:+,.0f}/yr; share of shuffles at or above the rule {pv:.2%}")
        if act <= p99: fails.append('E2 placebo')
        say(f"   E3 every entry and exit one bar later: ${late.mean() * 252:+,.0f}/yr, t {tstat(late):+.2f} (as tested ${pool.mean() * 252:+,.0f}/yr, t {tstat(pool):+.2f})")
        if tstat(late) < 2: fails.append('E3 late bar')
        say(f"   E6 roll-week sessions left out of the grid ({nthin} sessions): ${thin.sum():+,.0f} in total, ${thin.mean():+,.2f} a session (the other sessions ${pool.mean():+,.2f}), t {tstat(thin):+.2f}")
        say("   AUDIT E1-E4: " + ('HOLDS' if not fails else 'KILLED: ' + '; '.join(fails)))
        if not fails: keep.append(q)
    np.save(os.path.join(G.GX, 'audited.npy'), np.array(keep, dtype=np.int64).reshape(-1, 6))
    say(); say(f"HOLD AFTER E1-E4: {len(keep)} of {len(qs)} (E5, the independent rebuild on NinjaTrader's bars, is separate)"); say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
