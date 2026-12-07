r"""ACT (DB_PLAN.txt amendment 8): activity fallback for the band leg on a Bulenox Master.
    python act_fallback.py
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import e5n_band as B
import e5n_band_test as BT

RES = os.path.join(HERE, 'DB_RESULTS.txt'); LINES = []; TICK_COST = 2 * (3.01 * 0.5 + 0.61); PREF = 27875.0


def say(s=''):
    print(s, flush=True); LINES.append(s)


def run_act(df5, K=0, V=1.0, look=B.LOOK, warmup=B.LOOK):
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
        trade = k >= max(look, warmup) and pc == pc and not B.is_short(date)
        mult = V if (K > 0 and dry >= K) else 1.0; traded = False
        if trade:
            blk = np.array(hist[-look:]); cnt = (~np.isnan(blk)).sum(axis=0)
            with np.errstate(invalid='ignore'), np.testing.suppress_warnings() as sup:
                sup.filter(RuntimeWarning); mu = np.nanmean(blk, axis=0)
            mu[cnt < max(1, (look + 1) // 2)] = np.nan; sg = mu[slot] * mult
            vw = np.cumsum((H + L + C) / 3 * Vv) / np.maximum(np.cumsum(Vv), 1)
            hi, lo = max(O[0], pc), min(O[0], pc)
            st = dict(s=0.0, ref=0.0, p=0.0, vol=0.0, d=0, ext=0.0); viol = 0

            def fill(target, px):
                nd = int(np.sign(target)); st['p'] += st['s'] * (px - st['ref']); st['vol'] += abs(target - st['s']); st['s'] = target; st['ref'] = px
                if nd != 0 and nd != st['d']: st['ext'] = px
                st['d'] = nd
            for i in range(nb):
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
            traded = st['vol'] > 0
            rows.append((date, st['p'], st['vol'], O[0], mult))
            dry = 0 if traded else dry + 1
        if nb >= 30:
            mv = np.full(B.NS, np.nan); mv[slot] = np.abs(C / O[0] - 1); hist.append(mv); pc = C[-1]; e20 = e; k += 1
    return pd.DataFrame(rows, columns=['date', 'points', 'sides', 'open930', 'mult']).set_index('date')


def usd(R):
    return R.points / R.open930 * 2 * PREF - R.sides / 2 * TICK_COST


def runs(tr):
    out = []; c = 0
    for x in tr:
        if x:
            if c: out.append(c)
            c = 0
        else: c += 1
    if c: out.append(c)
    return np.array(out)


def main():
    t0 = time.time(); say(); say("=" * 160); say(f"ACT  ACTIVITY FALLBACK FOR A BULENOX MASTER  act_fallback.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  band leg live rules, 1 micro, $ at MNQ {PREF:,.0f}, 3.01 ticks a side; $ = points / RAW 09:30 price (re-run 2026-12-07: the first run divided by the back-adjusted price)"); say("=" * 160)
    import e5c_fast as C
    C.load(); raw = pd.Series(C.M.o930, index=C.M.dates)

    def rawed(R):
        off = (R.open930 - raw.reindex(R.index)).ffill().bfill(); R = R.copy(); R['open930'] = R.open930 - off
        return R
    for nm, era in (('NQ', '2013-19'), ('MNQ', '2019-26')):
        df = BT.load(nm); ref = B.run(df, live=True); base = run_act(df)
        j = ref.join(base, rsuffix='_c'); same = bool((np.abs(j.points - j.points_c) < 1e-9).all() and (j.sides == j.sides_c).all() and len(ref) == len(base))
        say(f"   {era}: parity of the research copy (V = 1) with e5n_band.run: {'EXACT' if same else 'DIFFERENT'} ({len(ref)} sessions)")
        lo = '2013-01-01' if nm == 'NQ' else '2019-05-06'; b = rawed(base[base.index >= lo]); ub = usd(b); yrs = len(b) / 252
        r0 = runs((b.sides > 0).values)
        say(f"      baseline: ${ub.mean() * 252:,.0f}/yr, max DD ${(np.maximum.accumulate(ub.cumsum()) - ub.cumsum()).max():,.0f}, days traded {(b.sides > 0).mean():.0%}, dry runs >= 5: {(r0 >= 5).sum() / yrs:.1f} a year, longest {r0.max()}")
        for code, K, V in (('ACT1', 3, 0.0), ('ACT2', 3, 0.5), ('ACT3', 2, 0.0)):
            x = run_act(df, K, V); x = rawed(x[x.index >= lo]); ux = usd(x); rr = runs((x.sides > 0).values)
            d = (ux - ub).values; t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else 0.0
            ddx = (np.maximum.accumulate(ux.cumsum()) - ux.cumsum()).max(); ddb = (np.maximum.accumulate(ub.cumsum()) - ub.cumsum()).max()
            fb = x[x.mult < 1]; fbu = usd(fb)
            say(f"      {code} K={K} V={V}: ${ux.mean() * 252:,.0f}/yr ({d.mean() * 252:+,.0f}, paired t {t:+.2f}), max DD ${ddx:,.0f} ({ddx / ddb - 1:+.0%}), dry runs >= 5: {(rr >= 5).sum() / yrs:.1f} a year, longest {rr.max()}, "
                f"fallback sessions {len(fb) / yrs:.1f} a year (traded {(fb.sides > 0).mean():.0%}, ${fbu.mean():+.1f} a session)")
    say(f"3 variants (compliance, not edge trials); run {time.time() - t0:.0f} s")
    with open(RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


if __name__ == '__main__':
    main()
