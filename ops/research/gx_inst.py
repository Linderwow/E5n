r"""GX part B2: what institutions do (DB_PLAN amendment 10c) -> GX_RESULTS.txt
    python gx_inst.py
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import gx_grid as G, gx_pro as P

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; PREF = G.PREF; SIDE = G.SIDE; ND = 1380


def say(s=''):
    print(s, flush=True); LINES.append(s)


def day1(nm):
    t, iid, o, h, l, c, v, raw = G.load_minutes(nm); td = (t + np.timedelta64(360, 'm')).astype('datetime64[D]')
    slot = (t - (td.astype('datetime64[m]') - np.timedelta64(360, 'm'))).astype(np.int64); k = (slot >= 0) & (slot < ND)
    days, di = np.unique(td[k], return_inverse=True); nd = len(days); N = nd * ND; key = di.astype(np.int64) * ND + slot[k]
    a = np.full(N, np.nan); a[key] = c[k]; have = np.zeros(N, bool); have[key] = True; C = pd.Series(a).ffill().bfill().to_numpy().reshape(nd, ND); hv = have.reshape(nd, ND)
    dates = pd.DatetimeIndex(days); ok = (dates.weekday < 5) & (hv.sum(1) >= 300) & hv[:, 1350:].any(1) & hv[:, :30].any(1)
    return dict(dates=dates[ok], C=C[ok], n=int(ok.sum()))


def fix_slot(dates, hh, mm, tz):
    out = []
    for d in dates:
        ts = pd.Timestamp(year=d.year, month=d.month, day=d.day, hour=hh, minute=mm, tz=tz).tz_convert('America/New_York')
        start = (pd.Timestamp(d) - pd.Timedelta(days=1)).tz_localize('America/New_York') + pd.Timedelta(hours=18)
        out.append(int((ts - start).total_seconds() // 60))
    return np.array(out)


def px(S, slot):
    s = np.broadcast_to(np.asarray(slot), (S['n'],)); return S['C'][np.arange(S['n']), s - 1]


def stats(dates, u, n_tr):
    yr = dates.year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= 60]; py = float(np.mean([u[yr == y].sum() > 0 for y in ys]))
    t = float(u.mean() / u.std() * math.sqrt(len(u))) if u.std() > 0 else 0.0; d5 = u.copy(); d5[np.argsort(u)[-5:]] = 0.0
    t5 = float(d5.mean() / d5.std() * math.sqrt(len(d5))) if d5.std() > 0 else 0.0
    return dict(t=t, t5=t5, py=py, yr=u.mean() * 252, n=n_tr, by=' '.join(f"{y % 100:02d}:{u[yr == y].sum():+,.0f}" for y in ys))


def row(lab, era, r, gross, verdict=''):
    say(f"   {lab:58s} | {era:11s} | {r['n']:6,d} | {r['yr']:+8,.0f} | {gross:+10,.0f} | {r['t']:+6.2f} | {r['t5']:+6.2f} | {r['py']:5.0%} | {verdict:8s} | {r['by']}")


def legs(nm, mult, side_cost, spec, title):
    S = day1(nm); tot = np.zeros(S['n']); tg = np.zeros(S['n'])
    for lab, sgn_, a, b in spec:
        g = sgn_ * (px(S, b) - px(S, a)) * mult; u = g - 2 * side_cost; r = stats(S['dates'], u, S['n'])
        ok = r['t'] >= 3.0 and r['py'] >= 2 / 3 and r['t5'] >= 2.0; row(lab, f"{nm.upper()} 2019-26", r, g.mean() * 252, 'PASS' if ok else 'DEAD'); tot += u; tg += g
    r = stats(S['dates'], tot, S['n'] * len(spec)); ok = r['t'] >= 3.0 and r['py'] >= 2 / 3 and r['t5'] >= 2.0
    row(title, f"{nm.upper()} 2019-26", r, tg.mean() * 252, 'PASS' if ok else 'DEAD')


def hsbc(S, hourly=False):
    n = S['n']; C = S['C']; O = S['O']; ref = C[:, 385:390].mean(1); lr = np.diff(np.log(ref), prepend=np.nan)
    sd = np.sqrt(pd.Series(lr ** 2).rolling(22).mean().shift(1).to_numpy()); u = np.zeros(n); g = np.zeros(n); ua = np.zeros(n); ub = np.zeros(n); nt = 0; na = 0; nb = 0
    for d in range(24, n):
        if not sd[d] > 0: continue
        hit = False
        for k in range(6):
            ret = C[d, 60 * k:60 * k + 5].mean() / ref[d - 1] - 1
            if abs(ret) < 0.5 * sd[d] or ret >= 0: continue
            w = max(-1.0 / 3, 20 * ret); e = C[d, 60 * k + 10:60 * k + 25].mean(); gg = w * (ref[d] - e) / S['raw'][d] * 2 * PREF
            g[d] += gg; u[d] += gg - 2 * SIDE * abs(w); nt += 1; hit = True
            ua[d] += -(O[d, 60 * k + 30] - O[d, 60 * k + 5]) / S['raw'][d] * 2 * PREF - 2 * SIDE; na += 1
        if hit: ub[d] += (C[d, 389] - O[d, 380]) / S['raw'][d] * 2 * PREF - 2 * SIDE; nb += 1
    return (u, g, nt), (ua, na), (ub, nb)


def main():
    t0 = time.time()
    say(); say("=" * 170); say(f"GX PART B2  WHAT INSTITUTIONS DO  gx_inst.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  1 contract (micro), $ at its own price for M6E / MGC, at MNQ {PREF:,.0f} for index rules"); say("=" * 170)
    say("   rule                                                       | era         | trades | $/yr net | before cost | t      | t -5   | yrs + | verdict  | $ by year")
    S = day1('m6e'); tk = fix_slot(S['dates'], 9, 55, 'Asia/Tokyo'); ecb = fix_slot(S['dates'], 14, 15, 'Europe/Berlin'); ldn = fix_slot(S['dates'], 16, 0, 'Europe/London')
    say(f"   (M6E sessions {S['n']:,}; Tokyo fix at slot {sorted(set(tk.tolist()))}, ECB {sorted(set(ecb.tolist()))}, London {sorted(set(ldn.tolist()))} minutes after 18:00 ET)")
    legs('m6e', 12500.0, 2 * 1.25 + 0.61, (('I2a short 18:05 -> Tokyo fix', -1, 5, tk), ('I2b long Tokyo fix -> 02:00', 1, tk, 480), ('I2c short 02:00 -> ECB fix', -1, 480, ecb), ('I2d long London fix -> 16:59', 1, ldn, 1379)),
         'I2e FX fixing W, all four legs')
    legs('mgc', 10.0, 2 * 1.00 + 0.61, (('I4a short 02:00 -> 11:00', -1, 480, 1020), ('I4b long 11:00 -> 16:59', 1, 1020, 1379), ('I4c long 18:05 -> 02:00', 1, 5, 480)), 'I4d gold hat, all three legs')
    for lab, pair in (('I3a HSBC intraday momentum short only (as published)', ('es', 'mes')), ('I3b the same on Nasdaq (my extension)', ('nq', 'mnqx'))):
        R = {}
        for nm in pair:
            S = P.rth(nm); (u, g, nt), (ua, na), (ub, nb) = hsbc(S); R[nm] = (S, stats(S['dates'], u, nt), g.mean() * 252, stats(S['dates'], ua, na), stats(S['dates'], ub, nb))
        ok = R[pair[0]][1]['t'] >= 3.0 and R[pair[1]][1]['t'] >= 2.0
        for nm in pair: row(lab, G_ERA[nm], R[nm][1], R[nm][2], '' if nm == pair[0] else ('PASS' if ok else 'DEAD'))
        if pair[0] == 'nq':
            for j, lb in ((3, 'I5a short :35 -> :00 after a down observation (inference)'), (4, 'I5b long 15:50 -> 16:00 on those days (inference)')):
                ok = R['nq'][j]['t'] >= 3.0 and R['mnqx'][j]['t'] >= 2.0
                for nm in pair: row(lb, G_ERA[nm], R[nm][j], float('nan'), '' if nm == 'nq' else ('PASS' if ok else 'DEAD'))
    say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


G_ERA = {'nq': 'NQ 2010-19', 'mnqx': 'MNQ 2019-26', 'es': 'ES 2010-19', 'mes': 'MES 2019-26'}

if __name__ == '__main__':
    main()
