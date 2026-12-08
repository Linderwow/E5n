r"""SD verification (SD_PLAN.txt amendment 3): the zone engine against cut-off data and against a second, plain simulator -> SD_RESULTS.txt
    python sd_verify.py          V1 look-ahead test and V2 independent replay
"""
import os, sys, time, bisect
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
if '-h' in sys.argv or '--help' in sys.argv: print(__doc__); sys.exit(0)
import numpy as np, pandas as pd
import bz_zones as BZ, sd_zones as S

TICK = 0.25


def cut(d, n2):
    c = BZ.D()
    for k in ('t', 'shift', 'ro', 'rh', 'rl', 'rc', 'o', 'h', 'l', 'c', 'md', 'tday', 'rth'): setattr(c, k, getattr(d, k)[:n2].copy())
    c.n = n2; last = np.full(n2, -1, np.int64); idx = np.flatnonzero(c.rth); dd = c.tday[idx]
    ends = idx[np.r_[np.flatnonzero(dd[1:] != dd[:-1]), len(idx) - 1]]; ed = c.tday[ends]
    pos = np.searchsorted(ed, c.tday); ok = pos < len(ed); pos = np.clip(pos, 0, len(ed) - 1); ok &= ed[pos] == c.tday; last[ok] = ends[pos[ok]]; c.send = last
    return c


def lookahead(d, tf, e):
    win = [int(pd.Timestamp(x).value // 10 ** 9 // 86400) for x in S.WINDOWS['nq']]; day_cut = int(pd.Timestamp('2015-01-01').value // 10 ** 9 // 86400)
    n2 = int(np.searchsorted(d.tday, day_cut, side='left')); d2 = cut(d, n2); lim = day_cut - 3
    out = []
    for dd in (d, d2):
        z, ev, usd, usd0, xi = S.build(dd, tf, e, win); m = ev['day'] < lim
        out.append(pd.DataFrame(dict(j=z.j[ev['zi'][m]], trig=ev['trig'][m], q=ev['q'][m], k=ev['k'][m], entry=ev['entry'][m], stop=ev['stop'][m], side=ev['side'][m], nested=ev['nested'][m],
                                     ctx=ev['ctx'][m], **{f'u{x}': usd[m, x] for x in range(5)}, **{f'x{x}': xi[m, x] for x in range(5)})))
    a, b = out; same = len(a) == len(b) and bool(np.array_equal(a.astype(float).values, b.astype(float).values, equal_nan=True))
    return len(a), len(b), same


def replay(d, tf, e, day_lo=None, day_hi=None):
    T = d.t.tolist(); O = d.o.tolist(); H = d.h.tolist(); L = d.l.tolist(); C = d.c.tolist(); n = d.n; MD = d.md.tolist(); TD = d.tday.tolist(); RTH = d.rth.tolist()

    def group(keyf):
        out = []; cur = None; ck = None
        for i in range(n):
            k_ = keyf(i)
            if k_ != ck:
                if cur is not None: out.append(cur)
                cur = [i, i, O[i], H[i], L[i], C[i]]; ck = k_
            else:
                cur[1] = i
                if H[i] > cur[3]: cur[3] = H[i]
                if L[i] < cur[4]: cur[4] = L[i]
                cur[5] = C[i]
        out.append(cur); return out

    zb = group((lambda i: TD[i]) if tf == 1440 else (lambda i: (T[i] + (360 if tf == 240 else 0)) // tf)); xb = group(lambda i: T[i] // e)
    atr = []; prev = None
    for j, (fi, li, o, h, l, c) in enumerate(zb):
        pc = zb[j - 1][5] if j else c; tr = max(h - l, abs(h - pc), abs(l - pc)); prev = tr if prev is None else prev + (tr - prev) / 14.0; atr.append(prev)
    xfirst = [b[0] for b in xb]; sess_end = {}
    for i in range(n):
        if RTH[i]: sess_end[TD[i]] = i
    events = []
    for j in range(1, len(zb)):
        fi, li, o, h, l, c = zb[j]; A = atr[j - 1]; body = c - o
        if abs(body) < A or h - l <= 0 or abs(body) < 0.6 * (h - l): continue
        nb = 0
        for k in (1, 2, 3):
            if j - k < 0 or abs(zb[j - k][5] - zb[j - k][2]) > 0.5 * A: break
            nb += 1
        if nb == 0: continue
        s = 1 if body > 0 else -1; base = zb[j - nb:j]
        if s > 0: P = max(max(b[2], b[5]) for b in base); Dd = min(min(b[4] for b in base), l)
        else: P = min(min(b[2], b[5]) for b in base); Dd = max(max(b[3] for b in base), h)
        th = s * (P - Dd)
        if th < 2 * TICK - 1e-9 or th > 1.5 * A or s * (c - P) < 0.5 * A: continue
        f = li + 1
        if f >= n: continue
        if day_lo is not None and not (day_lo <= TD[f] <= day_hi): continue
        jx = j + 1 + S.LIFE; fx = zb[jx][0] if jx < len(zb) else n
        Pm = s * P; Dm = s * Dd; mid = 0.5 * (Pm + Dm); x = bisect.bisect_left(xfirst, f)
        if x == 0 or x >= len(xb): continue
        prevc = s * xb[x - 1][5]; nret = 0; vis = None

        def low_of(i): return L[i] if s > 0 else -H[i]

        def first_min(b, level):
            for i in range(b[0], b[1] + 1):
                if low_of(i) < level: return i
            return b[0]

        while x < len(xb) and xb[x][0] < fx:
            b = xb[x]; lo = b[4] if s > 0 else -b[3]; cl = s * b[5]
            if lo <= Pm and prevc > Pm:
                nret += 1
                if nret <= 3:
                    vis = dict(q=nret - 1, start=x, vlow=lo, mid=False, closed=False, rej=False)
                    if lo < Pm:
                        i = first_min(b, Pm); events.append((j, 0, nret - 1, i, i, s, s * min(Pm, s * O[i]), s * (Dm - TICK)))
                else: vis = None
            if vis is not None and x - vis['start'] < S.VISIT:
                if lo < vis['vlow']: vis['vlow'] = lo
                if not vis['mid'] and not vis['closed'] and lo < mid:
                    i = first_min(b, mid); vis['mid'] = True; events.append((j, 1, vis['q'], i, i, s, s * min(mid, s * O[i]), s * (Dm - TICK)))
                if not vis['rej'] and cl > Pm:
                    vis['rej'] = True; i = b[1] + 1
                    if i < n: events.append((j, 2 if vis['vlow'] >= Dm else 3, vis['q'], i, b[0], s, O[i], s * ((Dm if vis['vlow'] >= Dm else vis['vlow']) - TICK)))
                if cl > Pm: vis['closed'] = True
            if cl < Dm:
                i = b[1] + 1
                if i < n: events.append((j, 4, 1 if nret >= 2 else 0, i, b[0], -s, O[i], s * (Pm + TICK)))
                break
            prevc = cl; x += 1
    rows = []
    for (j, trig, q, k, tb, side, entry, stop) in events:
        if not (RTH[k] and 570 <= MD[k] <= 945 and RTH[tb] and TD[tb] == TD[k] and T[k] - T[tb] <= e + 5 and side * (entry - stop) >= 2 * TICK - 1e-9): continue
        end = sess_end[TD[k]]; R = side * (entry - stop); tg = entry + side * 2 * R; lim = trig <= 1; px = None; xi = end
        for i in range(k, end + 1):
            adv = L[i] if side > 0 else H[i]; fav = H[i] if side > 0 else L[i]
            if side * (adv - stop) <= 0:
                px = stop if i == k else (min(O[i], stop) if side > 0 else max(O[i], stop)); xi = i; break
            if side * (fav - tg) >= TICK and not (i == k and lim):
                px = tg if i == k else (max(O[i], tg) if side > 0 else min(O[i], tg)); xi = i; break
        if px is None: px = C[end]
        rows.append((j, trig, q, k, side, entry, stop, side * (px - entry), xi))
    return pd.DataFrame(rows, columns=['j', 'trig', 'q', 'k', 'side', 'entry', 'stop', 'res', 'xi'])


def engine(d, tf, e, day_lo=None, day_hi=None):
    b = BZ.zbars(d, tf); z = S.zones(d, b); ev, end = S.lifecycle(d, z, e); ok = S.eligible(d, ev, e, (0, 10 ** 9)); ev = {k: v[ok] for k, v in ev.items()}
    if day_lo is not None:
        m = (d.tday[z.f[ev['zi']]] >= day_lo) & (d.tday[z.f[ev['zi']]] <= day_hi); ev = {k: v[m] for k, v in ev.items()}
    s = ev['side'].astype(float); R = s * (ev['entry'] - ev['stop'])
    res, xi, mk = S.outcomes(d, ev['k'], ev['side'], ev['entry'], ev['stop'], ev['trig'] <= 1, [ev['entry'] + s * 2 * R])
    return pd.DataFrame(dict(j=z.j[ev['zi']], trig=ev['trig'], q=ev['q'], k=ev['k'], side=ev['side'], entry=ev['entry'], stop=ev['stop'], res=res[:, 0], xi=xi[:, 0]))


def compare(a, b):
    key = ['j', 'trig', 'q', 'k', 'side']; a = a.sort_values(key).reset_index(drop=True); b = b.sort_values(key).reset_index(drop=True)
    m = a.merge(b, on=key, how='outer', suffixes=('_e', '_r'), indicator=True); both = m[m._merge == 'both']
    bad = both[(np.abs(both.entry_e - both.entry_r) > 1e-9) | (np.abs(both.stop_e - both.stop_r) > 1e-9) | (np.abs(both.res_e - both.res_r) > 1e-9) | (both.xi_e != both.xi_r)]
    return len(a), len(b), len(both), int((m._merge == 'left_only').sum()), int((m._merge == 'right_only').sum()), len(bad), m, bad


def main():
    S.idle(); t0 = time.time(); d = BZ.load('nq'); ok = True
    S.say(); S.say("=" * 190); S.say(f"SD VERIFICATION  sd_verify.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  (SD_PLAN.txt amendment 3)  NQ 2010-07 .. 2019-05"); S.say("=" * 190)
    S.say("V1 LOOK-AHEAD: data cut at the end of 2014 against the full run - events, flags and the P&L of all 5 exits before the cut")
    for tf, e in ((5, 1), (60, 5)):
        na, nb_, same = lookahead(d, tf, e); ok &= same and na > 0
        S.say(f"   {S.TFNAME[tf]} zones / {e}-minute execution: {na:,} events in the full run, {nb_:,} in the cut run -> {'IDENTICAL' if same else 'DIFFERENT'}")
    S.say("V2 INDEPENDENT REPLAY: plain minute-by-minute state machine against the engine - zone, trigger, return number, entry minute, entry, stop, 2 R result, exit minute")
    lo = int(pd.Timestamp('2016-01-01').value // 10 ** 9 // 86400); hi = int(pd.Timestamp('2016-12-31').value // 10 ** 9 // 86400)
    for tf, e, a, b in ((60, 5, None, None), (5, 1, lo, hi), (1, 2, lo, lo + 60), (1440, 5, None, None)):
        E = engine(d, tf, e, a, b); R = replay(d, tf, e, a, b); ne, nr, nboth, le, ri, nbad, m, bad = compare(E, R); good = le == 0 and ri == 0 and nbad == 0 and ne > 0; ok &= good
        S.say(f"   {S.TFNAME[tf]} zones / {e}-minute execution{'' if a is None else ' (zones formed in 2016' + ('' if b == hi else ', first 60 days') + ')'}: engine {ne:,} trades, replay {nr:,}, matched {nboth:,}, "
              f"engine only {le}, replay only {ri}, different price / result / exit {nbad}; by trigger " + " / ".join(f"{int((E.trig == t).sum()):,}" for t in range(5)) + f" -> {'IDENTICAL' if good else 'MISMATCH'}")
        if not good:
            print(m[m._merge != 'both'].head(10).to_string()); print(bad.head(10).to_string())
    S.say(f"   -> {'ALL VERIFIED' if ok else 'VERIFICATION FAILED'}   run {time.time() - t0:.0f} s"); S.flush(); return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
