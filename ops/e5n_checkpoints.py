import numpy as np, pandas as pd

N = (21, 60, 126, 252)
P5 = (-909, -1226, -1037, 116); MED = (349, 1246, 2786, 5708)
DRY_P90, DRY_MAX = 36, 245


def dry_spell(usd):
    eq = np.cumsum(np.asarray(usd, float)); peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    hi = np.flatnonzero(eq >= peak); n = int(len(eq) - 1 - hi[-1]) if len(hi) else len(eq)
    if n == 0: return n, "at a new high"
    note = f"{n} session{'s' if n != 1 else ''} without a new high, ${float(peak[-1] - eq[-1]):,.0f} below it"
    if n > DRY_MAX: return n, note + f" - LONGER than any spell in 2013-26 (longest about {DRY_MAX}: April 2025 - February 2026, then new highs)"
    if n > DRY_P90: return n, note + f" - long but seen before (9 in 10 spells end within {DRY_P90}; longest about {DRY_MAX}, April 2025 - February 2026)"
    return n, note + f" - normal (9 in 10 spells end within {DRY_P90} sessions)"


def line(n, pts, center=None):
    if n <= 0: return 0.0
    xs = (0,) + N; ys = (0.0,) + tuple(float(p) for p in pts)
    if n >= N[-1]:
        g = n / N[-1]
        if center is None: return ys[-1] * g
        c = float(center[-1]); return c * g - (c - ys[-1]) * np.sqrt(g)
    return float(np.interp(n, xs, ys))


def ledger(L):
    if L is None or not len(L): return dict(sessions=0, status='no sessions yet')
    n = len(L); x = L.band_usd.astype(float); tot = float(x.sum())
    r = dict(sessions=n, usd=round(tot, 2), p5=round(line(n, P5, MED)), median=round(line(n, MED)))
    r['dry_sessions'], r['dry_spell'] = dry_spell(x.values)
    flags = []
    if r['dry_sessions'] > DRY_MAX: flags.append(f"BAND LEG {r['dry_spell']}")
    if tot < r['p5']: flags.append(f"BAND LEG BELOW its fair 5% line (${tot:+,.0f} vs ${r['p5']:+,.0f} at {n} sessions) - worse than 19 of 20 fair outcomes")
    r['flags'] = flags
    due = [c for c in N[1:] if n >= c]
    r['checkpoint'] = f"{due[-1]}-session checkpoint reached" if due else f"next checkpoint at {[c for c in N[1:] if c > n][0]} sessions"
    r['status'] = ('STOP AND REVIEW' if any(f.startswith('BAND LEG BELOW') for f in flags) else
                   'on track' if tot >= r['median'] else 'inside the fair range, below its median')
    return r
