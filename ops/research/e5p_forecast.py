r"""Forecast for the band leg as it runs now (1 micro, model leg off), starting from the forward record: where the forward sessions sit in the
backtest's range, then month / quarter / year outcomes, an edge haircut, and the evaluation and Master at the user's prices. Information
for the user (2026-12-06), not a trial.
    python e5p_forecast.py
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
import e5p_band_now as E
from e5b_lab import say

LEDGER = os.path.join(os.path.dirname(HERE), 'data', 'e5n_ledger.csv')
FILLS = os.path.join(os.path.expanduser('~'), 'Documents', 'NinjaTrader 8', 'e5n', 'logs', 'E5n_fills_MNQ_Sim101.csv')
BAND_ONLY_FROM = '2026-11-27'


def live_band_only():
    f = pd.read_csv(FILLS); f = f[~f.time_et.str.endswith(':00.000')]; f['day'] = f.time_et.str[:10]; f = f[f.day >= BAND_ONLY_FROM]
    s = np.where(f.action.str.contains('Buy'), 1, -1); f['usd'] = -s * f.quantity * f.price * 2.0 - f.quantity * 0.94
    return f.groupby('day').usd.sum()


def dd_of(X):
    c = np.cumsum(X, axis=1); return (np.maximum.accumulate(np.maximum(c, 0), axis=1) - c).max(axis=1)


def main():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR
    L.OUT = os.path.join(HERE, 'E5P_FORECAST.txt'); E.X.SIDE = lambda t: E.ORIG(t - 2.35 + 3.01)
    led = pd.read_csv(LEDGER); fw = led.band_usd.values; n = len(fw); live = live_band_only()
    rep = led.set_index('date').band_usd.reindex(live.index)
    say(); say("=" * 160); say(f"BAND LEG FORECAST FROM THE FORWARD RECORD  e5p_forecast.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  1 micro, 2.35 ticks + $0.94 a side; "
        f"21-session block bootstrap, {BL.N_PATHS:,} paths"); say("=" * 160)
    say(f"FORWARD RECORD: {n} sessions {led.date.iloc[0]} .. {led.date.iloc[-1]} (nightly replay, C# identical): band leg ${fw.sum():+,.0f}, {int((led.band_trips > 0).sum())} trades, "
        f"max DD ${L.mdd(fw):,.0f}, best day ${fw.max():+,.0f}, without the best day ${fw.sum() - fw.max():+,.0f}")
    say(f"   LIVE Sim101 fills since the band leg ran alone ({BAND_ONLY_FROM}): " + ', '.join(f"{d} ${v:+,.0f} (replay ${rep[d]:+,.0f})" for d, v in live.items())
        + f"; total ${live.sum():+,.0f} vs replay ${rep.sum():+,.0f}")
    eras = (('2013-19', M.keep & E.G_isA()), ('2019-26', M.keep & ~E.G_isA()), ('2013-26', M.keep))
    for era, sel in eras:
        u, w = E.arrays(M.band, sel); nt = (u != 0).astype(float)
        X, _ = BR.boot_paths(n, BL.N_PATHS, u, nt, seed=BL.SEED_REPORT); s = X.sum(1)
        tt = u.mean() / u.std() * np.sqrt(252)
        say(); say(f"ERA {era}: ${u.mean() * 252:,.0f}/yr per micro, Sharpe {tt:.2f}, {len(u)} sessions; the forward ${fw.sum():+,.0f} over {n} sessions sits at the "
            f"{(s < fw.sum()).mean():.0%} point of its range (median ${np.median(s):+,.0f}, 5% ${np.percentile(s, 5):+,.0f}, 95% ${np.percentile(s, 95):+,.0f})")
        say("   horizon      | chance ahead |      5% |     25% |  median |     75% |     95% | deepest drawdown median / 95% | longest wait for a new high (median / 95%)")
        for h, lab in ((21, '1 month'), (63, '3 months'), (126, '6 months'), (252, '1 year')):
            X, _ = BR.boot_paths(h, BL.N_PATHS, u, nt, seed=BL.SEED_REPORT); s = X.sum(1); d = dd_of(X)
            c = np.cumsum(X, axis=1); hi = np.maximum.accumulate(np.maximum(c, 0), axis=1); under = c < hi
            run = np.zeros(X.shape[0]); cur = np.zeros(X.shape[0])
            for t in range(h):
                cur = np.where(under[:, t], cur + 1, 0); run = np.maximum(run, cur)
            q = np.percentile(s, [5, 25, 50, 75, 95])
            say(f"   {lab:12s} | {(s > 0).mean():12.0%} | " + ' | '.join(f"${v:+7,.0f}" for v in q)
                + f" | ${np.median(d):6,.0f} / ${np.percentile(d, 95):6,.0f}             | {np.median(run):3.0f} / {np.percentile(run, 95):3.0f} sessions")
        X, _ = BR.boot_paths(252, BL.N_PATHS, u, nt, seed=BL.SEED_REPORT); mu = u.mean()
        say("   1 year if the edge is smaller than backtested: " + ' | '.join(
            f"{lab}: median ${np.median((X - k * mu).sum(1)):+,.0f}, ahead {((X - k * mu).sum(1) > 0).mean():.0%}" for lab, k in (('full', 0.0), ('three quarters', 0.25), ('half', 0.5), ('none', 1.0))))
    u, w = E.arrays(M.band, M.keep); fwt = fw.mean() / fw.std() * np.sqrt(n)
    say(); say(f"HOW MUCH THE FORWARD RECORD CHANGES THE ESTIMATE: forward t {fwt:+.2f} on {n} sessions; pooled with {len(u):,} backtest sessions it carries "
        f"{n / (n + len(u)):.1%} of the weight; backtest ${u.mean() * 252:,.0f}/yr -> pooled ${(u.sum() + fw.sum()) / (len(u) + n) * 252:,.0f}/yr. It is consistent with the backtest; it cannot confirm or refute it yet "
        f"(a {n}-session record has a 1-sigma range of about ${u.std() * np.sqrt(n):,.0f}).")
    E.X.SIDE = E.ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


if __name__ == '__main__':
    main()
