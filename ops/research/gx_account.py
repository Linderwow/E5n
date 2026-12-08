r"""GX on Bulenox 50K accounts (DB_PLAN amendment 10e part B; an account policy, not a trial) -> GX_RESULTS.txt
    python gx_account.py
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import gx_grid as G, e5p_farm as F

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []; LIMIT = 7


def say(s=''):
    print(s, flush=True); LINES.append(s)


def mdd(u):
    c = np.cumsum(u); return float((np.maximum.accumulate(np.maximum(c, 0)) - c).max())


def main():
    t0 = time.time(); fair = float(open(os.path.join(G.GX, 'fair.txt')).read().strip()); mix = open(os.path.join(G.GX, 'mix.txt')).read().strip().split(',')
    S = F.series(2); eras = (('2013-19', 'nq'), ('2019-26', 'mnqx')); comp = {}
    for era, nm in eras:
        base, act = S[era]; u0, w0, n0 = F.usd(base); ua, wa, na = F.usd(act); comp[(era, 'band')] = ((u0, w0, n0), (ua, wa, na))
        df = pd.read_csv(os.path.join(G.GX, f'levers_daily_{nm}.csv'), index_col=0, parse_dates=True).reindex(base.index).fillna(0.0)
        for k in [c for c in df.columns if c.startswith('R') and '_' not in c]:
            x = (df[k].to_numpy(), df[k + '_w'].to_numpy(), (df[k + '_n'].to_numpy() > 0).astype(float)); comp[(era, k)] = (x, x)
    rules = sorted(k for e, k in comp if e == '2013-19' and k != 'band')
    best = max(rules, key=lambda k: comp[('2013-19', k)][0][0].mean() * 252 / mdd(comp[('2013-19', k)][0][0]))
    ports = [('band alone (reference)', ['band']), (f'{best} alone (best single rule)', [best]), (f'band + {best} (added, not registered)', ['band', best]), ('the part P mix: ' + ' + '.join(mix), mix)]
    say(); say("=" * 170); say(f"GX ON BULENOX 50K (amendment 10e part B)  gx_account.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  Option 2 rules and prices as in e5p_farm.py (evaluation ${F.EVAL:.0f}, activation ${F.ACT:.0f}, target "
        f"${F.P['target']:,.0f}, drawdown ${F.P['dd']:,.0f}, daily loss limit ${F.P['dll']:,.0f}, a trade every {F.P['idle']} sessions, three payouts then gone); {F.N_PATHS:,} paths; "
        f"FAIR = the new rules keep {fair:.0%} of their backtested edge (amendment 10f); the band leg as in the FARM"); say("=" * 170)
    scen = (('as backtested', 0.0, 0.0), ('fair', 0.0, 1 - fair), ('half of fair', 0.5, 1 - fair / 2))
    for lab, ks in ports:
        say(); say(f"##### {lab}  ({len(ks)} micro(s) a unit)")
        for era, nm in eras:
            u = sum(comp[(era, k)][0][0] for k in ks); yrs = len(u) / 252; tr = np.maximum.reduce([comp[(era, k)][1][2] for k in ks]); r = F.runs(tr > 0)
            say(f"   {era}: ${u.mean() * 252:+,.0f}/yr a unit, deepest drawdown ${mdd(u):,.0f}, worst day ${u.min():,.0f}, trades on {tr.mean():.0%} of sessions, runs of 5+ sessions without a trade {np.sum(r >= 5) / yrs:.1f} a year (longest {r.max()})")
        say("   era     | edge          | $/yr a unit | evaluation pass by units (micros): " + ' '.join(f"{q}u" for q in range(1, LIMIT // len(ks) + 1)) + " | best | $ per funded account | ONE LINE 24 months at 1 unit Master: net median | ahead | 10th pct | out of pocket 90th | Master ends: threshold / inactivity")
        for era, nm in eras:
            for sl, kb, kr in scen:
                ev = []; ma = []
                for k in ks:
                    kk = kb if k == 'band' else kr
                    for src, dst in ((comp[(era, k)][0], ev), (comp[(era, k)][1], ma)):
                        u, w, n = src; mu = u[n > 0].mean(); dst.append(F.haircut(u, w, n, kk, mu))
                e = (sum(x[0] for x in ev), sum(x[1] for x in ev), np.maximum.reduce([x[2] for x in ev])); m = (sum(x[0] for x in ma), sum(x[1] for x in ma), np.maximum.reduce([x[2] for x in ma]))
                X, W, NT = F.boot(F.ND, e); XM, WM, NTM = F.boot(F.ND, m); ps = []
                for q in range(1, LIMIT // len(ks) + 1):
                    F.Q_EVAL = q; ok, when = F.one_eval((X, W)); ps.append(ok.mean())
                qb = int(np.argmax(ps)) + 1; F.Q_EVAL = qb; sn = F.farm((X, W), (XM, WM, NTM), F.POLICIES[0][1], 1, True, True)[504]
                pay, end, third, npay = F.one_master((XM, WM, NTM), F.POLICIES[0][1], True, True)
                say(f"   {era} | {sl:13s} | {e[0].mean() * 252:+11,.0f} | {' '.join(f'{p:4.0%}' for p in ps):40s} | {qb}u   | ${F.EVAL / max(ps[qb - 1], 1e-9) + F.ACT:>8,.0f}           | "
                    f"${np.median(sn['net']):>+8,.0f}                                   | {np.mean(sn['net'] > 0):4.0%}  | ${np.percentile(sn['net'], 10):>+7,.0f} | ${np.percentile(sn['oop'], 90):>6,.0f}             | {np.mean(end == 1):4.0%} / {np.mean(end == 2):4.0%}")
    F.Q_EVAL = 7; say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
