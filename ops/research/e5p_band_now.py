r"""Band leg alone on Bulenox Option 2 (EOD drawdown + daily loss limit) at the real Tradovate commission ($0.94 a side): evaluation
odds by account size and contracts, then the Master account's payouts. Information for the user (2026-12-06), not a trial.
    python e5p_band_now.py [eras | option1 | policies | prices]
"""
import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import e5b_lab as L
import e5c_fast as C
import e5x_lab as X
import e5k_fair as K
import e5p_predict as PR
from e5b_lab import say

ORIG = X.SIDE
EVAL_FEE = 20
ACTIVATION = 150


def main():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR, masterscale as MS
    L.OUT = os.path.join(HERE, 'E5P_BAND_NOW.txt')
    say(); say("=" * 160)
    say(f"BAND LEG ALONE ON BULENOX OPTION 2  e5p_band_now.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  rules read 2026-12-06 (BULENOX_RULES_20261206.txt); 2019-26 sessions bootstrapped "
        f"in 21-session blocks, {BL.N_PATHS:,} paths; resets ${BL.RESET_FEE:.0f} with >= {BL.RESET_MIN_LEFT} sessions left (fee as read 2026-10-20)")
    say("=" * 160)
    for lab, tk in (('MEASURED live slippage 1.13 ticks + $0.94 commission (= 1.79 ticks at the research rate)', 1.79), ('ASSUMED 2.35 ticks + $0.94 (= 3.01 ticks)', 3.01), ('STRESS 4.5 ticks + $0.94 (= 5.16 ticks)', 5.16)):
        X.SIDE = lambda t, tk=tk: ORIG(t - 2.35 + tk)
        say(); say(f"COST {lab}")
        u1, w1 = K.day_arrays(M.band); say(f"   band leg, 1 micro, 2019-26: ${u1.mean() * 252:,.0f}/yr, worst day ${u1.min():,.0f}, max DD ${L.mdd(u1):,.0f}")
        say("   account | micros | pass a try | within 3 tries | median sessions to pass | resets a try | fees per pass")
        for acc in ('25K', '50K', '100K', '150K'):
            a = BR.SIZES[acc]
            for cb in (1, 2, 3, 4, 6, 8, 10):
                u, w = K.day_arrays(cb * M.band); nt = (u != 0).astype(float)
                X_, W_, _ = BL.paths(BL.N_WIN, u, w, nt, 1, BL.SEED_REPORT)
                ok, nres, when = PR.evaluation_t(BL, X_, W_, a['dd'], a['dll'], a['target']); p = ok.mean()
                fees = (a['qual'] + BL.RESET_FEE * nres.mean()) / p if p > 0 else np.inf
                say(f"   {acc:7s} | {cb:6d} | {p * 100:9.0f}% | {(1 - (1 - p) ** 3) * 100:13.0f}% | {np.median(when[ok]) if ok.any() else float('nan'):23.0f} | {nres.mean():12.2f} | ${fees:,.0f}")
        say("   MASTER 50K (2 years): sizing | any payout | lost before 1st | payouts 2 yrs avg / 25% / median / 75% | open 1 yr / 2 yrs")
        a = BR.SIZES['50K']
        for nm, cb, rule in (('band 1 fixed', 1, lambda cu: np.full(cu.shape, 1.0)), ('band 2 fixed', 2, lambda cu: np.full(cu.shape, 1.0)),
                             ('band 1 per $2,500 cushion, max 4', 1, lambda cu: np.clip(np.floor(cu / 2500), 1, 4)), ('band 1 per $3,000 cushion, max 6', 1, lambda cu: np.clip(np.floor(cu / 3000), 1, 6))):
            u, w = K.day_arrays(cb * M.band); nt = (u != 0).astype(float); X_, W_, NT = BL.paths(BL.N_FUNDED, u, w, nt, 1, BL.SEED_REPORT)
            pay, ou, mic = MS.master_dyn(X_, W_, NT, a, rule); tot = pay.sum(1); got = tot > 0
            q25, q50, q75 = np.percentile(tot, [25, 50, 75])
            say(f"   {nm:34s} | {got.mean() * 100:9.0f}% | {np.mean(~got & (ou < BL.N_FUNDED)) * 100:14.0f}% | ${tot.mean():7,.0f} / ${q25:7,.0f} / ${q50:7,.0f} / ${q75:7,.0f} | {np.mean(ou > 251) * 100:5.0f}% / {np.mean(ou > 503) * 100:4.0f}%")
    X.SIDE = ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


def arrays(net, sel):
    M = C.M; c1 = X.SIDE(2.35) * L.U; tr = np.abs(np.diff(np.c_[np.zeros(M.n), net], axis=1))
    cum = np.cumsum(net * M.dpx, axis=1) / M.o930[:, None] * L.U - c1 * np.cumsum(tr, axis=1)
    close = cum[:, -1] - c1 * np.abs(net[:, -1]); worst = np.minimum(np.minimum(cum.min(axis=1), close), 0.0)
    return close[sel], worst[sel]


def eras():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR, masterscale as MS
    L.OUT = os.path.join(HERE, 'E5P_BAND_NOW.txt'); X.SIDE = lambda t: ORIG(t - 2.35 + 3.01)
    say(); say("=" * 160); say(f"ERA CHECK + 25K MASTER  e5p_band_now.py eras  {pd.Timestamp.now():%Y-%m-%d %H:%M}  cost 2.35 ticks + $0.94; same engine, sessions drawn from one era at a time"); say("=" * 160)
    A_ = M.keep & G_isA(); B_ = M.keep & ~G_isA()
    for lab, sel in (('2013-19 (NQ, weaker band years)', A_), ('2019-26 (MNQ)', B_)):
        u1, w1 = arrays(M.band, sel); say(); say(f"ERA {lab}: band 1 micro ${u1.mean() * 252:,.0f}/yr, max DD ${L.mdd(u1):,.0f}, worst day ${u1.min():,.0f}, {len(u1)} sessions")
        for acc, sizes in (('25K', (2, 3, 4)), ('50K', (4, 6, 8))):
            a = BR.SIZES[acc]
            for cb in sizes:
                u, w = arrays(cb * M.band, sel); nt = (u != 0).astype(float); X_, W_, _ = BL.paths(BL.N_WIN, u, w, nt, 1, BL.SEED_REPORT)
                ok, nres, when = PR.evaluation_t(BL, X_, W_, a['dd'], a['dll'], a['target']); p = ok.mean(); fees = (a['qual'] + BL.RESET_FEE * nres.mean()) / p if p > 0 else np.inf
                say(f"   evaluation {acc} band {cb}: pass a try {p:4.0%}, within 3 tries {1 - (1 - p) ** 3:4.0%}, median sessions {np.median(when[ok]) if ok.any() else float('nan'):3.0f}, fees per pass ${fees:,.0f}")
        for acc in ('25K', '50K'):
            a = BR.SIZES[acc]
            for nm, cb, rule in (('band 1 fixed', 1, lambda cu: np.full(cu.shape, 1.0)), ('band 1 per $2,500 cushion, max 4', 1, lambda cu: np.clip(np.floor(cu / 2500), 1, 4))):
                u, w = arrays(cb * M.band, sel); nt = (u != 0).astype(float); X_, W_, NT = BL.paths(BL.N_FUNDED, u, w, nt, 1, BL.SEED_REPORT)
                pay, ou, mic = MS.master_dyn(X_, W_, NT, a, rule); tot = pay.sum(1); got = tot > 0; q25, q50, q75 = np.percentile(tot, [25, 50, 75])
                say(f"   MASTER {acc} {nm:34s}: any payout {got.mean():4.0%}, 2-yr payouts avg ${tot.mean():,.0f} / 25% ${q25:,.0f} / median ${q50:,.0f} / 75% ${q75:,.0f}, open 1 yr {np.mean(ou > 251):4.0%}")
    X.SIDE = ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


def arrays3(net, sel):
    M = C.M; c1 = X.SIDE(2.35) * L.U; tr = np.abs(np.diff(np.c_[np.zeros(M.n), net], axis=1))
    cum = np.cumsum(net * M.dpx, axis=1) / M.o930[:, None] * L.U - c1 * np.cumsum(tr, axis=1)
    close = cum[:, -1] - c1 * np.abs(net[:, -1]); worst = np.minimum(np.minimum(cum.min(axis=1), close), 0.0); best = np.maximum(cum.max(axis=1), 0.0)
    return close[sel], worst[sel], best[sel]


def option1():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR
    L.OUT = os.path.join(HERE, 'E5P_BAND_NOW.txt'); X.SIDE = lambda t: ORIG(t - 2.35 + 3.01)
    say(); say("=" * 160); say(f"OPTION 1 (TRAILING ON THE INTRADAY HIGH, OPEN PROFIT INCLUDED, NO DAILY LOSS LIMIT) vs OPTION 2  e5p_band_now.py option1  {pd.Timestamp.now():%Y-%m-%d %H:%M}  cost 2.35 ticks + $0.94")
    say("   bounds: PESSIMISTIC = the day's low comes after its high; OPTIMISTIC = the low comes first (the high of the day raises the threshold only after)"); say("=" * 160)
    for era, sel in (('2013-19', M.keep & G_isA()), ('2019-26', M.keep & ~G_isA())):
        for acc, sizes in (('25K', (2, 3, 4)), ('50K', (4, 6, 8))):
            a = BR.SIZES[acc]
            for cb in sizes:
                u, w, b = arrays3(cb * M.band, sel); nt = (u != 0).astype(float)
                Xc, _ = BR.boot_paths(BL.N_WIN, BL.N_PATHS, u, nt, seed=BL.SEED_REPORT); Wc, _ = BR.boot_paths(BL.N_WIN, BL.N_PATHS, w, nt, seed=BL.SEED_REPORT); Bc, _ = BR.boot_paths(BL.N_WIN, BL.N_PATHS, b, nt, seed=BL.SEED_REPORT)
                res = []
                for pess in (True, False):
                    bal = np.zeros(BL.N_PATHS); hi = np.zeros(BL.N_PATHS); alive = np.ones(BL.N_PATHS, bool); ok = np.zeros(BL.N_PATHS, bool)
                    for t in range(Xc.shape[1]):
                        h2 = np.maximum(hi, bal + Bc[:, t]); thr = (h2 if pess else hi) - a['dd']
                        br = alive & (bal + Wc[:, t] < thr); bal = np.where(alive & ~br, bal + Xc[:, t], bal); alive &= ~br
                        hi = np.where(alive, h2, hi); hit = alive & (bal >= a['target']); ok |= hit; alive &= ~hit
                    res.append(ok.mean())
                bal = np.zeros(BL.N_PATHS); hi = np.zeros(BL.N_PATHS); alive = np.ones(BL.N_PATHS, bool); ok2 = np.zeros(BL.N_PATHS, bool)
                for t in range(Xc.shape[1]):
                    x_, w_ = BL.day(Xc[:, t], Wc[:, t], a['dll']); br = alive & (bal + w_ < hi - a['dd'])
                    bal = np.where(alive & ~br, bal + x_, bal); alive &= ~br; hi = np.where(alive, np.maximum(hi, bal), hi)
                    hit = alive & (bal >= a['target']); ok2 |= hit; alive &= ~hit
                say(f"   {era} {acc} band {cb}: Option 1 pass a try {res[0]:4.0%} (pessimistic) .. {res[1]:4.0%} (optimistic) | Option 2 (EOD + daily loss limit) {ok2.mean():4.0%}   (no resets in either)")
    X.SIDE = ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


def eval_policy(BL, a, u1, w1, nt, size_of, own_stop=None):
    Xc, _ = BL.BR.boot_paths(BL.N_WIN, BL.N_PATHS, u1, nt, seed=BL.SEED_REPORT); Wc, _ = BL.BR.boot_paths(BL.N_WIN, BL.N_PATHS, w1, nt, seed=BL.SEED_REPORT)
    n_p, n_d = Xc.shape; bal = np.zeros(n_p); hi = np.zeros(n_p); alive = np.ones(n_p, bool); ok = np.zeros(n_p, bool); nres = np.zeros(n_p)
    for t in range(n_d):
        m = size_of(bal); x = Xc[:, t] * m; w = Wc[:, t] * m
        if own_stop is not None:
            hit = w <= -own_stop; x = np.where(hit, -own_stop, x); w = np.maximum(w, -own_stop)
        x, w = BL.day(x, w, a['dll'])
        br = alive & (bal + w < hi - a['dd']); bal = np.where(alive & ~br, bal + x, bal)
        rs = br & ((n_d - 1 - t) >= BL.RESET_MIN_LEFT); nres += rs; bal[rs] = 0.0; hi[rs] = 0.0; br &= ~rs; alive &= ~br
        hi = np.where(alive, np.maximum(hi, bal), hi); hit = alive & (bal >= a['target']); ok |= hit; alive &= ~hit
    return ok.mean(), nres.mean()


def policies():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR
    L.OUT = os.path.join(HERE, 'E5P_BAND_NOW.txt'); X.SIDE = lambda t: ORIG(t - 2.35 + 3.01); a = BR.SIZES['50K']
    say(); say("=" * 160); say(f"EVALUATION SIZING POLICIES (account policies, not trials)  e5p_band_now.py policies  {pd.Timestamp.now():%Y-%m-%d %H:%M}  50K Option 2, band leg, 2.35 ticks + $0.94, resets $78"); say("=" * 160)
    P = (('P0 8 micros fixed', lambda b: 8.0, None), ('P0b 6 micros fixed', lambda b: 6.0, None),
         ('P1 8 micros, 4 once up $1,500', lambda b: np.where(b >= 1500, 4.0, 8.0), None),
         ('P2 8 micros, own daily stop -$700', lambda b: 8.0, 700.0),
         ('P3 6 micros, 8 once up $1,000', lambda b: np.where(b >= 1000, 8.0, 6.0), None))
    for era, sel in (('2013-19', M.keep & G_isA()), ('2019-26', M.keep & ~G_isA())):
        u1, w1 = arrays(M.band, sel); nt = (u1 != 0).astype(float)
        for nm, f, st in P:
            p, r = eval_policy(BL, a, u1, w1, nt, f, st); fees = (a['qual'] + BL.RESET_FEE * r) / p if p > 0 else np.inf
            say(f"   {era} {nm:36s}: pass a try {p:4.0%}, within 3 tries {1 - (1 - p) ** 3:4.0%}, resets a try {r:.2f}, fees per pass ${fees:,.0f}")
    X.SIDE = ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


def prices():
    t0 = time.time(); C.load(); M = C.M; sys.path.insert(0, L.TR.RESEARCH)
    import biglever as BL, bulenox_routes as BR
    L.OUT = os.path.join(HERE, 'E5P_BAND_NOW.txt'); X.SIDE = lambda t: ORIG(t - 2.35 + 3.01); a = BR.SIZES['50K']; keep = BL.RESET_MIN_LEFT; BL.RESET_MIN_LEFT = 10 ** 6
    say(); say("=" * 160); say(f"AT THE USER'S PRICES  e5p_band_now.py prices  {pd.Timestamp.now():%Y-%m-%d %H:%M}  50K Option 2, band leg, 2.35 ticks + $0.94; evaluation ${EVAL_FEE} each, "
        f"activation ${ACTIVATION} (his statement 2026-12-06); no resets: a new ${EVAL_FEE} evaluation replaces a reset and restarts the 30-day clock"); say("=" * 160)
    for era, sel in (('2013-19', M.keep & G_isA()), ('2019-26', M.keep & ~G_isA())):
        for cb in (4, 6, 7, 8, 10, 12):
            u, w = arrays(cb * M.band, sel); nt = (u != 0).astype(float); X_, W_, _ = BL.paths(BL.N_WIN, u, w, nt, 1, BL.SEED_REPORT)
            ok, nres, when = PR.evaluation_t(BL, X_, W_, a['dd'], a['dll'], a['target']); p = ok.mean()
            say(f"   {era} 50K band {cb:2d}: pass per ${EVAL_FEE} evaluation {p:4.0%}, within 3 evaluations {1 - (1 - p) ** 3:4.0%}, within 5 {1 - (1 - p) ** 5:4.0%}, "
                f"median sessions to pass {np.median(when[ok]) if ok.any() else float('nan'):3.0f}, evaluations per pass {1 / p:4.2f}, cost per funded account ${EVAL_FEE / p + ACTIVATION:,.0f}")
    BL.RESET_MIN_LEFT = keep; X.SIDE = ORIG; say(f"run {time.time() - t0:.0f} s"); L.flush()


def G_isA():
    return np.asarray(L.G.isA)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'eras': eras()
    elif len(sys.argv) > 1 and sys.argv[1] == 'option1': option1()
    elif len(sys.argv) > 1 and sys.argv[1] == 'policies': policies()
    elif len(sys.argv) > 1 and sys.argv[1] == 'prices': prices()
    else: main()
