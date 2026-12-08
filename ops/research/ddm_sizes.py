r"""DDM amendment 1 (DDM_PLAN.txt): the Bulenox account size as the drawdown lever for the band leg -> DDM_RESULTS.txt
    python ddm_sizes.py
"""
import os, sys, time, ctypes
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
if '-h' in sys.argv or '--help' in sys.argv: print(__doc__); sys.exit(0)
import numpy as np, pandas as pd
import e5p_farm as F

OUT = os.path.join(HERE, 'DDM_RESULTS.txt'); LINES = []
SIZES = (('25K', 1500.0, 1500.0, 500.0, 1000.0, 1600.0, 143.0, 145.0), ('50K', 3000.0, 2500.0, 1100.0, 1500.0, 2600.0, 148.0, 175.0),
         ('100K', 6000.0, 3000.0, 2200.0, 1750.0, 3100.0, 248.0, 215.0), ('150K', 9000.0, 4500.0, 3300.0, 2000.0, 4600.0, 498.0, 325.0))
HIS = {'50K': (20.0, 150.0)}


def say(s=''):
    print(s, flush=True); LINES.append(s)


def main():
    t0 = time.time(); S = F.series(2); keep = (dict(F.P), F.EVAL, F.ACT, F.Q_EVAL); ref = {}
    say(); say("=" * 200); say(f"DDM AMENDMENT 1  ACCOUNT SIZE AS THE DRAWDOWN LEVER  ddm_sizes.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  band leg alone, evaluation on the plain leg, Master with the fallback after 2 quiet sessions; "
        f"rules as published 2026-12-08; {F.N_PATHS:,} paths x {F.ND} sessions; an account policy, not a trial"); say("=" * 200)
    for era in ('2013-19', '2019-26'):
        base, act = S[era]; u0, w0, n0 = F.usd(base); ua, wa, na = F.usd(act); mu = u0[n0 > 0].mean(); strict = bool(F.runs(na > 0).max() >= 5)
        for elab, kk in (('full edge', 0.0), ('half edge', 0.5)):
            EV = F.boot(F.ND, F.haircut(u0, w0, n0, kk, mu))[:2]; MA = F.boot(F.ND, F.haircut(ua, wa, na, kk, mu))
            say(); say(f"##### {era}, {elab}")
            say("   size  allowance | evaluation: best micros, pass | Master micros | lost to drawdown | any payout | 3 payouts | payouts median / mean | first payout (median session) | "
                "LINE 24 months net median, ahead, out of pocket 90th: list prices | his 50K prices | fees a funded account may cost to match the 50K line at his prices")
            for nm, target, dd, dll, cap, reserve, act_fee, eval_fee in SIZES:
                F.P.update(target=target, dd=dd, dll=dll, cap=cap, reserve=reserve); best = (0.0, 1)
                for q in range(1, 31):
                    F.Q_EVAL = q; ok, when = F.one_eval(EV); best = max(best, (float(ok.mean()), q))
                pe, q = best; F.Q_EVAL = q
                for mic in ((1, 2) if nm == '150K' else (1,)):
                    rule = F.POLICIES[mic - 1][1]; pay, end, third, npay = F.one_master(MA, rule, strict, True); tot = pay.sum(1); has = tot > 0
                    first = np.where(has, (pay > 0).argmax(1) + 1, 0)
                    F.EVAL, F.ACT = eval_fee, act_fee; ln = F.farm(EV, MA, rule, 1, strict, True)[504]; txt_his = '      -      '; txt_match = '      -      '
                    F.EVAL, F.ACT = 0.0, 0.0; free = F.farm(EV, MA, rule, 1, strict, True)[504]; n_acc = np.mean(free['act'])
                    if nm in HIS:
                        F.EVAL, F.ACT = HIS[nm]; h = F.farm(EV, MA, rule, 1, strict, True)[504]; ref[(era, elab)] = float(np.median(h['net']))
                        txt_his = f"${np.median(h['net']):>+6,.0f} {np.mean(h['net'] > 0):4.0%} ${np.percentile(h['oop'], 90):>5,.0f}"
                    elif (era, elab) in ref:
                        room = (np.median(free['net']) - ref[(era, elab)]) / max(n_acc, 1e-9); txt_match = f"${room:>+6,.0f} ({n_acc:.1f} accounts)"
                    say(f"   {nm:5s} ${dd:>5,.0f}    | {q:2d} micros, {pe:4.0%}             | {mic}             | {np.mean(end == 1):4.0%}             | {has.mean():4.0%}       | {np.mean(npay >= 3):4.0%}      | "
                        f"${np.median(tot):>6,.0f} / ${tot.mean():>6,.0f}     | {np.median(first[has]) if has.any() else float('nan'):5.0f}                         | "
                        f"${np.median(ln['net']):>+6,.0f} {np.mean(ln['net'] > 0):4.0%} ${np.percentile(ln['oop'], 90):>5,.0f}                          | {txt_his} | {txt_match}")
            F.P.clear(); F.P.update(keep[0]); F.EVAL, F.ACT, F.Q_EVAL = keep[1:]
    say(f"run {time.time() - t0:.0f} s")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


if __name__ == '__main__':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40); main()
