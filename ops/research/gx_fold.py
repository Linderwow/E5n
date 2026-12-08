r"""GX fold statistics for the selection-bias estimate (DB_PLAN amendment 10f) -> GX_RESULTS.txt
    python gx_fold.py run nq|mnqx [procs]    per-half sums for every rule
    python gx_fold.py report                 held-out retention
"""
import os, sys, time, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import gx_grid as G

OUT = os.path.join(HERE, 'GX_RESULTS.txt'); LINES = []


def say(s=''):
    print(s, flush=True); LINES.append(s)


def work(i_d):
    L = G.LIB; nF = L['F'].shape[0]; nH = L['Hf'].shape[0]; out = np.zeros((nF, nH, len(G.MODES), len(G.WINDOWS), 6, 4), np.float32); vi = L['vi']; h = len(vi) // 2
    for iw, (_, a, b) in enumerate(G.WINDOWS):
        Dw = np.asarray(L['D'][i_d][vi, a:b]); R = L['R'][iw]
        if not Dw.any(): continue
        for i_f in range(nF):
            for i_h in range(nH):
                ok = G.agree(L, i_f, i_h, Dw, a, b, vi)
                for im in range(len(G.MODES)):
                    X, _ = G.daily6(G.target(Dw, ok, im), R); X = X.astype(np.float64)
                    out[i_f, i_h, im, iw] = np.stack([X[:, :h].sum(1), (X[:, :h] ** 2).sum(1), X[:, h:].sum(1), (X[:, h:] ** 2).sum(1)], axis=1)
    return i_d, out


def run(nm, procs=None):
    import multiprocessing as mp
    t0 = time.time(); L = G.get(nm); nD = L['D'].shape[0]; procs = procs or max(1, min(26, (os.cpu_count() or 4) - 4))
    res = np.zeros((nD, L['F'].shape[0], L['Hf'].shape[0], len(G.MODES), len(G.WINDOWS), 6, 4), np.float32)
    with mp.Pool(procs, initializer=G.init, initargs=(nm,)) as pool:
        for i_d, out in pool.imap_unordered(work, range(nD)): res[i_d] = out
    np.save(os.path.join(G.GX, f'{nm}_fold.npy'), res); print(f"{nm}: fold sums saved, {time.time() - t0:.0f} s", flush=True)


def report():
    F = {}; N = {}; TR = {}
    for nm in ('nq', 'mnqx'):
        f = np.load(os.path.join(G.GX, f'{nm}_fold.npy')).astype(np.float64); n = int(np.load(os.path.join(G.GX, f'{nm}_valid.npy')).sum()); h = n // 2
        F[nm + '1'] = (f[..., 0], f[..., 1]); N[nm + '1'] = h; F[nm + '2'] = (f[..., 2], f[..., 3]); N[nm + '2'] = n - h
        r = np.load(os.path.join(G.GX, f'{nm}_res.npy')); TR[nm] = r[..., 3] * n / 252.0
    folds = ['nq1', 'nq2', 'mnqx1', 'mnqx2']; lab = {'nq1': 'NQ 2010-14', 'nq2': 'NQ 2015-19', 'mnqx1': 'MNQ 2019-23', 'mnqx2': 'MNQ 2023-26'}
    def t_of(keys):
        s = sum(F[k][0] for k in keys); q = sum(F[k][1] for k in keys); n = sum(N[k] for k in keys); mu = s / n; var = np.maximum(q / n - mu * mu, 1e-12)
        return mu, mu / np.sqrt(var) * math.sqrt(n)
    enough = (TR['nq'] >= 200) & (TR['mnqx'] >= 200)
    say(); say("=" * 170); say(f"GX SELECTION BIAS (amendment 10f)  gx_fold.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  every rule of the grid; a fold is half an era; selected on three folds, measured on the fourth"); say("=" * 170)
    say("   bar on 3 folds | held-out fold | rules selected | long-side share | in-sample $/yr | held-out $/yr | retention | held-out t mean / median | positive held out | held-out t >= 2")
    fair = {}
    for bar in (4.0, 4.5, 5.0):
        rets = []
        for ho in folds:
            ins = [k for k in folds if k != ho]; mu3, t3 = t_of(ins); sel = enough & (t3 >= bar)
            for k in ins: sel &= t_of([k])[1] >= 1.5
            muh, th = t_of([ho]); ns = int(sel.sum())
            if ns == 0: say(f"   {bar:14.1f} | {lab[ho]:13s} | {0:14d} |"); continue
            ret = float(muh[sel].mean() / mu3[sel].mean()); rets.append(ret); longs = float(sel[..., 0].sum() / ns)
            say(f"   {bar:14.1f} | {lab[ho]:13s} | {ns:14,d} | {longs:15.0%} | {mu3[sel].mean() * 252:+14,.0f} | {muh[sel].mean() * 252:+13,.0f} | {ret:9.0%} | {th[sel].mean():+11.2f} / {np.median(th[sel]):+6.2f}     | "
                f"{np.mean(muh[sel] > 0):17.0%} | {np.mean(th[sel] >= 2):15.0%}")
        fair[bar] = float(np.median(rets)) if rets else float('nan')
    say(f"FAIR-EDGE FACTOR (median retention of the 4 folds at 4.5): {fair[4.5]:.0%}  (at 4.0: {fair[4.0]:.0%}, at 5.0: {fair[5.0]:.0%})")
    with open(os.path.join(G.GX, 'fair.txt'), 'w') as fh: fh.write(f"{fair[4.5]:.4f}\n")
    with open(OUT, 'a', encoding='utf-8') as fh: fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else: report()
