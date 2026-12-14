import os, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np
import e5p_farm as F

OUT = os.path.join(HERE, 'BRAIN_RESULTS.txt'); LINES = []; MARK = 'BRAIN BOTTOM LINE'
SEED, BLOCK, PATHS, REPS, KMAX = 20261213, 21, 20000, 1000, 10000
WINDOWS = (21, 63, 126, 252, 504, 1008, 2520)
FIELDS = (10, 100, 1000, 10000)


def say(s=''):
    print(s, flush=True); LINES.append(s)


def days():
    out = {}
    for era, (base, _) in F.series(2).items():
        gross = (base.points / base.open930 * 2 * F.PREF).values.astype(float); cost = (base.sides * F.SIDE).values.astype(float)
        out[era] = (gross, cost)
    return out


def stats(net):
    n = len(net); m = net.mean(); s = net.std(ddof=1)
    return n, m, s, m / s * np.sqrt(252), m / s * np.sqrt(n)


def paths(n_src, length, count, rng):
    nb = -(-length // BLOCK); starts = rng.integers(0, n_src - BLOCK, (count, nb))
    return (starts[:, :, None] + np.arange(BLOCK)).reshape(count, -1)[:, :length]


def proof(net, rng):
    say('B  HOW LONG UNTIL FEEDBACK PROVES A REAL EDGE (the band rules, %d block-bootstrap paths of their own days)' % PATHS)
    say('   sessions  months | full edge: proven (t >= 2)  losing so far | half edge: proven  losing so far')
    idx = paths(len(net), max(WINDOWS), PATHS, rng)
    for label, x in (('full', net), ('half', net - 0.5 * net.mean())):
        p = x[idx]; cs = np.cumsum(p, axis=1); cq = np.cumsum(p * p, axis=1); row = []
        for n in WINDOWS:
            m = cs[:, n - 1] / n; v = np.maximum(cq[:, n - 1] / n - m * m, 1e-12) * n / (n - 1); t = m / np.sqrt(v) * np.sqrt(n)
            row.append(((t >= 2.0).mean(), (cs[:, n - 1] < 0).mean()))
        if label == 'full': full = row
        else: half = row
    for n, a, b in zip(WINDOWS, full, half):
        say('   %8d  %6.0f | %24.0f%%  %12.0f%% | %16.0f%%  %12.0f%%' % (n, n / 21, 100 * a[0], 100 * a[1], 100 * b[0], 100 * b[1]))
    say()


def race(gross, cost, rng):
    net = gross - cost
    say('C  A RACE OF ENGINES: the band rules against K engines with NO skill (each trades when the band rules trade, picks long or')
    say('   short by coin flip, pays the same cost). The leader after N sessions is promoted and traded for the next N sessions.')
    say('   %d races a row; $ a year a micro at MNQ %s.' % (REPS, format(int(F.PREF), ',')))
    say('   sessions  engines | band rules win the race  their median place | leader in the race $/yr  leader afterwards $/yr | band rules afterwards $/yr')
    for n in WINDOWS:
        acc = {k: dict(win=0, place=[], lead=[], after=[]) for k in FIELDS}; real_after = []
        for r in range(REPS):
            ix = paths(len(net), 2 * n, 1, rng)[0]; g = gross[ix].astype(np.float32); c = cost[ix]
            sg = rng.integers(0, 2, (KMAX, 2 * n), dtype=np.int8).astype(np.float32) * 2 - 1
            sel = sg[:, :n] @ g[:n] - c[:n].sum(); fwd = sg[:, n:] @ g[n:] - c[n:].sum()
            rs = net[ix[:n]].sum(); rf = net[ix[n:]].sum(); real_after.append(rf)
            for k in FIELDS:
                j = int(np.argmax(sel[:k])); top = float(sel[j]); a = acc[k]
                won = rs > top; a['win'] += won; a['place'].append(1 + int((sel[:k] > rs).sum()))
                a['lead'].append(max(top, rs)); a['after'].append(rf if won else float(fwd[j]))
        yr = 252.0 / n
        for k in FIELDS:
            a = acc[k]
            say('   %8d  %7d | %22.0f%%  %18.0f | %22s  %22s | %s' % (n, k, 100 * a['win'] / REPS, np.median(a['place']),
                format(int(round(np.mean(a['lead']) * yr)), '+,'), format(int(round(np.mean(a['after']) * yr)), '+,'),
                format(int(round(np.mean(real_after) * yr)), '+,')))
    say()


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED); d = days()
    say('BRAIN  WHAT A SELF-IMPROVING TRADING BRAIN CAN LEARN FROM THE DATA ON THIS PC  brain_sim.py  %s' % time.strftime('%Y-%m-%d %H:%M'))
    say('A projection on the band rules\' own days, not a trial: no rule is tested, the trial count does not change.')
    say('$ a micro at MNQ %s, cost %.2f ticks + $%.2f a side; blocks of %d sessions; seed %d.' % (format(int(F.PREF), ','), 2.35, 0.94, BLOCK, SEED))
    say()
    say('A  THE ONE EDGE THAT HAS PASSED ITS HISTORICAL TESTS (band rules, live rules, 1 micro)')
    say('   era        sessions  $/session   sd $   $/year  Sharpe      t')
    G, C = [], []
    for era, (g, c) in d.items():
        n, m, s, sh, t = stats(g - c); G.append(g); C.append(c)
        say('   %-9s  %8d  %9.2f  %5.0f  %7s  %6.2f  %5.2f' % (era, n, m, s, format(int(round(m * 252)), ','), sh, t))
    g = np.concatenate(G); c = np.concatenate(C); n, m, s, sh, t = stats(g - c)
    say('   %-9s  %8d  %9.2f  %5.0f  %7s  %6.2f  %5.2f' % ('both', n, m, s, format(int(round(m * 252)), ','), sh, t))
    say('   new sessions a year: 252 (21 a month). Nothing makes them arrive faster.')
    say()
    proof(g - c, rng); race(g, c, rng)
    say('run time %.0f s' % (time.time() - t0)); keep = []
    if os.path.exists(OUT):
        old = open(OUT, encoding='utf-8').read().split('\n'); k = next((i for i, s in enumerate(old) if s.startswith(MARK)), None)
        if k is not None: keep = [''] + old[k:]
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f: f.write('\n'.join(LINES + keep).rstrip('\n') + '\n')


if __name__ == '__main__':
    main()
