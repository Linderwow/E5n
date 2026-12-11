import os, sys, subprocess, csv

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, 'parity_test', 'E5nParity.exe'); DATA = os.path.join(HERE, 'data'); NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
NONE, LIVE, PAPER_EXIT = 0, 1, 2

CASES = [
    ('normal start, both flat', 0, 0, 1, [
        ((0, 0, 1, 0), dict(action=NONE, close=0, paper=0, carry=0, settled=1, mismatch=0, managed=0, events='', alarms='')),
        ((0, -1, 1, 0), dict(action=LIVE, close=0, events='')),
        ((-1, -1, 1, -1), dict(action=NONE, managed=-1, events='')),
        ((-1, 0, 1, -1), dict(action=LIVE, close=0)),
        ((0, 0, 1, 0), dict(action=NONE, managed=0, events=''))]),
    ('2026-12-10: switched off while short 1, on again 6 s later', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(action=NONE, close=0, paper=1, carry=-1, settled=1, mismatch=0, managed=-1, events='carry', alarms='')),
        ((-1, -1, 1, -1), dict(action=NONE, close=0, paper=1, carry=-1, mismatch=0, events='')),
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, paper=1, carry=0, mismatch=0, expect=0, events='carry_close', alarms='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, paper=0, carry=0, mismatch=0, managed=0, events='')),
        ((0, 1, 1, 0), dict(action=LIVE, close=0, events=''))]),
    ('same restart without a saved position (power cut)', -1, 0, 1, [
        ((-1, -1, 1, -1), dict(action=NONE, paper=1, carry=-1, mismatch=0, events='carry')),
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, events='carry_close'))]),
    ('late start: rules long, account flat', 1, 0, 1, [
        ((1, 1, 1, 0), dict(action=NONE, close=0, paper=1, carry=0, settled=1, mismatch=0, managed=0, events='paper', alarms='')),
        ((1, 1, 1, 0), dict(action=NONE, events='')),
        ((1, 0, 1, 0), dict(action=PAPER_EXIT, close=0, events='')),
        ((0, 0, 1, 0), dict(action=NONE, paper=0, mismatch=0, events='')),
        ((0, -1, 1, 0), dict(action=LIVE, close=0))]),
    ('2026-12-09: switched off while long 1, on again after the rules had left the trade', 0, 1, 1, [
        ((0, 0, 1, 1), dict(action=NONE, close=1, paper=0, carry=0, settled=1, mismatch=0, events='orphan_close', alarms='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, mismatch=0, events='')),
        ((0, 1, 1, 0), dict(action=LIVE, close=0))]),
    ('leftover closed while a new entry on the other side is due on the same bar', 0, 1, 1, [
        ((0, -1, 1, 1), dict(action=NONE, close=1, events='orphan_close')),
        ((0, -1, 1, 0), dict(action=LIVE, close=0, mismatch=0, events=''))]),
    ('leftover closed while an entry on the same side is due: closed first, entered on the next bar', 0, -1, 1, [
        ((0, -1, 1, -1), dict(action=NONE, close=-1, events='orphan_close')),
        ((0, -1, 1, 0), dict(action=LIVE, close=0, mismatch=0, events=''))]),
    ('account holds a position E5n never had', 0, 0, 1, [
        ((0, 0, 1, 1), dict(action=NONE, close=0, settled=1, mismatch=1, events='account_mismatch', alarms='account_mismatch')),
        ((0, -1, 1, 1), dict(action=NONE, close=0, mismatch=1, events='')),
        ((0, -1, 1, 0), dict(action=LIVE, close=0, mismatch=0, events='account_match', alarms=''))]),
    ('rules short 1, account long 2 that E5n never had', -1, 0, 1, [
        ((-1, -1, 1, 2), dict(action=NONE, close=0, paper=1, carry=0, mismatch=1, expect=0, events='paper+account_mismatch', alarms='account_mismatch')),
        ((-1, 0, 1, 2), dict(action=PAPER_EXIT, close=0, events='')),
        ((0, 0, 1, 2), dict(action=NONE, close=0, paper=0, mismatch=1, events='')),
        ((0, 1, 1, 2), dict(action=NONE, close=0)),
        ((0, 1, 1, 0), dict(action=LIVE, mismatch=0, events='account_match'))]),
    ('kept position closed by hand before the trade ends', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, -1, 1, 0), dict(action=NONE, close=0, paper=1, carry=-1, mismatch=1, events='account_mismatch', alarms='')),
        ((-1, 0, 1, 0), dict(action=PAPER_EXIT, close=0, carry=-1, events='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, paper=0, carry=0, mismatch=0, events='carry_gone+account_match', alarms='')),
        ((0, 1, 1, 0), dict(action=LIVE, close=0))]),
    ('account reads flat for one bar while E5n keeps the position', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, -1, 1, 0), dict(action=NONE, close=0, carry=-1, mismatch=1, events='account_mismatch', alarms='')),
        ((-1, -1, 1, -1), dict(action=NONE, close=0, carry=-1, mismatch=0, events='account_match')),
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, carry=0, events='carry_close'))]),
    ('account changed by hand while E5n keeps the position', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, -1, 1, -2), dict(action=NONE, close=0, carry=-1, mismatch=1, expect=-1, events='account_mismatch', alarms='account_mismatch')),
        ((-1, 0, 1, -2), dict(action=PAPER_EXIT, close=0, carry=-1, events='')),
        ((0, 0, 1, -2), dict(action=NONE, close=0, paper=0, carry=0, mismatch=1, events='carry_left', alarms='carry_left'))]),
    ('account wrong on the exit bar, right on the next: closed then', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, 0, 0, 0), dict(action=PAPER_EXIT, close=0, carry=-1, events='')),
        ((0, 0, 1, -1), dict(action=NONE, close=-1, paper=0, carry=0, events='carry_close', alarms='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, mismatch=0, events=''))]),
    ('trade ends while the account is not readable', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, 0, 0, 0), dict(action=PAPER_EXIT, close=0, carry=-1)),
        ((0, 0, 0, 0), dict(action=NONE, close=0, paper=0, carry=0, events='carry_left', alarms='carry_left'))]),
    ('rules reverse while E5n keeps the position', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, 1, 1, -1), dict(action=PAPER_EXIT, close=-1, carry=0, events='carry_close')),
        ((0, 1, 1, 0), dict(action=LIVE, close=0, paper=0, mismatch=0, events=''))]),
    ('size change with the same side leaves the kept position alone', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((-1, -2, 1, -1), dict(action=NONE, close=0, carry=-1, mismatch=0, events=''))]),
    ('paper position ended by the session-close backup', -1, -1, 1, [
        ((-1, -1, 1, -1), dict(carry=-1, events='carry')),
        ((0, 0, 1, -1), dict(action=NONE, close=-1, paper=0, carry=0, mismatch=0, events='carry_close', alarms='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, mismatch=0, events=''))]),
    ('paper exit still not filled: no second exit, no second close', -1, -1, 1, [
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, carry=0, events='carry+carry_close')),
        ((-1, 0, 1, 0), dict(action=NONE, close=0, paper=1, carry=0, mismatch=0, events='')),
        ((-1, 0, 1, 0), dict(action=NONE, close=0, paper=1, events='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, paper=0, mismatch=0, events=''))]),
    ('paper position crosses to the other side: no orders', -1, 0, 1, [
        ((-1, -1, 1, 0), dict(action=NONE, paper=1, events='paper')),
        ((1, 0, 1, 0), dict(action=NONE, close=0, paper=0, mismatch=1, events='account_mismatch', alarms='')),
        ((1, -1, 1, 0), dict(action=NONE, close=0))]),
    ('funded size: account short 2 that E5n had, rules short 1', -1, -2, 1, [
        ((-1, -1, 1, -2), dict(action=NONE, paper=1, carry=-2, mismatch=0, managed=-2, events='carry')),
        ((-1, 0, 1, -2), dict(action=PAPER_EXIT, close=-2, carry=0, events='carry_close'))]),
    ('other size without a saved position is not taken over', -1, 0, 1, [
        ((-1, -1, 1, -2), dict(action=NONE, close=0, paper=1, carry=0, mismatch=1, events='paper+account_mismatch', alarms='account_mismatch'))]),
    ('saved long 1 still in the account, rules now short', -1, 1, 1, [
        ((-1, -1, 1, 1), dict(action=NONE, close=1, paper=1, carry=0, mismatch=0, events='paper+orphan_close', alarms='')),
        ((-1, -1, 1, 0), dict(action=NONE, close=0, paper=1, mismatch=0, events='')),
        ((-1, 0, 1, 0), dict(action=PAPER_EXIT, close=0))]),
    ('account not readable for three bars: no orders, then on paper', -1, -1, 1, [
        ((-1, -1, 0, 0), dict(action=NONE, close=0, paper=1, carry=0, settled=0, mismatch=0, events='', alarms='')),
        ((-1, 0, 0, 0), dict(action=NONE, close=0, settled=0, events='')),
        ((-1, 0, 0, 0), dict(action=PAPER_EXIT, close=0, settled=1, events='paper'))]),
    ('account not readable on the first bar, the position shows on the second', -1, -1, 1, [
        ((-1, -1, 0, 0), dict(action=NONE, close=0, settled=0, events='')),
        ((-1, -1, 1, -1), dict(action=NONE, close=0, carry=-1, settled=1, events='carry')),
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, events='carry_close'))]),
    ('saved position, account reads flat on the first bar and shows it on the second', -1, -1, 1, [
        ((-1, -1, 1, 0), dict(action=NONE, close=0, carry=0, settled=0, mismatch=0, events='')),
        ((-1, -1, 1, -1), dict(action=NONE, close=0, carry=-1, settled=1, mismatch=0, events='carry'))]),
    ('saved position, account flat for good: three bars without orders, then live', 0, 1, 1, [
        ((0, 1, 1, 0), dict(action=NONE, close=0, settled=0, mismatch=0, managed=0, events='', alarms='')),
        ((0, 1, 1, 0), dict(action=NONE, close=0, settled=0, events='')),
        ((0, 1, 1, 0), dict(action=LIVE, close=0, settled=1, events=''))]),
    ('saved long 1 shows in the account one bar late: closed then', 0, 1, 1, [
        ((0, 0, 1, 0), dict(action=NONE, close=0, settled=0, events='')),
        ((0, 0, 1, 1), dict(action=NONE, close=1, settled=1, events='orphan_close'))]),
    ('leftover close did not go through', 0, 1, 1, [
        ((0, 0, 1, 1), dict(close=1, events='orphan_close')),
        ((0, 0, 1, 1), dict(action=NONE, close=0, mismatch=1, events='account_mismatch', alarms='account_mismatch')),
        ((0, 1, 1, 1), dict(action=NONE, close=0, events=''))]),
    ('running: position closed by hand', 0, 0, 1, [
        ((0, -1, 1, 0), dict(action=LIVE)),
        ((-1, -1, 1, -1), dict(action=NONE, mismatch=0, events='')),
        ((-1, -1, 1, 0), dict(action=NONE, close=0, mismatch=1, events='account_mismatch', alarms='')),
        ((-1, 0, 1, 0), dict(action=NONE, close=0, mismatch=1, events=''))]),
    ('restart on the bar the trade ends', -1, -1, 1, [
        ((-1, 0, 1, -1), dict(action=PAPER_EXIT, close=-1, paper=1, carry=0, events='carry+carry_close', alarms='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, paper=0, mismatch=0, events=''))]),
    ('saved long 1, account short 1', 0, 1, 1, [
        ((0, 0, 1, -1), dict(action=NONE, close=0, settled=1, mismatch=1, events='account_mismatch', alarms='account_mismatch'))]),
    ('entry order went live at the start: account doubled, saved position equal to E5n - nothing closed', 0, -1, 1, [
        ((-1, -1, 1, -2), dict(action=NONE, close=0, paper=0, carry=0, mismatch=1, events='account_mismatch', alarms='account_mismatch')),
        ((-1, 0, 1, -2), dict(action=NONE, close=0))]),
    ('live position at the first bar equal to the saved one is E5n\'s own trade, not a leftover', 0, -1, 1, [
        ((-1, -1, 1, -1), dict(action=NONE, close=0, paper=0, carry=0, mismatch=0, managed=-1, events='')),
        ((-1, 0, 1, -1), dict(action=LIVE, close=0))]),
    ('start behavior not "wait until flat", account holds the position: orders are live, no second close', -1, -1, 0, [
        ((-1, -1, 1, -1), dict(action=NONE, close=0, paper=0, carry=0, settled=1, mismatch=0, managed=-1, events='')),
        ((-1, 0, 1, -1), dict(action=LIVE, close=0, events='')),
        ((0, 0, 1, 0), dict(action=NONE, close=0, events=''))]),
    ('start behavior not "wait until flat", account flat: no orders', -1, 0, 0, [
        ((-1, -1, 1, 0), dict(action=NONE, close=0, paper=0, mismatch=1, events='account_mismatch', alarms='')),
        ((-1, 0, 1, 0), dict(action=NONE, close=0, events=''))]),
    ('start behavior not "wait until flat", saved position in the account: not closed by E5n', 0, 1, 0, [
        ((0, 0, 1, 1), dict(action=NONE, close=0, settled=1, mismatch=1, events='account_mismatch', alarms='account_mismatch'))]),
]


def main():
    if not os.path.exists(EXE): print('FAIL: E5nParity.exe missing - build it first'); return 1
    os.makedirs(DATA, exist_ok=True)
    src, dst = os.path.join(DATA, '_restart_in.csv'), os.path.join(DATA, '_restart_out.csv')
    with open(src, 'w', newline='') as f:
        f.write('scenario,start,left,wait,cur,want,known,acct\n')
        for i, (name, start, left, wait, steps) in enumerate(CASES):
            for (cur, want, known, acct), _ in steps: f.write(f'{i},{start},{left},{wait},{cur},{want},{known},{acct}\n')
    p = subprocess.run([EXE, 'restart', src, dst], capture_output=True, text=True, creationflags=NOWIN)
    if p.returncode != 0: print('FAIL: E5nParity restart returned', p.returncode, (p.stdout or p.stderr)[-300:]); return 1
    rows = list(csv.DictReader(open(dst, newline='')))
    want_rows = sum(len(c[4]) for c in CASES)
    if len(rows) != want_rows: print(f'FAIL: {len(rows)} result rows for {want_rows} steps'); return 1
    k, bad, checks = 0, 0, 0
    for i, (name, start, left, wait, steps) in enumerate(CASES):
        errs = []; closed = 0
        for n, (inp, exp) in enumerate(steps):
            row = rows[k]; k += 1
            for key, val in exp.items():
                checks += 1
                got = row[key]
                if str(val) != got: errs.append(f'step {n + 1} {inp}: {key} = {got!r}, expected {val!r}')
            closes = int(row['close']); closed += closes != 0
            if closes != 0 and (inp[2] != 1 or closes != inp[3]): errs.append(f'step {n + 1} {inp}: close {closes} is not the account position that was read ({inp[3]}, readable {inp[2]})')
            if int(row['action']) == LIVE and (int(row['paper']) or int(row['mismatch']) or closes): errs.append(f'step {n + 1} {inp}: a live order while on paper, in a mismatch or with a close order')
            checks += 2
        if closed > 1: errs.append(f'{closed} close orders in one case')
        checks += 1
        print(('PASS' if not errs else 'FAIL') + f' R{i + 1:02d} {name}' + ''.join('\n     ' + e for e in errs))
        bad += bool(errs)
    for f in (src, dst):
        try: os.remove(f)
        except OSError: pass
    print(('ALL PASS' if not bad else f'{bad} FAILED') + f' ({len(CASES)} restart cases, {checks} checks)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
