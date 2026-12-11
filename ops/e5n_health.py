import os, re, glob, gzip, hashlib, json, shutil, subprocess, datetime as dt
import numpy as np, pandas as pd
import e5n_calendar as CAL

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(os.path.dirname(HERE), 'nt8', 'bin', 'Custom', 'AddOns', 'E5nCore.cs')
PARITY_DIR = os.path.join(HERE, 'parity_test'); EXE = os.path.join(PARITY_DIR, 'E5nParity.exe')
CSC = r'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
DECISIONS = list(range(15, 386, 5))
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
LOW_GB, WARN_GB = 15, 50


def third_friday(y, m):
    d = dt.date(y, m, 1); return d + dt.timedelta(days=(4 - d.weekday()) % 7 + 14)


def roll_info(instrument, today):
    try:
        mm, yy = instrument.split()[-1].split('-'); y, m = 2000 + int(yy), int(mm)
    except Exception:
        return None
    exp = third_friday(y, m); roll = exp - dt.timedelta(days=4); nm = m + 3; ny = y + (nm > 12); nm = nm - 12 if nm > 12 else nm
    return dict(contract=f"{m:02d}-{y % 100:02d}", expiry=exp, roll=roll, days_to_roll=(roll - today).days, next_contract=f"{nm:02d}-{ny % 100:02d}")


def market_open(t):
    wd = t.weekday(); m = t.hour * 60 + t.minute
    if wd == 5 or (wd == 6 and m < 18 * 60) or (wd == 4 and m >= 17 * 60): return False
    return not (17 * 60 <= m < 18 * 60)


def heartbeat_due(t):
    m = t.hour * 60 + t.minute
    if not market_open(t) or not CAL.full_session(t.date()) and t.weekday() < 5: return False
    if t.weekday() < 5 and 9 * 60 + 50 <= m <= 16 * 60 + 55: return True
    return 18 * 60 + 10 <= m <= 23 * 60 + 55


def ranges(mins, step=5):
    if not mins: return ''
    out = []; a = b = mins[0]
    for x in mins[1:]:
        if x == b + step: b = x
        else: out.append((a, b)); a = b = x
    out.append((a, b)); f = lambda p: f"{(570 + p) // 60}:{(570 + p) % 60:02d}"
    return ', '.join(f(a) if a == b else f"{f(a)}-{f(b)}" for a, b in out)


def read_log(path):
    try:
        with open(path, encoding='ascii', errors='replace') as fh: lines = fh.read().splitlines()
    except OSError as e:
        return None, 0, f"cannot be read ({e})"
    if not lines: return pd.DataFrame(), 0, ''
    head = lines[0].split(','); good = []; bad = 0
    for ln in lines[1:]:
        p = ln.split(',')
        if len(p) == len(head): good.append(p)
        elif ln.strip(): bad += 1
    df = pd.DataFrame(good, columns=head)
    for c in df.columns:
        if c not in ('date', 'time_et', 'model', 'order', 'action'): df[c] = pd.to_numeric(df[c], errors='coerce')
    return df, bad, ''


def rebuild_parity():
    if not os.path.exists(CORE): return 'engine source missing'
    if os.path.exists(EXE) and os.path.getmtime(EXE) >= os.path.getmtime(CORE) and os.path.getmtime(EXE) >= os.path.getmtime(os.path.join(PARITY_DIR, 'E5nParity.cs')): return ''
    p = subprocess.run([CSC, '-nologo', '-optimize+', '-out:E5nParity.exe', 'E5nParity.cs', CORE], cwd=PARITY_DIR, capture_output=True, text=True, creationflags=NOWIN)
    return 'rebuilt the C# test program (the engine source was newer)' if p.returncode == 0 else f"C# test program rebuild FAILED: {(p.stdout or p.stderr)[-300:]}"


def fill_costs(fx, own_dir):
    out = []
    if fx is None or not len(fx): return pd.DataFrame(columns=['day', 'ticks', 'n'])
    for day, g in fx.groupby(fx.time_et.str.slice(0, 10)):
        files = sorted(glob.glob(os.path.join(own_dir, 'MNQ_*', f'{day}.csv')))
        if not files: continue
        best = None
        for f in files:
            b, _, _ = read_log(f)
            if b is None or not len(b): continue
            cl = dict(zip(b.time_et.astype(str).str.slice(0, 16), pd.to_numeric(b.close, errors='coerce')))
            ref = [cl.get(str(r.time_et)[:16]) for r in g.itertuples()]
            gap = [abs(float(r.price) - v) for r, v in zip(g.itertuples(), ref) if v is not None and v == v]
            score = float(np.median(gap)) if gap else np.inf
            if best is None or score < best[0]: best = (score, cl)
        if best is None or not np.isfinite(best[0]): continue
        close = best[1]
        for r in g.itertuples():
            ref = close.get(str(r.time_et)[:16])
            if ref is None or ref != ref: continue
            act = str(r.action); sgn = 1.0 if act in ('Buy', 'BuyToCover') else -1.0 if act in ('Sell', 'SellShort') else 0.0
            if sgn == 0.0: continue
            out.append((day, sgn * (float(r.price) - ref) / 0.25, int(r.quantity)))
    if not out: return pd.DataFrame(columns=['day', 'ticks', 'n'])
    d = pd.DataFrame(out, columns=['day', 'ticks', 'n'])
    return d.loc[d.index.repeat(d.n)].assign(n=1).reset_index(drop=True)


def account_checks(tag, st, ev):
    import e5n_account as A
    P, W = [], []; mode = st.get('account_mode') or 'Fixed'
    if mode == 'Fixed': return P, W, None
    acc = dict(mode=mode, units=st.get('units'), balance=st.get('balance'), threshold_balance=st.get('threshold_balance'), cushion=st.get('cushion'), target_reached=st.get('target_reached'))
    live = [e for e in ev if e[1] == 'live']
    cfg = re.search(r'Funded \(start (\S+), drawdown (\S+), lock (\S+), cushion per unit (\S+), max units (\d+)', live[-1][3]) if live else None
    if st.get('balance') is None and st.get('state') in ('running', 'halted'):
        P.append(f"{tag}: account mode {mode} but the account balance is not readable - sizing stays at 1 unit and the evaluation target is not watched")
    if any(e[1] == 'balance_missing' for e in ev[-50:]): W.append(f"{tag}: the strategy logged that the account's cash value was not available")
    if mode == 'Evaluation' and st.get('target_reached'):
        W.append(f"{tag}: evaluation target reached - E5n is flat for good on this account; once Bulenox confirms the pass, run E5n on the funded account (Account mode Funded)")
    if mode == 'Funded' and cfg:
        start, dd, lock, per = (float(cfg.group(i)) for i in range(1, 5)); mx = int(cfg.group(5))
        one = re.search(r'(?:1 unit|band only) until lock (on|off)', live[-1][3]); one = bool(one) and one.group(1) == 'on'
        bad = []
        for e in [e for e in ev if e[1] == 'sizing'][-30:]:
            q = re.search(r'balance (\S+), highest close (\S+), threshold (\S+), cushion (\S+), units (\d+) \(', e[3])
            if not q or q.group(1) == 'unknown': continue
            s = A.Sizer('Funded', start, dd, lock, 0, per, mx, float(q.group(2)) - start); u, _ = s.funded_size(float(q.group(1)), one)
            if abs(start + s.threshold - float(q.group(3))) > 0.011 or u != int(q.group(5)): bad.append(e[0][:10])
        if st.get('one_unit') or st.get('band_only'): W.append(f"{tag}: funded account at 1 unit until the threshold locks at start + {lock:,.0f} (by design)")
        if bad: P.append(f"{tag}: funded sizing does not follow the rule on {', '.join(bad[-5:])} - check the 'Account' settings")
        sz = [e for e in ev if e[1] == 'sizing']
        if len(sz) >= 2:
            a = re.search(r'units (\d+)', sz[-2][3]); b = re.search(r'units (\d+)', sz[-1][3])
            if a and b and a.group(1) != b.group(1): W.append(f"{tag}: funded size changed from {a.group(1)} to {b.group(1)} unit(s) on {sz[-1][0][:10]} ({sz[-1][3][:120]})")
    return P, W, acc


def activity_checks(tag, st, fx, days, since=None, limit=5):
    P, W = [], []; mode = st.get('account_mode') or 'Fixed'; act = int(st.get('band_activity') or 0)
    if mode == 'Fixed': return P, W, None
    if mode != 'Funded':
        if act: W.append(f"{tag}: 'Activity after quiet sessions' is {act} on an evaluation account - it belongs on a funded account only (0 = as tested)")
        return P, W, None
    if not act: W.append(f"{tag}: funded account with 'Activity after quiet sessions' at 0 - E5n can go {limit} or more sessions without a trade; set it to 2 on a funded account")
    traded = sorted(set(fx.time_et.astype(str).str.slice(0, 10))) if fx is not None and len(fx) else []
    ref = traded[-1] if traded else since
    if ref is None: return P, W, None
    quiet = sum(1 for d in days if d > ref)
    if quiet >= limit: P.append(f"{tag}: {quiet} trading days without a fill (last {ref}) - the funded account's rule of a trade every {limit} trading days is broken; contact the firm before trading on")
    elif quiet == limit - 1: P.append(f"{tag}: {quiet} trading days without a fill (last {ref}) - the next session MUST trade or the funded account breaks its rule of a trade every {limit} trading days")
    elif quiet == limit - 2: W.append(f"{tag}: {quiet} trading days without a fill (last {ref}) - 2 sessions left under the funded account's rule of a trade every {limit} trading days")
    return P, W, quiet


def nt_log_lines(nt_root, day):
    files = sorted(glob.glob(os.path.join(nt_root, 'log', f"log.{str(day).replace('-', '')}.[0-9][0-9][0-9][0-9][0-9].txt")))
    out = []
    for f in files:
        try:
            with open(f, encoding='utf-8', errors='replace') as fh:
                for ln in fh:
                    p = ln.rstrip('\n').split('|', 3)
                    if len(p) == 4 and len(p[0]) >= 19: out.append((p[0][:19], p[1], p[2], p[3]))
        except OSError: continue
    return out if files else None


def account_position_from_nt_log(nt_root, account, day):
    if day is None: return None
    lines = nt_log_lines(nt_root, day)
    if lines is None: return None
    at_close, later = None, None
    pat = re.compile(r"Account='" + re.escape(account) + r"' Average price=\S+ Quantity=(\d+) Market position=(\w+)")
    for ts, _, _, msg in lines:
        m = pat.search(msg)
        if not m: continue
        p = (m.group(2), int(m.group(1)), ts[11:19])
        if ts[11:19] < '16:01:00': at_close = p
        elif later is None and p[0] != 'Flat': later = p
    return at_close if at_close is not None and at_close[0] != 'Flat' else later or at_close


def mask(acct):
    return acct if acct.lower().startswith('sim') or len(acct) <= 6 else '...' + acct[-3:]


def nt_log_audit(nt_root, account, day, fills):
    P, W, I = [], [], {}
    lines = nt_log_lines(nt_root, day)
    if lines is None: return P, W, I
    ex = re.compile(r"Execution='[^']*' Instrument='([^']*)' Account='([^']*)' Exchange=\S+ Price=([\d.]+) Quantity=(\d+) Market position=(\w+) Operation=\w+ Order='([^']*)'")
    od = re.compile(r"Order='([^'/]*)/([^']*)' Name='([^']*)' New state='(\w+)'")
    names, rejected, execs = {}, [], []
    for ts, lvl, cat, msg in lines:
        m = od.search(msg)
        if m:
            names[m.group(1)] = m.group(3)
            if m.group(4) == 'Rejected':
                err = re.search(r"Native error='([^']+)'", msg) or re.search(r"Error='([^']+)'", msg)
                rejected.append((ts, m.group(2), m.group(3), err.group(1) if err else ''))
            continue
        m = ex.search(msg)
        if m and m.group(2) == account:
            execs.append(dict(ts=pd.Timestamp(ts), price=float(m.group(3)), qty=int(m.group(4)), side='Buy' if m.group(5) == 'Long' else 'Sell', order=m.group(6)))
    for ts, acct, name, err in rejected:
        lvl = P if acct == account else W
        lvl.append(f"{'E5n account ' + mask(acct) if acct == account else 'another account (' + mask(acct) + ')'}: order '{name}' rejected at {ts[11:19]}" + (f" - {err[:100]}" if err else ''))
    real = []
    if fills is not None and len(fills):
        f = fills[fills.time_et.astype(str).str.startswith(str(day))]
        for r in f.itertuples():
            real.append(dict(ts=pd.Timestamp(str(r.time_et)), price=float(r.price), qty=int(r.quantity), side='Buy' if str(r.action).startswith('Buy') else 'Sell', used=False, name=str(getattr(r, 'order', ''))))
    stray = []
    for e in execs:
        e['name'] = names.get(e['order'], '?')
        hit = next((x for x in real if not x['used'] and x['side'] == e['side'] and x['qty'] == e['qty'] and abs(x['price'] - e['price']) < 1e-6
                    and abs((x['ts'] - e['ts']).total_seconds()) <= 2), None)
        if hit: hit['used'] = True
        else: stray.append(e)
    if any(e['name'] == 'E5nCarry' for e in stray):
        stray = [e for e in stray if e['name'] != 'E5nCarry']
        for x in real:
            if x['name'] == 'E5nCarry': x['used'] = True
    I['executions_matched'] = f"{len(execs) - len(stray)}/{len(execs)} account executions are E5n fills, {sum(x['used'] for x in real)}/{len(real)} E5n fills found on the account"
    for e in stray:
        txt = f"{e['ts']:%H:%M:%S} {e['side']} {e['qty']} @ {e['price']:.2f} (order '{e['name']}')"
        in_rth = 570 <= e['ts'].hour * 60 + e['ts'].minute < 962
        (P if in_rth else W).append(f"{mask(account)}: account trade E5n did not make on {day}: {txt}" + (" - a trade by hand during the session changes the account against E5n" if in_rth else ''))
    for x in real:
        if not x['used']: P.append(f"{mask(account)}: E5n logged a fill at {x['ts']:%H:%M:%S} ({x['side']} {x['qty']} @ {x['price']:.2f}) that NinjaTrader never executed on the account")
    for ts, lvl, cat, msg in lines:
        if 'Enabling NinjaScript strategy' in msg and "'E5nStrategy" in msg:
            sp = re.search(r' Position=(\S+ \S+ \S+)', msg); ap = re.search(r'AccountPosition=(\S+ \S+ \S+)', msg)
            if sp or ap:
                W.append(f"E5n was started at {ts[11:19]} on {day} while " + (f"E5n's own replay held {sp.group(1).split()[-1]}" if sp else 'E5n was flat')
                         + (f" and the account held {ap.group(1).split()[-1]}" if ap else ' and the account was flat') + " - start or compile only when both are flat")
        elif re.search(r'(?i)error on calling|exception', msg) and 'E5n' in msg:
            P.append(f"E5n error at {ts[11:19]} on {day}: {msg[:160]}")
        m = re.search(r'^(\S+): Primary connection=(\w+), Price feed=(\w+)', msg)
        if m and (m.group(2) != 'Connected' or m.group(3) != 'Connected'):
            I.setdefault('connection_events', []).append(f"{ts[11:19]} {m.group(2)}/{m.group(3)}")
        if lvl == '3' and 'get_order_book error : 13' not in msg and 'E5n' not in msg:
            I.setdefault('nt_errors', []).append(f"{ts[11:19]} {msg[:140]}")
    ce = I.get('connection_events', [])
    down = [c for c in ce if 'Disconnected' in c or 'ConnectionLost' in c or 'Lost' in c]
    rth_down = [c for c in down if '09:30:00' <= c[:8] < '16:00:30']
    if rth_down: P.append(f"connection down during the session on {day}: {', '.join(rth_down[:6])}")
    elif down: W.append(f"connection dropped outside the session on {day}: {', '.join(down[:6])} (ticks missing then; no trading affected)")
    if I.get('nt_errors'): W.append(f"NinjaTrader errors on {day}: " + ' / '.join(I['nt_errors'][:4]))
    return P, W, I


def fill_delays(fills, day):
    if fills is None or not len(fills): return []
    f = fills[fills.time_et.astype(str).str.startswith(str(day))]
    t = pd.to_datetime(f.time_et.astype(str), format='ISO8601')
    sec = (t - t.dt.floor('min')).dt.total_seconds()
    return [(str(a)[11:19], round(float(s), 2)) for a, s in zip(f.time_et, sec) if s > 3.0]


def system_checks(now, run=None):
    P, W, I = [], [], {}
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=60, creationflags=NOWIN, encoding='utf-8', errors='replace').stdout)
    try:
        out = run(['powershell', '-NoProfile', '-Command', "(Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\WindowsUpdate\\UX\\Settings' -ErrorAction SilentlyContinue).PauseUpdatesExpiryTime"]).strip()
        if out:
            exp = pd.Timestamp(out[:19]).tz_localize(None) if 'T' in out else pd.Timestamp(out)
            days = (exp - pd.Timestamp(now)).total_seconds() / 86400; I['windows_update_paused_until'] = f"{exp:%Y-%m-%d}"
            if days < 0: W.append(f"Windows Update is no longer paused (pause ended {exp:%Y-%m-%d}) - it may restart the PC during a session; pause it again (Settings > Windows Update)")
            elif days <= 3: W.append(f"Windows Update pause ends {exp:%a %Y-%m-%d} - pause it again before then, or it may restart the PC during a session")
        else: I['windows_update_paused_until'] = 'not paused'
    except Exception as e: I['windows_update_paused_until'] = f'unreadable ({type(e).__name__})'
    try:
        since = (pd.Timestamp(now) - pd.Timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%S')
        out = run(['powershell', '-NoProfile', '-Command', f"Get-WinEvent -FilterHashtable @{{LogName='System'; Id=41,6008; StartTime=[datetime]'{since}'}} -ErrorAction SilentlyContinue | ForEach-Object {{ $_.TimeCreated.ToString('yyyy-MM-dd HH:mm') }}"])
        cuts = sorted(set(x.strip() for x in out.splitlines() if x.strip()))
        I['unexpected_shutdowns_24h'] = len(cuts)
        if cuts: W.append(f"the PC shut off without a clean shutdown in the last 24 hours ({', '.join(cuts[:4])}) - check that NinjaTrader and E5n came back")
    except Exception as e: I['unexpected_shutdowns_24h'] = f'unreadable ({type(e).__name__})'
    try:
        out = run(['w32tm', '/stripchart', '/computer:time.windows.com', '/samples:1', '/dataonly'])
        m = re.search(r'([+-]\d+\.\d+)s', out or '')
        if m:
            off = float(m.group(1)); I['clock_offset_s'] = off
            if abs(off) > 1.0: W.append(f"the PC clock is off by {off:+.2f} s - fill times and the fill-cost measure depend on it; sync the clock (Settings > Time > Sync now)")
        else: I['clock_offset_s'] = 'not measured (no time server answer)'
    except Exception as e: I['clock_offset_s'] = f'not measured ({type(e).__name__})'
    return P, W, I


def compress_depth(ddir, before):
    if before is None: return 0
    n = 0
    for f in glob.glob(os.path.join(ddir, 'MNQ_*', '*.csv')):
        day = os.path.basename(f)[:10]
        try:
            if dt.date.fromisoformat(day) >= before or dt.datetime.now().timestamp() - os.path.getmtime(f) < 3600: continue
        except ValueError: continue
        gz, tmp = f + '.gz', f + '.gz.tmp'
        try:
            h1 = hashlib.sha256()
            with open(f, 'rb') as src, gzip.open(tmp, 'wb', compresslevel=6) as dst:
                for chunk in iter(lambda: src.read(1 << 22), b''): h1.update(chunk); dst.write(chunk)
            h2 = hashlib.sha256()
            with gzip.open(tmp, 'rb') as chk:
                for chunk in iter(lambda: chk.read(1 << 22), b''): h2.update(chunk)
            if h1.digest() != h2.digest(): os.remove(tmp); continue
            os.replace(tmp, gz); os.remove(f); n += 1
        except OSError:
            try: os.remove(tmp)
            except OSError: pass
    return n


def tick_completeness(tdir, bars_dir, last):
    prev = last - dt.timedelta(days=1)
    lo, hi = pd.Timestamp(prev) + pd.Timedelta(hours=18), pd.Timestamp(last) + pd.Timedelta(hours=17)
    bar_v, tick_v, ohlc_bad, ohlc_n = [], [], [], 0
    for cdir in sorted(glob.glob(os.path.join(bars_dir, 'MNQ_*'))):
        c = os.path.basename(cdir)
        for d in (prev, last):
            bf, tf = os.path.join(cdir, f'{d}.csv'), os.path.join(tdir, c, f'{d}.csv')
            if not os.path.exists(bf): continue
            try:
                b = pd.read_csv(bf, usecols=['time_et', 'open', 'high', 'low', 'close', 'volume'])
                b.index = pd.to_datetime(b.time_et, format='ISO8601', errors='coerce')
                b = b[(b.index > lo) & (b.index <= hi)]
                bar_v.append(b.volume.groupby(level=0).sum())
                if os.path.exists(tf):
                    tk = pd.read_csv(tf, usecols=['time_et', 'price', 'size'])
                    tk['m'] = pd.to_datetime(tk.time_et, format='ISO8601', errors='coerce').dt.floor('min') + pd.Timedelta(minutes=1)
                    g = tk.groupby('m').agg(o=('price', 'first'), h=('price', 'max'), l=('price', 'min'), c=('price', 'last'), v=('size', 'sum'))
                    tick_v.append(g.v)
                    j = b.join(g, how='inner'); j = j[j.volume == j.v]; ohlc_n += len(j)
                    bad = j[((j.open - j.o).abs() > 1e-6) | ((j.high - j.h).abs() > 1e-6) | ((j.low - j.l).abs() > 1e-6) | ((j.close - j.c).abs() > 1e-6)]
                    ohlc_bad += [f"{t:%m-%d %H:%M} bar {r.open:g}/{r.high:g}/{r.low:g}/{r.close:g} ticks {r.o:g}/{r.h:g}/{r.l:g}/{r.c:g}" for t, r in bad.iterrows()]
            except (OSError, ValueError, KeyError, pd.errors.ParserError, pd.errors.EmptyDataError): continue
    if not bar_v: return None
    bv = pd.concat(bar_v).groupby(level=0).sum()
    bv = bv[(bv.index > lo) & (bv.index <= hi) & (bv > 0)]
    if not len(bv): return None
    tv = (pd.concat(tick_v).groupby(level=0).sum() if tick_v else pd.Series(dtype=float)).reindex(bv.index).fillna(0)
    short = (bv - tv)[bv > tv]
    runs, i = [], list(short.index)
    for k, x in enumerate(i):
        if k == 0 or x - i[k - 1] > pd.Timedelta(minutes=1): st = x
        if k == len(i) - 1 or i[k + 1] - x > pd.Timedelta(minutes=1): runs.append((st, x, int(short[st:x].sum())))
    return dict(bar=int(bv.sum()), ticks=int(tv.clip(upper=bv).sum()), minutes=len(bv), equal=int((bv == tv).sum()), runs=runs, ohlc_checked=ohlc_n, ohlc_bad=ohlc_bad)


def fmt_run(r):
    a, b, n = r
    span = f"{a:%m-%d %H:%M}" if a == b else f"{a:%m-%d %H:%M}-{b:%H:%M}"
    return f"{span} ({n:,} contracts)"


def check(now, bars, logs_dir, own_dir, rec_dir, disks=('C:\\', 'D:\\'), free_gb=None, rec_status=None, ticks_dir=None, system=False):
    P, W, I = [], [], {}
    today = now.date()
    if system:
        sP, sW, sI = system_checks(now); P += sP; W += sW; I['system'] = sI
    fix = rebuild_parity()
    if fix:
        (P if 'FAILED' in fix or 'missing' in fix else I.setdefault('repairs', [])).append(fix)
    for dsk in disks:
        try: free = free_gb[dsk] if free_gb else shutil.disk_usage(dsk).free / 1e9
        except OSError: continue
        I[f'free_{dsk[0]}_gb'] = round(free, 1)
        if free < LOW_GB: P.append(f"disk {dsk[0]}: only {free:.0f} GB free")
        elif free < WARN_GB: W.append(f"disk {dsk[0]}: {free:.0f} GB free")
    bars = bars if bars is not None else pd.DataFrame(columns=['date', 'pos'])
    full = sorted(d for d in pd.to_datetime(bars.date).dt.date.unique() if d <= today and CAL.full_session(d)) if len(bars) else []
    last = full[-1] if full else None; I['last_full_session'] = str(last) if last else ''
    if last is None or (today.weekday() < 5 and CAL.full_session(today) and now.hour * 60 + now.minute >= 16 * 60 + 5 and last < today):
        W.append(f"no one-minute bars for {today if last is None or last < today else last} yet - the strategy's bar log and the recorder both lack it")
    present = set(bars[pd.to_datetime(bars.date).dt.date == last].pos.astype(int)) if last else set()
    tags = [os.path.basename(f)[len('E5n_decisions_'):-4] for f in glob.glob(os.path.join(logs_dir, 'E5n_decisions_*.csv'))]
    live = sorted(t for t in tags if 'Backtest' not in t and '_to_' not in t)
    I['live_accounts'] = live
    if not live: W.append('E5n is not running on any account (no live decision log)')
    for tag in live:
        r = {}; I[tag] = r
        sp = os.path.join(logs_dir, f'E5n_status_{tag}.json'); st = None
        if os.path.exists(sp):
            try: st = json.load(open(sp, encoding='utf-8'))
            except Exception as e: P.append(f"{tag}: status file unreadable ({type(e).__name__})")
        ev = []
        try:
            with open(os.path.join(logs_dir, f'E5n_events_{tag}.txt'), encoding='utf-8', errors='replace') as fh: ev = [ln.split('|') for ln in fh.read().splitlines() if ln.count('|') >= 3]
        except OSError: pass
        last_ev = ev[-1] if ev else None
        if st is not None and last_ev and last_ev[1] == 'live' and pd.Timestamp(last_ev[0]) > pd.Timestamp(st.get('updated_et', '1970-01-01')):
            I.setdefault('notes', []).append(f"{tag}: E5n restarted at {last_ev[0]}, waiting for its first real-time bar (the status file is from the previous instance)")
            st = dict(st, state='running', updated_et=last_ev[0])
        for k, e in enumerate(ev):
            if e[1] in ('carry_failed', 'carry_left') and last and e[0][:10] == str(last):
                P.append(f"{tag}: at {e[0][11:16]} on {last} {e[3].strip()[:200]}")
            if e[1] == 'terminated' and last and e[0][:10] == str(last) and 'flat' not in e[3].lower() and '09:30:00' <= e[0][11:19] < '16:00:00':
                seg = []
                for x in ev[k + 1:]:
                    if x[1] == 'terminated': break
                    seg.append(x)
                got = {x[1]: x for x in seg}
                head = f"{tag}: E5n was switched off at {e[0][11:16]} on {last} while it held a trade ({e[3].strip()})"
                back = got.get('carry') or got.get('orphan_close')
                if 'carry_failed' in got or 'carry_left' in got or back is None:
                    P.append(head + " - the position stayed open in the account with nothing managing it (a disconnect by hand, a recompile or Enabled unticked during the session); "
                             "switch E5n on again or close it by hand")
                elif 'carry_closed' in got:
                    W.append(head + f"; switched on again, it took the account's position back at {back[0][11:16]} and closed it with a real order at {got['carry_closed'][0][11:16]} ({got['carry_closed'][3].strip()[:60]})")
                elif 'carry_gone' in got:
                    W.append(head + f"; switched on again, it took the account's position back at {back[0][11:16]}; the position was then closed outside E5n ({got['carry_gone'][0][11:16]})")
                else:
                    W.append(head + f"; switched on again, it took the account's position back at {back[0][11:16]} and manages it - no close order logged yet")
        if st is None:
            W.append(f"{tag}: no status file yet (written from the first real-time bar after 15:59 ET or the first decision)")
        else:
            upd = pd.Timestamp(st.get('updated_et', '1970-01-01')); age = (pd.Timestamp(now) - upd).total_seconds() / 60
            r.update(state=st.get('state'), updated=str(upd), position=st.get('position'), instrument=st.get('instrument'), connected=st.get('connected'))
            if st.get('state') == 'refused': P.append(f"{tag}: E5n refused to start - {st.get('halt_note', '')}")
            elif st.get('state') == 'terminated': P.append(f"{tag}: E5n was stopped (state terminated at {upd:%Y-%m-%d %H:%M}) - re-enable it")
            elif st.get('state') == 'halted': W.append(f"{tag}: daily loss stop hit - {st.get('halt_note', '')}")
            elif st.get('state') == 'account_mismatch':
                P.append(f"{tag}: the account holds {st.get('account_position')} contract(s) while E5n holds {st.get('quantity')} - E5n sends no orders until they match; flatten the account in NinjaTrader")
            mm = [e for e in ev if e[1] == 'account_mismatch' and last and e[0][:10] == str(last)]
            if mm and st.get('state') != 'account_mismatch': W.append(f"{tag}: account and E5n disagreed during {last} ({mm[-1][3][:120]}) - they agree again now")
            ap = account_position_from_nt_log(os.path.dirname(os.path.dirname(logs_dir)), tag.split('_', 1)[1] if '_' in tag else tag, last)
            if ap is not None and str(st.get('position', '')).lower() == 'flat' and ap[0] != 'Flat':
                P.append(f"{tag}: NinjaTrader shows the account {ap[0]} {ap[1]} at {ap[2]} while E5n is flat - a position left over (usually from a restart while E5n held a trade); flatten it in NinjaTrader")
            if st.get('state') in ('running', 'halted') and heartbeat_due(now) and age > 10:
                P.append(f"{tag}: no update for {age:.0f} minutes while the market is open - NinjaTrader closed, the strategy disabled or the data feed down")
            if st.get('connected') is False and st.get('state') in ('running', 'halted'): P.append(f"{tag}: account connection was down at the last update ({upd:%H:%M})")
            if st.get('band_off'): P.append(f"{tag}: E5n switched itself off - the chart has no overnight session (use the instrument's default trading hours)")
            if st.get('contracts'): P.append(f"{tag}: this instance still runs an older build with 'Model leg x' at {st.get('contracts')} - the removed model leg is trading; set it to 0 or install the current build")
            P_, W_, acc = account_checks(tag, st, ev); P += P_; W += W_
            if acc: r['account'] = acc
            m = now.hour * 60 + now.minute
            if st.get('position') not in (None, 'Flat') and not (9 * 60 + 30 <= m < 16 * 60 + 5) and age < 60: P.append(f"{tag}: holding {st.get('position')} x{st.get('quantity')} outside 09:30-16:00 ET")
            ri = roll_info(st.get('instrument', ''), today)
            if ri:
                r['roll'] = dict(contract=ri['contract'], roll=str(ri['roll']), days=ri['days_to_roll'])
                if ri['days_to_roll'] <= 0: P.append(f"{tag}: contract {ri['contract']} has rolled ({ri['roll']}) - disable E5n, change the instrument to MNQ {ri['next_contract']}, enable again")
                elif ri['days_to_roll'] <= 7: W.append(f"{tag}: MNQ {ri['contract']} rolls on {ri['roll']:%a %Y-%m-%d} - after that session close, switch E5n to MNQ {ri['next_contract']}")
        x, bad, err = read_log(os.path.join(logs_dir, f'E5n_decisions_{tag}.csv'))
        if err: P.append(f"{tag}: decision log {err}"); continue
        if bad: P.append(f"{tag}: decision log has {bad} broken line(s)")
        if x is None: continue
        if len(x):
            dup = int(x.duplicated(['date', 'minute']).sum())
            if dup: P.append(f"{tag}: decision log has {dup} duplicate decision(s)")
        if last is None: continue
        lives = [pd.Timestamp(e[0]) for e in ev if e[1] == 'live']
        if lives: since = min(lives)
        else: since = pd.Timestamp(st['live_since']) if st and st.get('live_since') else (pd.Timestamp(x.date.min()) if len(x) else pd.Timestamp(now))
        restarts = []
        for i, e in enumerate(ev):
            if e[1] in ('terminated', 'refused'):
                nxt = next((pd.Timestamp(f[0]) for f in ev[i + 1:] if f[1] == 'live'), None)
                if nxt is not None and (nxt - pd.Timestamp(e[0])).total_seconds() <= 120: restarts.append((pd.Timestamp(e[0]), nxt + pd.Timedelta(seconds=60)))
        y = x[x.date == str(last)] if len(x) else pd.DataFrame(columns=['minute']); got = set(y.minute.astype(int))
        at = lambda p: pd.Timestamp(last) + pd.Timedelta(minutes=570 + p)
        exp = [p for p in DECISIONS if (p - 1) in present and at(p) > since]
        miss = [p for p in exp if p not in got]
        in_restart = [p for p in miss if any(a <= at(p) <= b for a, b in restarts)]
        miss = [p for p in miss if p not in in_restart]
        r.update(decisions_last_session=len(got), expected=len(exp))
        if in_restart: W.append(f"{tag}: {len(in_restart)} decision(s) skipped on {last} while E5n was restarting ({ranges(in_restart)})")
        if exp and miss and len(miss) + len(in_restart) == len(exp): P.append(f"{tag}: no decisions at all on {last} although bars exist - the strategy was not running")
        elif miss: P.append(f"{tag}: {len(miss)} of {len(exp)} decisions missing on {last} ({ranges(miss)}) - the strategy or its data stopped then")
        if 'net' in y.columns and len(y) > 1:
            yy = y.sort_values('minute'); nxt = yy.position.shift(-1); ok = (yy.minute.shift(-1) - yy.minute == 5)
            r['followed'] = f"{int((nxt[ok] == yy.net[ok]).sum())}/{int(ok.sum())}"
            if int(ok.sum()) and (nxt[ok] != yy.net[ok]).sum(): P.append(f"{tag}: on {last} the position did not follow the net target {int((nxt[ok] != yy.net[ok]).sum())} time(s)")
        fx, fbad, ferr = read_log(os.path.join(logs_dir, f'E5n_fills_{tag}.csv'))
        if fx is not None and len(fx):
            paper = fx.time_et.astype(str).str.endswith(':00.000')
            p1 = fx[paper & fx.time_et.astype(str).str.startswith(str(last))]
            c1 = fx[(fx.order.astype(str) == 'E5nCarry') & fx.time_et.astype(str).str.startswith(str(last))] if 'order' in fx.columns else fx.iloc[0:0]
            if len(p1): W.append(f"{tag}: {len(p1)} fill(s) on {last} at {', '.join(p1.time_et.astype(str).str.slice(11, 16))} were paper exits while E5n waited until flat after a restart (no order reached the account) - left out of the fill cost; "
                                 + (f"the account's position was closed with a real order at {', '.join(c1.time_et.astype(str).str.slice(11, 19))}" if len(c1) else "check the account position"))
            fx = fx[~paper]
            f1 = fx[fx.time_et.str.startswith(str(last))]; r['fills_last_session'] = int(len(f1))
            if fbad: P.append(f"{tag}: fill log has {fbad} broken line(s)")
            late = f1[~f1.time_et.str.slice(11, 16).between('09:30', '16:02')]
            if len(late): W.append(f"{tag}: {len(late)} fill(s) on {last} outside 09:30-16:02 ET")
            ca = fill_costs(fx, own_dir); c1 = ca[ca.day == str(last)] if len(ca) else ca
            if len(ca):
                r['fill_cost_all'] = f"{ca.ticks.mean():+.2f} ticks a side over {int(ca.n.sum())} fills ({ca.day.nunique()} sessions; 2.35 assumed)"
            if len(c1):
                r['fill_cost_last_session'] = f"{c1.ticks.mean():+.2f} ticks a side over {int(c1.n.sum())} fills"
                if c1.ticks.mean() > 4.0: W.append(f"{tag}: fills on {last} cost {c1.ticks.mean():+.2f} ticks a side against the decision bar's close (2.35 assumed)")
            slow = fill_delays(fx, last)
            if slow: W.append(f"{tag}: {len(slow)} fill(s) on {last} came more than 3 s after the decision minute (" + ', '.join(f"{a} +{s:g} s" for a, s in slow[:5]) + ") - order routing or the feed was slow")
        if st is not None:
            done = now.hour * 60 + now.minute >= 16 * 60 + 5
            days = sorted({str(d) for d in pd.to_datetime(bars.date).dt.date.unique() if d < today or (d == today and done)}) if len(bars) else []
            qP, qW, quiet = activity_checks(tag, st, fx, days, since=ev[0][0][:10] if ev else None); P += qP; W += qW
            if quiet is not None: r['days_without_fill'] = quiet
        acct = tag.split('_', 1)[1] if '_' in tag else tag
        aP, aW, aI = nt_log_audit(os.path.dirname(os.path.dirname(logs_dir)), acct, last, fx if fx is not None else None)
        P += aP; W += aW; r.update(aI)
    own = sorted(glob.glob(os.path.join(own_dir, 'MNQ_*', f'{last}.csv'))) if last else []
    rec = sorted(glob.glob(os.path.join(rec_dir, 'MNQ_*', f'{last}_bars1minute.csv'))) if last else []
    if own:
        o, obad, _ = read_log(own[-1]); I['own_bars_last_session'] = int(len(o))
        if obad: P.append(f"strategy bar log {os.path.basename(own[-1])} has {obad} broken line(s)")
        t = pd.to_datetime(o.time_et, errors='coerce'); rth = ((t.dt.hour * 60 + t.dt.minute) > 570) & ((t.dt.hour * 60 + t.dt.minute) <= 960)
        I['own_bars_regular_session'] = int(rth.sum())
        if live and rth.sum() < 390:
            have = set((t[rth].dt.hour * 60 + t[rth].dt.minute - 570).astype(int))
            P.append(f"strategy bar log for {last} has {int(rth.sum())} of 390 regular-session minutes (missing {ranges([m for m in range(1, 391) if m not in have], 1)})")
        if rec:
            rr, _, _ = read_log(rec[-1])
            if rr is not None and len(rr):
                a = pd.DataFrame({'t': t, 'c': o.close}).dropna(); b = pd.DataFrame({'t': pd.to_datetime(rr.time_et, errors='coerce'), 'c2': rr.close}).dropna()
                j = a.merge(b, on='t'); same = float((np.abs(j.c - j.c2) < 0.011).mean()) if len(j) else float('nan')
                near = float((np.abs(j.c - j.c2) <= 0.51).mean()) if len(j) else float('nan')
                I['own_vs_recorder'] = f"{len(j)} common minutes, closes equal on {same:.1%}, within 2 ticks on {near:.1%}" if len(j) else 'no common minutes'
                if len(j) > 100 and near < 0.95:
                    W.append(f"on {last} the strategy's bars (NinjaTrader) and the recorder's live bars differ by more than 2 ticks on {1 - near:.1%} of minutes (normal: about 1%) - one of the two feeds was incomplete that day")
    tdir = ticks_dir if ticks_dir else os.path.join(os.path.dirname(own_dir), 'ticks')
    own_ticks = sorted(glob.glob(os.path.join(tdir, 'MNQ_*', f'{last}.csv'))) if last else []
    own_ok = False
    if own_ticks:
        mb = os.path.getsize(own_ticks[-1]) / 1e6; I['own_ticks_mb'] = round(mb, 1)
        try:
            with open(own_ticks[-1], encoding='ascii', errors='replace') as fh: head = fh.readline().strip(); row = fh.readline().strip().split(',')
            if head != 'time_et,price,size,bid,ask,bid_size,ask_size' or len(row) != 7: W.append(f"E5n tick file for {last} has an unexpected layout")
            elif mb < 10: W.append(f"E5n tick file for {last} is only {mb:.1f} MB (a full session is normally about 50-80 MB) - tick writing stopped part-way")
            else: own_ok = True
        except OSError as e: W.append(f"E5n tick file for {last} unreadable ({e})")
    elif live and last:
        dirs = [d for d in glob.glob(os.path.join(tdir, 'MNQ_*')) if os.path.isdir(d)]
        since = min((dt.datetime.fromtimestamp(os.path.getctime(d)) for d in dirs), default=None)
        if since is not None and since < dt.datetime.combine(last, dt.time(9, 30)):
            W.append(f"E5n wrote no tick file for {last} - check 'Write ticks' in the strategy settings")
    tc = tick_completeness(tdir, own_dir, last) if own_ticks else None
    if tc is not None:
        I['ticks_vs_bars'] = f"{tc['ticks']:,} of {tc['bar']:,} contracts in the {last} session ({tc['ticks'] / tc['bar']:.3%}), volume equal on {tc['equal']}/{tc['minutes']} minutes"
        I['tick_holes'] = [fmt_run(r) for r in tc['runs']]
        I['bars_vs_ticks'] = f"open/high/low/close equal on {tc['ohlc_checked'] - len(tc['ohlc_bad'])}/{tc['ohlc_checked']} complete minutes"
        if tc['ohlc_bad']: P.append(f"E5n's bars differ from its own ticks on {len(tc['ohlc_bad'])} minute(s) in the {last} session (" + '; '.join(tc['ohlc_bad'][:3]) + ") - the bar data E5n decides on is not what traded")
        if tc['runs']:
            W.append(f"ticks missing in the {last} session: {tc['bar'] - tc['ticks']:,} of {tc['bar']:,} contracts in " + ', '.join(fmt_run(r) for r in tc['runs'][:6])
                     + (' ...' if len(tc['runs']) > 6 else '') + " - E5n was stopped or restarting then")
    for tag in live:
        sp = os.path.join(logs_dir, f'E5n_status_{tag}.json')
        try: st_ = json.load(open(sp, encoding='utf-8'))
        except Exception: continue
        I.setdefault(tag, {}).update(ticks_written=st_.get('ticks_written'), tick_errors=st_.get('tick_errors'))
        if st_.get('tick_errors'): W.append(f"{tag}: the tick writer reported {st_['tick_errors']} write error(s)")
        if (st_.get('tick_queue') or 0) > 200000: W.append(f"{tag}: {st_['tick_queue']:,} ticks waiting to be written - the disk is not keeping up")
        if st_.get('account_mode', 'Fixed') == 'Fixed':
            drift = [f"{k} {st_.get(k)} (tested {v})" for k, v in (('size', 1), ('band_contracts', 1), ('max_daily_loss', 0), ('band_activity', 0)) if k in st_ and st_.get(k) != v]
            if drift: W.append(f"{tag}: settings differ from the tested rules the forward ledger assumes - " + ', '.join(drift))
        if 'depth_written' in st_:
            I[tag].update(depth_written=st_.get('depth_written'), depth_errors=st_.get('depth_errors'))
            if st_.get('depth_errors'): W.append(f"{tag}: the order-book writer reported {st_['depth_errors']} write error(s)")
            if (st_.get('depth_queue') or 0) > 2000000: W.append(f"{tag}: {st_['depth_queue']:,} order-book changes waiting to be written - the disk is not keeping up")
    ddir = os.path.join(os.path.dirname(tdir), 'depth')
    I['depth_compressed'] = compress_depth(ddir, last)
    own_depth = sorted(glob.glob(os.path.join(ddir, 'MNQ_*', f'{last}.csv*'))) if last else []
    if own_depth:
        mb = os.path.getsize(own_depth[-1]) / 1e6; I['own_depth_mb'] = round(mb, 1)
        try:
            op = gzip.open if own_depth[-1].endswith('.gz') else open
            with op(own_depth[-1], 'rt', encoding='ascii', errors='replace') as fh: head = fh.readline().strip(); row = fh.readline().strip().split(',')
            if head != 'time_et,side,op,level,price,size' or len(row) != 6: W.append(f"E5n order-book file for {last} has an unexpected layout")
        except (OSError, EOFError) as e: W.append(f"E5n order-book file for {last} unreadable ({e})")
    elif live and last and any(os.path.isdir(d) and dt.datetime.fromtimestamp(os.path.getctime(d)) < dt.datetime.combine(last, dt.time(9, 30)) for d in glob.glob(os.path.join(ddir, 'MNQ_*'))):
        refused = False
        for lf in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(logs_dir)), 'log', 'log.*.txt')))[-10:]:
            try:
                with open(lf, encoding='utf-8', errors='replace') as fh: refused = refused or 'get_order_book error' in fh.read()
            except OSError: pass
        if refused: I['order_book'] = "the data feed refuses the order book (Rithmic 'get_order_book error : 13' = no permission) - nothing to record until the feed includes market depth"
        else: W.append(f"E5n wrote no order-book file for {last} - check 'Write order book' in the strategy settings")
    tapes =sorted(glob.glob(os.path.join(rec_dir, 'MNQ_*', '*_tape.csv')), key=os.path.basename)
    if tapes: I['recorder_last_tape'] = os.path.basename(tapes[-1])[:10]
    if own_ok: return dict(problems=P, warnings=W, info=I)
    if last:
        tp = [f for f in tapes if os.path.basename(f).startswith(str(last))]
        if not tp: W.append(f"tick recorder: no tick file for {last} - order-flow history is not being collected (keep the TapeRecorder indicator on a chart)")
        else:
            gb = os.path.getsize(tp[-1]) / 1e9; I['recorder_tape_gb'] = round(gb, 2)
            if gb < 0.3: W.append(f"tick recorder: the tick file for {last} is only {gb * 1000:.0f} MB (a full session is normally 3-4 GB) - recording stopped part-way")
            try:
                with open(tp[-1], encoding='ascii', errors='replace') as fh: head = fh.readline().strip().split(','); row = fh.readline().strip().split(',')
                if head[:7] != ['kind', 'feed_utc', 'recv_utc', 'price', 'size', 'bid', 'ask'] or len(row) < 7: W.append(f"tick recorder: unexpected tick file layout {head[:7]}")
            except OSError as e: W.append(f"tick recorder: tick file unreadable ({e})")
    rsp = rec_status if rec_status else os.path.join(os.path.expanduser('~'), 'Documents', 'NinjaTrader 8', 'agent_exports', 'TapeRecorder_status.json')
    if os.path.exists(rsp):
        try:
            rs = json.load(open(rsp, encoding='utf-8')); upd = pd.Timestamp(rs.get('updated_utc', '1970-01-01')).tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)
            I['recorder_state'] = f"{rs.get('state')} (updated {upd:%Y-%m-%d %H:%M} ET)"
            if heartbeat_due(now) and (rs.get('state') != 'running' or (pd.Timestamp(now) - upd).total_seconds() > 1800):
                W.append(f"tick recorder not running (state {rs.get('state')}, last update {upd:%Y-%m-%d %H:%M} ET) while the market is open")
            if rs.get('dropped') or rs.get('lost') or rs.get('stream_failures'): W.append(f"tick recorder reports dropped {rs.get('dropped')}, lost {rs.get('lost')}, stream failures {rs.get('stream_failures')}")
        except Exception as e: W.append(f"tick recorder status unreadable ({type(e).__name__})")
    else:
        W.append('tick recorder status file missing - the TapeRecorder indicator has never run on this PC')
    return dict(problems=P, warnings=W, info=I)
