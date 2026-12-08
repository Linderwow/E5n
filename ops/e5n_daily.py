r"""E5n nightly job - its own Windows task ("E5n nightly"); it never touches another strategy's files.
Scores E5n's rules on MNQ one-minute bars (the strategy's own bar log, the recorder's files, the minute store), runs the C# engine on
the same bars as a cross-check, reads the strategy's own logs (decisions, status, Strategy Analyzer run) and appends the forward ledger.
    python e5n_daily.py          one run; writes ops\data\e5n_ledger.csv, e5n_daily_status.json, e5n_daily_log.txt
"""
import os, re, sys, glob, json, subprocess, datetime as dt
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import e5n_paths as PATHS
import e5n_calendar as CAL
import e5n_band as B
import e5n_map as MAP
import e5n_health as H
import e5n_checkpoints as CK
import e5n_target as TGT

ROOT = os.path.dirname(HERE)
EXE = os.path.join(HERE, 'parity_test', 'E5nParity.exe')
DATA = os.path.join(HERE, 'data')
LEDGER = os.path.join(DATA, 'e5n_ledger.csv'); TRADE_MAP = os.path.join(DATA, 'e5n_trade_map.html'); STATUS = os.path.join(DATA, 'e5n_daily_status.json'); LOG = os.path.join(DATA, 'e5n_daily_log.txt')
NT = os.path.join(os.path.expanduser('~'), 'Documents', 'NinjaTrader 8')
NT_E5N = os.path.join(NT, 'e5n'); OWN_BARS = os.path.join(NT_E5N, 'bars')
NT_MIN = os.path.join(PATHS.NT_MINUTE, 'MNQ')
REC = 'D:/nt_recorder'
TRAIN_END = pd.Timestamp('2026-10-15')
WARMUP = 20
COLS = ['date', 'band_pts', 'band_trips', 'band_usd', 'csharp_same', 'recorded']
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


SIDE_USD = 0.5 * 2.35 + 0.61; TRADOVATE_FROM = dt.date(2026, 11, 30); TRADOVATE_EXTRA = 0.94 - 0.61


def usd(pts, trips, d=None):
    side = SIDE_USD + (TRADOVATE_EXTRA if d is not None and d >= TRADOVATE_FROM else 0.0)
    return round(pts * 2.0 - trips * 2 * side, 2)


def all_bars():
    parts = []
    for d in sorted(glob.glob(os.path.join(OWN_BARS, 'MNQ_*'))):
        code = os.path.basename(d)[4:]
        for f in sorted(glob.glob(os.path.join(d, '*.csv'))):
            if os.path.getsize(f) == 0: continue
            x = pd.read_csv(f)
            if x.empty: continue
            parts.append(pd.DataFrame({'end': pd.to_datetime(x.time_et), 'o': x.open, 'h': x.high, 'l': x.low, 'c': x.close, 'v': x.volume.astype(float), 'code': code}))
    for f in sorted(glob.glob(os.path.join(NT_MIN, '*.parquet'))):
        code = os.path.basename(f)[:-8]; x = pd.read_parquet(f)
        t = pd.DatetimeIndex(x.time).tz_convert('America/New_York').tz_localize(None)
        parts.append(pd.DataFrame({'end': t, 'o': x.open.values, 'h': x.high.values, 'l': x.low.values, 'c': x.close.values, 'v': x.volume.values.astype(float), 'code': code}))
    for d in sorted(glob.glob(os.path.join(REC, 'MNQ_*'))):
        code = os.path.basename(d)[4:]
        for f in sorted(glob.glob(os.path.join(d, '*_bars1minute.csv'))):
            if os.path.getsize(f) == 0: continue
            x = pd.read_csv(f)
            if x.empty: continue
            parts.append(pd.DataFrame({'end': pd.to_datetime(x.time_et), 'o': x.open, 'h': x.high, 'l': x.low, 'c': x.close, 'v': x.volume.astype(float), 'code': code}))
    cols = ['end', 'o', 'h', 'l', 'c', 'v', 'code', 'date', 'pos', 'tday']
    if not parts: return pd.DataFrame(columns=cols), pd.DataFrame(columns=cols)
    a = pd.concat(parts).drop_duplicates(['end', 'code']).sort_values(['end', 'code']).reset_index(drop=True)
    start = a.end - pd.Timedelta(minutes=1); a['date'] = start.dt.normalize(); a['pos'] = start.dt.hour * 60 + start.dt.minute - 570
    a['tday'] = (start + pd.Timedelta(hours=6)).dt.normalize()
    r = a[(a.pos >= 0) & (a.pos < 390)]
    front = r.groupby(['tday', 'code']).v.sum().reset_index().sort_values(['tday', 'v']).drop_duplicates('tday', keep='last').set_index('tday').code
    front = front.reindex(sorted(a.tday.unique())).bfill().ffill()
    return a, a[a.code.values == a.tday.map(front).values].sort_values('end').reset_index(drop=True)


def minute_bars(keep=None):
    if keep is None: keep = all_bars()[1]
    return keep[(keep.pos >= 0) & (keep.pos < 390)].reset_index(drop=True)


def continuous(a, keep):
    codes = keep.groupby('tday').code.first(); days = list(codes.index); offs = []
    nt = None; p = os.path.join(OWN_BARS, 'rollovers_MNQ.csv')
    if os.path.exists(p):
        try: nt = pd.read_csv(p, parse_dates=['date'])
        except Exception: nt = None
    for i in range(1, len(days)):
        if codes.iat[i] == codes.iat[i - 1]: continue
        old, new = codes.iat[i - 1], codes.iat[i]; x = a[(a.tday == days[i - 1]) & a.code.isin([old, new])]
        pv = x.pivot_table(index='end', columns='code', values='c')
        off = 0.0
        if old in pv.columns and new in pv.columns:
            pv = pv[[old, new]].dropna()
            if len(pv): off = float(pv[new].iloc[-1] - pv[old].iloc[-1])
        if nt is not None and len(nt):
            near = nt[(nt.date - days[i]).abs() <= pd.Timedelta(days=7)]
            if len(near): off = float(near.offset.iloc[0])
        offs.append((days[i], off))
    adj = np.zeros(len(keep)); td = keep.tday.values
    for day, off in offs: adj[td < np.datetime64(day)] += off
    out = keep[['end', 'v']].copy()
    for k in 'ohlc': out[k] = keep[k].values + adj
    return out, offs


class Sessions:
    def __init__(self, bars):
        rows = []; O = []; H = []; L = []; C = []; V = []; P = []
        for d, g in bars.groupby('date', sort=True):
            if not CAL.full_session(d.date()) or g.pos.iat[0] != 0 or g.pos.iat[-1] < 385 or len(g) < 201: continue
            arr = {k: np.full(390, np.nan) for k in 'ohlcv'}
            for k in 'ohlcv': arr[k][g.pos.values] = g[k].values
            c = pd.Series(arr['c']).ffill().values; o = np.where(np.isnan(arr['o']), c, arr['o'])
            h = np.where(np.isnan(arr['h']), c, arr['h']); l = np.where(np.isnan(arr['l']), c, arr['l']); v = np.nan_to_num(arr['v'])
            rows.append(dict(date=pd.Timestamp(d))); O.append(o); H.append(h); L.append(l); C.append(c); V.append(v)
            P.append(~np.isnan(arr['c']))
        self.D = pd.DataFrame(rows); self.O, self.H, self.L, self.C, self.V = (np.array(x) for x in (O, H, L, C, V)); self.present = np.array(P)


def closes(S):
    if not len(S.D): return pd.DataFrame(columns=['date', 'minute', 'close'])
    p = np.array(H.DECISIONS); k, j = np.nonzero(S.present[:, p - 1])
    return pd.DataFrame({'date': S.D.date.values[k], 'minute': p[j], 'close': S.C[k, p[j] - 1]})


def band_days(cont, activity=0):
    marks = []; R = B.run(B.five(cont), live=True, warmup=WARMUP, bars=marks, activity=activity)
    out = {d.date(): dict(pts=round(float(r.points), 2), trips=float(r.sides) / 2) for d, r in R.iterrows()}
    tg = pd.concat(marks, ignore_index=True) if marks else pd.DataFrame(columns=['time', 'target'])
    return out, tg


def csharp_band(cont):
    if not os.path.exists(EXE): return None, 'C# test program not built'
    src = os.path.join(DATA, 'bars_for_band.csv'); dst = os.path.join(DATA, 'band_from_engine.csv')
    x = pd.DataFrame({'time': cont.end.dt.strftime('%Y-%m-%d %H:%M'), 'open': cont.o, 'high': cont.h, 'low': cont.l, 'close': cont.c, 'volume': cont.v})
    x.to_csv(src, index=False, float_format='%.10g')
    try:
        p = subprocess.run([EXE, 'band1', src, dst, str(WARMUP)], capture_output=True, text=True, timeout=900, creationflags=NOWIN)
        if p.returncode != 0: return None, f"C# engine failed: {(p.stderr or p.stdout)[-300:]}"
        y = pd.read_csv(dst, parse_dates=['date'])
        return {d.date(): dict(pts=round(float(a), 2), trips=float(b) / 2) for d, a, b in zip(y.date, y.points, y.sides)}, None
    finally:
        for f in (src, dst):
            try: os.remove(f)
            except OSError: pass


def band_diffs(b, day):
    w = b[(b.d == day) & (b.band.astype(int) != b.py_band.astype(int))]
    out = []
    for r in w.itertuples():
        s = f"{str(r.time_et)[-5:]} live {int(r.band)} / Python {int(r.py_band)}"
        ub, lb = getattr(r, 'py_ub', np.nan), getattr(r, 'py_lb', np.nan)
        if ub == ub and lb == lb:
            edge = min(abs(float(r.close) - ub), abs(float(r.close) - lb))
            s += f" (close {float(r.close):.2f}, {edge:.2f} pts from Python's band)"
        out.append(s)
    return out


def tag_activity(logs, tag):
    try:
        with open(os.path.join(logs, f'E5n_events_{tag}.txt'), encoding='utf-8', errors='replace') as fh: ev = [ln.split('|', 3) for ln in fh.read().splitlines() if ln.count('|') >= 3]
    except OSError: return 0
    live = [e[3] for e in ev if e[1] == 'live']
    m = re.search(r', activity after (\d+)', live[-1]) if live else None
    return int(m.group(1)) if m else 0


def band_key(band_marks):
    return band_marks.assign(d=band_marks.time.dt.strftime('%Y-%m-%d'), minute=band_marks.time.dt.hour * 60 + band_marks.time.dt.minute - 570).set_index(['d', 'minute'])[['target'] + [k for k in ('ub', 'lb') if k in band_marks.columns]].rename(
        columns={'target': 'py_band', 'ub': 'py_ub', 'lb': 'py_lb'}) if len(band_marks) else pd.DataFrame(columns=['py_band'])


def strategy_logs(px, band_marks, band_for=None):
    out = {}; logs = os.path.join(NT_E5N, 'logs')
    key = px.assign(d=pd.to_datetime(px.date).dt.strftime('%Y-%m-%d')).set_index(['d', 'minute'])[['close']].rename(columns={'close': 'py_close'})
    bms = {0: band_key(band_marks)}
    for f in sorted(glob.glob(os.path.join(logs, 'E5n_decisions_*.csv'))):
        tag = os.path.basename(f)[len('E5n_decisions_'):-4]
        if '_to_' in tag: continue
        try:
            if os.path.getsize(f) == 0: out[tag] = dict(decisions=0, compared=0, note='empty - no real-time decision yet'); continue
            x = pd.read_csv(f, on_bad_lines='skip')
            if 'band' not in x.columns: out[tag] = dict(decisions=int(len(x)), compared=0, note='written by a build older than the band rules - not compared'); continue
            x = x[x.band.notna()].reset_index(drop=True)
            j = x.assign(d=x.date.astype(str)).join(key, on=['d', 'minute'], how='inner')
            r = dict(decisions=int(len(x)), compared=int(len(j)), format='two legs (build 9 or older)' if 'base_target' in x.columns else 'band',
                     prices_same=int((abs(j.close.astype(float) - j.py_close) < 0.011).sum()),
                     first=str(x.date.min()) if len(x) else '', last=str(x.date.max()) if len(x) else '',
                     file_time=dt.datetime.fromtimestamp(os.path.getmtime(f)).strftime('%Y-%m-%d %H:%M'))
            act = tag_activity(logs, tag) if band_for is not None else 0
            if act not in bms: bms[act] = band_key(band_for(act))
            if act: r['band_activity'] = act
            b = x.assign(d=x.date.astype(str)).join(bms[act], on=['d', 'minute'], how='inner')
            r['band_compared'] = int(len(b)); r['band_same'] = int((b.band.astype(int) == b.py_band.astype(int)).sum())
            r['band_diff_last'] = band_diffs(b, str(x.date.max()))
            nxt = x.position.shift(-1); ok = (x.date == x.date.shift(-1)) & (x.minute < 385)
            r['orders_checked'] = int(ok.sum()); r['orders_followed'] = int((nxt[ok] == x.net[ok]).sum())
            out[tag] = r
        except Exception as e:
            out[tag] = dict(error=f"{type(e).__name__}: {e}")
    st = {}
    for f in sorted(glob.glob(os.path.join(logs, 'E5n_status_*.json'))):
        try: st[os.path.basename(f)[len('E5n_status_'):-5]] = json.load(open(f, encoding='utf-8'))
        except Exception as e: st[os.path.basename(f)] = dict(error=str(e))
    return out, st


def dd(x):
    eq = x.cumsum(); return round(float((np.maximum(eq.cummax(), 0) - eq).max()), 2) if len(x) else 0.0


def main():
    os.makedirs(DATA, exist_ok=True); now = dt.datetime.now(); problems = []
    a, keep = all_bars(); bars = minute_bars(keep); S = Sessions(bars)
    cont, offs = continuous(a, keep); bd, marks = band_days(cont)
    cb, err = csharp_band(cont)
    if err: problems.append(err)
    bcmp = bsame = 0; bdiff = []
    if cb is not None:
        for d in sorted(set(bd) | set(cb)):
            p_, c_ = bd.get(d), cb.get(d)
            if p_ is None or c_ is None:
                if (p_ or c_)['trips'] > 0: bdiff.append(str(d))
                continue
            bcmp += 1
            if abs(p_['pts'] - c_['pts']) < 0.011 and p_['trips'] == c_['trips']: bsame += 1
            else: bdiff.append(str(d))
        if bdiff: problems.append(f"C# engine and Python differ on {len(bdiff)} day(s): {', '.join(bdiff[:6])}")
    old = pd.read_csv(LEDGER) if os.path.exists(LEDGER) else pd.DataFrame(columns=COLS)
    layout = list(old.columns) == COLS
    if not layout: problems.append(f"forward ledger has an unexpected layout ({', '.join(old.columns[:6])} ...) - nothing appended")
    have = set(pd.to_datetime(old.date).dt.date)
    days = [pd.Timestamp(d).date() for d in S.D.date.iloc[WARMUP:]] if len(S.D) else []
    new = [d for d in days if pd.Timestamp(d) > TRAIN_END and d not in have] if layout else []
    if new:
        rows = []
        for d in new:
            b = bd.get(d, dict(pts=0.0, trips=0.0))
            rows.append(dict(date=d, band_pts=b['pts'], band_trips=b['trips'], band_usd=usd(b['pts'], b['trips'], d),
                             csharp_same=('' if cb is None or d not in cb or d not in bd else bool(cb[d] == bd[d])), recorded=now.strftime('%Y-%m-%d %H:%M')))
        pd.DataFrame(rows)[COLS].to_csv(LEDGER, mode='a', header=not os.path.exists(LEDGER), index=False)
    L = pd.read_csv(LEDGER) if os.path.exists(LEDGER) else pd.DataFrame(columns=COLS)
    x = L.band_usd.astype(float) if len(L) else pd.Series(dtype=float)
    t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 and x.std() > 0 else 0.0
    try:
        TS, tadded = TGT.append_ledger(TGT.shadow(cont[cont.end > TRAIN_END], marks[marks.time > TRAIN_END]), TRAIN_END, now); target = dict(TGT.summary(TS), added=tadded)
    except Exception as e: target = dict(error=f"{type(e).__name__}: {e}")
    try:
        BS, badded = TGT.append_ledger(TGT.bracket(cont[cont.end > TRAIN_END], marks[marks.time > TRAIN_END]), TRAIN_END, now, TGT.LEDGER_BR)
        bracket_sh = dict(TGT.summary(BS), added=badded)
    except Exception as e: bracket_sh = dict(error=f"{type(e).__name__}: {e}")
    restated = []
    for r_ in L.itertuples() if len(L) else []:
        d_ = pd.Timestamp(r_.date).date()
        if d_ in bd:
            now_usd = usd(bd[d_]['pts'], bd[d_]['trips'], d_)
            if abs(now_usd - float(r_.band_usd)) > 1.0: restated.append((str(d_), float(r_.band_usd), round(now_usd, 2)))
    logs, st = strategy_logs(closes(S), marks, band_for=lambda act: band_days(cont, act)[1])
    ck = CK.ledger(L)
    try: health = H.check(now, bars, os.path.join(NT_E5N, 'logs'), OWN_BARS, REC, system=True)
    except Exception as e: health = dict(problems=[f"live checks failed: {type(e).__name__}: {e}"], warnings=[], info={})
    problems += health['problems']
    if ck.get('status') == 'STOP AND REVIEW': problems += [f for f in ck['flags'] if f.startswith('BAND LEG BELOW')]
    health['warnings'] += [f for f in ck.get('flags', []) if not f.startswith('BAND LEG BELOW')]
    big = [x_ for x_ in restated if abs(x_[2] - x_[1]) > 50]
    if big: health['warnings'].append(f"ledger day(s) recorded with different bars than today's: " + ', '.join(f"{d} ${a:+,.0f} -> ${b:+,.0f}" for d, a, b in big[:5]))
    summary = (f"Forward test: {ck.get('sessions', 0)} sessions, ${ck.get('usd', 0):+,.0f} (fair median ${ck.get('median', 0):+,.0f}, "
               f"stop line ${ck.get('p5', 0):+,.0f}) - {ck.get('status')}; {ck.get('checkpoint', '')}; {ck.get('dry_spell', '')}. "
               f"Profit target (shadow, not traded): {target.get('status', target.get('error', 'no sessions yet'))}. "
               f"2-ATR stop + 6-ATR target (shadow, not traded): {bracket_sh.get('status', bracket_sh.get('error', 'no sessions yet'))}.")
    health['summary'] = summary
    for nm, sh_ in (('profit target shadow', target), ('stop + target shadow', bracket_sh)):
        if sh_.get('error'): health['warnings'].append(f"{nm} not updated: {sh_['error']}")
        elif str(sh_.get('status', '')).startswith(('DROPPED', 'CANDIDATE', 'NOT ADOPTED')): health['warnings'].append(f"{nm}: {sh_['status']}")
    try: MAP.write(TRADE_MAP, bars, marks, L, health=dict(health, problems=problems))
    except Exception as e: problems.append(f"trade map not written: {type(e).__name__}: {e}")
    for tag, r in logs.items():
        if r.get('compared', 0) and r['prices_same'] < r['compared'] * 0.90: problems.append(f"NinjaTrader prices ({tag}) equal the raw contract prices on only {r['prices_same']} of {r['compared']} decisions - back-adjustment not removed correctly")
        if r.get('band_compared', 0) and r['band_same'] < r['band_compared'] * 0.97: problems.append(f"NinjaTrader decisions ({tag}) match Python on only {r['band_same']} of {r['band_compared']}")
        elif r.get('band_diff_last') and tag != 'MNQ_Backtest':
            d_ = r['band_diff_last']; health['warnings'].append(f"{tag}: decisions differ from Python on {r.get('last', '')} at {len(d_)} decision(s): " + '; '.join(d_[:4]) + (' ...' if len(d_) > 4 else ''))
        if r.get('orders_checked', 0) and r['orders_followed'] < r['orders_checked'] * 0.995: problems.append(f"NinjaTrader position ({tag}) followed the target on only {r['orders_followed']} of {r['orders_checked']} decisions")
    last_session = str(S.D.date.max().date()) if len(S.D) else ''
    own = sorted(glob.glob(os.path.join(OWN_BARS, 'MNQ_*', '*.csv')))
    status = dict(time=now.strftime('%Y-%m-%d %H:%M'), sessions_available=int(len(S.D)), last_session=last_session, ledger_sessions=int(len(L)),
                  ledger_max_dd=dd(x), ledger_total_usd=round(float(x.sum()), 2) if len(x) else 0.0, ledger_usd_per_day=round(float(x.mean()), 2) if len(x) else 0.0, ledger_t=round(t, 2),
                  added=[str(d) for d in new], csharp=dict(days_compared=bcmp, identical=bsame) if cb is not None else None, roll_offsets=[[str(pd.Timestamp(d).date()), o] for d, o in offs[-4:]],
                  own_bar_files=len(own), own_bars_last=os.path.basename(own[-1])[:-4] if own else '', strategy_decision_logs=logs, strategy_status=st, health=health, checkpoint=ck,
                  ledger_restated=restated, target_shadow=target, bracket_shadow=bracket_sh, warnings=health['warnings'], problems=problems)
    text = json.dumps(status, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    tmp = STATUS + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh: fh.write(text)
    os.replace(tmp, STATUS)
    line = (f"{status['time']} | bars to {last_session} | ledger {status['ledger_sessions']} sessions, ${status['ledger_total_usd']:+,.0f} "
            f"(${status['ledger_usd_per_day']:+,.0f}/day, t {status['ledger_t']:+.2f}, max drawdown ${status['ledger_max_dd']:,.0f}), added {len(new)} | C# vs Python "
            + (f"{bsame}/{bcmp} days identical" if cb is not None else 'not run') + " | "
            + ("; ".join(f"{k}: " + (f"{v['band_same']}/{v['band_compared']} decisions as Python, prices equal on {v.get('prices_same', '?')}/{v.get('compared', '?')}, "
                                      f"position followed the target {v['orders_followed']}/{v['orders_checked']}" if 'band_same' in v else v.get('note', v.get('error', 'not compared')))
                         for k, v in logs.items()) or "no strategy logs yet")
            + " | live: " + ("; ".join(f"{k}: {v.get('decisions_last_session', 0)}/{v.get('expected', '?')} decisions on {health['info'].get('last_full_session', '?')}, "
                                       f"{v.get('state', 'no status')}, roll in {v.get('roll', {}).get('days', '?')} days" for k, v in health['info'].items() if k in health['info'].get('live_accounts', [])) or 'not running')
            + f" | {summary}"
            + (" | WARNINGS: " + " / ".join(health['warnings']) if health['warnings'] else '')
            + (" | PROBLEMS: " + " / ".join(problems) if problems else " | ok"))
    with open(LOG, 'a', encoding='utf-8') as fh: fh.write(line + "\n")
    print(line)
    return 1 if problems else 0


def full_verify(now):
    try:
        subprocess.run([sys.executable.replace('pythonw.exe', 'python.exe'), '-B', os.path.join(HERE, 'e5n_verify.py')], cwd=HERE, capture_output=True, text=True,
                       timeout=3000, creationflags=NOWIN, encoding='utf-8', errors='replace')
        head = open(os.path.join(DATA, 'e5n_verify.txt'), encoding='utf-8').readline().strip()
        if not head.startswith(f"VERIFY {now:%Y-%m-%d}"): head = f"VERIFY {now:%Y-%m-%d %H:%M}: did not complete (no new result file)"
    except Exception as e: head = f"VERIFY {now:%Y-%m-%d %H:%M}: did not complete ({type(e).__name__}: {e})"
    try:
        with open(STATUS, encoding='utf-8') as fh: st = json.load(fh)
        st['verify'] = head; tmp = STATUS + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh: json.dump(st, fh, indent=1)
        os.replace(tmp, STATUS)
    except Exception: pass


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(__doc__); sys.exit(0 if sys.argv[1] in ('-h', '--help', '/?') else 2)
    try:
        rc = main(); full_verify(dt.datetime.now()); sys.exit(rc)
    except Exception as e:
        os.makedirs(DATA, exist_ok=True)
        with open(LOG, 'a', encoding='utf-8') as fh: fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M} | FAILED: {type(e).__name__}: {e}\n")
        raise
