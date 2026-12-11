import os, sys, shutil, tempfile
import datetime as dt
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import e5n_daily as D
import e5n_calendar as CAL
import e5n_band as B
import e5n_map as MAP

FAIL = []


def check(name, ok, info=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{info}]" if not ok and info else '')); ok or FAIL.append(name)


def fake_log(folder, px, marks, old=False, shift=0.0, bad_band=0.0, bad_orders=0.0, bad_last=0):
    os.makedirs(os.path.join(folder, 'logs'), exist_ok=True)
    x = px.copy().reset_index(drop=True); rng = np.random.default_rng(2)
    m = marks.assign(d=marks.time.dt.normalize(), minute=marks.time.dt.hour * 60 + marks.time.dt.minute - 570)
    x = x.merge(m[['d', 'minute', 'target']].rename(columns={'d': 'date', 'target': 'band'}), on=['date', 'minute'], how='left'); x['band'] = x.band.fillna(0).astype(int)
    band = x.band.copy()
    if bad_band: band[rng.random(len(x)) < bad_band] = 9
    if bad_last: band[np.flatnonzero((x.date == x.date.max()).values)[:bad_last]] = 9
    net = band.copy(); pos = net.shift(1).fillna(0).astype(int); pos[x.date != x.date.shift(1)] = 0
    if bad_orders: pos[rng.random(len(x)) < bad_orders] = 7
    cols = {'date': pd.to_datetime(x.date).dt.strftime('%Y-%m-%d'), 'time_et': '10:00', 'minute': x.minute}
    if old: cols.update(forecast=0.0, base_target=0, check=0.0, target=0, model='wf')
    cols.update(band=band, net=net, position=pos, close=x.close + shift, adjustment=0.0, sessions=30)
    pd.DataFrame(cols).to_csv(os.path.join(folder, 'logs', 'E5n_decisions_MNQ_Backtest.csv'), index=False)


def first_log(folder, px):
    os.makedirs(os.path.join(folder, 'logs'), exist_ok=True)
    pd.DataFrame({'date': pd.to_datetime(px.date).dt.strftime('%Y-%m-%d'), 'time_et': '10:00', 'minute': px.minute, 'forecast': 0.0, 'target': 0, 'model': 'wf', 'position': 0,
                  'close': px.close, 'adjustment': 0.0, 'sessions': 30}).to_csv(os.path.join(folder, 'logs', 'E5n_decisions_MNQ_Backtest.csv'), index=False)


check("T54 ledger commission: $0.61 a side before the Tradovate switch (2026-11-30), $0.94 from it; points unchanged",
      D.usd(10.0, 2.0, dt.date(2026, 11, 27)) == round(20.0 - 4 * D.SIDE_USD, 2) and D.usd(10.0, 2.0, dt.date(2026, 11, 30)) == round(20.0 - 4 * (D.SIDE_USD + 0.33), 2)
      and D.usd(10.0, 2.0) == D.usd(10.0, 2.0, dt.date(2026, 11, 27)))
check("T1 calendar: 2026-11-26 Thanksgiving and 11-27 are not full sessions, 11-25 is", not CAL.full_session(dt.date(2026, 11, 26))
      and not CAL.full_session(dt.date(2026, 11, 27)) and CAL.full_session(dt.date(2026, 11, 25)))
check("T2 calendar: Good Friday 2026-04-03 and Christmas are closed", not CAL.full_session(dt.date(2026, 4, 3)) and not CAL.full_session(dt.date(2026, 12, 25)))
a, keep = D.all_bars(); a = a[a.end >= '2026-05-01']; keep = keep[keep.end >= '2026-05-01'].reset_index(drop=True)
_last = keep.end.max()
if _last.hour < 16:
    a = a[a.end < _last.normalize()]; keep = keep[keep.end < _last.normalize()].reset_index(drop=True)
bars = D.minute_bars(keep); bars = bars[bars.date >= '2026-06-01']; S = D.Sessions(bars); px = D.closes(S)
check("T3 decision minutes with their prices exist on the recent NinjaTrader bars (75 a complete session)", len(px) > 3000 and len(S.D) > 60 and int(px.groupby('date').size().max()) == 75, f"{len(px)} minutes, {len(S.D)} sessions")
cont, offs = D.continuous(a, keep); bd, marks = D.band_days(cont); cb, err = D.csharp_band(cont)
bsame = sum(1 for d in bd if d in cb and cb[d] == bd[d])
check("T6 the C# band leg (one-minute feed) reproduces every Python day", err is None and len(bd) > 60 and bsame == len(bd) and set(cb) == set(bd), f"{bsame} of {len(bd)}; {err}")
holiday = [d for d in bd if B.is_short(d)]
check("T7 the band leg takes no trades on early-close days and is flat outside 09:35-16:00", not holiday and int(marks.target.abs().sum()) > 0
      and bool((marks[(marks.time.dt.hour * 60 + marks.time.dt.minute) >= 960].target == 0).all()), str(holiday))
tmp = tempfile.mkdtemp(); keep_dir = D.NT_E5N
try:
    D.NT_E5N = tmp
    fake_log(tmp, px, marks); logs, st = D.strategy_logs(px, marks); r = logs['MNQ_Backtest']
    check("T8 a correct log in the current layout: prices, decisions and position all match", r['compared'] == len(px) and r['prices_same'] == r['compared'] and r['format'] == 'band'
          and r['band_same'] == r['band_compared'] > 0 and r['orders_followed'] == r['orders_checked'] > 0, str(r))
    fake_log(tmp, px, marks, shift=296.5); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    check("T9 a back-adjusted Analyzer log (prices +296.5): prices flagged, decisions still match", r['prices_same'] == 0 and r['band_same'] == r['band_compared'] > 0, str(r))
    first_log(tmp, px); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    check("T10 a log from a build without these rules is named and not compared", r['compared'] == 0 and 'note' in r and 'band_same' not in r, str(r))
    fake_log(tmp, px, marks, old=True); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    check("T11 a log in the layout of build 9 or older (two legs) is still read: prices, decisions and position match", r['format'].startswith('two legs') and r['prices_same'] == r['compared'] == len(px)
          and r['band_same'] == r['band_compared'] > 0 and r['orders_followed'] == r['orders_checked'] > 0, str(r))
    fake_log(tmp, px, marks, bad_band=0.2); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    check("T13 a log with 20% wrong decisions: counted", r['band_same'] < 0.9 * r['band_compared'], str(r))
    fake_log(tmp, px, marks, bad_orders=0.1); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    check("T14 a log where the position ignores the target 10% of the time: counted", r['orders_followed'] < 0.95 * r['orders_checked'], str(r))
    fake_log(tmp, px, marks); clean = D.strategy_logs(px, marks)[0]['MNQ_Backtest'].get('band_diff_last')
    fake_log(tmp, px, marks, bad_last=2); r = D.strategy_logs(px, marks)[0]['MNQ_Backtest']; bdl = r.get('band_diff_last', [])
    check("T53 decisions that differ from Python on the last session are listed with time, both values and the distance to Python's band; none when all match",
          len(bdl) == 2 and all('live 9 / Python' in s and "pts from Python's band" in s for s in bdl) and r['band_same'] >= 0.97 * r['band_compared'] and clean == [], f"{bdl} / clean {clean}")
    lg56 = os.path.join(tmp, 'logs'); ev56 = os.path.join(lg56, 'E5n_events_MNQ_Backtest.txt'); head56 = '|live|Sim101|contracts 1, warm-up sessions 20, band days 30, account mode '; acts = [D.tag_activity(lg56, 'MNQ_Backtest')]
    for body in ('2026-12-01 09:00:00' + head56 + 'Fixed',
                 '2026-12-01 09:00:00' + head56 + 'Fixed, activity after 3' + chr(10) + '2026-12-02 09:30:00|sizing|Sim101|mode Funded, activity after 9' + chr(10)
                 + '2026-12-03 09:00:00' + head56 + 'Funded (start 50000, max units 4, known high 0, 1 unit until lock on), activity after 2' + chr(10) + '2026-12-03 16:10:00|terminated|Sim101|position Flat x0'):
        open(ev56, 'w').write(body + chr(10)); acts.append(D.tag_activity(lg56, 'MNQ_Backtest'))
    marks2 = D.band_days(cont, 2)[1]; calls = []; fake_log(tmp, px, marks2)
    r2 = D.strategy_logs(px, marks, band_for=lambda k: (calls.append(k), marks2)[1])[0]['MNQ_Backtest']; r0 = D.strategy_logs(px, marks)[0]['MNQ_Backtest']
    os.remove(ev56); r1 = D.strategy_logs(px, marks, band_for=lambda k: (calls.append(k), marks2)[1])[0]['MNQ_Backtest']
    check("T56 activity setting: read from the tag's latest 'live' line (none, no such text = 0; the newest of two wins); a tag at 2 is compared with the Python rules at 2, a tag at 0 as before",
          acts == [0, 0, 2] and calls == [2] and r2['band_same'] == r2['band_compared'] > 0 and r2.get('band_activity') == 2 and r0['band_same'] < r0['band_compared']
          and r1['band_same'] == r0['band_same'] and 'band_activity' not in r1 and 'band_activity' not in r0, f"{acts} {calls} {r2} {r0} {r1}")
    Lm = pd.DataFrame({'date': [str(d.date()) for d in S.D.date.iloc[-25:]], 'band_pts': 1.0, 'band_trips': 1.0, 'band_usd': [30.0, -10.0] * 12 + [30.0], 'csharp_same': True, 'recorded': 'x'})
    mp = os.path.join(tmp, 'map.html'); okm = MAP.write(mp, bars, marks, Lm); doc = open(mp, encoding='utf-8').read() if okm else ''
    check("T57 trade map: one panel a ledger session (21 shown), written from the ledger's own columns", okm and doc.count('<section class="day">') == 21 and 'winning sessions' in doc, str(okm))
finally:
    D.NT_E5N = keep_dir; shutil.rmtree(tmp, ignore_errors=True)
check("T58 forward ledger on this PC has the layout the nightly job appends to", not os.path.exists(D.LEDGER) or list(pd.read_csv(D.LEDGER).columns) == D.COLS)
import json as _json
import e5n_health as HL
day = dt.date(2026, 11, 13); fb = pd.DataFrame({'date': pd.Timestamp(day), 'pos': np.arange(390)})
now = dt.datetime(2026, 11, 13, 18, 45)


def live_env(rows=None, status=None, extra='', bars_own=None, bars_rec=None, old=False):
    t = tempfile.mkdtemp(); lg = os.path.join(t, 'logs'); own = os.path.join(t, 'bars'); rec = os.path.join(t, 'rec'); [os.makedirs(x) for x in (lg, os.path.join(own, 'MNQ_12-26'), os.path.join(rec, 'MNQ_12-26'))]
    head = "date,time_et,minute,forecast,base_target,check,target,model,band,net,position,close,adjustment,sessions" if old else "date,time_et,minute,band,net,position,close,adjustment,sessions"
    tail = "0.0,0,0.0,0,final,0,0,0,28000,0,40" if old else "0,0,0,28000,0,40"
    rows = HL.DECISIONS if rows is None else rows
    with open(os.path.join(lg, 'E5n_decisions_MNQ_Sim101.csv'), 'w') as fh:
        fh.write(head + "\n" + "".join(f"{day},{(570 + m) // 60:02d}:{(570 + m) % 60:02d},{m},{tail}\n" for m in rows) + extra)
    st = dict(state='running', updated_et=f"{now:%Y-%m-%d %H:%M:%S}", position='Flat', quantity=0, instrument='MNQ 12-26', connected=True, band_off=False, live_since='2026-11-12 10:00:00')
    st.update(status or {})
    with open(os.path.join(lg, 'E5n_status_MNQ_Sim101.json'), 'w') as fh: _json.dump(st, fh)
    for d_, b_ in ((own, bars_own), (rec, bars_rec)):
        if b_ is not None:
            nm = f'{day}.csv' if d_ == own else f'{day}_bars1minute.csv'
            b_.to_csv(os.path.join(d_, 'MNQ_12-26', nm), index=False)
    return t, lg, own, rec


def run(**kw):
    t, lg, own, rec = live_env(**kw)
    try: return HL.check(now, fb, lg, own, rec, free_gb={'C:\\': 500, 'D:\\': 500})
    finally: shutil.rmtree(t, ignore_errors=True)


h = run(); check("T15 a complete live day: no problems, 75/75 decisions", not h['problems'] and h['info']['MNQ_Sim101']['decisions_last_session'] == 75, str(h['problems']))
t_, lg_, own_, rec_ = live_env(old=True)
try: ho = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check("T15b a complete live day written by build 9 or older (two-leg layout) passes the same way", not ho['problems'] and ho['info']['MNQ_Sim101']['decisions_last_session'] == 75, str(ho['problems']))
h1 = run(status=dict(contracts=1, check15=True, band_contracts=1)); h0 = run(status=dict(contracts=0, check15=True, band_contracts=1))
check("T59 an instance still on an older build: the removed model leg trading there is a problem; switched off there (0) is not", any('Model leg x' in x for x in h1['problems']) and not any('Model leg' in x or 'settings differ' in x for x in h0['problems'] + h0['warnings']), str(h1['problems']) + str(h0['problems']) + str(h0['warnings']))
h = run(rows=[m for m in HL.DECISIONS if not 60 <= m <= 90])
check("T16 decisions missing 10:30-11:00 are found with their times", any('7 of 75 decisions missing' in x and '10:30-11:00' in x for x in h['problems']), str(h['problems']))
h = run(rows=[]); check("T17 a session with no decisions at all is reported", any('no decisions at all' in x for x in h['problems']), str(h['problems']))
t_, lg_, own_, rec_ = live_env(status=dict(updated_et='2026-11-12 17:30:00'))
try: h = HL.check(dt.datetime(2026, 11, 12, 18, 45), fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check("T18 a status not updated for 75 minutes on a Thursday evening (market open) is reported", any('no update for 75 minutes' in x for x in h['problems']), str(h['problems']))
hf = run(status=dict(updated_et='2026-11-13 16:58:00'))
check("T18b Friday 18:45 (market closed for the weekend): an older status is not an error", not any('no update' in x for x in hf['problems']), str(hf['problems']))
t_, lg_, own_, rec_ = live_env(status=dict(state='terminated', updated_et='2026-11-13 12:30:10'))
open(os.path.join(lg_, 'E5n_events_MNQ_Sim101.txt'), 'w').write('2026-11-13 12:30:10|terminated|Sim101|position Flat x0' + chr(10) + '2026-11-13 12:30:31|live|Sim101|restart' + chr(10))
try: hr = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check("T19b a restart (terminated, then live again) is not reported as stopped", not any('stopped' in x for x in hr['problems']) and any('restarted' in x for x in hr['info'].get('notes', [])), str(hr))
EV_OFF_ON = '2026-11-12 10:00:00|live|Sim101|start' + chr(10) + '2026-11-13 11:24:59|terminated|Sim101|position Short x1' + chr(10) + '2026-11-13 11:25:09|live|Sim101|restart' + chr(10)
EV_AFTER_CLOSE = '2026-11-12 10:00:00|live|Sim101|start' + chr(10) + '2026-11-13 17:03:34|terminated|Sim101|position Flat x0' + chr(10) + '2026-11-13 17:03:45|live|Sim101|restart' + chr(10)
for name_, rows_, ev_, want_ in (
        ("T19c a restart after the close still checks the whole session (75 expected)", HL.DECISIONS, EV_AFTER_CLOSE, lambda h: h['info']['MNQ_Sim101']['expected'] == 75 and not h['problems']),
        ("T19d a decision lost in a short restart is a warning, not a problem", [m for m in HL.DECISIONS if m != 115],
         '2026-11-12 10:00:00|live|Sim101|start' + chr(10) + '2026-11-13 11:24:59|terminated|Sim101|position Flat x0' + chr(10) + '2026-11-13 11:25:09|live|Sim101|restart' + chr(10),
         lambda h: not h['problems'] and any('skipped' in x and '11:25' in x for x in h['warnings'])),
        ("T19g E5n switched off in the session while it held a trade is a problem that names the time and the position", [m for m in HL.DECISIONS if m != 115],
         '2026-11-12 10:00:00|live|Sim101|start' + chr(10) + '2026-11-13 11:24:59|terminated|Sim101|position Short x1' + chr(10) + '2026-11-13 11:25:09|live|Sim101|restart' + chr(10),
         lambda h: sum('switched off at 11:24' in x and 'Short x1' in x and 'close it by hand' in x for x in h['problems']) == 1),
        ("T19h E5n switched off after the close while it held nothing in the session is not that problem", HL.DECISIONS, EV_AFTER_CLOSE,
         lambda h: not any('switched off at' in x for x in h['problems'])),
        ("T19i switched off in a trade and on again: the position taken back and closed with a real order is a warning, not a problem", [m for m in HL.DECISIONS if m != 115],
         EV_OFF_ON + '2026-11-13 11:26:00|carry|Sim101|started in the middle of a trade' + chr(10) + '2026-11-13 16:00:00|carry_close|Sim101|closing the account' + chr(10)
         + '2026-11-13 16:01:00|carry_closed|Sim101|BuyToCover 1 at 26002.5 - closed' + chr(10),
         lambda h: not any('switched off at' in x for x in h['problems']) and sum('switched off at 11:24' in x and 'position back at 11:26' in x and 'real order at 16:01' in x for x in h['warnings']) == 1),
        ("T19j the same, but the close order failed: a problem that names the failure and the switch-off", [m for m in HL.DECISIONS if m != 115],
         EV_OFF_ON + '2026-11-13 11:26:00|carry|Sim101|started in the middle of a trade' + chr(10) + '2026-11-13 16:00:00|carry_close|Sim101|closing the account' + chr(10)
         + '2026-11-13 16:02:00|carry_failed|Sim101|the order that closes the account position is Rejected - close it by hand' + chr(10),
         lambda h: sum('switched off at 11:24' in x and 'close it by hand' in x for x in h['problems']) == 1 and sum('at 16:02' in x and 'Rejected' in x for x in h['problems']) == 1),
        ("T19k switched off in a trade, on again after the rules left it: the leftover closed with a real order is a warning", [m for m in HL.DECISIONS if m != 115],
         EV_OFF_ON + '2026-11-13 11:26:00|orphan_close|Sim101|the account still holds the short 1' + chr(10) + '2026-11-13 11:27:00|carry_closed|Sim101|BuyToCover 1 at 26950 - closed' + chr(10),
         lambda h: not any('switched off at' in x for x in h['problems']) and sum('switched off at 11:24' in x and 'real order at 11:27' in x for x in h['warnings']) == 1),
        ("T19l taken back, then switched off again in the trade and left off: the second switch-off is the problem", [m for m in HL.DECISIONS if m != 115],
         EV_OFF_ON + '2026-11-13 11:26:00|carry|Sim101|started in the middle of a trade' + chr(10) + '2026-11-13 13:10:00|terminated|Sim101|position Short x1' + chr(10)
         + '2026-11-13 17:03:45|live|Sim101|restart' + chr(10),
         lambda h: sum('switched off at 13:10' in x and 'close it by hand' in x for x in h['problems']) == 1 and not any('switched off at 11:24' in x for x in h['problems'])),
        ("T19e decisions missing before an after-close restart are still a problem", [m for m in HL.DECISIONS if not 60 <= m <= 90], EV_AFTER_CLOSE,
         lambda h: any('7 of 75 decisions missing' in x for x in h['problems'])),
        ("T19f E5n off for hours mid-session: missing decisions are a problem", [m for m in HL.DECISIONS if m < 150],
         '2026-11-12 10:00:00|live|Sim101|start' + chr(10) + '2026-11-13 12:00:30|terminated|Sim101|position Flat x0' + chr(10) + '2026-11-13 17:03:45|live|Sim101|restart' + chr(10),
         lambda h: any('decisions missing' in x and '12:00-15:55' in x for x in h['problems']))):
    t_, lg_, own_, rec_ = live_env(rows=rows_, status=dict(live_since=[ln for ln in ev_.strip().splitlines() if '|live|' in ln][-1].split('|')[0]))
    open(os.path.join(lg_, 'E5n_events_MNQ_Sim101.txt'), 'w').write(ev_)
    try: hx = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
    finally: shutil.rmtree(t_, ignore_errors=True)
    check(name_, want_(hx), str(hx['problems']) + str(hx['warnings']))
h = run(status=dict(state='refused', halt_note='not started: test')); check("T19 a refused start is reported with its reason", any('refused' in x and 'test' in x for x in h['problems']), str(h['problems']))
h = run(extra="garbage line\n2026-11-13,09:45,15,0,0,0,28000,0,40\n")
check("T20 broken lines and duplicate decisions are reported", any('broken line' in x for x in h['problems']) and any('duplicate' in x for x in h['problems']), str(h['problems']))
tt = [f"{day} {(570 + i) // 60:02d}:{(570 + i) % 60:02d}" for i in range(1, 391)]
a_ = pd.DataFrame({'time_et': tt, 'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': 28000.0, 'volume': 5}); b_ = a_.copy(); b_.loc[::10, 'close'] = 28001.0
h = run(bars_own=a_, bars_rec=a_); check("T21 strategy bar log and recorder that agree pass", not h['problems'] and '100.0%' in h['info'].get('own_vs_recorder', ''), str(h))
h = run(bars_own=a_, bars_rec=b_); b2 = a_.copy(); b2.loc[::10, 'close'] = 28003.0
h = run(bars_own=a_, bars_rec=b2)
check("T22 strategy bar log and recorder 3 points apart on 10% of minutes: warning; 1 tick apart: nothing", any('differ by more than 2 ticks' in x for x in h['warnings']) and not h['problems'] and not any('2 ticks' in x for x in run(bars_own=a_, bars_rec=a_.assign(close=np.where(np.arange(len(a_)) % 10 == 0, 28000.25, 28000.0)))['warnings']), str(h))
r1 = HL.roll_info('MNQ 12-26', dt.date(2026, 12, 8)); r2 = HL.roll_info('MNQ 12-26', dt.date(2026, 12, 14)); r3 = HL.roll_info('MNQ 03-27', dt.date(2026, 12, 15))
check("T23 rollover dates: MNQ 12-26 rolls Mon 2026-12-14 (next 03-27), 03-27 rolls Mon 2027-03-15",
      str(r1['roll']) == '2026-12-14' and r1['days_to_roll'] == 6 and r1['next_contract'] == '03-27' and r2['days_to_roll'] == 0 and str(r3['roll']) == '2027-03-15', f"{r1} {r3}")
t_, lg_, own_, rec_ = live_env()
try:
    hw = HL.check(dt.datetime(2026, 12, 8, 18, 45), fb, lg_, own_, rec_, free_gb={'C:\\': 500, 'D:\\': 10})
    hp = HL.check(dt.datetime(2026, 12, 14, 18, 45), fb, lg_, own_, rec_, free_gb={'C:\\': 500, 'D:\\': 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check("T24 a roll within 7 days is a warning, a passed roll and a nearly full disk are problems",
      any('rolls on Mon 2026-12-14' in x for x in hw['warnings']) and any('has rolled' in x for x in hp['problems']) and any('disk D: only 10 GB' in x for x in hw['problems']), f"{hw} {hp}")
t_, lg_, own_, rec_ = live_env()
tk = os.path.join(t_, 'ticks', 'MNQ_12-26'); os.makedirs(tk)
try:
    with open(os.path.join(tk, f'{day}.csv'), 'w') as fh:
        fh.write('time_et,price,size,bid,ask,bid_size,ask_size' + chr(10))
        line = f'{day} 10:00:00.123,28000.25,1,28000,28000.25,12,9' + chr(10)
        fh.write(line * 300000)
    rs = os.path.join(t_, 'rec_status.json'); open(rs, 'w').write('{"state": "terminated", "updated_utc": "2026-11-12 16:42:14"}')
    hk = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500}, rec_status=rs, ticks_dir=os.path.join(t_, 'ticks'))
    check("T27 a full E5n tick file is accepted and then the separate recorder is not required", not hk['warnings'] and hk['info'].get('own_ticks_mb', 0) > 10, str(hk))
    with open(os.path.join(tk, f'{day}.csv'), 'w') as fh: fh.write('time_et,price,size,bid,ask,bid_size,ask_size' + chr(10) + line * 1000)
    hs = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500}, rec_status=rs, ticks_dir=os.path.join(t_, 'ticks'))
    check("T28 a short E5n tick file is reported, and the recorder's absence is then reported too", any('tick writing stopped' in x for x in hs['warnings']) and any('recorder' in x for x in hs['warnings']), str(hs['warnings']))
finally: shutil.rmtree(t_, ignore_errors=True)
import e5n_checkpoints as CK
r1 = CK.ledger(pd.DataFrame({'band_usd': [-100.0] * 60})); r2 = CK.ledger(pd.DataFrame({'band_usd': [40.0] * 60}))
check("T29 checkpoints: -$6,000 after 60 sessions is STOP AND REVIEW at the 60-session checkpoint; +$2,400 is on track",
      r1['status'] == 'STOP AND REVIEW' and r1['checkpoint'].startswith('60-session') and r2['status'] == 'on track' and r1['p5'] == -1226 and any(f.startswith('BAND LEG BELOW') for f in r1['flags']), str((r1, r2)))
import e5n_target as TGT
tm = pd.date_range('2026-11-16 09:31', '2026-11-16 16:00', freq='min'); op = np.full(len(tm), 100.0)
op[31:60] = 100.0 - np.arange(29) * 1.0; op[60:] = 95.0
cont_t = pd.DataFrame({'end': tm, 'o': op, 'h': op, 'l': op, 'c': op, 'v': 1.0})
mt = pd.date_range('2026-11-16 09:35', '2026-11-16 16:00', freq='5min'); tgv = np.zeros(len(mt)); tgv[5:20] = -1.0
marks_t = pd.DataFrame({'time': mt, 'target': tgv, 'ub': 105.0, 'lb': 95.0})
sh_t = TGT.shadow(cont_t, marks_t); r_t = sh_t.iloc[0]
check("T32 band target shadow: a short from 100 with a 5-point half-width leaves one minute after the open profit reaches 10 points (at 89), not at the leg's exit (95)",
      len(sh_t) == 1 and r_t.trades == 1 and r_t.hits == 1 and abs(r_t.diff_pts - 6.0) < 1e-9, str(sh_t.values.tolist()))
sh_n = TGT.shadow(cont_t, marks_t.assign(ub=120.0, lb=80.0)); check('T33 band target shadow: no hit when the target is not reached', sh_n.hits.sum() == 0 and sh_n.diff_pts.sum() == 0.0)
s_a = TGT.summary(pd.DataFrame({'trades': [1] * 252, 'hits': [1] * 20 + [0] * 232, 'diff_usd': [40.0] * 20 + [0.0] * 232}))
s_b = TGT.summary(pd.DataFrame({'trades': [1] * 252, 'hits': [1] * 20 + [0] * 232, 'diff_usd': [-40.0] * 20 + [0.0] * 232})); s_c = TGT.summary(pd.DataFrame({'trades': [1] * 30, 'hits': [0] * 30, 'diff_usd': [0.0] * 30}))
check('T34 band target shadow lines: +$800 at 252 sessions = candidate, -$800 = dropped, earlier = collecting', s_a['status'].startswith('CANDIDATE') and s_b['status'].startswith('DROPPED') and s_c['status'].startswith('collecting'), str((s_a, s_b, s_c)))
import gzip, glob, time
d_ = tempfile.mkdtemp()
try:
    c_ = os.path.join(d_, 'MNQ_12-26'); os.makedirs(c_); body = 'time_et,side,op,level,price,size\n' + ''.join(f'2026-11-16 09:30:00.{i:03d},B,U,{i % 10},25000.25,{i}\n' for i in range(1000))
    old_, new_ = os.path.join(c_, '2026-11-16.csv'), os.path.join(c_, '2026-11-17.csv')
    for p_ in (old_, new_):
        with open(p_, 'w', newline='') as fh_: fh_.write(body)
        os.utime(p_, (time.time() - 7200, time.time() - 7200))
    n_ = HL.compress_depth(d_, dt.date(2026, 11, 17))
    ok_ = n_ == 1 and not os.path.exists(old_) and os.path.exists(new_) and gzip.open(old_ + '.gz', 'rt', newline='').read() == body and not glob.glob(os.path.join(c_, '*.tmp'))
    check('T35 order-book files: finished days are gzip-compressed byte for byte, the current day is left alone', ok_, f'compressed {n_}')
finally: shutil.rmtree(d_, ignore_errors=True)
import e5n_checkpoints as CK2
g4 = 1008 / 252
ok36 = (CK2.line(1008, CK2.MED) == CK2.MED[-1] * g4 and abs(CK2.line(1008, CK2.P5, CK2.MED) - (CK2.MED[-1] * g4 - (CK2.MED[-1] - CK2.P5[-1]) * 2)) < 1e-9
        and CK2.line(252, CK2.P5, CK2.MED) == CK2.P5[-1] and CK2.line(21, CK2.P5, CK2.MED) == CK2.P5[0])
check('T36 checkpoint lines after 252 sessions: the median grows with sessions, the 5% line with the square root', ok36)
n1, s1_ = CK2.dry_spell([10, 20, -5, -5]); n2, s2_ = CK2.dry_spell([50] + [-1] * 40); n3, s3_ = CK2.dry_spell([100] + [-0.1] * 260); n4, _ = CK2.dry_spell([5, 5])
import json as _j
check('T39 checkpoint result is plain JSON (no numpy values)', isinstance(n1, int) and bool(_j.dumps(CK2.ledger(pd.DataFrame({'band_usd': [10.0, -5.0]})))))
check('T38 dry-spell gauge: sessions since the last high, graded normal / long / longer than ever', n1 == 2 and 'normal' in s1_ and n2 == 40 and 'long but seen' in s2_ and n3 == 260 and 'LONGER' in s3_ and n4 == 0,
      str((n1, s1_, n2, n3, n4)))
mt9 = marks_t.assign(atr=1.0); b9 = TGT.bracket(cont_t, mt9).iloc[0]
b9s = TGT.bracket(cont_t.assign(o=200.0 - cont_t.o, h=200.0 - cont_t.h, l=200.0 - cont_t.l, c=200.0 - cont_t.c), mt9).iloc[0]
check('T41 band bracket shadow: a short running 6+ points in its favour leaves at the next minute after +6 ATR; one running 2 points against it leaves after -2 ATR',
      b9.trades == 1 and b9.hits == 1 and abs(b9.diff_pts - (95.0 - 93.0)) < 1e-9 and b9s.hits == 1 and abs(b9s.diff_pts - ((200 - 95.0) - (200 - 97.0))) < 1e-9, str((b9.values.tolist(), b9s.values.tolist())))
d8 = tempfile.mkdtemp()
try:
    os.makedirs(os.path.join(d8, 'log'))
    with open(os.path.join(d8, 'log', 'log.20261117.00000.txt'), 'w') as fh8:
        fh8.write("2026-11-17 12:45:00:422|1|64|Instrument='MNQ 12-26' Account='Sim101' Average price=27005 Quantity=1 Market position=Short Operation=Operation_Add\n"
                  "2026-11-17 16:00:01:145|1|64|Instrument='MNQ 12-26' Account='Sim101' Average price=26953 Quantity=1 Market position=Short Operation=Update\n"
                  "2026-11-17 16:00:02:000|1|64|Instrument='MNQ 12-26' Account='Other' Average price=0 Quantity=0 Market position=Flat Operation=Remove\n")
    ap8 = HL.account_position_from_nt_log(d8, 'Sim101', dt.date(2026, 11, 17))
    check('T40 a position left on the account after the close is read from NinjaTrader\'s own log (per account)', ap8 == ('Short', 1, '16:00:01'), str(ap8))
    with open(os.path.join(d8, 'log', 'log.20261117.00001.txt'), 'w') as fh8:
        fh8.write("2026-11-17 19:00:41:420|1|64|Instrument='MNQ 12-26' Account='Sim101' Average price=0 Quantity=0 Market position=Flat Operation=Remove\n")
    ap8b = HL.account_position_from_nt_log(d8, 'Sim101', dt.date(2026, 11, 17))
    check('T40b the leftover is still reported after it was closed by hand later that evening (and a second log file after a NinjaTrader restart is read)', ap8b == ('Short', 1, '16:00:01'), str(ap8b))
finally: shutil.rmtree(d8, ignore_errors=True)
d7 = tempfile.mkdtemp()
try:
    for c7, px7 in (('MNQ_12-26', 25000.0), ('MNQ_03-27', 25280.0)):
        os.makedirs(os.path.join(d7, c7))
        with open(os.path.join(d7, c7, '2026-12-14.csv'), 'w', newline='') as fh7: fh7.write('time_et,open,high,low,close,volume\n2026-12-14 10:00,1,1,1,%s,1\n' % px7)
    fx7 = pd.DataFrame({'time_et': ['2026-12-14 10:00:00'], 'action': ['Buy'], 'price': [25280.5], 'quantity': [1]})
    fc7 = HL.fill_costs(fx7, d7)
    check('T37 fill cost on a roll day is measured against the contract that was traded (not the other one, ~280 points away)', len(fc7) == 1 and abs(fc7.ticks.iloc[0] - 2.0) < 1e-9, str(fc7.values.tolist()))
finally: shutil.rmtree(d7, ignore_errors=True)
d8 = tempfile.mkdtemp()
try:
    bd8, td8 = os.path.join(d8, 'bars', 'MNQ_12-26'), os.path.join(d8, 'ticks', 'MNQ_12-26'); os.makedirs(bd8); os.makedirs(td8)
    for dd, start, end in ((dt.date(2026, 11, 12), 18 * 60, 24 * 60), (dt.date(2026, 11, 13), 0, 17 * 60)):
        mins = range(start, end)
        pd.DataFrame({'time_et': [f"{pd.Timestamp(dd) + pd.Timedelta(minutes=m + 1):%Y-%m-%d %H:%M}" for m in mins], 'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': 1.0, 'volume': 3}).to_csv(os.path.join(bd8, f'{dd}.csv'), index=False)
        tk = [(f"{pd.Timestamp(dd) + pd.Timedelta(minutes=m, seconds=s):%Y-%m-%d %H:%M:%S}.000", 1.0, z, 1.0, 1.0, 1, 1) for m in mins for s, z in ((10, 1), (40, 2))]
        pd.DataFrame(tk, columns=['time_et', 'price', 'size', 'bid', 'ask', 'bid_size', 'ask_size']).to_csv(os.path.join(td8, f'{dd}.csv'), index=False)
    tc8 = HL.tick_completeness(os.path.join(d8, 'ticks'), os.path.join(d8, 'bars'), dt.date(2026, 11, 13))
    check('T42 ticks complete: tick volume equals bar volume on every minute of the session (18:00 the evening before to 17:00)', tc8['runs'] == [] and tc8['minutes'] == 23 * 60 and tc8['ticks'] == tc8['bar'] == 3 * 23 * 60, str({k: tc8[k] for k in ('bar', 'ticks', 'minutes')}))
    f8 = os.path.join(td8, '2026-11-13.csv'); t8 = pd.read_csv(f8)
    keep = ~t8.time_et.str.slice(11, 16).between('10:00', '10:04') & (t8.time_et != '2026-11-13 14:30:40.000')
    t8[keep].to_csv(f8, index=False)
    tc8 = HL.tick_completeness(os.path.join(d8, 'ticks'), os.path.join(d8, 'bars'), dt.date(2026, 11, 13))
    rr = [HL.fmt_run(r) for r in tc8['runs']]
    check('T43 missing ticks are found to the minute and the contract: 10:01-10:05 (15) and 14:31 (2)', rr == ['11-13 10:01-10:05 (15 contracts)', '11-13 14:31 (2 contracts)'] and tc8['bar'] - tc8['ticks'] == 17, str(rr))
finally: shutil.rmtree(d8, ignore_errors=True)
t_, lg_, own_, rec_ = live_env()
with open(os.path.join(lg_, 'E5n_fills_MNQ_Sim101.csv'), 'w') as fh9:
    fh9.write("time_et,order,action,quantity,price,position_after\n2026-11-13 11:20:00.420,E5nShort,SellShort,1,26964.75,-1\n"
              "2026-11-13 12:11:00.000,E5nCover,BuyToCover,1,26935.75,0\n2026-11-13 12:35:00.404,E5nLong,Buy,1,27014.75,1\n")
try: h9 = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check('T44 a paper exit while waiting until flat (stamped on the bar, :00.000) is named and left out of the fills', h9['info']['MNQ_Sim101'].get('fills_last_session') == 2 and any('paper exits' in x and '12:11' in x and 'check the account position' in x for x in h9['warnings']), str(h9['warnings']))
t_, lg_, own_, rec_ = live_env()
with open(os.path.join(lg_, 'E5n_fills_MNQ_Sim101.csv'), 'w') as fh9:
    fh9.write("time_et,order,action,quantity,price,position_after" + chr(10) + "2026-11-13 11:20:00.420,E5nShort,SellShort,1,26964.75,-1" + chr(10)
              + "2026-11-13 12:10:00.512,E5nCarry,BuyToCover,1,26936.25,0" + chr(10) + "2026-11-13 12:11:00.000,E5nCover,BuyToCover,1,26935.75,0" + chr(10))
try: h9 = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check('T44b a paper exit next to a real close order: the warning names the real order, which counts as a fill', h9['info']['MNQ_Sim101'].get('fills_last_session') == 2
      and any('paper exits' in x and 'real order at 12:10:00' in x and 'check the account position' not in x for x in h9['warnings']), str(h9['warnings']))
d10 = tempfile.mkdtemp()
try:
    os.makedirs(os.path.join(d10, 'log'))
    q = chr(39)
    def exl(ts, px, side, oid): return f"2026-11-13 {ts}|1|8|Execution={q}x{oid}{q} Instrument={q}MNQ 12-26{q} Account={q}Sim101{q} Exchange=Default Price={px} Quantity=1 Market position={side} Operation=Operation_Add Order={q}{oid}{q} Time={q}x{q}"
    def orl(ts, oid, acct, name, state, extra=''): return f"2026-11-13 {ts}|1|32|Order={q}{oid}/{acct}{q} Name={q}{name}{q} New state={q}{state}{q} Instrument={q}MNQ 12-26{q}{extra}"
    L10 = [orl('10:35:00:300', 'a1', 'Sim101', 'E5nLong', 'Filled'), exl('10:35:00:415', '27028.5', 'Long', 'a1'),
           orl('11:00:00:300', 'a2', 'Sim101', 'E5nSell', 'Filled'), exl('11:00:00:414', '27050', 'Short', 'a2'),
           orl('13:10:05:000', 'm1', 'Sim101', 'Close', 'Filled'), exl('13:10:05:100', '27100.25', 'Long', 'm1'),
           orl('09:40:46:002', 'r1', 'EVAL-ACCT-00678', 'Entry', 'Rejected', f" Error={q}Order rejected{q} Native error={q}Order can be placed by administrators only{q}"),
           f"2026-11-13 11:25:09:008|1|4|Enabling NinjaScript strategy {q}E5nStrategy/1{q} : On starting a real-time strategy - StartBehavior=WaitUntilFlat Position=MNQ 12-26 1S AccountPosition=MNQ 12-26 1S EntryHandling=All entries",
           "2026-11-13 12:00:00:000|1|2|Bullenox: Primary connection=ConnectionLost, Price feed=ConnectionLost",
           "2026-11-13 12:00:20:000|1|2|Bullenox: Primary connection=Connected, Price feed=Connected"]
    open(os.path.join(d10, 'log', 'log.20261113.00000.txt'), 'w').write(chr(10).join(L10) + chr(10))
    fx10 = pd.DataFrame({'time_et': ['2026-11-13 10:35:00.415', '2026-11-13 11:00:00.414', '2026-11-13 14:00:00.400'], 'action': ['Buy', 'Sell', 'SellShort'],
                         'quantity': [1, 1, 1], 'price': [27028.5, 27050.0, 27000.0]})
    P10, W10, I10 = HL.nt_log_audit(d10, 'Sim101', dt.date(2026, 11, 13), fx10)
    check('T45 account audit: E5n fills match NinjaTrader executions (2/3), a trade by hand in the session and a fill never executed are problems',
          I10['executions_matched'].startswith('2/3') and any('did not make' in x and '13:10:05' in x and "'Close'" in x for x in P10) and any('never executed' in x and '14:00:00' in x for x in P10), str(P10))
    L10b = [orl('11:20:00:300', 'a1', 'Sim101', 'E5nShort', 'Filled'), exl('11:20:00:415', '26964.75', 'Short', 'a1'),
            orl('12:10:00:300', 'c1', 'Sim101', 'E5nCarry', 'Filled'), exl('12:10:00:400', '26936', 'Long', 'c1'), exl('12:10:00:430', '26936.5', 'Long', 'c1')]
    os.makedirs(os.path.join(d10, 'b', 'log'))
    open(os.path.join(d10, 'b', 'log', 'log.20261113.00000.txt'), 'w').write(chr(10).join(L10b) + chr(10))
    fx10b = pd.DataFrame({'time_et': ['2026-11-13 11:20:00.415', '2026-11-13 12:10:00.512'], 'order': ['E5nShort', 'E5nCarry'], 'action': ['SellShort', 'BuyToCover'], 'quantity': [1, 2], 'price': [26964.75, 26936.25]})
    P10b, W10b, I10b = HL.nt_log_audit(os.path.join(d10, 'b'), 'Sim101', dt.date(2026, 11, 13), fx10b)
    check("T45b account audit: the real close order's executions (two partial fills, one logged line) are E5n's own, not a trade by hand", not P10b and not any('did not make' in x for x in W10b), str(P10b) + str(W10b))
    check('T46 account audit: a rejected order elsewhere is named with its reason (account masked), a start while holding a position is warned',
          any('...678' in x and 'administrators only' in x for x in W10) and not any('EVAL-ACCT' in x for x in W10) and any('11:25:09' in x and 'held 1S' in x for x in W10), str(W10))
    check('T47 account audit: a connection loss during the session is a problem', any('connection down during the session' in x and '12:00:00' in x for x in P10), str(P10))
    check('T48 fill delays: a fill 4.2 s after the decision minute is named, 0.4 s is not',
          HL.fill_delays(pd.DataFrame({'time_et': ['2026-11-13 10:35:00.415', '2026-11-13 10:40:04.200']}), dt.date(2026, 11, 13)) == [('10:40:04', 4.2)])
    fake = {'PauseUpdates': '2026-11-15T10:00:00Z', 'Get-WinEvent': '2026-11-13 03:12' + chr(10), 'w32tm': '13:00:00, -1.5432100s'}
    sP, sW, sI = HL.system_checks(dt.datetime(2026, 11, 13, 18, 45), run=lambda cmd: next((v for k, v in fake.items() if k in ' '.join(cmd)), ''))
    check('T49 system: Windows Update pause ending in 2 days, a power cut and a clock 1.5 s off are all warned',
          any('pause ends' in x for x in sW) and any('without a clean shutdown' in x and '03:12' in x for x in sW) and any('-1.54 s' in x for x in sW), str(sW))
    bd = os.path.join(d10, 'bars', 'MNQ_12-26'); td = os.path.join(d10, 'ticks', 'MNQ_12-26'); os.makedirs(bd); os.makedirs(td)
    pd.DataFrame({'time_et': ['2026-11-13 10:01', '2026-11-13 10:02'], 'open': [1.0, 2.0], 'high': [3.0, 4.0], 'low': [1.0, 2.0], 'close': [2.0, 3.0], 'volume': [3, 3]}).to_csv(os.path.join(bd, '2026-11-13.csv'), index=False)
    pd.DataFrame({'time_et': ['2026-11-13 10:00:10.000', '2026-11-13 10:00:20.000', '2026-11-13 10:00:50.000', '2026-11-13 10:01:10.000', '2026-11-13 10:01:20.000', '2026-11-13 10:01:50.000'],
                  'price': [1.0, 3.0, 2.0, 2.0, 4.5, 3.0], 'size': [1, 1, 1, 1, 1, 1], 'bid': 1.0, 'ask': 1.0, 'bid_size': 1, 'ask_size': 1}).to_csv(os.path.join(td, '2026-11-13.csv'), index=False)
    tc10 = HL.tick_completeness(os.path.join(d10, 'ticks'), os.path.join(d10, 'bars'), dt.date(2026, 11, 13))
    check('T50 bars vs ticks: a bar whose high differs from its ticks (4 vs 4.5) is named; the matching bar passes', tc10['ohlc_checked'] == 2 and len(tc10['ohlc_bad']) == 1 and '10:02' in tc10['ohlc_bad'][0], str(tc10['ohlc_bad']))
finally: shutil.rmtree(d10, ignore_errors=True)
t_, lg_, own_, rec_ = live_env(bars_own=pd.DataFrame({'time_et': [f"{pd.Timestamp(day) + pd.Timedelta(minutes=571 + m):%Y-%m-%d %H:%M}" for m in range(390) if not 100 <= m < 103],
                                                     'open': 1.0, 'high': 1.0, 'low': 1.0, 'close': 1.0, 'volume': 1}))
try: h11 = HL.check(now, fb, lg_, own_, rec_, free_gb={'C:' + chr(92): 500, 'D:' + chr(92): 500})
finally: shutil.rmtree(t_, ignore_errors=True)
check('T51 a regular session with 3 bar minutes missing is a problem naming them (11:11-11:13)', any('387 of 390' in x and '11:11-11:13' in x for x in h11['problems']), str(h11['problems']))
r_up = CK.ledger(pd.DataFrame({'band_usd': [24.0] * 34})); r_dn = CK.ledger(pd.DataFrame({'band_usd': [-60.0] * 34}))
check('T55 the stop line, status and dry spell follow the ledger alone (+$816 after 34 sessions is no stop; -$2,040 is below the 5% line)',
      r_up['status'] != 'STOP AND REVIEW' and r_up['usd'] == 816.0 and r_dn['status'] == 'STOP AND REVIEW' and r_dn['dry_sessions'] == 34, str((r_up, r_dn)))
print('ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL))
sys.exit(1 if FAIL else 0)
