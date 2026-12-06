r"""DB family CT (DB_PLAN.txt amendment 5): leveraged-fund positioning in Nasdaq-100 futures (CFTC Traders in Financial Futures).
    python db_cot.py fetch    yearly CFTC files -> data\web\cftc\tff_nasdaq.csv
    python db_cot.py run      CT1 band-leg filter, CT2 day sleeve
"""
import os, sys, io, time, zipfile, urllib.request
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd
import red_rules as RR
import db_events as EV

DIR = os.path.join(EV.WEB, 'cftc'); OUT = os.path.join(DIR, 'tff_nasdaq.csv'); CODE = '209742'


def fetch():
    os.makedirs(DIR, exist_ok=True); parts = []
    urls = ['https://www.cftc.gov/files/dea/history/fin_fut_txt_2006_2016.zip'] + [f'https://www.cftc.gov/files/dea/history/fut_fin_txt_{y}.zip' for y in range(2017, 2027)]
    for u in urls:
        f = os.path.join(DIR, os.path.basename(u))
        if not os.path.exists(f):
            req = urllib.request.Request(u, headers={'User-Agent': 'research-client/1.0'})
            with urllib.request.urlopen(req, timeout=120) as r: open(f, 'wb').write(r.read())
            time.sleep(1)
        z = zipfile.ZipFile(f)
        for nm in z.namelist():
            x = pd.read_csv(io.BytesIO(z.read(nm)), dtype=str, low_memory=False)
            x.columns = [c.strip() for c in x.columns]
            code = [c for c in x.columns if c.startswith('CFTC_Contract_Market_Code')][0]
            k = x[x[code].str.strip() == CODE]
            print(f"   {os.path.basename(u)} {nm}: {len(x):,} rows, Nasdaq mini {len(k)}", flush=True); parts.append(k)
    a = pd.concat(parts, ignore_index=True)
    dcol = [c for c in a.columns if c.startswith('Report_Date_as_YYYY-MM-DD') or c == 'Report_Date_as_YYYY_MM_DD'][0]
    keep = {'date': dcol, 'oi': 'Open_Interest_All', 'lev_long': 'Lev_Money_Positions_Long_All', 'lev_short': 'Lev_Money_Positions_Short_All',
            'am_long': 'Asset_Mgr_Positions_Long_All', 'am_short': 'Asset_Mgr_Positions_Short_All', 'name': 'Market_and_Exchange_Names'}
    o = pd.DataFrame({k: a[v].str.strip() for k, v in keep.items()})
    o['date'] = pd.to_datetime(o.date)
    for c in ('oi', 'lev_long', 'lev_short', 'am_long', 'am_short'): o[c] = o[c].str.replace(',', '').astype(float)
    o = o.drop_duplicates('date').sort_values('date').reset_index(drop=True); o.to_csv(OUT, index=False)
    gaps = o.date.diff().dt.days.value_counts().sort_index()
    print(f"{len(o)} weekly reports {o.date.min():%Y-%m-%d} .. {o.date.max():%Y-%m-%d}; names {o.name.unique()[:3]}; report spacing (days: count) {dict(gaps)}")


def zscores():
    o = pd.read_csv(OUT, parse_dates=['date']); o['net'] = (o.lev_long - o.lev_short) / o.oi
    m = o.net.shift(1).rolling(156, min_periods=156).mean(); s = o.net.shift(1).rolling(156, min_periods=156).std()
    o['z'] = (o.net - m) / s
    o['use_from'] = o.date + pd.to_timedelta((8 - o.date.dt.weekday) % 7, unit='D')
    o.loc[o.use_from <= o.date + pd.Timedelta(days=3), 'use_from'] += pd.Timedelta(days=7)
    for a, b in (('2013-09-24', '2013-11-19'), ('2018-12-18', '2019-03-05'), ('2025-09-23', '2026-01-13')):
        o.loc[(o.date >= a) & (o.date <= b), 'z'] = np.nan
    return o.dropna(subset=['z']).reset_index(drop=True)


def z_on(o, days):
    u = o.use_from.values.astype('datetime64[D]'); i = np.searchsorted(u, days.astype('datetime64[D]'), side='right') - 1
    z = np.where(i >= 0, o.z.values[np.clip(i, 0, None)], np.nan)
    age = np.where(i >= 0, (days.astype('datetime64[D]') - u[np.clip(i, 0, None)]).astype(int), 999)
    return np.where(age <= 6, z, np.nan)


def sleeve(name, o):
    d = RR.load(name); ix, day = EV.index(d); a, b = (EV.dnum(x) for x in RR.WIN[name])
    days = np.unique(day[(d['md'] >= 570) & (d['md'] < 960)]); days = days[(days >= a) & (days <= b)]
    z = z_on(o, (days * 86400).astype('datetime64[s]')); tr = []
    for dy, zz in zip(days, z):
        if not np.isfinite(zz) or abs(zz) < 1.5: continue
        o_in, o_out = EV.px(d, ix, dy, 575, 'o'), EV.px(d, ix, dy, 955, 'o')
        if o_in is not None and o_out is not None: tr.append((dy, (-1 if zz > 0 else 1) * (o_out - o_in) / EV.px(d, ix, dy, 575, 'raw_o') * RR.NUSD))
    return tr


def run():
    import e5b_lab as L, e5c_fast as C, e5u_bandml as UB
    t0 = time.time(); o = zscores(); EV.RES = os.path.join(HERE, 'DB_RESULTS.txt')
    EV.say(); EV.say("=" * 160); EV.say(f"DB family CT  CROWDED LEVERAGED FUNDS (CFTC TFF, Nasdaq-100 mini)  db_cot.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}"); EV.say("=" * 160)
    EV.say(f"   reports with a z-score: {len(o)} ({o.date.min():%Y-%m-%d} .. {o.date.max():%Y-%m-%d}); weeks with z >= 1.5: {int((o.z >= 1.5).sum())}, <= -1.5: {int((o.z <= -1.5).sum())}; "
           f"report -> first use: {', '.join(f'{a:%a %m-%d}->{b:%a %m-%d}' for a, b in zip(o.date.tail(3), o.use_from.tail(3)))}")
    g = EV.grade(sleeve('nq', o), EV.C235); ok = g['t'] >= 2.6 and g['td5'] >= 2.0 and g['lose'] <= g['ny'] / 2
    EV.say(f"   CT2 day sleeve NQ 2010-19: {g['n']:4d} ${g['per']:+7.1f} a trade t {g['t']:+6.2f} (zero cost {g['t0']:+6.2f}) drop-5 {g['td5']:+6.2f} years against {g['lose']}/{g['ny']} -> {'PASSES DISCOVERY' if ok else 'dead'}")
    if ok:
        for m in ('mnqx', 'es', 'mes'):
            h = EV.grade(sleeve(m, o), EV.C235); EV.say(f"   CT2 {m}: {h['n']} trades t {h['t']:+6.2f} ${h['per']:+7.1f}")
    C.load(); M = C.M; L.OUT = EV.RES
    model = C.path(M.g5, M.g15, 'set', M.grid); BT = UB.trades()
    z = z_on(o, pd.DatetimeIndex(BT.date).values.astype('datetime64[s]')); skip = np.isfinite(z) & (((z >= 1.5) & (BT.d.values > 0)) | ((z <= -1.5) & (BT.d.values < 0)))
    base, _ = C.simm(model + M.band, 4.5); x, _ = C.simm(model + UB.path_with(BT, np.where(skip, 0.0, 1.0)), 4.5)
    A_ = (base.index >= '2013-01-01') & (base.index <= L.JOIN); B_ = base.index > L.JOIN
    shp = lambda q: q.mean() / q.std() * np.sqrt(252) if q.std() > 0 else 0.0
    sel = shp(x[A_]) > shp(base[A_]) and L.mdd(x[A_]) <= L.mdd(base[A_]); d = (x[B_] - base[B_]).values; t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else 0.0
    u = BT.usd.values
    EV.say(f"   CT1 band filter: skips {int(skip.sum())} of {len(BT)} band trades (they averaged ${u[skip].mean():+.1f} vs ${u[~skip].mean():+.1f} kept, 2.35 ticks) | 2013-19 Sharpe {shp(x[A_]):.2f} vs {shp(base[A_]):.2f}, "
           f"DD ${L.mdd(x[A_]):,.0f} vs ${L.mdd(base[A_]):,.0f} -> {'SELECTED' if sel else 'not selected'}" + (f" | 2019-26 {(x[B_] - base[B_]).mean() * 252:+,.0f}/yr paired t {t:+.2f} -> {'CONFIRMED' if t >= 2.0 and L.mdd(x[B_]) <= L.mdd(base[B_]) else 'DEAD'}" if sel else ''))
    EV.say(f"2 trials; run {time.time() - t0:.0f} s")
    with open(EV.RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(EV.LINES) + "\n")


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'fetch': fetch()
    elif c == 'run': run()
    else: print(__doc__)
