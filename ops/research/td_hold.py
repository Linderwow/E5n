r"""DB family TD (DB_PLAN.txt amendment 6): trend holds inside one Bulenox trading day (18:05 -> 16:55 ET).
    python td_hold.py build    per-day window prices for the Bulenox micros -> data\research\td_days.parquet
    python td_hold.py run      TD1 eight-market book, TD2 / TD3 bitcoin trend
"""
import os, sys, math, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import numpy as np, pandas as pd

DATA = os.path.join(os.path.dirname(OPS), 'data'); DB1 = os.path.join(DATA, 'market', 'databento_1m'); OUT = os.path.join(DATA, 'research', 'td_days.parquet')
RES = os.path.join(HERE, 'DB_RESULTS.txt'); LINES = []
SPEC = {'MES': (['MES_ohlcv-1m_2019-2026.dbn.zst'], 5.0, 0.25, 0.94), 'MNQ': (['mnq_ohlcv1m_2018-01-01_2022-12-31.dbn.zst', 'mnq_ohlcv1m_2023-01-01_2025-12-31.dbn.zst', 'MNQ_ohlcv-1m_2026-2026.dbn.zst'], 2.0, 0.25, 0.94),
        'MYM': (['MYM_ohlcv-1m_2019-2026.dbn.zst'], 0.5, 1.0, 0.94), 'M2K': (['M2K_ohlcv-1m_2019-2026.dbn.zst'], 5.0, 0.1, 0.94),
        'MGC': (['MGC_ohlcv-1m_2019-2026.dbn.zst'], 10.0, 0.1, 1.29), 'MCL': (['MCL_ohlcv-1m_2021-2026.dbn.zst'], 100.0, 0.01, 1.19),
        'M6E': (['M6E_ohlcv-1m_2019-2026.dbn.zst'], 12500.0, 0.0001, 0.83), 'MBT': (['MBT_ohlcv-1m_2021-2026.dbn.zst'], 0.1, 5.0, 1.74)}
SLIP = 2


def say(s=''):
    print(s, flush=True); LINES.append(s)


def windows(df):
    t = df.index.tz_convert('America/New_York'); m = t.hour * 60 + t.minute
    tday = (t + pd.Timedelta(hours=6)).normalize().tz_localize(None)
    x = pd.DataFrame({'tday': tday.values, 'm': m, 'o': df.open.values, 'c': df.close.values, 'iid': df.instrument_id.values})
    x = x[pd.DatetimeIndex(x.tday).weekday < 5]
    ev = x[(x.m >= 1085)]; ent = ev.groupby('tday').first()
    dy = x[(x.m <= 1015)]; ex = dy[dy.m <= 1015].groupby('tday').last()
    cl = x[(x.m <= 1019) & (x.m < 1080)].groupby('tday').last()
    out = pd.DataFrame({'e_px': ent.o, 'e_iid': ent.iid, 'e_m': ent.m}).join(pd.DataFrame({'x_px': ex.o, 'x_iid': ex.iid, 'x_m': ex.m}), how='inner')
    out = out.join(pd.DataFrame({'c_px': cl.c, 'c_iid': cl.iid}), how='left')
    return out


def build():
    import databento as db
    parts = []
    for k, (files, mult, tick, comm) in SPEC.items():
        t0 = time.time(); d = pd.concat([db.DBNStore.from_file(os.path.join(DB1, f)).to_df() for f in files]).sort_index()
        d = d[~d.index.duplicated(keep='first')]
        w = windows(d); w['mk'] = k; parts.append(w.reset_index())
        print(f"   {k}: {len(d):,} bars -> {len(w):,} trading days {w.index.min():%Y-%m-%d} .. {w.index.max():%Y-%m-%d}, rolls inside the window {int((w.e_iid != w.x_iid).sum())}, {time.time() - t0:.0f} s", flush=True)
    a = pd.concat(parts, ignore_index=True); a.to_parquet(OUT, index=False); print(f"-> {OUT}")


def tstat(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0


def mdd(x):
    eq = np.cumsum(np.nan_to_num(np.asarray(x, float))); return float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()) if len(eq) else 0.0


def market_frame(a, k):
    mult, tick, comm = SPEC[k][1:]
    w = a[a.mk == k].set_index('tday').sort_index()
    w = w[w.e_m.between(1085, 1100) & w.x_m.between(1000, 1015)]
    w['ok'] = w.e_iid == w.x_iid
    w['gross'] = np.where(w.ok, (w.x_px - w.e_px) * mult, np.nan)
    w['cost'] = 2 * (SLIP * tick * mult + comm)
    same = (w.c_iid == w.c_iid.shift(1)) & w.c_px.notna() & w.c_px.shift(1).notna()
    r = np.where(same, w.c_px / w.c_px.shift(1) - 1, np.where(w.ok, w.x_px / w.e_px - 1, 0.0))
    w['r'] = r; w['idx'] = np.cumprod(1 + np.nan_to_num(w.r.values))
    return w


def book(a, look=252, start='2020-05-01'):
    F = {k: market_frame(a, k) for k in SPEC}; days = sorted(set().union(*[set(f.index) for f in F.values()]))
    days = pd.DatetimeIndex(days); P = pd.DataFrame(index=days); P1 = pd.DataFrame(index=days); G = pd.DataFrame(index=days)
    for k, f in F.items():
        f = f.reindex(days)
        sig = np.sign(f.idx / f.idx.shift(look) - 1).shift(1)
        vol = f.gross.rolling(60, min_periods=40).std().shift(1)
        net = sig * f.gross - np.where(sig.abs() > 0, f.cost, 0.0)
        P[k] = net / vol; P1[k] = net; G[k] = sig * f.gross / vol
    P = P[P.index >= start]; P1 = P1[P1.index >= start]; G = G[G.index >= start]
    return P, P1, G


def btc_days():
    b = pd.read_csv(os.path.join(os.path.dirname(OPS), 'data', 'web', 'btc_usd_hourly_coinbase.csv'))
    t = pd.to_datetime(b.time_utc, utc=True).dt.tz_convert('America/New_York') + pd.Timedelta(hours=1)
    s = pd.Series(b.close.values, index=t.dt.tz_localize(None)).sort_index(); s = s[~s.index.duplicated()]
    full = pd.date_range(s.index.min().ceil('h'), s.index.max().floor('h'), freq='h'); s = s.reindex(full).ffill(limit=3)
    ent = s[s.index.hour == 18]; ex = s[s.index.hour == 17]
    e = pd.Series(ent.values, index=(ent.index + pd.Timedelta(days=1)).normalize()); x = pd.Series(ex.values, index=ex.index.normalize())
    d = pd.DataFrame({'e': e, 'x': x}).dropna(); d = d[d.index.weekday < 5]
    daily = s[s.index.hour == 17]; daily.index = daily.index.normalize()
    return d, daily


def btc_test(n, d, daily, bps_cost):
    past = daily / daily.shift(n) - 1
    sig = np.sign(past).shift(1).reindex(d.index)
    r = sig * (d.x / d.e - 1) - np.where(sig.abs() > 0, bps_cost, 0.0)
    return r.dropna()


def run():
    t0 = time.time(); a = pd.read_parquet(OUT)
    say(); say("=" * 160); say(f"DB family TD  TREND HOLDS INSIDE ONE BULENOX DAY (18:05 -> 16:55 ET)  td_hold.py  {pd.Timestamp.now():%Y-%m-%d %H:%M}  Tradovate commissions + {SLIP} ticks a side"); say("=" * 160)
    for k in SPEC:
        f = market_frame(a, k); g = f.gross.dropna(); c = float(f.cost.iloc[0])
        say(f"   {k}: {len(f):,} days {f.index.min():%Y-%m-%d} .. {f.index.max():%Y-%m-%d}, roll days skipped {int((~f.ok).sum())}, daily window $ sd {g.std():,.0f} a micro "
            f"(= ${g.std() * math.sqrt(252):,.0f} a year), round trip ${c:.2f} = {c * 252:,.0f} a year if held daily")
    P, P1, G = book(a)
    port = P.sum(axis=1, min_count=1).dropna(); gross = G.sum(axis=1, min_count=1).dropna(); port1 = P1.sum(axis=1, min_count=1).dropna()
    sc = 150.0 / port.std(); ps = port * sc; half = ps.index <= '2023-06-30'
    srt = np.sort(ps.values); d5 = srt[:-5]
    ok = tstat(ps) >= 2.0 and ps[half].sum() > 0 and ps[~half].sum() > 0 and tstat(d5) >= 1.5
    say(f"   TD1 eight-market book (equal risk, scaled to $150 a day sd): {len(ps):,} days, ${ps.mean() * 252:+,.0f}/yr, Sharpe {ps.mean() / ps.std() * math.sqrt(252):+.2f}, t {tstat(ps):+.2f} "
        f"(before costs t {tstat(gross):+.2f}), halves ${ps[half].mean() * 252:+,.0f} / ${ps[~half].mean() * 252:+,.0f} a year, drop-5 t {tstat(d5):+.2f}, max DD ${mdd(ps):,.0f} -> {'PASSES' if ok else 'dead'}")
    yrs = ps.groupby(ps.index.year).sum(); say("      by year: " + ", ".join(f"{y}: {v:+,.0f}" for y, v in yrs.items()))
    for k in P.columns:
        x = P[k].dropna() * sc; say(f"      {k}: t {tstat(x):+.2f}, ${x.mean() * 252:+,.0f}/yr at book scale")
    say(f"   TD1 with 1 micro of each market (integer): ${port1.mean() * 252:+,.0f}/yr, t {tstat(port1):+.2f}, max DD ${mdd(port1):,.0f}, worst day ${port1.min():+,.0f}")
    mbt = market_frame(a, 'MBT'); px0 = float(mbt.e_px.iloc[-1])
    d, daily = btc_days(); bps = 2 * (SLIP * 5.0 * 0.1 + 1.74) / (0.1 * px0)
    say(f"   bitcoin: {len(d):,} Bulenox-window days {d.index.min():%Y-%m-%d} .. {d.index.max():%Y-%m-%d}; cost a round trip {bps * 1e4:.1f} bp (MBT at today's ${px0:,.0f})")
    for code, n in (('TD2', 28), ('TD3', 7)):
        r = btc_test(n, d, daily, bps); disc = r[(r.index >= '2015-08-01') & (r.index <= '2020-12-31')]
        yy = disc.groupby(disc.index.year).sum(); srt = np.sort(disc.values)
        ok = tstat(disc) >= 2.3 and tstat(srt[:-5]) >= 1.5 and (yy < 0).sum() <= len(yy) / 2
        say(f"   {code} BTC {n}-day trend DISCOVERY 2015-20: {len(disc):,} days, {disc.mean() * 252:+.1%}/yr, t {tstat(disc):+.2f}, drop-5 {tstat(srt[:-5]):+.2f}, years against {int((yy < 0).sum())}/{len(yy)} -> {'PASSES DISCOVERY' if ok else 'dead'}")
        if ok:
            past = mbt.idx / mbt.idx.shift(n) - 1; sig = np.sign(past).shift(1)
            net = (sig * mbt.gross - np.where(sig.abs() > 0, mbt.cost, 0.0)).dropna(); net = net[net.index >= '2021-06-01']
            yy2 = net.groupby(net.index.year).sum()
            say(f"   {code} HOLDOUT MBT 2021-26 (1 micro): {len(net):,} days, ${net.mean() * 252:+,.0f}/yr, t {tstat(net):+.2f}, max DD ${mdd(net):,.0f}, by year " + ", ".join(f"{y}: {v:+,.0f}" for y, v in yy2.items()))
    say(f"3 trials; run {time.time() - t0:.0f} s")
    with open(RES, 'a', encoding='utf-8') as fh: fh.write("\n".join(LINES) + "\n")


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'build': build()
    elif c == 'run': run()
    else: print(__doc__)
