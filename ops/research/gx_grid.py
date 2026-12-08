r"""GX: every trend x volume x higher-timeframe combination as a stand-alone intraday rule (DB_PLAN amendment 10, part A).
    python gx_grid.py build [nq mnq es mes]   5-minute day grids + signal libraries -> data\research\gx
    python gx_grid.py check                   engine checks (independent simulator, no look-ahead, slot and count checks)
    python gx_grid.py run nq|mnq|es|mes       evaluate every combination on one history
"""
import os, sys, time, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd
import e5n_paths as PATHS, e5n_calendar as CAL

GX = os.path.join(PATHS.CACHE, 'gx'); NS = 276; PREF = 27875.0; SIDE = 2.35 * 0.5 + 0.94; RTH0, RTH1 = 186, 264
TFS = (1, 3, 6, 12); TFN = {1: '5m', 3: '15m', 6: '30m', 12: '60m'}
XO = ((5, 20), (8, 21), (9, 20), (9, 50), (12, 26), (13, 34), (20, 50), (20, 100), (20, 200), (50, 100), (50, 200), (100, 200))
WINDOWS = (('rth', 186, 263), ('morning', 186, 209), ('afternoon', 227, 263), ('day', 0, 274), ('night', 0, 184))
MODES = ('state', 'latch'); RULES = ('long', 'short', 'both', 'fade short', 'fade long', 'fade both'); STATS = ('mean', 't', 'posyears', 'trades_yr', 'corr_band')


def ema(x, n): return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy(copy=True)
def wilder(x, n): return pd.Series(x).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
def sma(x, n): return pd.Series(x).rolling(n).mean().to_numpy()
def rsum(x, n): return pd.Series(x).rolling(n).sum().to_numpy()
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()
def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()
def lag(x, k=1): return np.array(pd.Series(x).shift(k), dtype=float)
def sgn(x): return np.sign(np.nan_to_num(np.asarray(x, dtype=float))).astype(np.int8)


def wconv(x, w):
    out = np.full(len(x), np.nan); n = len(w)
    if len(x) >= n: out[n - 1:] = np.convolve(x, w[::-1], mode='valid')
    return out


def wma(x, n):
    w = np.arange(1, n + 1, dtype=float); return wconv(np.nan_to_num(x), w / w.sum())


def true_range(h, l, c):
    pc = lag(c); pc[0] = c[0]; return np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))


def supertrend(h, l, c, p, k):
    a = wilder(true_range(h, l, c), p); mid = (h + l) / 2; ub = (mid + k * a).tolist(); lb = (mid - k * a).tolist(); cc = c.tolist(); n = len(cc)
    d = [1] * n; fu = ub[0]; fl = lb[0]
    for i in range(1, n):
        nu = ub[i] if (ub[i] < fu or cc[i - 1] > fu) else fu; nl = lb[i] if (lb[i] > fl or cc[i - 1] < fl) else fl
        d[i] = 1 if cc[i] > fu else (-1 if cc[i] < fl else d[i - 1]); fu, fl = nu, nl
    return np.array(d, dtype=np.int8)


def psar(h, l):
    hh = h.tolist(); ll = l.tolist(); n = len(hh); d = [1] * n; sar = ll[0]; ep = hh[0]; af = 0.02; up = True
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, ll[i - 1], ll[i - 2] if i > 1 else ll[i - 1])
            if ll[i] < sar: up = False; sar = ep; ep = ll[i]; af = 0.02
            elif hh[i] > ep: ep = hh[i]; af = min(af + 0.02, 0.2)
        else:
            sar = max(sar, hh[i - 1], hh[i - 2] if i > 1 else hh[i - 1])
            if hh[i] > sar: up = True; sar = ep; ep = hh[i]; af = 0.02
            elif ll[i] < ep: ep = ll[i]; af = min(af + 0.02, 0.2)
        d[i] = 1 if up else -1
    return np.array(d, dtype=np.int8)


def kama(c, n=10, fast=2, slow=30):
    ch = np.abs(c - lag(c, n)); vol = rsum(np.abs(np.diff(c, prepend=c[0])), n); er = np.nan_to_num(ch / np.where(vol > 0, vol, np.nan))
    sc = ((er * (2.0 / (fast + 1) - 2.0 / (slow + 1)) + 2.0 / (slow + 1)) ** 2).tolist(); cc = c.tolist(); k = [cc[0]] * len(cc)
    for i in range(1, len(cc)): k[i] = k[i - 1] + sc[i] * (cc[i] - k[i - 1])
    return np.array(k)


def state_of(ev):
    return pd.Series(np.where(ev == 0, np.nan, ev)).ffill().fillna(0).to_numpy().astype(np.int8)


def load_minutes(nm, upto=None):
    z = np.load(PATHS.bars_1m(nm)); t = z['t']; k = slice(None) if upto is None else t < upto
    t = t[k]; iid = z['iid'][k]; o, h, l, c, v, sh = (z[x][k].astype(float) for x in ('o', 'h', 'l', 'c', 'v', 'shift'))
    ch = np.flatnonzero(iid[1:] != iid[:-1]) + 1
    if len(ch):
        ja = np.abs((c[ch] + sh[ch]) - (c[ch - 1] + sh[ch - 1])); jb = np.abs((c[ch] - sh[ch]) - (c[ch - 1] - sh[ch - 1])); s = 1.0 if np.median(ja) <= np.median(jb) else -1.0
    else: s = 1.0
    return t, iid, o + s * sh, h + s * sh, l + s * sh, c + s * sh, v, o


def day_grid(nm, upto=None):
    t, iid, o, h, l, c, v, raw = load_minutes(nm, upto)
    td = (t + np.timedelta64(360, 'm')).astype('datetime64[D]'); slot = ((t - (td.astype('datetime64[m]') - np.timedelta64(360, 'm'))).astype(np.int64)) // 5
    keep = (slot >= 0) & (slot < NS); days, di = np.unique(td[keep], return_inverse=True); key = di.astype(np.int64) * NS + slot[keep]
    f = pd.DataFrame({'k': key, 'o': o[keep], 'h': h[keep], 'l': l[keep], 'c': c[keep], 'v': v[keep], 'raw': raw[keep], 'iid': iid[keep]})
    g = f.groupby('k', sort=True).agg(o=('o', 'first'), h=('h', 'max'), l=('l', 'min'), c=('c', 'last'), v=('v', 'sum'), raw=('raw', 'first'), iid=('iid', 'first'))
    nd = len(days); N = nd * NS; idx = g.index.to_numpy()
    def dense(col, fill=np.nan):
        a = np.full(N, fill); a[idx] = g[col].to_numpy(); return a
    C = pd.Series(dense('c')).ffill().bfill().to_numpy(); have = np.zeros(N, bool); have[idx] = True
    O = np.where(have, dense('o'), C); H = np.where(have, dense('h'), C); L = np.where(have, dense('l'), C); V = dense('v', 0.0)
    RAW = pd.Series(dense('raw')).ffill().bfill().to_numpy(); IID = pd.Series(dense('iid')).ffill().bfill().to_numpy().astype(np.int64)
    sh2 = lambda a: a.reshape(nd, NS)
    dates = pd.DatetimeIndex(days); rthn = (sh2(V)[:, RTH0:RTH1] > 0).sum(1); iday = sh2(IID)[:, RTH0]
    valid = np.array([CAL.full_session(d.date()) for d in dates]) & (rthn >= 75)
    chg = np.flatnonzero(iday[1:] != iday[:-1]); thin = np.zeros(nd, bool)
    for q in chg: thin[max(0, q - 5):q + 1] = True
    valid &= ~thin; valid[:30] = False
    return dict(dates=dates, O=sh2(O), H=sh2(H), L=sh2(L), C=sh2(C), V=sh2(V), raw=sh2(RAW)[:, 0].copy(), valid=valid, thin=thin)


def agg(G, m):
    nd = len(G['dates']); n = nd * NS // m; r = lambda a: a.reshape(n, m)
    return r(G['O'])[:, 0].copy(), r(G['H']).max(1), r(G['L']).min(1), r(G['C'])[:, -1].copy(), r(G['V']).sum(1)


def expand(s, m, N):
    k = (np.arange(N) + 1) // m - 1; out = s[np.maximum(k, 0)].copy(); out[k < 0] = 0; return out


def trend_signals(o, h, l, c, v):
    out = []; E = {n: ema(c, n) for n in (5, 8, 9, 12, 13, 20, 21, 26, 34, 50, 100, 200)}
    for f, s in XO: out.append((f'xo{f}_{s}', sgn(E[f] - E[s])))
    for n in (9, 20, 50, 100, 200): out.append((f'px{n}', sgn(c - E[n])))
    for n in (20, 50, 200): out.append((f'sl{n}', sgn(E[n] - lag(E[n], 3))))
    macd = E[12] - E[26]; out.append(('macdh', sgn(macd - ema(macd, 9))))
    out.append(('tri9_21_50', np.where((E[9] > E[21]) & (E[21] > E[50]), 1, np.where((E[9] < E[21]) & (E[21] < E[50]), -1, 0)).astype(np.int8)))
    out.append(('tri20_50_200', np.where((E[20] > E[50]) & (E[50] > E[200]), 1, np.where((E[20] < E[50]) & (E[50] < E[200]), -1, 0)).astype(np.int8)))
    out.append(('st10_3', supertrend(h, l, c, 10, 3.0))); out.append(('st14_2', supertrend(h, l, c, 14, 2.0)))
    for n in (20, 55):
        hh = lag(rmax(h, n)); ll = lag(rmin(l, n)); out.append((f'don{n}', state_of(np.where(c > hh, 1, np.where(c < ll, -1, 0)))))
    for n in (6, 12, 24): out.append((f'roc{n}', sgn(c - lag(c, n))))
    dc = np.diff(c, prepend=c[0]); up = wilder(np.maximum(dc, 0), 14); dn = wilder(np.maximum(-dc, 0), 14)
    out.append(('rsi50', sgn(up - dn)))
    hac = (o + h + l + c) / 4; hao = pd.Series(hac).shift(1).ewm(alpha=0.5, adjust=False).mean().to_numpy(); out.append(('ha', sgn(hac - hao)))
    um = h - lag(h); dm = lag(l) - l; pdm = np.where((um > dm) & (um > 0), um, 0.0); mdm = np.where((dm > um) & (dm > 0), dm, 0.0)
    out.append(('di', sgn(wilder(np.nan_to_num(pdm), 14) - wilder(np.nan_to_num(mdm), 14))))
    out.append(('psar', psar(h, l)))
    ten = (rmax(h, 9) + rmin(l, 9)) / 2; kij = (rmax(h, 26) + rmin(l, 26)) / 2; sa = lag((ten + kij) / 2, 26); sb = lag((rmax(h, 52) + rmin(l, 52)) / 2, 26)
    out.append(('ichi_tk', sgn(ten - kij)))
    with np.errstate(invalid='ignore'): out.append(('ichi_cloud', np.where(c > np.fmax(sa, sb), 1, np.where(c < np.fmin(sa, sb), -1, 0)).astype(np.int8)))
    for n in (16, 55):
        hm = wma(2 * wma(c, n // 2) - wma(c, n), int(round(np.sqrt(n)))); hm[:2 * n] = np.nan; out.append((f'hull{n}', sgn(hm - lag(hm))))
    km = kama(c); out.append(('kama10', sgn(km - lag(km))))
    for n in (20, 50):
        w = np.arange(n, dtype=float) - (n - 1) / 2.0; out.append((f'lr{n}', sgn(wconv(c, w))))
    return out


def volume_signals(o, h, l, c, v):
    g, d = [], []; v20 = lag(sma(v, 20))
    g.append(('volema5_20', ema(v, 5) > ema(v, 20)))
    with np.errstate(invalid='ignore'): g.append(('spike3', np.nan_to_num(rmax((v > 2 * v20).astype(float), 3)) > 0))
    tr = true_range(h, l, c); atr = wilder(tr, 14); um = h - lag(h); dm = lag(l) - l
    pdm = np.nan_to_num(np.where((um > dm) & (um > 0), um, 0.0)); mdm = np.nan_to_num(np.where((dm > um) & (dm > 0), dm, 0.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        pdi = wilder(pdm, 14) / atr; mdi = wilder(mdm, 14) / atr; adx = wilder(np.nan_to_num(100 * np.abs(pdi - mdi) / (pdi + mdi)), 14)
    g.append(('adx20', adx > 20)); g.append(('adx25', adx > 25))
    dc = np.diff(c, prepend=c[0]); obv = np.cumsum(np.sign(dc) * v); d.append(('obv', sgn(obv - ema(obv, 20))))
    with np.errstate(invalid='ignore', divide='ignore'):
        mfm = np.nan_to_num(((c - l) - (h - c)) / (h - l)); cmf = rsum(mfm * v, 20) / rsum(v, 20)
    d.append(('cmf20', sgn(cmf)))
    tp = (h + l + c) / 3; dtp = np.diff(tp, prepend=tp[0]); pos = rsum(np.where(dtp > 0, tp * v, 0.0), 14); neg = rsum(np.where(dtp < 0, tp * v, 0.0), 14)
    with np.errstate(invalid='ignore', divide='ignore'): mfi = 100 * pos / (pos + neg)
    d.append(('mfi50', sgn(mfi - 50))); d.append(('mfi80_20', np.where(np.nan_to_num(mfi, nan=50) > 80, 1, np.where(np.nan_to_num(mfi, nan=50) < 20, -1, 0)).astype(np.int8)))
    ad = np.cumsum(mfm * v); d.append(('adline', sgn(ad - ema(ad, 20))))
    d.append(('force13', sgn(ema(dc * v, 13))))
    pc = lag(c); pc[0] = c[0]; vpt = np.cumsum(v * dc / pc); d.append(('vpt', sgn(vpt - ema(vpt, 20))))
    d.append(('updown20', sgn(rsum(np.where(c > o, v, 0.0), 20) - rsum(np.where(c < o, v, 0.0), 20))))
    with np.errstate(invalid='ignore', divide='ignore'):
        vw12 = rsum(c * v, 12) / rsum(v, 12); vw26 = rsum(c * v, 26) / rsum(v, 26)
    vm = pd.Series(vw12 - vw26).ffill().to_numpy(); d.append(('vwmacd', sgn(vm - pd.Series(vm).ewm(span=9, adjust=False).mean().to_numpy())))
    sv = v * np.sign(dtp); ko = ema(sv, 34) - ema(sv, 55); d.append(('klinger', sgn(ko - ema(ko, 13))))
    mid = (h + l) / 2
    with np.errstate(invalid='ignore', divide='ignore'): eom = np.where(v > 0, np.diff(mid, prepend=mid[0]) * (h - l) / np.where(v > 0, v, 1.0), 0.0)
    d.append(('eom14', sgn(sma(eom, 14))))
    return g, d


def prior_mean(A, valid, n=20):
    vi = np.flatnonzero(valid); B = A[vi]; cs = np.vstack([np.zeros((1, A.shape[1])), np.cumsum(B, axis=0)]); out = np.full(A.shape, np.nan)
    if len(vi) > n: out[vi[n:]] = (cs[n:-1] - cs[:-n - 1]) / n
    return out


def library(G):
    nd = len(G['dates']); N = nd * NS; O, H, L, C, V = (G[k] for k in 'OHLCV'); flat = lambda a: a.reshape(N); two = lambda a: a.reshape(nd, NS)
    D, F, Hh = [], [], []; byname = {}
    for m in TFS:
        for nm, s in trend_signals(*agg(G, m)):
            a = two(expand(s, m, N)); D.append((f'{TFN[m]} {nm}', a)); byname[(m, nm)] = a
    cd = C[:, RTH1 - 1]; pcd = np.r_[np.nan, cd[:-1]]; o930 = O[:, RTH0]; j = np.arange(NS)[None, :]
    tp = (H + L + C) / 3
    def vwap(a0):
        w = np.where(j >= a0, V, 0.0); cv = np.cumsum(w, 1); cpv = np.cumsum(w * tp, 1); cp2 = np.cumsum(w * tp * tp, 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            vw = cpv / cv; sd = np.sqrt(np.maximum(cp2 / cv - vw * vw, 0))
        return vw, sd
    vw930, sd930 = vwap(RTH0); vw18, _ = vwap(0)
    D.append(('vwap930', np.where(j >= RTH0, sgn(C - vw930), 0).astype(np.int8))); D.append(('vwap18', sgn(C - vw18)))
    D.append(('open930', np.where(j >= RTH0, sgn(C - o930[:, None]), 0).astype(np.int8))); D.append(('prior_close', sgn(C - pcd[:, None])))
    F.append(('none', 'n', np.ones((nd, NS), np.int8)))
    val = G['valid'] | G['thin']; val[:1] = False
    with np.errstate(invalid='ignore', divide='ignore'):
        rv = V / prior_mean(V, G['valid']); V15 = V.reshape(nd, NS // 3, 3).sum(2); rv15s = V15 / prior_mean(V15, G['valid'])
        k15 = (np.arange(NS) + 1) // 3 - 1; rv15 = np.where(k15[None, :] >= 0, rv15s[:, np.maximum(k15, 0)], np.nan)
        cv = np.cumsum(V, 1); crv = cv / prior_mean(cv, G['valid'])
    for x in (1.0, 1.5, 2.0): F.append((f'5m rvol>{x}', 'g', (np.nan_to_num(rv) > x).astype(np.int8)))
    for x in (1.0, 1.5, 2.0): F.append((f'15m rvol>{x}', 'g', (np.nan_to_num(rv15) > x).astype(np.int8)))
    for x in (1.0, 1.2): F.append((f'session rvol>{x}', 'g', (np.nan_to_num(crv) > x).astype(np.int8)))
    F.append(('5m rvol<0.8', 'g', (np.nan_to_num(rv, nan=9.0) < 0.8).astype(np.int8)))
    rng = (H[:, RTH0:RTH1].max(1) - L[:, RTH0:RTH1].min(1)) / cd; prng = np.r_[np.nan, rng[:-1]]; med = pd.Series(prng).rolling(20).median().shift(1).to_numpy()
    with np.errstate(invalid='ignore'):
        F.append(('range high', 'g', np.repeat((prng > med)[:, None], NS, 1).astype(np.int8))); F.append(('range low', 'g', np.repeat((prng < med)[:, None], NS, 1).astype(np.int8)))
    for m in (1, 3):
        g, d = volume_signals(*agg(G, m))
        for nm, s in g: F.append((f'{TFN[m]} {nm}', 'g', two(expand(np.nan_to_num(s).astype(np.int8), m, N))))
        for nm, s in d: F.append((f'{TFN[m]} {nm}', 'd', two(expand(s, m, N))))
    F.append(('vwap side', 'd', np.where(j >= RTH0, sgn(C - vw930), 0).astype(np.int8)))
    with np.errstate(invalid='ignore'): F.append(('vwap 1sd', 'd', np.where(j >= RTH0, np.where(C > vw930 + sd930, 1, np.where(C < vw930 - sd930, -1, 0)), 0).astype(np.int8)))
    Hh.append(('none', None))
    Hh.append(('60m xo50_200', byname[(12, 'xo50_200')])); Hh.append(('60m px200', byname[(12, 'px200')])); Hh.append(('15m xo20_50', byname[(3, 'xo20_50')]))
    cds = pd.Series(cd)
    for n in (20, 50, 200):
        x = sgn((cds - cds.rolling(n).mean()).shift(1).to_numpy()); Hh.append((f'daily sma{n}', np.repeat(x[:, None], NS, 1)))
    Hh.append(('yesterday', np.repeat(sgn((cds - cds.shift(1)).shift(1).to_numpy())[:, None], NS, 1)))
    Hh.append(('gap', np.where(j >= RTH0, sgn(o930 - pcd)[:, None], 0).astype(np.int8)))
    Hh.append(('day so far', np.where(j >= RTH0, sgn(C - o930[:, None]), 0).astype(np.int8)))
    return D, F, Hh


def returns(G, a, b):
    O, C = G['O'], G['C']; R = np.empty((len(G['dates']), b - a)); R[:, :-1] = O[:, a + 2:b + 1] - O[:, a + 1:b]; R[:, -1] = C[:, b] - O[:, b]
    return (R / G['raw'][:, None] * 2 * PREF).astype(np.float32)


def band_daily(nm, G):
    out = np.zeros(len(G['dates']))
    if nm not in ('nq', 'mnqx'): return out
    import e5n_band as B, e5n_band_test as BT
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); R = B.run(BT.load('NQ' if nm == 'nq' else 'MNQ'), live=True)
    k = pd.Series(np.arange(len(G['dates'])), index=G['dates']).reindex(R.index); ok = k.notna().to_numpy(); ki = k[ok].astype(int).to_numpy()
    out[ki] = R.points.to_numpy()[ok] / G['raw'][ki] * 2 * PREF - R.sides.to_numpy()[ok] * SIDE
    return out


def build(nm, upto=None, save=True):
    t0 = time.time(); G = day_grid(nm, upto); D, F, Hh = library(G)
    out = dict(dates=G['dates'].values, valid=G['valid'], thin=G['thin'], raw=G['raw'], O=G['O'], C=G['C'], H=G['H'], L=G['L'], V=G['V'],
               D=np.stack([a for _, a in D]).astype(np.int8), F=np.stack([a for _, _, a in F]).astype(np.int8),
               Hf=np.stack([np.zeros((len(G['dates']), NS), np.int8) if a is None else a for _, a in Hh]).astype(np.int8),
               dn=np.array([n for n, _ in D]), fn=np.array([n for n, _, _ in F]), fk=np.array([k for _, k, _ in F]), hn=np.array([n for n, _ in Hh]), band=band_daily(nm, G))
    if save:
        os.makedirs(GX, exist_ok=True)
        for k, v in out.items(): np.save(os.path.join(GX, f'{nm}_{k}.npy'), v)
        print(f"{nm}: {len(G['dates']):,} days in the grid, {int(G['valid'].sum()):,} traded sessions ({int(G['thin'].sum())} roll-week sessions left out), "
              f"{out['D'].shape[0]} trend signals, {out['F'].shape[0]} filters, {out['Hf'].shape[0]} higher-timeframe filters, {time.time() - t0:.0f} s", flush=True)
    return out


def get(nm, mmap=True):
    return {k: np.load(os.path.join(GX, f'{nm}_{k}.npy'), mmap_mode='r' if mmap and k in ('D', 'F', 'Hf') else None, allow_pickle=False)
            for k in ('dates', 'valid', 'raw', 'O', 'C', 'D', 'F', 'Hf', 'dn', 'fn', 'fk', 'hn', 'band')}


def agree(L, i_f, i_h, Dw, a, b, vi):
    nz = Dw != 0; kind = str(L['fk'][i_f])
    if kind == 'n': af = nz
    elif kind == 'g': af = nz & (np.asarray(L['F'][i_f][vi, a:b]) != 0)
    else: af = nz & (np.asarray(L['F'][i_f][vi, a:b]) == Dw)
    return af if i_h == 0 else af & (np.asarray(L['Hf'][i_h][vi, a:b]) == Dw)


def target(Dw, ok, mode):
    if mode == 0: return Dw * ok
    w = Dw.shape[1]; new = np.ones(Dw.shape, bool); new[:, 1:] = Dw[:, 1:] != Dw[:, :-1]
    start = np.maximum.accumulate(np.where(new, np.arange(w)[None, :], 0), axis=1); cs = np.cumsum(ok, axis=1, dtype=np.int32)
    before = np.take_along_axis(cs, start, 1) - np.take_along_axis(ok.astype(np.int32), start, 1)
    return Dw * ((cs - before) > 0)


def daily6(tgt, R):
    pl = tgt > 0; ps = tgt < 0; z = np.zeros((tgt.shape[0], 1), np.int8)
    gl = (R * pl).sum(1); gs = -(R * ps).sum(1)
    cl = SIDE * np.abs(np.diff(np.hstack([z, pl.astype(np.int8), z]), axis=1)).sum(1); cs = SIDE * np.abs(np.diff(np.hstack([z, ps.astype(np.int8), z]), axis=1)).sum(1)
    X = np.stack([gl - cl, gs - cs, gl + gs - cl - cs, -gl - cl, -gs - cs, -gl - gs - cl - cs]); return X, np.stack([cl, cs, cl + cs, cl, cs, cl + cs]) / (2 * SIDE)


def stats6(X, T, Y, bz, yrs):
    n = X.shape[1]; mu = X.mean(1); sd = X.std(1); t = np.where(sd > 0, mu / np.where(sd > 0, sd, 1) * np.sqrt(n), 0.0)
    py = ((X @ Y) > 0).mean(1); tr = T.sum(1) / yrs
    with np.errstate(invalid='ignore', divide='ignore'): cb = np.nan_to_num(((X - mu[:, None]) @ bz) / (sd * n))
    return np.stack([mu, t, py, tr, cb], axis=1).astype(np.float32)


LIB = {}


def init(nm):
    L = get(nm); vi = np.flatnonzero(L['valid']); L['vi'] = vi
    G = dict(dates=pd.DatetimeIndex(L['dates']), O=L['O'], C=L['C'], raw=L['raw'])
    L['R'] = [returns(G, a, b)[vi] for _, a, b in WINDOWS]
    yr = pd.DatetimeIndex(L['dates'])[vi].year.to_numpy(); ys = [y for y in np.unique(yr) if (yr == y).sum() >= 60]
    L['Y'] = np.stack([(yr == y) for y in ys], axis=1).astype(np.float32); L['yrs'] = len(vi) / 252.0
    b = L['band'][vi]; L['bz'] = ((b - b.mean()) / b.std()).astype(np.float32) if b.std() > 0 else np.zeros(len(vi), np.float32)
    LIB.clear(); LIB.update(L)


def work(i_d):
    L = LIB; nF = L['F'].shape[0]; nH = L['Hf'].shape[0]; out = np.zeros((nF, nH, len(MODES), len(WINDOWS), 6, 5), np.float32); vi = L['vi']
    for iw, (_, a, b) in enumerate(WINDOWS):
        Dw = np.asarray(L['D'][i_d][vi, a:b]); R = L['R'][iw]
        if not Dw.any(): continue
        for i_f in range(nF):
            for i_h in range(nH):
                ok = agree(L, i_f, i_h, Dw, a, b, vi)
                for im in range(len(MODES)):
                    X, T = daily6(target(Dw, ok, im), R); out[i_f, i_h, im, iw] = stats6(X, T, L['Y'], L['bz'], L['yrs'])
    return i_d, out


def run(nm, procs=None):
    import multiprocessing as mp
    t0 = time.time(); L = get(nm); nD = L['D'].shape[0]; procs = procs or max(1, min(26, (os.cpu_count() or 4) - 4))
    res = np.zeros((nD, L['F'].shape[0], L['Hf'].shape[0], len(MODES), len(WINDOWS), 6, 5), np.float32)
    with mp.Pool(procs, initializer=init, initargs=(nm,)) as pool:
        for k, (i_d, out) in enumerate(pool.imap_unordered(work, range(nD))):
            res[i_d] = out
            if (k + 1) % 28 == 0: print(f"   {nm}: {k + 1}/{nD} trend signals done, {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(GX, f'{nm}_res.npy'), res)
    print(f"{nm}: {res[..., 0].size:,} rules evaluated on {int(L['valid'].sum()):,} sessions in {time.time() - t0:.0f} s", flush=True)


def slow(L, i_d, i_f, i_h, im, iw, rule):
    _, a, b = WINDOWS[iw]; vi = L['vi']; D = np.asarray(L['D'][i_d]); F = np.asarray(L['F'][i_f]); Hf = np.asarray(L['Hf'][i_h]); kind = str(L['fk'][i_f])
    O = L['O']; C = L['C']; raw = L['raw']; out = []; fade = rule >= 3; side = rule % 3
    for d in vi:
        pos = 0; pnl = 0.0; cost = 0.0; armed = False; prev = None
        for j in range(a, b):
            dv = int(D[d, j]); ok = dv != 0
            if ok and kind == 'g': ok = F[d, j] != 0
            if ok and kind == 'd': ok = F[d, j] == dv
            if ok and i_h > 0: ok = Hf[d, j] == dv
            if im == 0: tg = dv if ok else 0
            else:
                if prev is None or dv != prev: armed = False
                if ok: armed = True
                tg = dv if armed else 0
            prev = dv
            if fade: tg = -tg
            want_long = side == 0; want_short = side == 1
            if fade: want_long, want_short = (side == 1), (side == 0)
            if want_long and tg < 0: tg = 0
            if want_short and tg > 0: tg = 0
            r = (O[d, j + 2] - O[d, j + 1]) if j < b - 1 else (C[d, b] - O[d, b])
            pnl += tg * r / raw[d] * 2 * PREF; cost += abs(tg - pos) * SIDE; pos = tg
        cost += abs(pos) * SIDE; out.append(pnl - cost)
    return np.array(out)


def fast(L, i_d, i_f, i_h, im, iw, rule):
    _, a, b = WINDOWS[iw]; vi = L['vi']; Dw = np.asarray(L['D'][i_d][vi, a:b]); X, _ = daily6(target(Dw, agree(L, i_f, i_h, Dw, a, b, vi), im), L['R'][iw]); return X[rule]


def check():
    ok = True; rng = np.random.default_rng(20261207)
    for nm in ('nq', 'mnqx'):
        init(nm); L = LIB; nD, nF, nH = L['D'].shape[0], L['F'].shape[0], L['Hf'].shape[0]; worst = 0.0; nz = 0
        for _ in range(100):
            q = (int(rng.integers(nD)), int(rng.integers(nF)), int(rng.integers(nH)), int(rng.integers(2)), int(rng.integers(len(WINDOWS))), int(rng.integers(6)))
            a_ = fast(L, *q); b_ = slow(L, *q); worst = max(worst, float(np.abs(a_ - b_).max())); nz += int(np.abs(b_).sum() > 0)
        good = worst < 0.05 and nz >= 60; ok &= good
        print(f"{nm}: grid engine vs the bar-by-bar simulator on 100 random rules: largest daily difference ${worst:.4f}, {nz} of them trade -> {'PASS' if good else 'FAIL'}", flush=True)
        V = np.load(os.path.join(GX, f'{nm}_V.npy'))[L['vi']]; prof = V.mean(0); pk = int(np.argmax(prof)); good = pk in (RTH0, RTH1 - 1, RTH0 + 1)
        ok &= good; print(f"{nm}: busiest 5-minute slot is {pk} ({(18 * 60 + pk * 5) // 60 % 24:02d}:{(pk * 5) % 60:02d} ET), 09:30 slot volume {prof[RTH0]:,.0f} vs 09:25 {prof[RTH0 - 1]:,.0f} -> {'PASS' if good else 'FAIL'}", flush=True)
        full = {k: np.load(os.path.join(GX, f'{nm}_{k}.npy')) for k in ('D', 'F', 'Hf', 'dates', 'valid')}
        cut = full['dates'][900]; part = build(nm, upto=np.datetime64(cut, 'm'), save=False); n0 = len(part['dates']) - 12; bad = []
        for k in ('D', 'F', 'Hf'):
            va = part['valid'][:n0] & full['valid'][:n0]; dif = (part[k][:, :n0][:, va] != full[k][:, :n0][:, va]).reshape(part[k].shape[0], -1).mean(1)
            bad += [f"{k}{i} {x:.4f}" for i, x in enumerate(dif) if x > 0]
        good = not bad; ok &= good
        print(f"{nm}: signals rebuilt on a history cut at {str(cut)[:10]} equal the full-history values on {n0:,} days: {'PASS' if good else 'FAIL ' + ', '.join(bad[:12])}", flush=True)
    print('GX ENGINE CHECKS: ' + ('ALL PASS' if ok else 'FAILED')); return ok


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'build':
        for nm in (sys.argv[2:] or ['nq', 'mnqx', 'es', 'mes']): build(nm)
    elif cmd == 'check': sys.exit(0 if check() else 1)
    elif cmd == 'run': run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else: print(__doc__)
