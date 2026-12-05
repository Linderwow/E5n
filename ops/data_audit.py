r"""Open every file under E5n\data and report what is there and whether it reads back whole -> data\DATA_AUDIT.txt
    python data_audit.py
"""
import os, sys, json, time, struct
sys.dont_write_bytecode = True
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'); OUT = os.path.join(ROOT, 'DATA_AUDIT.txt')


def dbn(p):
    import zstandard, databento as db
    d = zstandard.ZstdDecompressor(); n = 0
    with open(p, 'rb') as fh, d.stream_reader(fh) as r:
        while True:
            b = r.read(1 << 24)
            if not b: break
            n += len(b)
    m = db.DBNStore.from_file(p).metadata
    return f"{m.schema} {','.join(m.symbols)[:40]} {str(m.start)[:10]}..{str(m.end)[:10]} {n / 1e6:,.0f} MB decompressed"


def parquet(p):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(p); n = f.metadata.num_rows
    if os.path.getsize(p) < 300 << 20:
        for i in range(f.num_row_groups): f.read_row_group(i)
    return f"{n:,} rows, {f.metadata.num_columns} columns"


def csvf(p):
    n = 0; last = b''
    with open(p, 'rb') as fh:
        head = fh.readline(); n = 1
        while True:
            b = fh.read(1 << 24)
            if not b: break
            n += b.count(b'\n'); last = b
    if not head.strip(): raise ValueError('empty header')
    return f"{n - 1:,} data lines"


def nrd(p):
    with open(p, 'rb') as fh: h = fh.read(960)
    if len(h) < 960: raise ValueError('short header')
    cnt = [struct.unpack_from('<q', h, k * 80 + 72)[0] for k in range(12)]
    if cnt[2] <= 0: raise ValueError('no trades in header')
    return f"trades {cnt[2]:,}, ask {cnt[0]:,}, bid {cnt[1]:,}, depth {cnt[10]:,}/{cnt[11]:,}"


def ncd(p):
    s = os.path.getsize(p)
    with open(p, 'rb') as fh: b = fh.read(64)
    if s == 0 or not any(b): raise ValueError('empty')
    return None


def check(p):
    n = p.lower()
    if n.endswith('.dbn.zst'): return dbn(p)
    if n.endswith('.parquet'): return parquet(p)
    if n.endswith('.csv'): return csvf(p)
    if n.endswith('.npz'):
        z = np.load(p); return f"arrays {', '.join(f'{k}{z[k].shape}' for k in list(z.files)[:6])}"
    if n.endswith('.npy'): np.load(p, mmap_mode='r'); return None
    if n.endswith('.json'): json.load(open(p, encoding='utf-8')); return None
    if n.endswith('.jsonl'):
        for ln in open(p, encoding='utf-8'):
            if ln.strip(): json.loads(ln)
        return None
    if n.endswith('.nrd'): return nrd(p)
    if n.endswith('.ncd'): return ncd(p)
    if n.endswith('.txt') or n.endswith('.done'): open(p, encoding='utf-8', errors='strict').read(); return None
    if os.path.getsize(p) == 0: raise ValueError('empty file')
    return None


def main():
    t0 = time.time(); rows = []; bad = []; per = {}
    for d, _, fs in os.walk(ROOT):
        for f in sorted(fs):
            p = os.path.join(d, f)
            if p == OUT or f.endswith('.part'): continue
            rel = os.path.relpath(p, ROOT); top = rel.split(os.sep)[0] + ('\\' + rel.split(os.sep)[1] if rel.count(os.sep) >= 2 else '')
            g = per.setdefault(top, [0, 0, 0]); g[0] += 1; g[1] += os.path.getsize(p)
            try:
                info = check(p)
                if info: rows.append(f"  OK   {rel}  {os.path.getsize(p) / 1e6:,.1f} MB  {info}")
            except Exception as e:
                g[2] += 1; bad.append(f"  BAD  {rel}: {type(e).__name__}: {str(e)[:160]}")
    L = [f"E5n DATA AUDIT {time.strftime('%Y-%m-%d %H:%M')}  ({time.time() - t0:.0f} s): {sum(v[0] for v in per.values()):,} files, "
         f"{sum(v[1] for v in per.values()) / 1e9:,.2f} GB, {len(bad)} unreadable -> {'ALL READ BACK WHOLE' if not bad else 'PROBLEMS BELOW'}", '', 'BY FOLDER']
    L += [f"  {k:52s} {v[0]:6,d} files {v[1] / 1e9:8.2f} GB  {v[2]} bad" for k, v in sorted(per.items())]
    L += ['', 'UNREADABLE'] + (bad or ['  none']) + ['', 'DETAIL (bought / downloaded market data and other described files)'] + rows
    open(OUT, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L[:len(per) + 6 + len(bad)]))


if __name__ == '__main__':
    main()
