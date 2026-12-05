r"""DB family NS (DB_PLAN.txt amendment 1): headline text + FinBERT sentiment.
    python ns_news.py fetch     headlines + summaries -> data\web\news_text.parquet (resumable by year)
    python ns_news.py score     FinBERT score on the GPU (run with the code-search tool's python) -> data\web\news_sent.parquet
"""
import os, sys, time, json, urllib.request, urllib.parse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); OPS = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, OPS)
import pandas as pd

WEB = os.path.join(os.path.dirname(OPS), 'data', 'web'); OUT = os.path.join(WEB, 'news_text.parquet'); PARTS = os.path.join(WEB, 'news_text_parts')
SENT = os.path.join(WEB, 'news_sent.parquet'); URL = 'https://data.alpaca.markets/v1beta1/news'
SYMS = 'AAPL,MSFT,NVDA,AMZN,GOOGL,META,AVGO,TSLA,QQQ'


def keys():
    import e5s_alpaca as AL
    return AL.keys()


def get(params, k, s):
    req = urllib.request.Request(URL + '?' + urllib.parse.urlencode(params), headers={'APCA-API-KEY-ID': k, 'APCA-API-SECRET-KEY': s, 'accept': 'application/json'})
    for a in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read().decode('utf-8'))
        except Exception:
            time.sleep(min(60, 2 ** a))
    raise RuntimeError('news request failed 8 times')


def fetch():
    k, s = keys(); os.makedirs(PARTS, exist_ok=True); t0 = time.time()
    for y in range(2016, 2027):
        for h in (1, 2):
            f = os.path.join(PARTS, f'{y}_{h}.parquet')
            if os.path.exists(f): continue
            a = f'{y}-01-01T00:00:00Z' if h == 1 else f'{y}-07-01T00:00:00Z'
            b = f'{y}-07-01T00:00:00Z' if h == 1 else (f'{y + 1}-01-01T00:00:00Z' if y < 2026 else '2026-12-05T00:00:00Z')
            params = dict(symbols=SYMS, start=a, end=b, limit=50, sort='asc', include_content='false'); rows = []; pages = 0
            while True:
                j = get(params, k, s); pages += 1
                for x in j.get('news') or []:
                    rows.append((x['id'], x['created_at'], x.get('headline') or '', x.get('summary') or '', ','.join(x.get('symbols') or [])))
                if not j.get('next_page_token'): break
                params['page_token'] = j['next_page_token']; time.sleep(0.35)
            pd.DataFrame(rows, columns=['id', 't', 'headline', 'summary', 'symbols']).drop_duplicates('id').to_parquet(f, index=False)
            print(f"   {y} half {h}: {len(rows):,} headlines, {pages} requests, {time.time() - t0:.0f} s", flush=True)
    a = pd.concat([pd.read_parquet(os.path.join(PARTS, f)) for f in sorted(os.listdir(PARTS))], ignore_index=True).drop_duplicates('id')
    a['m'] = pd.to_datetime(a.t, utc=True, format='ISO8601').dt.tz_convert('America/New_York').dt.tz_localize(None)
    a = a.drop(columns='t').sort_values('m').reset_index(drop=True); a.to_parquet(OUT, index=False)
    print(f"{len(a):,} headlines {a.m.min():%Y-%m-%d} .. {a.m.max():%Y-%m-%d} -> {OUT}; empty headlines {(a.headline.str.len() == 0).sum()}")


def fnspid():
    import re
    url = 'https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv'
    raw = os.path.join(WEB, 'fnspid', 'All_external.csv'); t0 = time.time()
    if not os.path.exists(raw):
        tmp = raw + '.part'
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as fh:
            got = 0
            while True:
                b = r.read(16 << 20)
                if not b: break
                fh.write(b); got += len(b)
                if got % (512 << 20) < (16 << 20): print(f"   downloaded {got / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
        os.replace(tmp, raw)
    want = set(SYMS.split(',')) | {'GOOG', 'FB'}; parts = []; n = 0
    for ch in pd.read_csv(raw, usecols=['Date', 'Article_title', 'Stock_symbol', 'Url', 'Publisher'], chunksize=1_000_000, dtype=str, on_bad_lines='skip'):
        n += len(ch); k = ch[ch.Stock_symbol.isin(want)]
        if len(k): parts.append(k)
        print(f"   {n:,} rows read, {sum(len(p) for p in parts):,} kept, {time.time() - t0:.0f} s", flush=True)
    a = pd.concat(parts, ignore_index=True)
    a['id'] = a.Url.str.extract(r'/(\d{6,9})/', expand=False).astype(float)
    t = pd.read_parquet(os.path.join(WEB, 'news_times.parquet'))
    j = a.dropna(subset=['id']).astype({'id': 'int64'}).merge(t[['id', 'm']], on='id', how='inner')
    g = j.groupby('id').agg(headline=('Article_title', 'first'), symbols=('Stock_symbol', lambda s: ','.join(sorted(set(s)))), m=('m', 'first'), fn_date=('Date', 'first')).reset_index()
    g['summary'] = ''; g.to_parquet(OUT, index=False)
    print(f"FNSPID rows for the 9 symbols {len(a):,}; with a Benzinga id {a.id.notna().sum():,}; joined to true times {len(g):,} of {len(t):,} -> {OUT}")
    print(g.m.dt.year.value_counts().sort_index().to_string())


def score():
    import subprocess
    a = pd.read_parquet(OUT); txt = (a.headline.str.strip() + '. ' + a.summary.str.strip()).str.strip(' .').str.slice(0, 600)
    src = os.path.join(WEB, 'fnspid', 'texts.jsonl'); dst = os.path.join(WEB, 'fnspid', 'finbert.csv')
    with open(src, 'w', encoding='utf-8') as fh:
        for i, t in zip(a.id.values, txt.values): fh.write(json.dumps({'id': int(i), 'text': t}) + '\n')
    gpu = r'D:\dev\tooling\code-rag-mcp\.venv\Scripts\python.exe'
    subprocess.run([gpu, '-I', os.path.join(HERE, 'ns_finbert.py'), src, dst], check=True)
    s = pd.read_csv(dst); a = a.merge(s, on='id', how='inner'); a['score'] = a.pos - a.neg
    a[['id', 'm', 'symbols', 'pos', 'neg', 'score']].to_parquet(SENT, index=False)
    print(f"scored {len(a):,} in {time.time() - t0:.0f} s; mean score {a.score.mean():+.3f}, share |score| > 0.5: {(a.score.abs() > 0.5).mean():.1%} -> {SENT}")


if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''
    if c == 'fetch': fetch()
    elif c == 'score': score()
    elif c == 'fnspid': fnspid()
    else: print(__doc__)
