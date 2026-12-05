r"""FinBERT scores for a JSON-lines file of {"id", "text"} (run with the code-search tool's python: torch + transformers, no pandas).
    ns_finbert.py <in.jsonl> <out.csv>
"""
import sys, json, time, csv
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(x) for x in open(src, encoding='utf-8')]
tok = AutoTokenizer.from_pretrained('ProsusAI/finbert')
mdl = AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert', use_safetensors=True).cuda().eval()
lab = {v.lower(): k for k, v in mdl.config.id2label.items()}; t0 = time.time()
with open(dst, 'w', newline='', encoding='utf-8') as fh, torch.no_grad():
    w = csv.writer(fh); w.writerow(['id', 'pos', 'neg'])
    for i in range(0, len(rows), 512):
        b = rows[i:i + 512]
        enc = tok([r['text'] for r in b], padding=True, truncation=True, max_length=96, return_tensors='pt').to('cuda')
        p = torch.softmax(mdl(**enc).logits.float(), dim=1).cpu().numpy()
        for r, q in zip(b, p): w.writerow([r['id'], f"{q[lab['positive']]:.5f}", f"{q[lab['negative']]:.5f}"])
        if i % 51200 == 0: print(f"   {i:,} of {len(rows):,}, {time.time() - t0:.0f} s", flush=True)
print(f"scored {len(rows):,} in {time.time() - t0:.0f} s -> {dst}")
