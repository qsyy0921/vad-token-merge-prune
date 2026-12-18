"""Read the fixed, previously reviewed 11-class labels and scoring tables."""
import json,csv,os
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def rows(f):
    return [json.loads(s) for s in f.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def table(f,rr):
    if not rr:return
    with f.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rr[0]))
        w.writeheader();w.writerows(rr)
