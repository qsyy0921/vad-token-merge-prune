from pathlib import Path
import json, hashlib, time, numpy as np
root=Path("campus12_prompt")
rd=lambda p:json.loads(p.read_text())
target=root/"run"
for i in range(440):
 if all((target/f"{v}.json").exists() for v in ["01_0014","01_0015"]): break
 time.sleep(1)
for f in root.glob("rank*.log"):print(f.name,f.read_text()[-225:])
hold=False
for n in range(2):
 cp=target/f"config{n}.json"
 if not cp.exists():hold=True;continue
 cfg=rd(cp);prev=rd(Path("semvid_campus12/run")/cp.name)
 diff=[k for k in cfg if cfg[k]!=prev.get(k)]
 print(n,diff)
 assert set(diff)=={"prompt_sha","signature"} and cfg["prompt_sha"]==hashlib.sha256((root/'prompt.txt').read_text().strip().encode()).hexdigest()
 v=cfg['videos'][0]
 path=target/(v+".json")
 if not path.exists():hold=True;continue
 a=rd(path)
 print(v,a['kept'],a['role_counts'])
 with np.load(target/(v+".npz")) as x, np.load(Path("semvid_campus12/run")/(v+".npz")) as y:
  print("identical masks",all(np.array_equal(x[k],y[k]) for k in x.files))
  assert np.array_equal(x["keep"],y["keep"])
 for m,ans in a['answers'].items():
  print(m,ans['tokens'],ans["eos"],ans["text"][:135])
  if not (ans["eos"] and isinstance(ans["parsed"],dict) and isinstance(ans["parsed"].get("异常对象"),list) and isinstance(ans["parsed"].get("异常类别"),list)):hold=True
print("PILOT", "HOLD" if hold else "OK")
if not hold: (target/"continue").touch()