"""Optional per-process numerical profile for this 4090. Original study scripts are unchanged."""
import os,sys,runpy
from pathlib import Path
if __name__=='__main__':
    if len(sys.argv)<2:
        raise SystemExit('usage: .venv/bin/python -B run_4090.py script.py [args ...]')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
    import torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    script=Path(sys.argv[1]).resolve()
    sys.argv=sys.argv[1:]
    sys.path[0]=str(script.parent)
    runpy.run_path(str(script),run_name='__main__')
