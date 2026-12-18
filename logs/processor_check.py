from pathlib import Path as P
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
import transformers,torch
from transformers import AutoConfig,AutoProcessor
import json
print(transformers.__version__,torch.__version__)
for n in (4,8):
    folder=P(f'models/Qwen3-VL-{n}B-Instruct')
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    processor=AutoProcessor.from_pretrained(folder,local_files_only=True)
    assert cfg.model_type=='qwen3_vl'
    print(n,cfg.model_type,cfg.text_config.hidden_size,processor.__class__.__name__,len(processor.tokenizer),flush=True)
print('READY')
