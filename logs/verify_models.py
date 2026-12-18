"""Validate the two local ModelScope snapshots without GPU allocation or external access."""
import os,json,time,hashlib,concurrent.futures as cf
from pathlib import Path as P
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1")
root=P(__file__).resolve().parent.parent
os.chdir(root)
def sha(f):
    with f.open('rb')as src:return hashlib.file_digest(src,'sha256').hexdigest()
def verify(n):
    folder=P(f'models/Qwen3-VL-{n}B-Instruct')
    meta=json.loads(P(f'logs/ms{n}.json').read_bytes())['Data']['Files']
    files={q['Path']:q for q in meta}
    assert set(f.name for f in folder.iterdir()if f.is_file())==set(files)
    ctrl=json.loads((folder/'model.safetensors.index.json').read_bytes())
    st=ctrl['weight_map']
    assert set(st.values())=={q for q in files if q.endswith('.safetensors')}
    checks={};count=0
    done={a.split()[1]:a.split()[2] for a in P(f'logs/weights{n}.log').read_text().splitlines() if a.startswith('OK ')}
    for k,q in files.items():
        f=folder/k
        assert f.is_file()and not f.is_symlink()and f.stat().st_size==q['Size'],k
        if k.endswith('.safetensors'):
            from safetensors import safe_open
            assert done[k]==q['Sha256'],k
            with safe_open(str(f),framework='np',device='cpu')as model:
                names=set(model.keys())
                assert names=={key for key,path in st.items()if path==k},k
                count+=len(names)
            with f.open('rb') as fp:
                h=int.from_bytes(fp.read(8),'little')
                assert 0<h<16000000
                header=json.loads(fp.read(h))
                assert max(z['data_offsets'][1] for name,z in header.items()if name!='__metadata__')+8+h==q['Size']
            actual=done[k]
        else:actual=sha(f)
        assert actual==q['Sha256'],k
        checks[k]=actual
    assert count==len(st)
    cfg=json.loads((folder/'config.json').read_bytes())
    assert cfg['model_type']=='qwen3_vl' and cfg['text_config']['hidden_size']=={4:2560,8:4096}[n]
    report=dict(folder=str(folder),repo='Qwen/'+folder.name,listed_files=len(files),file_bytes=sum(q['Size'] for q in meta),
                weight_files=len(set(st.values())),tensors=count,weight_bytes=ctrl['metadata']['total_size'],sha256=checks,
                family=cfg['architectures'],hidden_size=cfg['text_config']['hidden_size'],deepstack=cfg['vision_config'].get('deepstack_visual_indexes'),
                source='ModelScope official metadata and auxiliary files, existing weight shards matched by SHA-256')
    P(f'logs/verified_{n}B.json').write_text(json.dumps(report,indent=2))
    print('OK',n,report['listed_files'],report['file_bytes'],count,flush=True)
    return report
if __name__=='__main__':
    reports=[verify(n)for n in (4,8)]
    P('logs/models.sha256').write_text(''.join(h+'  '+z['folder']+'/'+name+'\n' for z in reports for name,h in z['sha256'].items()))
    print('VERIFIED',time.ctime())
