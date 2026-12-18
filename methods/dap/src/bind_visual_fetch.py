"""Fetch only the vision parameters from the same public Qwen checkpoint. No video leaves the machine."""
import subprocess,re,concurrent.futures,hashlib,argparse,json,time,shutil
from pathlib import Path
URL='https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/'
ALT='https://www.modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct/resolve/master/'
MODEL='model-00004-of-00004.safetensors'
def get(file,dst,pair=None):
    for i in range(5):
        url=(URL if i%2==0 else ALT)+file
        args=['curl.exe','-fsSL','--connect-timeout','12','--max-time','99','--output',str(dst)]
        if pair:
            a,b=pair
            args+=['--max-filesize',str(b-a),'--range',f'{a}-{b-1}','-D','-']
        result=subprocess.run(args+[url],capture_output=True)
        if result.returncode==0 and dst.is_file():
            if not pair:return
            rg=re.findall(br'content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',result.stdout,re.I)
            if rg and int(rg[-1][0])==a and int(rg[-1][1])+1==b and dst.stat().st_size==b-a:return
        time.sleep(i+1)
    raise RuntimeError((file,pair,result.returncode))
def run(root):
    root.mkdir(exist_ok=True,parents=True)
    out=root/'vision.safetensors'
    if out.exists():raise FileExistsError(out)
    for f in ['config.json','video_preprocessor_config.json','preprocessor_config.json','model.safetensors.index.json']:
        if not(root/f).exists():get(f,root/f)
    keys=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    head=root/'vision.header'
    get(MODEL,head,(0,131072))
    b=head.read_bytes();n=int.from_bytes(b[:8],'little')
    info=json.loads(b[8:8+n])
    vis={k:v for k,v in info.items()if k.startswith('model.visual.')}
    assert len(vis)==351 and set(vis)=={k for k in keys if k.startswith('model.visual.')}
    assert all(keys[k]==MODEL and vis[k]['dtype']=='BF16'for k in vis)
    start=min(d['data_offsets'][0]for d in vis.values())
    for v in vis.values():v['data_offsets']=[i-start for i in v['data_offsets']]
    size=sum(e['data_offsets'][1]-e['data_offsets'][0]for e in vis.values())
    assert size==1152776672 and size==max(d['data_offsets'][1]for d in vis.values())
    fixed=json.dumps({k[13:]:v for k,v in vis.items()},separators=(',',':')).encode()
    assert 'pos_embed.weight'in json.loads(fixed)
    fixed+=b' '*((-len(fixed))%8)
    base=8+n+start
    chunk=16*1024*1024
    def segment(i):
        file=root/f'.vision_{i:03d}.part'
        a=i*chunk;b=min(size,(i+1)*chunk)
        if not file.exists()or file.stat().st_size!=b-a:get(MODEL,file,(base+a,base+b))
        return file
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool,out.with_suffix('.tmp').open('wb')as dest:
        dest.write(len(fixed).to_bytes(8,'little'));dest.write(fixed)
        for i,p in enumerate(pool.map(segment,range((size+chunk-1)//chunk))):
            with p.open('rb')as src:shutil.copyfileobj(src,dest)
            if i%5==0:print('VISUAL',i+1,flush=True)
    tmp=out.with_suffix('.tmp')
    assert tmp.stat().st_size==8+len(fixed)+size
    with tmp.open('rb')as src:sha=hashlib.file_digest(src,'sha256').hexdigest()
    tmp.replace(out)
    (root/'vision_source.json').write_text(json.dumps(dict(repository='Qwen/Qwen3-VL-8B-Instruct',
        shard=MODEL,header_sha256=hashlib.sha256(b[8:8+n]).hexdigest(),start=base,bytes=size,sha256=sha,keys=len(vis)),indent=2))
    for i in range((size+chunk-1)//chunk):(root/f'.vision_{i:03d}.part').unlink()
    print('VISION READY',sha)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    run(p.parse_args().root)
