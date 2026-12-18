"""Offline CPU path for the identical Qwen3-VL-8B-Instruct vision tower only.
Pairwise encoder inference does not use the language model, a detector or a tracker.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
import sys,base64,time,argparse,gc,platform,json
from bind_core import *
from campus import rescale
from PIL import Image
from pathlib import Path
from safetensors.torch import load_file
import torch,transformers
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel,Qwen3VLVisionConfig,Qwen3VLVisionRotaryEmbedding
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
def model(root):
    c=Qwen3VLVisionConfig(**read(root/'config.json')['vision_config'])
    assert list(c.deepstack_visual_indexes)==[8,16,24] and c.temporal_patch_size==2 and c.spatial_merge_size==2
    c._attn_implementation='sdpa'
    with torch.device('meta'):net=Qwen3VLVisionModel(c)
    state=load_file(str(root/'vision.safetensors'))
    net.load_state_dict(state,strict=True,assign=True)
    net.rotary_pos_emb=Qwen3VLVisionRotaryEmbedding((c.hidden_size//c.num_heads)//2)
    del state
    net.requires_grad_(False).eval().float()
    gc.collect()
    proc=Qwen3VLVideoProcessor.from_pretrained(str(root),local_files_only=True)
    return net,proc
def pair_data(path,v,ns):
    ims=[]
    for n in ns:
        with Image.open(path/'frames'/v/f'{n:03d}.jpg')as src:
            assert src.size==(856,480)
            ims.append(src.convert('RGB'))
    return rescale(ims,(27,15))
def jobs(panel):
    keys={}
    for v,ts in regions()[panel].items():
        if panel=='main'and sum(len(rs)>=2 for rs in ts.values())<2:continue
        for t,rs in ts.items():
            if panel=='multi'or len(rs)>1:keys[v,t]=rs[0]['frames']
    return keys
def pooled_name(folder,v,t):return folder/(v+f'_{t:03d}.npy')
def previous():
    src=(ROOT/'results/heatmaps.html').read_text('utf8')
    b=json.JSONDecoder().raw_decode(src,src.index('{"names":'))[0]
    query=['001','076','156','219','204','193']
    return {i['k']:i for i in b['items']if i['k']in query}
def score(x,h):
    with np.load(ROOT/'results/weights'/f'fold_{h}.npz')as fo:
        return x.astype(np.float32)@fo['W'].T-fo['b']
@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    print('CPU',torch.__version__,transformers.__version__,args.threads,flush=True)
    folder=args.root/'pmv_cache';folder.mkdir(parents=True,exist_ok=True)
    dest=LOCAL/'visual';dest.mkdir(exist_ok=True,parents=True)
    annotations={r['id']:r for r in jl(D/'annotations.jsonl')}
    source=read(args.root/'vision_source.json')
    old=previous();plan={}
    for k,it in old.items():
        a=annotations[k];plan[it['v'],a['time_group']]=[f['frame']for f in it['frames']]
    assert len(plan)==6
    for g in ('multi','main'):plan.update(jobs(g))
    for b in jl(D/'binding_negatives.jsonl'):
        plan[b['video'],b['time_group']]=[a['frame']for a in b['frames']]
    if args.extra:
        for a in annotations.values():plan[a['video'],a['time_group']]=[f['frame']for f in a['frames']]
    book=folder/'metadata.json'
    meta=dict(sha=source['sha256'],precision='float32',input='bfloat16',cache='float16',
              grid=[27,15],streams=LAYER_NAMES,version=transformers.__version__,torch=torch.__version__)
    if book.exists():assert read(book)==meta
    dump(book,meta);dump(dest/'runtime.json',dict(**meta,platform=platform.platform()))
    oldhash=read(D/'binding_sha.json')
    for key,h in oldhash.items():assert hashlib.sha256((args.test_root/'frames'/key).read_bytes()).hexdigest()==h
    net,proc=model(args.root)
    print('LOADED',len(plan),flush=True)
    checks=[];outputs=[]
    for i,((v,t),ns)in enumerate(plan.items()):
        file=pooled_name(folder,v,t)
        tick=time.time()
        full=read(ROOT/'results/whole/videos'/v/'full.json')
        assert full['frame_indices'][2*t:2*t+2]==ns,(v,t,ns)
        if not file.exists():
            ar=pair_data(args.test_root,v,ns)
            data=proc(videos=[ar],do_sample_frames=False,do_resize=False,return_tensors='pt')
            thw=data.video_grid_thw
            assert thw.tolist()==[[1,30,54]]
            px=data.pixel_values_videos.bfloat16().float()
            x,z=net(px,grid_thw=thw)
            assert x.shape==(405,4096) and len(z)==3 and all(f.shape==x.shape for f in z)
            y=torch.stack([x,*z]).half().numpy()
            assert np.isfinite(y).all()and np.all(np.linalg.norm(y.astype(np.float32),axis=2)>0)
            temp=file.with_suffix('.tmp.npy');np.save(temp,y);temp.replace(file)
            del x,z,y
        a=np.load(file,mmap_mode='r')
        assert a.shape==(4,405,4096) and a.dtype==np.float16
        if i<6:
            k=list(old)[i];it=old[k]
            prior=np.frombuffer(base64.b64decode(it['maps']['27']['values']),dtype='<f4').reshape(12,405)
            new=score(a[0],it['fold']).T
            cc=np.array([np.corrcoef(u,w)[0,1]for u,w in zip(prior,new)])
            top=lambda row:set(np.argsort(-row)[:20])
            top20=np.mean([len(top(u)&top(w))/20 for u,w in zip(prior,new)])
            checks.append(dict(id=k,video=v,t=t,macro_r=cc.mean(),min_r=cc.min(),top20_overlap=top20,
                              **{f'r{j}':q for j,q in enumerate(cc)}))
            table(dest/'gpu_projection_check.csv',checks)
            print('ALIGN',k,round(cc.mean(),4),round(cc.min(),4),round(top20,3),flush=True)
            assert cc.mean()>.92 and cc.min()>.75
        del a
        outputs.append(dict(video=v,t=t,frame1=ns[0],frame2=ns[1],seconds=round(time.time()-tick,4),bytes=file.stat().st_size))
        if i%4==0 or i+1==len(plan):
            table(dest/'encoding.csv',outputs)
            print('ENCODE',i+1,len(plan),v,t,outputs[-1]['seconds'],flush=True)
        if args.limit and i+1==args.limit:break
    table(dest/'encoding.csv',outputs)
    print('VISION DONE',len(outputs),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test-root',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--limit',type=int);p.add_argument('--extra',action='store_true')
    run(p.parse_args())
