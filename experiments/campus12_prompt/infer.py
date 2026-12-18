"""ShanghaiTech Campus: original SemVID selection, identical masks, paired DeepStack ablation."""
import os, sys, ast, hashlib, time, runpy, subprocess, re, json, traceback, argparse
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='3')
import torch, numpy as np, transformers
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('VAD_TOKEN_ROOT',HERE.parents[1]))
BASE = ROOT/'baseline/semvid'
MODEL = ROOT/'models/Qwen3-VL-8B-Instruct'
DS = ROOT/'datasets/shanghaitech-capus'
PIN = '1152adb225efeb049e2cff1734ff3f3bb975beb7'
MOD = BASE/'src/models/models/modeling_qwen3_vl_semvid.py'
CFG = BASE/'configs/_base_/methods/semvid_qwen3.py'
RATIO = .10
PROMPT = (HERE/'prompt.txt').read_text(encoding='utf8').strip()
LABELS = re.findall(r'^\d+\. ([a-z_]+)（',PROMPT,re.M)
assert len(LABELS)==len(set(LABELS))==12 and LABELS[9]=='loitering'
QUERY=', '.join(LABELS)
LIMIT=1536
def digest(b):
    return hashlib.sha256(b).hexdigest()
def dump(path,rec):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(rec,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def git(*args):
    return subprocess.check_output(['git','-C',str(BASE),*args]).decode().strip()
def tick():
    torch.cuda.synchronize()
    return time.perf_counter()
def get_selector():
    assert git('rev-parse','HEAD')==PIN
    for path in [MOD,CFG]:
        assert git('hash-object',str(path))==git('rev-parse',PIN+':'+path.relative_to(BASE).as_posix())
    # Reuse the upstream selector verbatim. Do not import the vendored older HF model or its CUDA extensions.
    src=ast.parse(MOD.read_text())
    klass=next(x for x in src.body if isinstance(x,ast.ClassDef) and x.name=='Qwen3VLForConditionalGenerationSemVID')
    names={'_compute_query_embedding','_allocate_integer_budget','_allocate_integer_budget_with_cap','_mmr_select','_semantic_prune_video_region','_fastvid_select_keep_indices_with_budget'}
    nodes=[n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    from typing import Optional,List,Tuple,Dict,Any
    ns=dict(locals(),torch=torch,np=np)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(MOD),'exec'),ns)
    args=runpy.run_path(str(CFG))['script_args']['model_hyper_parameters'].copy()
    args.update(semantic_retention_ratio=RATIO,semantic_query_token_max=50)
    obj=type('UpstreamSemVID',(),{n:ns[n] for n in names})()
    vars(obj).update(args)
    return obj,args
def jobs():
    # Enumerate actual frame directories. Only timing and length are needed from the media index.
    md={r['video']:r for r in json.loads((ROOT/'methods/dap/results/whole/sampling.json').read_text())['stats']}
    assert len(md)==107 and set(md)=={d.name for d in (DS/'test/frames').iterdir() if d.is_dir()}
    streams=[[],[]];loads=[0.,0.]
    for v in sorted(md,key=lambda k:(0 if k in ('01_0014','01_0015') else 1,-md[k]['source_frames'],k)):
        r=md[v];n=int(r['source_frames']);fps=float(r['source_fps'])
        ns=np.rint(np.linspace(0,n-1,int(n/fps*4))).astype(int).tolist()
        assert len(ns)==r['sampled']
        if len(ns)%2: ns.append(ns[-1])
        i=loads.index(min(loads));streams[i].append((v,ns,fps));loads[i]+=len(ns)+90
    return streams
def readframes(job):
    v,ns,_=job
    a=np.empty((len(ns),480,864,3),dtype=np.uint8)
    for j,n in enumerate(ns):
        with Image.open(DS/'test/frames'/v/f'{n:03d}.jpg') as im:
            a[j]=np.asarray(im.convert('RGB').resize((864,480),Image.Resampling.BICUBIC))
    return a
class Test:
    def __init__(self):
        self.sel,self.args=get_selector()
        self.p=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.tok=self.p.tokenizer
        self.net=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        self.net.requires_grad_(False)
        self.m=self.net.model
        self.sel.model=self.m; self.sel.config=self.net.config
        self.qids=self.tok.encode(QUERY,add_special_tokens=True)
        q=torch.tensor(self.qids,device='cuda')
        self.query=self.sel._compute_query_embedding(input_ids=q,inputs_embeds=self.m.get_input_embeddings()(q),query_ids=q)
        assert self.query.ndim==2 and self.query.shape[0]<=50
        self.vid=self.net.config.video_token_id
        self.eos=set(self.net.generation_config.eos_token_id)
        msg=[{'role':'user','content':[{'type':'video','video':'frames'},{'type':'text','text':PROMPT}]}]
        self.template=self.p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        self.mark='<|vision_start|><|video_pad|><|vision_end|>'
        assert self.template.count(self.mark)==1
    def context(self,ns,fps):
        times=self.p._calculate_timestamps(ns,fps,2)
        b='<|vision_start|>'+'<|video_pad|>'*405+'<|vision_end|>'
        prompt=self.template.replace(self.mark,''.join(f'<{t:.1f} seconds>'+b for t in times))
        ids=torch.tensor([self.tok.encode(prompt,add_special_tokens=False)])
        mask=ids.eq(self.vid)
        assert mask.sum()==len(times)*405
        thw=torch.tensor([[len(times),30,54]])
        pos,_=self.m.get_rope_index(input_ids=ids,mm_token_type_ids=2*mask.long(),video_grid_thw=thw)
        return ids.cuda(),mask.cuda(),pos.cuda()
    def encode(self,arr):
        xs=[];zs=[[],[],[]]
        for start in range(0,len(arr),8):
            a=arr[start:start+8]
            inp=self.p.video_processor(videos=[a],do_sample_frames=False,do_resize=False,return_tensors='pt')
            assert inp.video_grid_thw.tolist()==[[len(a)//2,30,54]]
            f=self.m.visual(inp.pixel_values_videos.to('cuda',dtype=self.net.dtype),grid_thw=inp.video_grid_thw.cuda())
            xs.append(f.pooler_output)
            assert len(f.deepstack_features)==3
            for z,row in zip(zs,f.deepstack_features):z.append(row)
        x=torch.cat(xs);z=[torch.cat(y) for y in zs]
        assert x.shape==(len(arr)//2*405,4096) and all(y.shape==x.shape for y in z)
        return x,z
    def generate(self,context,x,z,keep):
        ids,mask,pos=context
        offset=int(pos.max())+1
        live=(~mask).clone()
        live[mask]=False
        live[0,torch.where(mask[0])[0][keep]]=True
        take=live[0]
        ids=ids[:,take];pos=pos[:,:,take];mask=mask[:,take]
        assert int(mask.sum())==len(keep)
        emb=self.m.get_input_embeddings()(ids)
        emb[mask]=x[keep]
        # Two independent samples in a batch. Row zero has no injected hidden states.
        # Only row one has positions marked for all three DeepStack feature streams.
        bmask=torch.cat((torch.zeros_like(mask),mask))
        out=self.m.language_model(inputs_embeds=emb.repeat(2,1,1),position_ids=pos.repeat(1,2,1),
                  attention_mask=torch.ones_like(ids).repeat(2,1),use_cache=True,visual_pos_masks=bmask,
                  deepstack_visual_embeds=[a[keep] for a in z])
        first=tick()
        token=self.net.lm_head(out.last_hidden_state[:,-1:]).argmax(-1)
        seq=[[],[]];done=[False,False]
        step=torch.full((3,2,1),offset,dtype=torch.long,device='cuda')
        for i in range(LIMIT):
            for b,t in enumerate(token[:,0].tolist()):
                if done[b]:continue
                if t in self.eos:done[b]=True
                else:seq[b].append(t)
            if all(done) or i+1==LIMIT:break
            out=self.m.language_model(input_ids=token,position_ids=step+i,past_key_values=out.past_key_values,use_cache=True)
            token=self.net.lm_head(out.last_hidden_state[:,-1:]).argmax(-1)
        answers={}
        for method,buf,stop in zip(['semvid','semvid_ds'],seq,done):
            text=self.tok.decode(buf,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            try:obj=json.loads(text)
            except ValueError:obj=None
            answers[method]=dict(text=text,parsed=obj,tokens=len(buf),eos=stop)
        return answers,first,ids.shape[1]
    def run(self,job,a,outdir):
        v,ns,fps=job
        torch.cuda.reset_peak_memory_stats()
        start=tick()
        x,z=self.encode(a)
        ctx=self.context(ns,fps)
        enc=tick()
        f=x.view(-1,405,4096)
        _,ix,roles=self.sel._semantic_prune_video_region(video_hidden_states=f,frame_token_scores=f.float().norm(dim=-1),
          frame_global_features=f.mean(dim=1),query_embed=self.query,device=f.device,return_coords=True)
        ix=ix.long()
        assert len(ix)==round(RATIO*len(x)) and bool((ix[1:]>ix[:-1]).all())
        assert torch.equal(ix,torch.cat([r[:,0]*405+r[:,1] for r in roles.values()]).sort().values)
        assert len(torch.unique(ix//405))==len(ns)//2
        sel=tick()
        answers,pref,n=self.generate(ctx,x,z,ix)
        end=tick()
        np.savez_compressed(outdir/(v+'.npz'),keep=ix.cpu().numpy().astype('i4'),**{k:t.cpu().numpy().astype('i4') for k,t in roles.items()})
        return dict(video=v,ns=ns,fps=fps,visual=len(x),kept=len(ix),prompt_tokens=n,role_counts={k:len(t) for k,t in roles.items()},
                encode_s=enc-start,select_s=sel-enc,prefill_pair_s=pref-sel,decode_pair_s=end-pref,peak_gb=torch.cuda.max_memory_allocated()/1e9,answers=answers)
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('rank',type=int);p.add_argument('--out',default='run');p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(3);torch.manual_seed(42)
    target=HERE/args.out;target.mkdir(exist_ok=True)
    todo=jobs()[args.rank]
    print('loading',args.rank,len(todo),'GPU',os.environ['CUDA_VISIBLE_DEVICES'],time.ctime(),flush=True)
    eng=Test()
    config=dict(prompt_sha=digest(PROMPT.encode()),query=QUERY,query_ids=eng.qids,selector=eng.args,version=PIN,
        script_sha=digest(Path(__file__).read_bytes()),model=MODEL.name,dtype='bfloat16',transformers=transformers.__version__,
        torch=str(torch.__version__),fps=4,grid=[27,15],decoding='greedy',max_new_tokens=LIMIT,deepstack=list(eng.net.config.vision_config.deepstack_visual_indexes))
    sig=digest(json.dumps(config,sort_keys=True).encode())
    dump(target/f'config{args.rank}.json',dict(**config,signature=sig,gpu=os.environ['CUDA_VISIBLE_DEVICES'],videos=[j[0] for j in todo]))
    print('ready',sig,len(eng.qids),time.ctime(),flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=None
        for i,job in enumerate(todo):
            v=job[0];path=target/(v+'.json')
            if path.exists():
                old=json.loads(path.read_text());assert old['signature']==sig and job[1]==old['ns']
                continue
            a=pending.result() if pending else readframes(job)
            pending=pool.submit(readframes,todo[i+1]) if i+1<len(todo) and not (target/(todo[i+1][0]+'.json')).exists() else None
            result=eng.run(job,a,target)
            result.update(signature=sig,rank=args.rank)
            dump(path,result)
            print(i+1,len(todo),v,result['visual'],result['kept'],[(j['tokens'],j['eos'],bool(j['parsed'])) for j in result['answers'].values()],round(result['decode_pair_s'],2),round(result['peak_gb'],2),time.ctime(),flush=True)
            if i==0 and args.pilot:
                until=time.time()+600
                while not (target/'continue').exists():
                    if time.time()>until:raise TimeoutError('pilot approval timeout')
                    time.sleep(1)
    print('FINISHED',len(todo),time.ctime(),flush=True)
if __name__=='__main__': main()
