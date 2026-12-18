"""Qwen3-VL 4.57.1. All visual indices below refer to the final, spatially merged stream."""
import os,time,platform
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch, numpy as np
import torch.nn.functional as F
import transformers
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from campus import *

class Engine:
    def __init__(self):
        torch.set_num_threads(4)
        torch.manual_seed(CFG['seed'])
        torch.use_deterministic_algorithms(True,warn_only=False)
        self.device='cuda'
        self.proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        self.tok=self.proc.tokenizer
        self.net=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
        self.net.requires_grad_(False)
        self.m=self.net.model
        vc=self.net.config.vision_config
        assert (vc.spatial_merge_size,vc.patch_size,vc.temporal_patch_size,vc.out_hidden_size)==(2,16,2,4096)
        self.vid=self.net.config.video_token_id
        self.answers=None
        self.dtype=self.net.dtype
        self.device_info={'model':str(MODEL),'transformers':transformers.__version__,'torch':str(torch.__version__),
              'device':torch.cuda.get_device_name(0),'python':platform.python_version(),'dtype':str(self.dtype),
              'deepstack':list(vc.deepstack_visual_indexes),'amp':'sdpa'}
        print('model ready',self.device_info,flush=True)
    def prompt(self,text,closed):
        msgs=[{'role':'user','content':[{'type':'video','video':'raw_frames'},{'type':'text','text':text+(' Answer yes or no.' if closed else '')}]}]
        p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        return p+('The answer is' if closed else '')
    def tokens(self,question,ns,fps,grid,closed=True):
        gx,gy=grid
        assert len(ns)%2==0
        p=self.prompt(question,closed)
        mark='<|vision_start|><|video_pad|><|vision_end|>'
        assert p.count(mark)==1
        block='<|vision_start|>'+'<|video_pad|>'*(gx*gy)+'<|vision_end|>'
        times=self.proc._calculate_timestamps(list(ns),fps,2)
        p=p.replace(mark,''.join(f'<{t:.1f} seconds>'+block for t in times))
        enc=lambda x:self.tok.encode(x,add_special_tokens=False)
        ids=enc(p)
        if closed:
            ys=[]
            for ans in (' yes',' no'):
                b=enc(p+ans)
                assert len(b)==len(ids)+1 and b[:-1]==ids,'Unsafe answer boundary'
                ys.append(b[-1])
            assert self.answers is None or self.answers==ys
            self.answers=ys
        tokens=torch.tensor([ids],device=self.device)
        thw=torch.tensor([[len(times),gy*2,gx*2]],device=self.device)
        pos,_=self.m.get_rope_index(input_ids=tokens,video_grid_thw=thw)
        return tokens,pos,tokens.eq(self.vid)
    def preprocess(self,array,grid):
        v=self.proc.video_processor(videos=[array],do_sample_frames=False,do_resize=False,return_tensors='pt')
        thw=v.video_grid_thw
        assert thw.tolist()==[[len(array)//2,grid[1]*2,grid[0]*2]],thw
        return v.pixel_values_videos.to(self.device,dtype=self.dtype),thw.to(self.device)
    @torch.no_grad()
    def encode(self,array,grid):
        v,thw=self.preprocess(array,grid)
        x,z=self.m.visual(v,grid_thw=thw)
        assert len(z)==3 and all(a.shape==x.shape for a in z)
        assert x.shape==(len(array)//2*grid[0]*grid[1],4096)
        return x.detach(),[e.detach()for e in z]
    def decoder_input(self,context,x,z,keep=None):
        ids,pos,mask=context
        if keep is not None:
            # Preserve original M-RoPE coordinates and every nonvisual token, including timestamps.
            keep=torch.as_tensor(keep,device=x.device,dtype=torch.bool).reshape(-1)
            assert len(keep)==len(x) and keep.any()
            live=~mask.clone()
            live[mask]=keep
            take=live[0]
            ids=ids[:,take];pos=pos[:,:,take];mask=mask[:,take]
            x=x[keep];z=[a[keep] for a in z]
        assert mask.sum().item()==len(x) and all(e.shape==x.shape for e in z)
        emb=self.m.get_input_embeddings()(ids)
        emb=emb.masked_scatter(mask.unsqueeze(-1),x.to(self.dtype))
        # No padding. Explicit attention prevents HF from treating repeated temporal positions as packed samples.
        return dict(inputs_embeds=emb,position_ids=pos,attention_mask=torch.ones_like(ids),visual_pos_masks=mask,deepstack_visual_embeds=z)
    def hidden(self,context,x,z,keep=None):
        inputs=self.decoder_input(context,x,z,keep)
        return self.m.language_model(**inputs,use_cache=False).last_hidden_state[0,-1]
    def margin(self,context,x,z,keep=None):
        h=self.hidden(context,x,z,keep)
        a,b=F.linear(h.float(),self.net.lm_head.weight[self.answers].float()).unbind()
        return a-b
    def gradient(self,context,x,z,mask):
        # One offset shared by selected PMV vectors gives the SUM of their derivatives.
        offset=torch.zeros(x.shape[-1],device=x.device,requires_grad=True)
        weights=torch.as_tensor(mask,device=x.device,dtype=torch.float32)
        assert weights.sum()>0
        delta=offset[None,:]*weights[:,None]
        margin=self.margin(context,x.float()+delta,z)
        grad,=torch.autograd.grad(margin,offset)
        assert torch.isfinite(grad).all() and grad.norm()>0
        center=(x.float()*weights[:,None]).sum(0)/weights.sum()
        return grad.detach().cpu().numpy(),center.cpu().numpy(),margin.item()
    @torch.no_grad()
    def check(self,d):
        grid=tuple(CFG['primary_grid']);v,ns=d.key('001')
        meta=d.meta[v];fps=meta['fps']
        prompt=d.questions['O02']
        sample=rescale(get_frames(v,ns),grid)
        context=self.tokens(prompt,ns,fps,grid)
        md=dict(fps=fps,total_num_frames=meta['frames'],frames_indices=list(ns))
        inp=self.proc(text=[self.prompt(prompt,True)],videos=[sample],video_metadata=[md],do_sample_frames=False,do_resize=False,return_tensors='pt')
        assert torch.equal(inp.input_ids,context[0].cpu())
        pixels,thw=self.preprocess(sample,grid)
        assert torch.equal(inp.pixel_values_videos.to(self.dtype),pixels.cpu())
        x,z=self.encode(sample,grid)
        h=self.hidden(context,x,z)
        ref=self.net(**inp.to(self.device),logits_to_keep=1,use_cache=False).logits[0,-1]
        ours=self.net.lm_head(h.view(1,1,-1))[0,-1]
        err=(ours-ref).abs().max().item()
        all_live=self.hidden(context,x,z,torch.ones(len(x),dtype=torch.bool,device=x.device))
        err100=(h-all_live).abs().max().item()
        assert torch.allclose(ref,ours,rtol=.005,atol=.05)and err100==0,(err,err100)
        with torch.enable_grad():
            mask=overlap(d.boxes('001','O02'),grid,mode='any')
            g,mu,logit=self.gradient(context,x,z,mask)
            shared=torch.zeros(4096,device=x.device,requires_grad=True)
            probe=x.detach().float()+torch.as_tensor(mask,device=x.device)[:,None]*shared
            grad,shared_grad=torch.autograd.grad(self.margin(context,probe,z),(probe,shared))
            direct=grad[mask.astype(bool)].sum(0).cpu().numpy()
            same=float(np.max(abs(shared_grad.cpu().numpy()-direct)))
            assert same<1e-5,same
            diff=float(np.max(abs(g-direct)))
            rel=float(np.linalg.norm(g-direct)/np.linalg.norm(direct))
            gcos=float(g@direct/(np.linalg.norm(g)*np.linalg.norm(direct)))
            print('repeat backward: absolute max / relative L2 / cosine',diff,rel,gcos)
            assert np.isfinite(rel) and gcos>.9999,(diff,rel,gcos)
        # A grid marker exercises actual patch permutation and 2-frame interleaving.
        marker=np.zeros_like(sample)
        marker[1,32*4:32*5,32*8:32*9,:]=255
        px,_=self.preprocess(marker,grid)
        hit=(px.reshape(len(x),-1).amax(1)>0).nonzero().flatten().tolist()
        assert hit==[4*grid[0]+8],hit
        # Batched pair extraction must be equivalent to independent encoding.
        xx,_=self.encode(np.concatenate([sample,sample[::-1]]),grid)
        cosine=F.cosine_similarity(x.float(),xx[:len(x)].float(),dim=1).mean().item()
        assert cosine>.999
        info=dict(**self.device_info,answers=self.answers,original_frames=ns,video_grid_thw=thw.tolist(),pmv=list(x.shape),
                  max_logit_error=err,keep100_hidden_error=err100,gradient_error=diff,grad_norm=float(np.linalg.norm(g)),
                  same_pass_gradient_error=same,gradient_cosine=gcos,gradient_relative_l2=rel,margin=logit,marker=hit,batched_cosine=cosine)
        dump(OUT/'check.json',info);print('CHECK',info)
if __name__=='__main__':
    d=Campus()
    eng=Engine()
    eng.check(d)
