import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import whole_score as w
from whole_coverage import rectangle
import numpy as np
import json

class WholeTest(unittest.TestCase):
    def test_cache_independent(self):
        import torch
        from transformers import AutoConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
        from fullrun import BatchCache, MODEL
        cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True).text_config
        cfg.num_hidden_layers=2;cfg.num_attention_heads=2;cfg.num_key_value_heads=1
        cfg.hidden_size=256;cfg.intermediate_size=512;cfg.vocab_size=128;cfg.pad_token_id=None
        cfg.layer_types=['full_attention','full_attention']
        cfg._attn_implementation='sdpa'
        torch.set_num_threads(2);torch.manual_seed(61127)
        with torch.no_grad():
            model=Qwen3VLTextModel(cfg).eval()
            cache=BatchCache(cfg,4,15,10)
            orig=[]
            tokens=torch.randint(0,128,(4,21))
            for row in range(4):
                r=model(input_ids=tokens[row:row+1,:15],use_cache=True)
                orig.append(r.past_key_values)
                cache.import_row(row,orig[-1])
            for step in range(6):
                pos=(torch.arange(4)+41+step).view(1,4,1).expand(3,-1,-1)
                inp=tokens[:,15+step:16+step]
                bat=model(input_ids=inp,past_key_values=cache,use_cache=True,position_ids=pos).last_hidden_state
                cache.pos+=1
                for row in range(4):
                    serial=model(input_ids=inp[row:row+1],past_key_values=orig[row],use_cache=True,
                                 position_ids=pos[:,row:row+1]).last_hidden_state
                    torch.testing.assert_close(bat[row:row+1],serial,rtol=1e-4,atol=5e-6)

    def test_area(self):
        np.testing.assert_allclose(rectangle((0,0,856,480)),1/405)
        self.assertAlmostEqual(rectangle((852,479,856,480))[-1],1.)
        self.assertAlmostEqual(rectangle((0,0,856/27,32))[0],1.)

    def test_invalid(self):
        self.assertEqual(w.decoded({'answer':'{"异常类别": ["running"]'}),([],[],False,False))
        self.assertEqual(w.decoded({'answer':'{"异常类别": [],"异常对象":[]}'}),([],[],True,True))
        self.assertFalse(w.decoded({'answer':'{"异常类别": ["running"],"异常对象":[]}'})[3])

    def test_duplicate_and_multilabel(self):
        r={'fold':'A','stop':True,'visual_full':405,'visual_kept':101,'prompt_tokens':900,'n_generated':50,
           'prefill_s':.2,'encoder_s':.1,'selection_s':.002}
        a={'对象描述':'灰衣','异常类别':['running','jumping'],'异常原因':'步幅和腾空','异常具体描述':'灰衣向左'}
        r['answer']=json.dumps({'异常类别':a['异常类别'],'异常对象':[a,a]})
        ref={'labels':['running','jumping'],'actors':{'P01':dict(labels=a['异常类别'],desc='灰衣')}}
        code=w.key('v',w.decoded(r)[1][0])
        z,_=w.det('v','m',r,ref,{code:'P01'},[])
        self.assertEqual((z['tp'],z['actor_gt'],z['actor_pred'],z['actor_strict'],z['count_tp']),(2,2,4,2,2))
        self.assertAlmostEqual(w.metrics([z])['strict_f1'],2/3)
        self.assertEqual((z['whole_actors'],z['whole_multi'],z['exact_grouping']),(1,1,0))
        z,_=w.det('v','m',r,ref,{code:'?P01'},[])
        self.assertEqual((z['actor_strict'],z['actor_inclusive']),(0,2))
        a1=dict(a,异常类别=['running'])
        a2=dict(a,异常类别=['jumping'])
        r['answer']=json.dumps({'异常类别':a['异常类别'],'异常对象':[a1,a2]})
        z,_=w.det('v','m',r,ref,{w.key('v',obj):'P01' for obj in w.decoded(r)[1]},[])
        self.assertEqual((z['actor_strict'],z['whole_multi'],z['exact_grouping']),(2,0,0))
if __name__=='__main__':unittest.main()
