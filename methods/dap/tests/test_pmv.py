"""Run with python -m unittest discover -s tests -v from the experiment root."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from campus import *
from measure import binary
class TestGeometry(unittest.TestCase):
    def test_separate_boxes_not_sweep(self):
        boxes=[[0,0,1,2],[78,78,80,80]]
        wm=overlap(boxes,(4,4),(80,80))
        self.assertEqual([0,15],np.flatnonzero(wm).tolist())
        self.assertAlmostEqual(wm[15]/wm[0],2)
        self.assertEqual(0,overlap(boxes,(4,4),(80,80),'center').sum())
    def test_auc_tied(self):
        rows=[dict(y=k,video=str(k),score=1)for k in (1,0)]
        self.assertEqual(binary(rows,'score'),(.5,.5,.5))
        rows[0]['score']=2
        self.assertEqual(binary(rows*3,'score'),(1.,1.,.5))
    def test_time_and_splits(self):
        d=Campus()
        for f in d.folds['rounds']:
            train=set(f['calibration_pool']);test=set(f['evaluation_videos'])
            self.assertFalse(train&test)
            self.assertEqual(train|test,set(d.group))
            self.assertFalse({k[:2]for k in train}&{k[:2]for k in test})
            for c in d.questions:
                r=d.calibration(c,f['held_out_fold'])
                self.assertEqual(len(r),2*sum(z['y']for z in r))
                self.assertTrue({z['video']for z in r}<=train)
                self.assertEqual(len(r),len({(z['video'],z['y'])for z in r}))
                self.assertFalse(any(z['kind']=='same_object_negative'for z in r))
        self.assertNotIn(('222','P06'),d.screen);self.assertNotIn(('N016','P06'),d.screen)
    def test_selection(self):
        from video import indices
        scores=np.random.default_rng(0).normal(size=(2,405,12))
        for p in ['semantic','norm','random','uniform']:
            b=indices(scores,scores[:,:,0],'vid',101,p)
            self.assertEqual([101,101],b.reshape(2,-1).sum(1).tolist())
if __name__=='__main__':unittest.main()
