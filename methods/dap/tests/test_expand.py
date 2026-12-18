"""Only needs the dataset manifest and the released pilot tables. No GPU or video decoding."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from anchor62 import *
class AdditionalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=Campus()
        cls.qq=properties(cls.d)
        cls.rows=anchors(cls.d)
    def test_held_out(self):
        self.assertEqual(len(self.qq),62)
        self.assertEqual(len(self.rows),50)
        for c,rr in self.rows.items():
            for h in 'ABC':
                fit,mode=calibrate(self.d,c,h,rr)
                self.assertTrue(all(q['fold']!=h and q['video']in self.d.group for q in fit))
                by=collections.Counter(q['y']for q in fit)
                self.assertEqual(by[0],by[1])
                self.assertEqual(len(set((q['y'],q['video'])for q in fit)),len(fit))
                self.assertEqual(mode=='context_only',by[1]==0)
                self.assertEqual(mode=='paired',by[1]>=4)
                self.assertTrue(all((r['y']is None)==(r['kind']=='unlabelled_context') for r in fit))
    def test_time_and_geometry(self):
        for c,rr in self.rows.items():
            for r in rr:
                n=sample_time(self.d.meta[r['video']])
                t=n.index(r['frames'][0])
                self.assertEqual(t%2,0)
                self.assertEqual(n[t:t+2],list(r['frames']))
                w=overlap(r['boxes'],CFG['primary_grid'])
                self.assertGreater(w.sum(),0)
                self.assertLessEqual(w.max(),1)
    def test_no_imputed_positives(self):
        for c in ['O06','O09','P10','S17','R03','R09','R12','R16','R21']:
            self.assertFalse(any(r['y'] for r in self.rows[c]))
if __name__=='__main__':unittest.main()
