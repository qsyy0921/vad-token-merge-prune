from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hybrid import *
class StudyTests(unittest.TestCase):
    def test_permutation(self):
        rng=np.random.default_rng(12)
        scores=rng.normal(size=(405,12));n=rng.normal(size=405)
        perm=norm_permute(scores,n,14)
        self.assertFalse(np.array_equal(scores,perm))
        for g in np.array_split(np.argsort(n),20):
            self.assertTrue(np.array_equal(np.sort(scores[g],axis=0),np.sort(perm[g],axis=0)))
    def test_original_endpoints(self):
        rng=np.random.default_rng(52)
        cs=read(D/'concepts.json')
        assert cs[3]['id']=='P02' and cs[4]['id']=='P05'
        for k in (101,202):
            for _ in range(8):
                s=rng.normal(size=(405,12));n=rng.normal(size=405)
                a=combine(s,n,k,1.);c=combine(s,n,k,0)
                np.testing.assert_array_equal(a,equal_semantics(s,k))
                np.testing.assert_array_equal(c,choose(n,k))
                for f in [.25,.5,.75]:
                    u=combine(s,n,k,f)
                    self.assertEqual(k,u.sum());self.assertTrue(u[a&c].all())
                    self.assertEqual(int(round((a&~c).sum()*f)),int((u&~c).sum()))
                near=combine(s,n,k,.5,True)
                hit=neighborhood(s,round(.2*k))
                self.assertEqual(near.sum(),k);self.assertTrue(near[hit].all())
                self.assertFalse((near&~hit&~combine(s,n,k,.5)).any())
    def test_replacement(self):
        for v in ['01_0014','08_0044']:
            for k in K:
                a,b,c,d=partition(v,k);out=replace_video(v,k)
                self.assertTrue(out[a].all());self.assertTrue((out.sum(1)==k).all())
                self.assertFalse((out&(b|c)).any())
if __name__=='__main__':unittest.main()
