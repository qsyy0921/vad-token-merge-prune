from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bind_analyze import *
from bind_local import pixel_weights,weights_x
class Align(unittest.TestCase):
    def test_all_pairs(self):
        d=regions()
        self.assertEqual(sum(len(g)for g in d['multi'].values()),47)
        self.assertEqual(sum(len(r)for g in d['multi'].values()for r in g.values()),108)
        for panel,g in d.items():
            count=0
            for v,ts in g.items():
                feats={r['id']:np.ones((2,3,1))for rr in ts.values()for r in rr}
                count+=len(retrieval(panel,v,ts,feats,{}))
                for t,rr in ts.items():
                    for r in rr:np.testing.assert_allclose(weights(r['boxes']).sum(),1,atol=1e-5)
            self.assertEqual(count,252 if panel=='multi'else 24)
    def test_coverage(self):
        w=pixel_weights(np.ones((480,856),np.uint8),weights_x())
        np.testing.assert_allclose(w/w.sum(),np.full(405,1./405),atol=1e-7)
        a=np.zeros((480,856),np.uint8);a[19,23]=1
        self.assertAlmostEqual(pixel_weights(a,weights_x())[0],1.)
    def test_assignment(self):
        self.assertEqual(set(assign(np.array([[.1,.9],[.7,.1]]))),{(0,1),(1,0)})
        self.assertEqual(len(assign(np.array([[.1],[.2],[.3]]))),1)
        m=np.full((3,10),.15);m[0,4]=.77;m[1,2]=.70;m[2,:7]=.01
        self.assertEqual(dict(assign_links(m)),{0:4,1:2,2:9})
    def test_labels_not_used_by_linker(self):
        import copy
        ts=regions()['multi']['07_0049']
        fake=copy.deepcopy(ts)
        for t,rr in fake.items():
            for j,r in enumerate(rr):r['subject']=f'unknown_{t}_{j}'
        rng=np.random.default_rng(237)
        examples={t:(rng.standard_normal((4,405,24)).astype('f'),rng.standard_normal((405,12)),rng.random(405)) for t in ts}
        baseline={k:np.stack([np.arange(405)<k]*40) for k in K}
        run=lambda ts:template_run('07_0049',ts,lambda t:examples[t],baseline)
        actual,log=run(ts);alt,other=run(fake)
        self.assertEqual([q['track']for q in log if q['method'].startswith('link')],[q['track']for q in other if q['method'].startswith('link')])
        for (m,k),aa in actual.items():
            if m.startswith('link'):np.testing.assert_array_equal(aa,alt[m,k])
            self.assertTrue((aa.sum(1)==k).all())
            self.assertTrue(all(np.array_equal(aa[t],baseline[k][t])for t in range(len(aa))if t not in ts))
        self.assertFalse(np.array_equal(actual['shuffle_joint',101],actual['oracle_joint',101]))
    def test_per_stream(self):
        a=np.ones((4,3,2));a[:,:,1]=0;b=a.copy();b[1]*=-1
        np.testing.assert_allclose(affinity(a,b),[1,-1,1,1])
        rr=regions()['multi']['01_0026']
        x=np.random.default_rng(18).standard_normal((4,405,16)).astype('f')
        bb=next(iter(rr.values()))[0]['boxes']
        np.testing.assert_allclose(descriptor(x,bb),descriptor_masked(x,bands(bb),np.ones(405,bool)),atol=1e-5)
    def test_events(self):
        ee=window_events()
        n=0
        for v,g in regions()['multi'].items():
            for p,events in ee[v].items():
                expected={y for l,u,y in events}
                n+=int(len(expected)>1)
                seen=set().union(*(active(ee[v],p,r['frames']) for rr in g.values()for r in rr if r['subject']==p))
                self.assertEqual(expected,seen)
        self.assertEqual(n,10)
class Grad(unittest.TestCase):
    def test_gradient(self):
        from bind_gpu import grad4,edited,torch,disjoint,clips
        class Tiny:
            def margin(self,ctx,x,z):return sum((j+1)*v.sum()for j,v in enumerate([x,*z]))
        vals=[torch.arange(32).view(8,4).float() for i in range(4)]
        g=grad4(Tiny(),None,vals[0],vals[1:],np.array([0,1,1,0,0,0,1,0]))
        np.testing.assert_allclose(g,np.repeat((np.arange(1,5)*3)[:,None],4,axis=1))
        x,z,_=edited(vals,[1,2],[0]);self.assertIs(x,vals[0]);self.assertIs(z[2],vals[3])
        np.testing.assert_allclose(z[0][0],vals[1].mean(0))
        a,b=disjoint(np.array([.1,.1,.2,0]),np.array([0,.1,0,.2]));self.assertEqual((a.tolist(),b.tolist()),([2],[3]))
        for t in [1,12,13,14,29,63]:
            self.assertEqual(set(range(t)),{i for a,b in clips(t)for i in range(a,b)})
if __name__=='__main__':unittest.main()
