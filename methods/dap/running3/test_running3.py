"""Run with python -B running3/test_running3.py."""
import unittest,itertools
from pathlib import Path
import numpy as np
from layers import assignment,program,order,distribute,choose,connect
class Checks(unittest.TestCase):
    def test_budget(self):
        for n in (1,2,3,24,37,77):
            for k in (101,202):
                for s in [np.ones(n),np.arange(n,dtype=float),np.arange(n)%2]:
                    b=distribute(s,k)
                    self.assertEqual(int(b.sum()),k*n)
                    self.assertTrue((b>0).all() and (b<=405).all())
                    if np.ptp(s)==0:self.assertTrue((b==k).all())
    def test_assignment(self):
        matrix=np.array([[.6,.58],[.53,.01],[-1.,-1.]])
        self.assertEqual(assignment(matrix),((0,1),(1,0)))
        self.assertEqual(assignment(np.empty((2,0))),())
    def test_order_and_fallback(self):
        idx=order(np.zeros((405,12)))
        np.testing.assert_array_equal(idx,np.arange(405))
        sel=choose(idx[None,:],np.zeros((1,405)),np.array([101]))
        np.testing.assert_array_equal(np.flatnonzero(sel),np.arange(101))
    def test_identity_crossing(self):
        def person(x,t,i):
            return dict(t=t,x=x,y=4,h=5,desc=np.eye(2)[i],upper=np.ones(1),lower=np.ones(1),spread=0,offset=0,pose=.1)
        groups=[[person(2,0,0),person(5,0,1)],[person(2,1,1),person(5,1,0)]]
        connect(groups,np.array([0,.5]))
        self.assertEqual(groups[0][0]['track'],groups[1][1]['track'])
        self.assertEqual(groups[0][1]['track'],groups[1][0]['track'])
    def test_flat_input(self):
        names='O01 P02 P03 P05 P06 P07 S02 S07 S08 S09 S10 S11 S15 S16 S18'.split()
        new='person torso leg foot lean wide bent split arms heel'.split()
        ns=np.array([1,2])
        a=dict(s=np.zeros((1,405,len(names)),'f'),base=np.zeros((1,405,12),'f'),ids=names,ns=ns,change=np.zeros((4,1,405),'f'))
        f=dict(ns=ns,fps=24.,raw=np.zeros((4,1,405,10),'f'),queries=new,fg=a['change'],**{k:np.zeros((1,405,8),'f')for k in ['app','d8','d16']})
        m,tracks,z=program(a,f)
        self.assertFalse(tracks);self.assertEqual(float(z['event_score'][0]),0.)
        for (name,k),mask in m.items():np.testing.assert_array_equal(mask,m['semantic',k])
if __name__=='__main__':unittest.main()
