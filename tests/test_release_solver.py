import unittest, numpy as np, torch
from release_solver.family import cylinder, TRAIN, D_MEAN, D_STD, residual, compose, Net
from release_solver.references import sphere_initial, sphere_transient, radial_temperature
class ReleaseTests(unittest.TestCase):
    def test_domain_mask(self):
        g=cylinder(.5,.7); P=np.array([[.99,.99,.9],[.5,.5,.5],[.5,.5,.9],[.99,.99,.5]])
        self.assertGreater(g.w_np(P)[0],0)
        np.testing.assert_array_equal(g.inside(P),[False,True,False,False]); self.assertTrue(g.inside(g.eval_cloud(8000,777)).all())
    def test_center(self):
        self.assertEqual(sphere_initial(0,.5),1); self.assertAlmostEqual(sphere_transient(0,0),1)
        self.assertAlmostEqual(sphere_transient(0,1,R=.5,initial_eigenmode=False),.25/3,places=5)
        self.assertAlmostEqual(sphere_transient(0,.2),sphere_transient(1e-8,.2),places=12)
        r=np.linspace(0,.5,401); v=r*(.25-r*r)/3; self.assertAlmostEqual(radial_temperature(v,r)[0],.25/3,places=5)
    def test_descriptor_stats(self):
        np.testing.assert_allclose(D_MEAN,[.5112719047619049,.35638491583562304,.7739203941242944],rtol=0,atol=1e-12)
        np.testing.assert_allclose(D_STD,[.27217139062371715,.039843963453530216,.14274594998687115],rtol=0,atol=1e-12)
    def test_stencil(self):
        from unittest.mock import patch
        X=torch.tensor([[.3,.4,.5,.6]],dtype=torch.float64); g=TRAIN[0]; net=Net(11)
        def linear(net, P, g): return P[:,0:1]+2*P[:,1:2]+3*P[:,2:3]+4*P[:,3:4],P[:,0:1],P[:,1:2],P[:,2:3]
        with patch('release_solver.family.compose',linear):
            for h in (1e-3,1e-4,2e-5):
                e=residual(net,X,g,h=h); np.testing.assert_allclose([float(x) for x in e],[-.7,-1.6,-2.5,1.5],atol=1e-9)
            with self.assertRaises(ValueError):residual(net,X,g,h=0)
    def test_hard_conditions(self):
        net=Net(11); g=TRAIN[0]; X=torch.tensor([[.3,.4,.5,0],[0,.4,.5,.3]],dtype=torch.float64)
        self.assertTrue(torch.equal(compose(net,X,g)[0],torch.zeros((2,1),dtype=torch.float64)))
if __name__=='__main__':unittest.main()
