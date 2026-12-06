"""Geometry, periodic motion, and Cartesian-adapter checks for path dynamics."""
import unittest
import numpy as np
import torch

from .dataset import features
from .relative_coordinates import REPRESENTATION
from .path_model import ClosedPath,PathSpeedNet,PathDynamics
from .train_path_model import rollout_loss


def circle():
    a=np.arange(64)*2*np.pi/64
    return ClosedPath(np.column_stack((np.cos(a),np.sin(a))))


class PathModelTests(unittest.TestCase):
    def test_projection_and_position_roundtrip_across_loop_boundary(self):
        path=circle();phase=np.array([-.02,0,.23,.99,1.01,3.4])
        position,tangent=path.position_tangent(phase)
        projected,distance=path.project(position)
        error=np.mod(projected-phase+.5,1)-.5
        np.testing.assert_allclose(error,0,atol=1e-12)
        np.testing.assert_allclose(distance,0,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(tangent,axis=1),1)

    def test_incomplete_route_coverage_is_rejected(self):
        with self.assertRaises(ValueError):ClosedPath.fit(np.tile([1.,0.],(500,1)))

    def test_fit_recovers_route_without_validation_points(self):
        a=np.linspace(0,2*np.pi,1000,endpoint=False)
        training=np.column_stack((np.cos(a),np.sin(a)))
        path,report=ClosedPath.fit(training)
        self.assertEqual(report['observed_bins'],64)
        self.assertLess(path.project(training)[1].mean(),.003)
        self.assertGreater(path.project(training*2)[1].mean(),.99)

    def test_cartesian_adapter_advances_signed_phase(self):
        path=circle();net=PathSpeedNet(5,8)
        for p in net.parameters():
            with torch.no_grad():p.zero_()
        with torch.no_grad():net.net[-1].bias.fill_(-1)
        adapter=PathDynamics(path,net,5,.1)
        phase=np.array([.99,.985,.98,.975,.97])
        p,t=path.position_tangent(phase)
        state=np.column_stack((p,t*(-.1*path.perimeter)))
        geometry=np.array([-1,-1,1,-1,1,1,-1,1,1.])
        x=features(state,np.full(5,-180/255),np.full(5,.05),np.full(5,.1),.05,geometry,REPRESENTATION)[None]
        predicted=adapter.predict_next(x,state[-1:],np.array([.05]))
        expected,_=path.position_tangent(.965)
        np.testing.assert_allclose(predicted[0,:2],expected,atol=1e-7)
        self.assertLess(path.project(predicted[:,:2])[1][0],1e-10)

    def test_multistep_loss_preserves_wrap_direction_and_gradients(self):
        net=PathSpeedNet(5,8)
        for p in net.parameters():
            with torch.no_grad():p.zero_()
        with torch.no_grad():net.net[-1].bias.fill_(1.)
        # The unwrapped target crosses phase 1 without a discontinuity.
        phase=torch.tensor([[.98+i*.005 for i in range(10)]],dtype=torch.float32)
        speed=torch.full_like(phase,.1);actions=torch.ones_like(phase)
        previous_dt=torch.full_like(phase,.05);age=torch.full_like(phase,.1)
        dt=torch.full((1,5),.05)
        loss=rollout_loss(net,phase,speed,actions,previous_dt,age,dt,5,5,.1)
        self.assertLess(loss.item(),1e-7)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))


if __name__=='__main__':unittest.main()
