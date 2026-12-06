"""Representation invariance, rollout feature parity, and pixel metric checks."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from .dataset import Trajectory, features, feature_names, make_samples, make_rollout_sequences
from .relative_coordinates import LEGACY, REPRESENTATION, normalize_blocks, torch_features
from .models import ResidualMLP
from .train_dynamics import evaluate_one_step, evaluate_rollout, rollout_batch_loss


def example():
    n = 20
    t = np.arange(n, dtype=float)*.05
    # A 1000x600 px reference layout with known constant-velocity motion.
    pivots = np.array([[-500,-300],[500,-300],[500,300],[-500,300.]])
    states = np.column_stack((100+30*t, -50+10*t, np.full(n,30.),np.full(n,10.)))
    return Trajectory('example',0,1,t,states,np.full(n,180/255),
                      np.full(n,.1),np.r_[pivots.ravel(),1.],np.arange(n))


class RelativeCoordinatesTests(unittest.TestCase):
    def test_translation_and_camera_scale_invariance_without_mutating_source(self):
        b = example(); original = b.states.copy()
        moved_states = b.states.copy(); moved_states[:,:2] += [200,-300]
        g = b.geometry.copy();g[:8]=(g[:8].reshape(4,2)+[200,-300]).ravel()
        moved = replace(b,states=moved_states,geometry=g)
        scaled = replace(b,states=b.states*2,geometry=np.r_[b.geometry[:8]*2,1.])
        refs = []
        for block in (b,moved,scaled):
            norm = normalize_blocks([block])[0]
            refs.append(make_samples([norm]).x)
            np.testing.assert_allclose(norm.states*norm.length_scale_px,block.states)
        np.testing.assert_allclose(refs[0],refs[1],atol=1e-12)
        np.testing.assert_allclose(refs[0],refs[2],atol=1e-12)
        np.testing.assert_array_equal(b.states,original)
        self.assertEqual(b.representation,LEGACY)

    def test_numpy_and_torch_rollout_features_are_identical(self):
        b = normalize_blocks([example()])[0]
        seq = make_rollout_sequences([b],history=5,horizon=5)
        tensors = [torch.tensor(x) for x in (seq.states[:,:5],seq.actions[:,:5],
            seq.prev_dt[:,:5],seq.vel_age[:,:5],seq.next_dt[:,:1],seq.geometry)]
        tensor_x = torch_features(*tensors,REPRESENTATION).numpy()
        for i in range(len(tensor_x)):
            expected = features(seq.states[i,:5],seq.actions[i,:5],seq.prev_dt[i,:5],
                seq.vel_age[i,:5],seq.next_dt[i,0],seq.geometry[i],REPRESENTATION)
            np.testing.assert_allclose(tensor_x[i],expected,atol=1e-7)
        self.assertEqual(tensor_x.shape[1],75)
        self.assertEqual(len(feature_names(5,REPRESENTATION)),75)

    def test_metrics_and_plot_trajectories_are_restored_to_pixels(self):
        b = normalize_blocks([example()])[0]
        class Stationary:
            def predict_next(self,x,state,dt):return state.copy()
        samples = make_samples([b])
        metric = evaluate_one_step(Stationary(),samples)
        expected = np.sqrt(((30*.05)**2+(10*.05)**2)/2)
        self.assertAlmostEqual(metric['pos_rmse_px'],expected)
        metrics,trajectories = evaluate_rollout(Stationary(),samples,horizon=5,history=5)
        self.assertAlmostEqual(metrics['final_pos_rmse_px'],expected*5)
        np.testing.assert_allclose(trajectories[0][0][0],example().states[4])

    def test_small_pivot_measurement_change_stays_small(self):
        b = example();g=b.geometry.copy();g[0]+=3.2
        a,c=normalize_blocks([b,replace(b,geometry=g)])
        x=make_samples([a]).x;y=make_samples([c]).x
        self.assertLess(np.max(np.abs(x-y)),.01)

    def test_missing_geometry_fails_instead_of_fabricating_pivots(self):
        with self.assertRaises(ValueError):normalize_blocks([replace(example(),geometry=np.zeros(9))])
        with self.assertRaises(ValueError):normalize_blocks(normalize_blocks([example()]))

    def test_rollout_loss_backpropagates_with_relative_features(self):
        b = normalize_blocks([example()])[0]
        seq=make_rollout_sequences([b],history=5,horizon=5)
        args=[torch.tensor(x[:2]) for x in (seq.states,seq.actions,seq.prev_dt,seq.vel_age,seq.next_dt,seq.geometry)]
        model=ResidualMLP(75,hidden_dim=8,depth=1,dropout=0)
        loss,rmse=rollout_batch_loss(model,*args,torch.zeros(75),torch.ones(75),
            torch.ones(4),history=5,horizon=5,loss_fn=torch.nn.SmoothL1Loss(),
            representation=REPRESENTATION,pixel_scales=torch.full((2,),b.length_scale_px))
        loss.backward()
        self.assertTrue(np.isfinite(rmse))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_batched_validation_uses_same_pixel_error_as_evaluation(self):
        b=normalize_blocks([example()])[0]
        seq=make_rollout_sequences([b],history=5,horizon=5)
        model=ResidualMLP(75,hidden_dim=8,depth=1,dropout=0)
        for p in model.parameters():
            with torch.no_grad():p.zero_()
        args=[torch.tensor(x) for x in (seq.states,seq.actions,seq.prev_dt,seq.vel_age,seq.next_dt,seq.geometry)]
        _,rmse=rollout_batch_loss(model,*args,torch.zeros(75),torch.ones(75),torch.ones(4),
            history=5,horizon=5,loss_fn=torch.nn.SmoothL1Loss(),representation=REPRESENTATION,
            pixel_scales=torch.full((len(seq.states),),b.length_scale_px))
        expected=5*np.sqrt(((30*.05)**2+(10*.05)**2)/2)
        self.assertAlmostEqual(rmse,expected,places=4)

    def test_legacy_feature_layout_remains_unchanged(self):
        b=example();states=b.states[:5];a=b.actions[:5]
        previous=np.array([0,.05,.05,.05,.05]);age=b.velocity_age[:5]
        expected=np.r_[np.column_stack((states,a,previous,age)).ravel(),.05,b.geometry]
        np.testing.assert_allclose(features(states,a,previous,age,.05,b.geometry),expected)
        self.assertEqual(len(expected),45)


if __name__ == '__main__':
    unittest.main()
