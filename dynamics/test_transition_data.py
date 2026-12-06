"""Safe transition history, target masks, and feature/loss parity."""
import json
import unittest
import numpy as np
import torch

from . import test_action_alignment as helpers
from .transition_data import CommandTimeline,load_transition_session
from .relative_coordinates import normalize_blocks,TRANSITION_REPRESENTATION,torch_features
from .dataset import features,feature_names,make_samples,make_rollout_sequences,rollout_refs
from .models import ResidualMLP
from .train_dynamics import rollout_batch_loss
from dataclasses import replace


class TransitionDataTests(unittest.TestCase):
    def setUp(self):
        self.fixture=helpers.ActionAlignmentTests();self.fixture.setUp()
        for r in self.fixture.rows:r['toy_detected']='True'
        self.fixture.write_rows()
        self.fixture.events[1]['t_send']=.8
        self.fixture.events.extend([dict(event='action_request',t_request=0.,action=180),
                                   dict(event='action_request',t_request=.79,action=-180)])
        self.fixture.write_events()

    def tearDown(self):self.fixture.tearDown()

    def blocks(self):
        blocks,_=load_transition_session(self.fixture.root)
        return [replace(b,representation=TRANSITION_REPRESENTATION) for b in normalize_blocks(blocks)]

    def test_known_application_interval_keeps_history_but_masks_targets(self):
        blocks=self.blocks();self.assertEqual(len(blocks),1)
        b=blocks[0];ix=np.flatnonzero((b.times>.8)&(b.times<=1.))
        self.assertGreater(len(ix),0);self.assertFalse(b.supervision_mask[ix].any())
        self.assertTrue(np.all(np.diff(b.frame_ids)==1))
        self.assertTrue(np.any((b.times[:-1]<1)&(b.times[1:]>=1)))

    def test_context_is_causal(self):
        timeline=CommandTimeline(self.fixture.events)
        before,ctx=timeline.at(.78)
        self.assertAlmostEqual(before,180/255);self.assertAlmostEqual(ctx[0],180/255)
        during,ctx=timeline.at(.9)
        self.assertAlmostEqual(during,180/255);self.assertAlmostEqual(ctx[0],-180/255);self.assertEqual(ctx[2],1)
        after,ctx=timeline.at(1.01)
        self.assertAlmostEqual(after,-180/255);self.assertEqual(ctx[2],0)

    def test_uncertain_or_discarded_attempt_breaks_history(self):
        self.fixture.events.extend([dict(event='communication_uncertain',t_start=1.05),
            dict(event='communication_recovered',t_start=1.05,t_end=1.2)])
        self.fixture.write_events()
        with (self.fixture.root/'schedule.jsonl').open('a') as f:
            f.write('\n'+json.dumps(dict(event='interval_interrupted',request_id=2,t_start=1.4,t=1.6)))
        blocks=self.blocks()
        for b in blocks:
            self.assertFalse(np.any((b.times>=1.05)&(b.times<1.2)))
            self.assertFalse(np.any((b.times>=1.4)&(b.times<=1.6)))
            self.assertFalse(b.times[0]<1.05 and b.times[-1]>1.2)

    def test_camera_exclusion_remains_a_gap(self):
        (self.fixture.root/'camera_exclusions.json').write_text(json.dumps(dict(frame_ids=[10,11,12])))
        for b in self.blocks():self.assertFalse(set(b.frame_ids)&{10,11,12})

    def test_numpy_torch_feature_parity_and_sequence_counts(self):
        blocks=self.blocks();seq=make_rollout_sequences(blocks);samples=make_samples(blocks)
        tensors=[torch.tensor(a) for a in (seq.states[:,:5],seq.actions[:,:5],seq.prev_dt[:,:5],seq.vel_age[:,:5],seq.next_dt[:,:1],seq.geometry)]
        actual=torch_features(*tensors,TRANSITION_REPRESENTATION,torch.tensor(seq.context[:,:5])).numpy()
        self.assertEqual(actual.shape[1],90);self.assertEqual(len(feature_names(5,TRANSITION_REPRESENTATION)),90)
        expected=features(seq.states[0,:5],seq.actions[0,:5],seq.prev_dt[0,:5],seq.vel_age[0,:5],seq.next_dt[0,0],seq.geometry[0],TRANSITION_REPRESENTATION,seq.context[0,:5])
        np.testing.assert_allclose(actual[0],expected,atol=1e-6)
        self.assertEqual(len(seq.states),len(rollout_refs(samples,5)))
        self.assertTrue(all(b.supervision_mask[i+1] for b,i in samples.refs))

    def test_masked_future_target_does_not_affect_loss_or_gradients(self):
        seq=make_rollout_sequences(self.blocks())
        tensors=[torch.tensor(a[:3]) for a in (seq.states,seq.actions,seq.prev_dt,seq.vel_age,seq.next_dt,seq.geometry)]
        context=torch.tensor(seq.context[:3]);mask=torch.ones_like(torch.tensor(seq.mask[:3]));mask[:,6]=0
        net=ResidualMLP(90,hidden_dim=8,depth=1,dropout=0)
        kwargs=dict(history=5,horizon=5,loss_fn=torch.nn.SmoothL1Loss(beta=.5),representation=TRANSITION_REPRESENTATION,context=context,supervision_mask=mask)
        loss,_=rollout_batch_loss(net,*tensors,torch.zeros(90),torch.ones(90),torch.ones(4),**kwargs)
        changed=[a.clone() for a in tensors];changed[0][:,6]+=1000
        second,_=rollout_batch_loss(net,*changed,torch.zeros(90),torch.ones(90),torch.ones(4),**kwargs)
        torch.testing.assert_close(loss,second)
        loss.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))


if __name__=='__main__':unittest.main()
