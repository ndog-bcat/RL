"""Pure controller and fake-transport tests; never contact physical hardware."""
import unittest

from .actions import action_to_pwm, validate_action
from .motor_controller import MotorCommand, MotorConfig, MotorController, MotorState
from .esp32_adapter import ESP32Adapter
from .sim_adapter import SimulationAdapter


class SignedPWMControlTests(unittest.TestCase):
    def controller(self):
        return MotorController(MotorConfig())

    def test_mapping_stop_endpoints_magnitude_and_model_label(self):
        for action,expected in [(0,(0,0)),(255,(255,1)),(-255,(255,-1)),
                                (210,(210,1)),(-210,(210,-1)),(180,(180,1))]:
            self.assertEqual(action_to_pwm(action),expected)
        self.assertAlmostEqual(MotorCommand(218,-1).model_action,-218/255)
        self.assertEqual(MotorCommand(0,0).model_action,0.)

    def test_invalid_actions_rejected_without_silent_clipping(self):
        for action in (True,None,'0.5',[],float('nan'),float('inf'),1,-1,179,-179,256,-256,210.5,-210.5):
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate_action(action)

    def test_every_integer_pwm_is_reachable_and_mapping_is_monotone(self):
        previous=180
        for pwm in range(180,256):
            magnitude=pwm
            self.assertEqual(action_to_pwm(magnitude),(pwm,1))
            self.assertEqual(action_to_pwm(-magnitude),(pwm,-1))
            self.assertGreaterEqual(pwm,previous)
            previous=pwm

    def test_same_direction_magnitude_change_has_no_coast_or_boost(self):
        c=self.controller();c.set_action(188)
        self.assertEqual(c.update(0),MotorCommand(188,1))
        c.set_action(240)
        self.assertEqual(c.update(.1),MotorCommand(240,1))

    def test_reverse_waits_200ms_and_applies_latest_magnitude(self):
        c=self.controller();c.set_action(255);c.update(0)
        c.set_action(-218)
        self.assertEqual(c.update(.1),MotorCommand(0,0))
        c.set_action(-240)
        self.assertEqual(c.update(.299),MotorCommand(0,0))
        self.assertEqual(c.update(.3),MotorCommand(240,-1))

    def test_stop_cancels_reverse_and_short_stop_does_not_bypass_coast(self):
        c=self.controller();c.set_action(255);c.update(0)
        c.set_action(0);self.assertEqual(c.update(.1),MotorCommand(0,0))
        c.set_action(-255);self.assertEqual(c.update(.2),MotorCommand(0,0))
        c.set_action(0);self.assertEqual(c.update(.25),MotorCommand(0,0))
        self.assertEqual(c.update(1),MotorCommand(0,0))
        c.set_action(-255);self.assertEqual(c.update(1.1),MotorCommand(255,-1))

    def test_old_config_cannot_disable_minimum_reverse_delay(self):
        c=MotorController(MotorConfig(reverse_delay=0))
        self.assertEqual(c.reverse_delay,.2)

    def test_hardware_delay_is_anchored_to_stop_ack(self):
        class Clock:
            t=0.
            def __call__(self):return self.t
        clock=Clock()
        class Client:
            def set_motor(self,pwm,direction):clock.t+=.03
            def stop(self):clock.t+=.04
        c=self.controller();adapter=ESP32Adapter(c,Client(),clock)
        c.set_action(218);self.assertEqual(adapter.update().pwm,218)
        clock.t=.1;c.set_action(-218)
        self.assertEqual(adapter.update().pwm,0)
        ack=clock.t
        clock.t=ack+.199;self.assertEqual(adapter.update().pwm,0)
        clock.t=ack+.2;self.assertEqual(adapter.update(),MotorCommand(218,-1))

    def test_simulation_splits_long_step_at_reversal_boundary(self):
        sim=SimulationAdapter(self.controller())
        self.assertEqual(sim.advance(218,.1)[0].command,MotorCommand(218,1))
        segments=sim.advance(-218,.5)
        self.assertEqual([s.command for s in segments],[MotorCommand(0,0),MotorCommand(218,-1)])
        self.assertAlmostEqual(segments[0].duration_s,.2)
        self.assertAlmostEqual(segments[1].duration_s,.3)
        self.assertAlmostEqual(sim.time,.6)

    def test_simulation_preserves_pending_coast_across_steps(self):
        sim=SimulationAdapter(self.controller());sim.advance(255,.1)
        self.assertEqual(sim.advance(-255,.1)[0].command.pwm,0)
        segments=sim.advance(-218,.15)
        self.assertAlmostEqual(segments[0].duration_s,.1)
        self.assertEqual(segments[0].command.pwm,0)
        self.assertEqual(segments[1].command,MotorCommand(218,-1))
        self.assertAlmostEqual(segments[1].duration_s,.05)

    def test_fault_stays_stopped_until_explicit_recovery(self):
        c=self.controller();c.set_action(255);c.update(0);c.set_error()
        c.set_action(-255)
        self.assertEqual(c.update(.1),MotorCommand(0,0))
        self.assertEqual(c.state,MotorState.ERROR)

    def test_ui_steps_skip_invalid_pwm_and_saturate(self):
        from dynamics.config import step_pwm_action
        for action,delta,expected in [(0,1,180),(0,-1,-180),(180,-1,0),
                                      (-180,1,0),(210,1,211),(-210,-1,-211),
                                      (255,1,255),(-255,-1,-255)]:
            self.assertEqual(step_pwm_action(action,delta),expected)

    def test_configured_limits_reject_without_changing_previous_target(self):
        c=MotorController(MotorConfig(max_pwm=240))
        c.set_action(210)
        self.assertEqual(c.update(0),MotorCommand(210,1))
        with self.assertRaises(ValueError):c.set_action(255)
        self.assertEqual(c.update(.1),MotorCommand(210,1))


if __name__=='__main__':unittest.main()
