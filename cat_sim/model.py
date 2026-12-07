"""Random strategy selection, reactive execution; no fitted behavioral claims.

Coordinates, speed and acceleration must use one common floor-plane unit.
step() takes the toy observation at the START of dt and returns cat state at its
end. Call at 10 Hz or faster. Visibility is supplied by the caller; body direction
alone is deliberately not treated as a measurement of a cat's visual field.
"""
from collections import deque
from dataclasses import dataclass
from math import atan2, cos, exp, hypot, isfinite, pi, sin
import random


def wrap(angle):
    return (angle + pi) % (2*pi) - pi


def limit(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class ToyMotion:
    x: float
    y: float
    vx: float = 0.
    vy: float = 0.
    visible: bool = True

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.x, self.y, self.vx, self.vy)):
            raise ValueError('Toy coordinates and velocity must be finite')


@dataclass(frozen=True)
class CatConfig:
    # Arbitrary initial values, NOT measurements of reo or oz.
    pursuit_speed: float = 1.25
    follow_speed: float | None = None
    cut_speed: float | None = None
    lunge_speed: float = 2.5
    return_speed: float = .65
    acceleration: float = 3.
    braking: float = 2.2
    lateral_acceleration: float = 2.
    turn_rate: float = 3.
    lunge_turn_rate: float = .65
    reaction_delay: float = .18
    memory_s: float = .65
    arrive_radius: float = .12
    follow_distance: float = .14
    body_length: float = .50
    body_width: float = .20
    # FOLLOW, CUT, WAIT, LUNGE. Independent of toy speed/location.
    strategy_weights: tuple = (.38, .38, .14, .10)
    return_probability: float = .55
    observation_spots: tuple | None = None
    observation_weights: tuple | None = None
    observation_labels: tuple | None = None
    # Optional arena; outer walls only, NOT a model of furniture/pivots.
    bounds: tuple | None = (0., 0., 4., 3.)
    lunge_range: float = .80
    # Optional: per-lunge trigger distance drawn from [lunge_range_min, lunge_range].
    lunge_range_min: float | None = None
    lunge_cooldown: float = .70
    lunge_lead_s: float = .10
    lunge_aim_tolerance: float = .25
    lunge_velocity_tolerance: float = .40
    lunge_duration_min: float = .30
    lunge_duration_max: float = .50
    lunge_wait_probability: float = .50
    # Optional video-measured extensions (None/0 keeps prototype behaviour).
    # Per-lunge lead time drawn from [lunge_lead_s, lunge_lead_max]: cats aim
    # ahead of the toy's motion (oz 13/15 lunges). lunge_aim_noise: Gaussian SD (rad).
    lunge_lead_max: float | None = None
    lunge_aim_noise: float = 0.
    # With this probability the lead comes from [lunge_lead_max, lunge_lead_long_max]
    # (measured: ~1/4 of lunges aim about 1 s ahead).
    lunge_lead_long_probability: float = 0.
    lunge_lead_long_max: float | None = None
    # Optional push-off: gate on facing the TOY, then at launch the body/velocity
    # turns toward the lead aim by at most this angle (rad). Measured launch
    # direction differs from the toy direction by 31-47 deg median, p90 ~59 deg.
    lunge_push_off_max: float | None = None
    # Optional vision (None = caller-supplied visibility only, prototype behaviour).
    # fov_half_angle: toy is seen only within this angle (rad) of the head
    # direction `look`. occluders: ((x,y,r),...) discs that hide a toy inside
    # them (pivot housings). Head-turn limit look_turn_rate (rad/s).
    fov_half_angle: float | None = None
    occluders: tuple | None = None
    look_turn_rate: float = 5.
    # Pursuit length timer (s) after TARGET; random strategy keeps it.
    track_duration_min: float = 2.
    track_duration_max: float = 4.5
    # Optional: while TRACKing, a geometrically possible lunge fires at this
    # rate per second instead of immediately (measured ~0.35/s close+facing).
    track_lunge_rate: float | None = None
    # REST (RL): a resting cat stays put for a long time (set by rest()); it only turns toward a
    # toy that comes within alert range, and ambushes at this rate per second while a lunge is
    # geometrically possible. Videos: ~1/3 of lunges start from standstill, mostly when the toy
    # came close. The rate itself is NOT measured (randomised per episode in the RL env).
    rest_ambush_rate: float = 1.
    rest_alert_margin: float = .3
    # Interest (RL variant K, an ASSUMPTION): a cat only starts a pursuit (FOLLOW / CUT / LUNGE, or
    # re-acquiring after SEARCH) if it SAW the toy move within the last `interest_s` seconds; otherwise
    # it keeps observing (WAIT). None = the original rule (strategy drawn regardless of the toy).
    # Videos (23 lunges): none followed a toy that stood still for the whole preceding 2 s, but the toy
    # stood still only 22% of the time there, so this is weak support, not a measurement.
    interest_s: float | None = None
    interest_speed: float = .2  # plane units/s of the perceived toy that count as "moving"
    # Pursuit speed = per-pursuit effort (lognormal: median, sigma) scaled by
    # 1+pursuit_toy_gain*(toy_speed-pursuit_toy_ref); capped by follow/cut speed.
    # Measured: pursuit speed barely depends on distance to the toy.
    pursuit_effort_median: float | None = None
    pursuit_effort_sigma: float = .5
    pursuit_toy_gain: float = .1
    pursuit_toy_ref: float = 1.3

    def __post_init__(self):
        positive = (self.pursuit_speed, self.lunge_speed, self.return_speed,
                    self.acceleration, self.braking, self.lateral_acceleration,
                    self.turn_rate, self.lunge_turn_rate, self.memory_s,
                    self.arrive_radius, self.body_length, self.body_width,
                    self.lunge_range, self.lunge_aim_tolerance,
                    self.lunge_velocity_tolerance, self.lunge_duration_min,
                    self.lunge_duration_max)
        if any(not isfinite(v) or v <= 0 for v in positive):
            raise ValueError('Movement limits must be finite and positive')
        if any(v is not None and (not isfinite(v) or v<=0) for v in (self.follow_speed,self.cut_speed)):
            raise ValueError('Optional pursuit speeds must be finite and positive')
        if self.lunge_range_min is not None and (not isfinite(self.lunge_range_min) or not 0 < self.lunge_range_min <= self.lunge_range):
            raise ValueError('lunge_range_min must be in (0, lunge_range]')
        if not isfinite(self.lunge_cooldown) or self.lunge_cooldown < 0:
            raise ValueError('lunge_cooldown must be nonnegative')
        if not isfinite(self.lunge_lead_s) or self.lunge_lead_s < 0:
            raise ValueError('lunge_lead_s must be nonnegative')
        if self.lunge_lead_max is not None and (not isfinite(self.lunge_lead_max) or self.lunge_lead_max < self.lunge_lead_s):
            raise ValueError('lunge_lead_max must be >= lunge_lead_s')
        if not 0 <= self.lunge_lead_long_probability <= 1 or (self.lunge_lead_long_max is not None and (self.lunge_lead_max is None or not self.lunge_lead_long_max >= self.lunge_lead_max)):
            raise ValueError('Invalid long-lead setting')
        if self.lunge_push_off_max is not None and (not isfinite(self.lunge_push_off_max) or self.lunge_push_off_max <= 0):
            raise ValueError('lunge_push_off_max must be positive')
        if self.fov_half_angle is not None and (not isfinite(self.fov_half_angle) or not 0 < self.fov_half_angle <= pi):
            raise ValueError('fov_half_angle must be in (0, pi]')
        if self.occluders is not None and any(len(o)!=3 or not all(isfinite(v) for v in o) or o[2]<=0 for o in self.occluders):
            raise ValueError('occluders must be (x, y, radius>0) triples')
        if not (isfinite(self.track_duration_min) and isfinite(self.track_duration_max) and 0 < self.track_duration_min <= self.track_duration_max):
            raise ValueError('Invalid track duration interval')
        if self.track_lunge_rate is not None and (not isfinite(self.track_lunge_rate) or self.track_lunge_rate < 0):
            raise ValueError('track_lunge_rate must be nonnegative')
        if not isfinite(self.look_turn_rate) or self.look_turn_rate <= 0:
            raise ValueError('look_turn_rate must be positive')
        if not isfinite(self.lunge_aim_noise) or self.lunge_aim_noise < 0:
            raise ValueError('lunge_aim_noise must be nonnegative')
        if self.pursuit_effort_median is not None and (not isfinite(self.pursuit_effort_median) or self.pursuit_effort_median <= 0
                                                       or not isfinite(self.pursuit_effort_sigma) or self.pursuit_effort_sigma < 0):
            raise ValueError('Invalid pursuit effort distribution')
        if self.lunge_duration_min > self.lunge_duration_max:
            raise ValueError('Invalid lunge duration interval')
        if not isfinite(self.lunge_wait_probability) or not 0<=self.lunge_wait_probability<=1:
            raise ValueError('lunge_wait_probability must be in [0,1]')
        if not isfinite(self.reaction_delay) or self.reaction_delay < 0:
            raise ValueError('reaction_delay must be nonnegative')
        if not isfinite(self.follow_distance) or self.follow_distance < 0:
            raise ValueError('follow_distance must be nonnegative')
        if not isfinite(self.return_probability) or not 0 <= self.return_probability <= 1:
            raise ValueError('return_probability must be in [0,1]')
        if len(self.strategy_weights) != 4 or any(not isfinite(w) or w < 0 for w in self.strategy_weights) or sum(self.strategy_weights) <= 0:
            raise ValueError('Expected four nonnegative strategy weights')
        if self.bounds is not None:
            x0,y0,x1,y1 = self.bounds
            if not all(isfinite(v) for v in self.bounds) or x0 >= x1 or y0 >= y1:
                raise ValueError('Expected bounds (left,top,right,bottom)')


class CatSimulator:
    STRATEGIES = ('FOLLOW', 'CUT', 'WAIT', 'LUNGE')

    def __init__(self, config=None, *, seed=0, position=(3.2,2.5),
                 observation_spots=None, observation_weights=None):
        self.config = config or CatConfig()
        self.rng = random.Random(seed)
        configured = observation_spots is None and self.config.observation_spots is not None
        selected_spots = self.config.observation_spots if configured else observation_spots
        self.spots = tuple(tuple(p) for p in (selected_spots if selected_spots is not None else ((3.2,2.5),(.6,2.6),(3.3,.4))))
        if not self.spots or any(len(p)!=2 or not all(isfinite(v) for v in p) for p in self.spots):
            raise ValueError('Provide finite observation spots')
        selected_weights = observation_weights if observation_weights is not None else (self.config.observation_weights if configured else None)
        self.spot_weights = tuple(selected_weights) if selected_weights is not None else (1.,)*len(self.spots)
        if len(self.spot_weights)!=len(self.spots) or any(not isfinite(w) or w<0 for w in self.spot_weights) or sum(self.spot_weights)<=0:
            raise ValueError('Observation weights must match spots and have positive total')
        self.spot_labels = tuple(self.config.observation_labels) if configured and self.config.observation_labels is not None else tuple(f'spot_{i}' for i in range(len(self.spots)))
        if len(self.spot_labels)!=len(self.spots):
            raise ValueError('Observation labels must match spots')
        self.observation_spot = None
        if len(position)!=2 or not all(isfinite(v) for v in position):
            raise ValueError('Provide finite starting position')
        if self.config.bounds:
            a,b,c,d = self.config.bounds
            if any(not (a<=x<=c and b<=y<=d) for x,y in (tuple(position), *self.spots)):
                raise ValueError('Starting position and observation spots must be inside bounds')
        self.x,self.y = position
        self.vx = self.vy = self.heading = self.look = self.time = 0.
        self.lunge_cd = 0.
        self.toy_in_fov,self.toy_occluded = True,False
        self.lunge_trigger = self._draw_lunge_trigger()
        self.lunge_lead = self._draw_lunge_lead()
        self.t_toy_moved = -1e9  # last time the cat saw the toy moving (interest rule)
        self.track_effort = None
        self.state = 'OBSERVE'
        self.strategy = 'WAIT'
        self.remaining = .6
        self.history = deque()
        self.last_seen = None
        self.destination = None
        self.event = ''
        self.slipping = False
        self.lunge_mode = None
        self.launch_heading = None
        self.launch_info = {}

    def choose_strategy(self):
        """Called at decision boundaries, never randomly every frame."""
        self.strategy = self.rng.choices(self.STRATEGIES, self.config.strategy_weights)[0]
        self.event = 'strategy_selected:' + self.strategy
        self.destination = None
        self.lunge_mode = None
        self.observation_spot = None
        if self.strategy != 'WAIT' and not self.interested():
            self.strategy, self.event = 'WAIT', 'strategy_selected:WAIT(toy_still)'
        if self.strategy == 'WAIT':
            self.state,self.remaining = 'OBSERVE',self.rng.uniform(.8,2.)
        else:
            self.state,self.remaining = 'TARGET',self.rng.uniform(.15,.4)

    def interested(self):
        """Interest rule (CatConfig.interest_s): saw the toy move recently. Always True when off."""
        c = self.config
        return c.interest_s is None or self.time - self.t_toy_moved <= c.interest_s

    def rest(self, duration):
        """Rest in place for `duration` s, then continue with the normal strategy choice."""
        self.state, self.remaining = 'REST', float(duration)
        self.strategy, self.lunge_mode, self.destination = 'WAIT', None, None
        self.vx = self.vy = 0.
        self.event = 'rest_started'

    def _rest_alerted(self, perceived):
        return perceived is not None and hypot(perceived.x-self.x, perceived.y-self.y) <=             self.lunge_trigger + self.config.rest_alert_margin

    def start_engaged(self, position, heading, speed, toy):
        """Start mid-play (RL chase episodes): placed near the toy, already aware of it.

        The strategy is still drawn from strategy_weights exactly as in choose_strategy:
        WAIT -> observing in place, FOLLOW/CUT -> TRACK, LUNGE -> WAIT_NEAR/APPROACH.
        The toy sample is pre-loaded as already perceived (older than reaction_delay).
        """
        self.x,self.y = position
        self.heading = self.look = heading
        self.t_toy_moved = self.time  # already engaged: it has just seen the toy move
        self.choose_strategy()
        if self.strategy == 'WAIT':
            speed = 0.
        elif self.strategy == 'LUNGE':
            self.lunge_mode = 'WAIT_NEAR' if self.rng.random()<self.config.lunge_wait_probability else 'RUN_IN'
            self.state = 'WAIT_NEAR' if self.lunge_mode=='WAIT_NEAR' else 'APPROACH'
            self.remaining = self.rng.uniform(3.,5.)
            if self.state == 'WAIT_NEAR':
                speed = 0.
        else:
            self._start_track(self.rng.uniform(self.config.track_duration_min,self.config.track_duration_max))
        self.vx,self.vy = speed*cos(heading),speed*sin(heading)
        self.lunge_cd = 0.
        stamp = self.time-self.config.reaction_delay
        self.history = deque([(stamp,toy)])
        self.last_seen = (stamp,toy)
        self.event = 'engaged_start'

    def _draw_lunge_trigger(self):
        c = self.config
        return c.lunge_range if c.lunge_range_min is None else self.rng.uniform(c.lunge_range_min, c.lunge_range)

    def _draw_lunge_lead(self):
        c = self.config
        if c.lunge_lead_max is None:
            return c.lunge_lead_s
        if c.lunge_lead_long_max is not None and self.rng.random() < c.lunge_lead_long_probability:
            return self.rng.uniform(c.lunge_lead_max, c.lunge_lead_long_max)
        return self.rng.uniform(c.lunge_lead_s, c.lunge_lead_max)

    def _start_track(self, duration):
        c = self.config
        self.state, self.remaining = 'TRACK', duration
        self.track_effort = None if c.pursuit_effort_median is None else c.pursuit_effort_median*self.rng.lognormvariate(0., c.pursuit_effort_sigma)

    def _aim_point(self, toy):
        return (toy.x+self.lunge_lead*toy.vx,
                toy.y+self.lunge_lead*toy.vy)

    def _try_lunge(self, toy, visible, rate_dt=None):
        """Random intent is separate from physically aiming at the toy.

        rate_dt=(rate, dt): fire only with probability 1-exp(-rate*dt) once the
        geometry allows a lunge (pursuit rarely ends in a lunge in the videos).
        """
        if toy is None or not visible or self.lunge_cd>0:
            return False
        distance = hypot(toy.x-self.x,toy.y-self.y)
        aim = self._aim_point(toy)
        angle = atan2(aim[1]-self.y,aim[0]-self.x)
        push = self.config.lunge_push_off_max
        gate = atan2(toy.y-self.y,toy.x-self.x) if push is not None else angle
        heading_error = abs(wrap(gate-self.heading))
        speed = hypot(self.vx,self.vy)
        velocity_error = abs(wrap(gate-atan2(self.vy,self.vx))) if speed>.15 else 0.
        if distance>self.lunge_trigger or heading_error>self.config.lunge_aim_tolerance or velocity_error>self.config.lunge_velocity_tolerance:
            return False
        if rate_dt is not None and self.rng.random() >= 1-exp(-rate_dt[0]*rate_dt[1]):
            return False
        self.state = 'LUNGE'
        self.remaining = self.rng.uniform(self.config.lunge_duration_min,self.config.lunge_duration_max)
        self.lunge_cd = self.config.lunge_cooldown
        self.lunge_trigger = self._draw_lunge_trigger()
        self.lunge_lead = self._draw_lunge_lead()
        if self.config.lunge_aim_noise:
            # Committed direction scatters around the aim point (measured, reo ~19 deg).
            angle += self.rng.gauss(0., self.config.lunge_aim_noise)
            reach = max(hypot(aim[0]-self.x,aim[1]-self.y),.05)
            aim = (self.x+reach*cos(angle),self.y+reach*sin(angle))
        if push is not None:
            # Push-off: redirect body and momentum toward the aim, limited turn.
            turn = limit(wrap(angle-self.heading),-push,push)
            self.heading = wrap(self.heading+turn)
            angle = self.heading
            reach = max(hypot(aim[0]-self.x,aim[1]-self.y),.05)
            aim = (self.x+reach*cos(angle),self.y+reach*sin(angle))
            self.vx,self.vy = speed*cos(angle),speed*sin(angle)
        self.destination = aim
        self.launch_heading = angle
        self.launch_info = dict(distance=distance,heading_error=heading_error,
                                velocity_error=velocity_error,speed=speed)
        self.event = 'lunge_started'
        return True

    def bbox(self):
        """Body rectangle plus detector-style, axis-aligned XYXY in floor units.

        Heading comes from the simulator, not from detected ears/nose/paws.
        The enclosing AABB changes with orientation even with fixed body size.
        Boxes are not clipped to arena bounds (the body may cross an edge).
        """
        half_l,half_w = self.config.body_length/2,self.config.body_width/2
        c,s = cos(self.heading),sin(self.heading)
        corners = tuple((self.x+a*c-b*s,self.y+a*s+b*c)
                        for a,b in ((half_l,half_w),(half_l,-half_w),
                                    (-half_l,-half_w),(-half_l,half_w)))
        xs,ys = zip(*corners)
        xyxy = (min(xs),min(ys),max(xs),max(ys))
        width,height = xyxy[2]-xyxy[0],xyxy[3]-xyxy[1]
        return dict(bbox_xyxy=xyxy,bbox_cxcywh=(self.x,self.y,width,height),
                    body_corners=corners)

    def _finish_pursuit(self):
        self.state = 'COAST'
        self.remaining = .25
        self.event = 'pursuit_finished'

    def _after_stop(self):
        if self.rng.random() < self.config.return_probability:
            index = self.rng.choices(range(len(self.spots)),weights=self.spot_weights)[0]
            self.destination = self.spots[index]
            self.observation_spot = self.spot_labels[index]
            self.state,self.remaining = 'RETURN',0.
            self.event = 'observation_spot_selected'
        else:
            self.observation_spot = None
            self.state,self.remaining = 'OBSERVE',self.rng.uniform(.7,1.5)
            self.event = 'observe_in_place'

    def _vision(self, toy):
        """Geometric visibility from the cat's own head direction and occluders."""
        c = self.config
        in_fov = c.fov_half_angle is None or abs(wrap(atan2(toy.y-self.y,toy.x-self.x)-self.look)) <= c.fov_half_angle
        occluded = any(hypot(toy.x-x,toy.y-y) < r for x,y,r in (c.occluders or ()))
        return in_fov,occluded

    def _perceive(self, toy):
        self.history.append((self.time,toy))
        cutoff = self.time-self.config.reaction_delay
        while len(self.history)>1 and self.history[1][0] <= cutoff:
            self.history.popleft()
        stamp,obs = self.history[0]
        visible = stamp <= cutoff and obs.visible
        if visible:
            self.last_seen = (stamp,obs)
        if self.last_seen is None:
            return None,False
        stamp,obs = self.last_seen
        age = self.time-stamp
        if age > self.config.reaction_delay+self.config.memory_s:
            return None,False
        # Bounded extrapolation of an OLD observation, never hidden live position.
        age = min(age,self.config.memory_s)
        return ToyMotion(obs.x+obs.vx*age,obs.y+obs.vy*age,obs.vx,obs.vy),visible

    def _move(self, target, max_speed, dt, *, lunge=False, aim=None):
        c = self.config
        speed = hypot(self.vx,self.vy)
        if target is None:
            # Targeting/waiting turns the body BEFORE the restricted lunge.
            if aim is not None:
                desired = atan2(aim[1]-self.y,aim[0]-self.x)
                self.heading = wrap(self.heading+limit(wrap(desired-self.heading),-c.turn_rate*dt,c.turn_rate*dt))
            # Momentum persists while braking; no snap to zero after a lunge.
            new_speed = max(0.,speed-c.braking*dt)
            scale = new_speed/speed if speed else 0.
            self.vx *= scale
            self.vy *= scale
            self.slipping = False
        else:
            dx,dy = target[0]-self.x,target[1]-self.y
            distance = hypot(dx,dy)
            desired = atan2(dy,dx) if distance>1e-9 else self.heading
            if lunge and dx*cos(self.launch_heading)+dy*sin(self.launch_heading)<=0:
                # Already passed the committed point: continue through it.
                desired = self.heading
            turn = wrap(desired-self.heading)
            rate = c.lunge_turn_rate if lunge else c.turn_rate
            self.heading = wrap(self.heading+limit(turn,-rate*dt,rate*dt))
            # Arrive smoothly except committed lunges, which may overshoot.
            goal_speed = max_speed if lunge else min(max_speed,(2*c.braking*max(0.,distance-c.arrive_radius))**.5)
            if not lunge:
                goal_speed *= max(.12,cos(min(abs(turn),pi/2)))
            goal_speed = limit(goal_speed,speed-c.braking*dt,speed+c.acceleration*dt)
            gx,gy = goal_speed*cos(self.heading),goal_speed*sin(self.heading)
            # Limit lateral impulse independently of forward acceleration.
            axis = atan2(self.vy,self.vx) if speed>.05 else self.heading
            fx,fy = cos(axis),sin(axis)
            ax,ay = gx-self.vx,gy-self.vy
            along = limit(ax*fx+ay*fy,-c.braking*dt,c.acceleration*dt)
            lateral_wanted = -ax*fy+ay*fx
            lateral = limit(lateral_wanted,-c.lateral_acceleration*dt,c.lateral_acceleration*dt)
            self.vx += along*fx-lateral*fy
            self.vy += along*fy+lateral*fx
            # Proxy only: demand exceeds available lateral traction at speed.
            self.slipping = speed > .7*c.pursuit_speed and abs(lateral_wanted)>c.lateral_acceleration*dt+1e-6
        self.x += self.vx*dt
        self.y += self.vy*dt
        if c.bounds:
            a,b,cx,d = c.bounds
            if not a<=self.x<=cx:
                self.x,self.vx = limit(self.x,a,cx),0.
            if not b<=self.y<=d:
                self.y,self.vy = limit(self.y,b,d),0.

    def step(self, toy, dt):
        if not isfinite(dt) or not 0 < dt <= .1:
            raise ValueError('dt must be in (0,0.1]; supply toy samples at 10Hz or faster')
        self.event = ''
        self.toy_in_fov,self.toy_occluded = self._vision(toy)
        if not (self.toy_in_fov and not self.toy_occluded) and toy.visible:
            toy = ToyMotion(toy.x,toy.y,toy.vx,toy.vy,False)
        perceived,visible = self._perceive(toy)
        if visible and hypot(perceived.vx, perceived.vy) >= self.config.interest_speed:
            self.t_toy_moved = self.time
        self.remaining -= dt
        self.lunge_cd = max(0., self.lunge_cd - dt)
        if perceived:
            desired_look = atan2(perceived.y-self.y,perceived.x-self.x)
            rate = self.config.look_turn_rate
            self.look = wrap(self.look+limit(wrap(desired_look-self.look),-rate*dt,rate*dt))
        elif self.state == 'SEARCH':
            self.look = wrap(self.look+2*dt)
        elif self.config.fov_half_angle is not None and self.state in ('OBSERVE','WAIT_NEAR','TARGET','REST'):
            # With a limited field of view an idle cat slowly scans; otherwise it
            # could never notice a toy behind it.
            self.look = wrap(self.look+dt)

        if self.state == 'REST':
            if self.remaining <= 0:
                self.choose_strategy()
            elif self._rest_alerted(perceived) and self._try_lunge(perceived, visible, (self.config.rest_ambush_rate, dt)):
                self.lunge_mode = 'AMBUSH'
        elif self.state == 'OBSERVE' and self.remaining<=0:
            self.choose_strategy()
        elif self.state == 'TARGET' and self.remaining <= 0:
            if perceived is None:
                self.state, self.remaining = 'SEARCH', .8
            elif self.strategy == 'LUNGE':
                self.lunge_mode = 'WAIT_NEAR' if self.rng.random()<self.config.lunge_wait_probability else 'RUN_IN'
                self.state = 'WAIT_NEAR' if self.lunge_mode=='WAIT_NEAR' else 'APPROACH'
                self.remaining = self.rng.uniform(3.,5.)
            else:
                self._start_track(self.rng.uniform(self.config.track_duration_min,self.config.track_duration_max))
        elif self.state in ('WAIT_NEAR','APPROACH'):
            if perceived is None:
                self.state,self.remaining = 'SEARCH',.9
                self.event = 'target_memory_expired'
            elif self.remaining<=0:
                self._finish_pursuit()
            else:
                self._try_lunge(perceived,visible)
        elif self.state == 'TRACK':
            if perceived is None:
                self.state, self.remaining = 'SEARCH', .9
                self.event = 'target_memory_expired'
            else:
                if self.remaining <= 0:
                    self._finish_pursuit()
                elif self._try_lunge(perceived,visible,None if self.config.track_lunge_rate is None else (self.config.track_lunge_rate,dt)):
                    self.lunge_mode = 'FROM_TRACK'
        elif self.state == 'LUNGE' and self.remaining<=0:
            self._finish_pursuit()
        elif self.state == 'COAST' and hypot(self.vx,self.vy)<.04:
            self._after_stop()
        elif self.state == 'SEARCH':
            if visible and self.interested():
                self._start_track(self.rng.uniform(1.,3.))
                if self.strategy not in ('FOLLOW','CUT'):
                    self.strategy = self.rng.choice(('FOLLOW','CUT'))
                self.event = 'target_reacquired'
            elif self.remaining<=0:
                self._after_stop()
        elif self.state == 'RETURN' and hypot(self.destination[0]-self.x,self.destination[1]-self.y)<=self.config.arrive_radius+.02 and hypot(self.vx,self.vy)<.12:
            self.state,self.remaining = 'OBSERVE',self.rng.uniform(1.,2.)
            self.event = 'observation_spot_reached'

        pursuit_limit = (self.config.cut_speed if self.strategy=='CUT' else self.config.follow_speed) or self.config.pursuit_speed
        target,speed = None,pursuit_limit
        if self.state == 'TRACK' and perceived:
            dx,dy = perceived.x-self.x,perceived.y-self.y
            distance = hypot(dx,dy)
            ratio = hypot(perceived.vx,perceived.vy)/pursuit_limit
            if self.strategy == 'CUT':
                horizon = min(.8,distance/pursuit_limit*.45)*(0.4+min(ratio,2.)*.5)
                target = (perceived.x+perceived.vx*horizon,perceived.y+perceived.vy*horizon)
            else:
                toy_speed = hypot(perceived.vx,perceived.vy)
                offset = self.config.follow_distance/max(toy_speed,1e-9)
                target = (perceived.x-perceived.vx*offset,perceived.y-perceived.vy*offset)
            # Relative toy speed changes movement within either strategy.
            if self.track_effort is None:
                speed *= min(1.,.35+.65*ratio+.3*distance)
            else:
                c = self.config
                toy_speed = hypot(perceived.vx,perceived.vy)
                speed = min(speed,self.track_effort*max(.3,1+c.pursuit_toy_gain*(toy_speed-c.pursuit_toy_ref)))
        elif self.state == 'LUNGE':
            target,speed = self.destination,self.config.lunge_speed
        elif self.state == 'APPROACH' and perceived:
            # Run toward a moving toy from afar; commit only after aiming.
            target = self._aim_point(perceived)
        elif self.state == 'RETURN':
            target,speed = self.destination,self.config.return_speed
        aim = self._aim_point(perceived) if perceived and (self.state in ('TARGET','WAIT_NEAR','OBSERVE')
                                                           or self.state == 'REST' and self._rest_alerted(perceived)) else None
        self._move(target,speed,dt,lunge=self.state=='LUNGE',aim=aim)
        self.time += dt
        return dict(t=self.time,x=self.x,y=self.y,vx=self.vx,vy=self.vy,
                    heading=self.heading,look=self.look,state=self.state,
                    strategy=self.strategy,slip_proxy=self.slipping,
                    target_visible=visible,target_in_memory=perceived is not None,
                    toy_in_fov=self.toy_in_fov,toy_occluded=self.toy_occluded,
                    destination=self.destination,event=self.event,
                    observation_spot=self.observation_spot,
                    lunge_mode=self.lunge_mode,
                    launch_info=self.launch_info if self.state=='LUNGE' else {},
                    **self.bbox())
