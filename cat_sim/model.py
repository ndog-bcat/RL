"""Random strategy selection, reactive execution; no fitted behavioral claims.

Coordinates, speed and acceleration must use one common floor-plane unit.
step() takes the toy observation at the START of dt and returns cat state at its
end. Call at 10 Hz or faster. Visibility is supplied by the caller; body direction
alone is deliberately not treated as a measurement of a cat's visual field.
"""
from collections import deque
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin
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
    lunge_cooldown: float = .70
    lunge_lead_s: float = .10
    lunge_aim_tolerance: float = .25
    lunge_velocity_tolerance: float = .40
    lunge_duration_min: float = .30
    lunge_duration_max: float = .50
    lunge_wait_probability: float = .50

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
        if not isfinite(self.lunge_cooldown) or self.lunge_cooldown < 0:
            raise ValueError('lunge_cooldown must be nonnegative')
        if not isfinite(self.lunge_lead_s) or self.lunge_lead_s < 0:
            raise ValueError('lunge_lead_s must be nonnegative')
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
        if self.strategy == 'WAIT':
            self.state,self.remaining = 'OBSERVE',self.rng.uniform(.8,2.)
        else:
            self.state,self.remaining = 'TARGET',self.rng.uniform(.15,.4)

    def _aim_point(self, toy):
        return (toy.x+self.config.lunge_lead_s*toy.vx,
                toy.y+self.config.lunge_lead_s*toy.vy)

    def _try_lunge(self, toy, visible):
        """Random intent is separate from physically aiming at the toy."""
        if toy is None or not visible or self.lunge_cd>0:
            return False
        distance = hypot(toy.x-self.x,toy.y-self.y)
        aim = self._aim_point(toy)
        angle = atan2(aim[1]-self.y,aim[0]-self.x)
        heading_error = abs(wrap(angle-self.heading))
        speed = hypot(self.vx,self.vy)
        velocity_error = abs(wrap(angle-atan2(self.vy,self.vx))) if speed>.15 else 0.
        if distance>self.config.lunge_range or heading_error>self.config.lunge_aim_tolerance or velocity_error>self.config.lunge_velocity_tolerance:
            return False
        self.state = 'LUNGE'
        self.remaining = self.rng.uniform(self.config.lunge_duration_min,self.config.lunge_duration_max)
        self.lunge_cd = self.config.lunge_cooldown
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
        perceived,visible = self._perceive(toy)
        self.remaining -= dt
        self.lunge_cd = max(0., self.lunge_cd - dt)
        if perceived:
            desired_look = atan2(perceived.y-self.y,perceived.x-self.x)
            self.look = wrap(self.look+limit(wrap(desired_look-self.look),-5*dt,5*dt))
        elif self.state == 'SEARCH':
            self.look = wrap(self.look+2*dt)

        if self.state == 'OBSERVE' and self.remaining<=0:
            self.choose_strategy()
        elif self.state == 'TARGET' and self.remaining <= 0:
            if perceived is None:
                self.state, self.remaining = 'SEARCH', .8
            elif self.strategy == 'LUNGE':
                self.lunge_mode = 'WAIT_NEAR' if self.rng.random()<self.config.lunge_wait_probability else 'RUN_IN'
                self.state = 'WAIT_NEAR' if self.lunge_mode=='WAIT_NEAR' else 'APPROACH'
                self.remaining = self.rng.uniform(3.,5.)
            else:
                self.state, self.remaining = 'TRACK', self.rng.uniform(2., 4.5)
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
                elif self._try_lunge(perceived,visible):
                    self.lunge_mode = 'FROM_TRACK'
        elif self.state == 'LUNGE' and self.remaining<=0:
            self._finish_pursuit()
        elif self.state == 'COAST' and hypot(self.vx,self.vy)<.04:
            self._after_stop()
        elif self.state == 'SEARCH':
            if visible:
                self.state,self.remaining = 'TRACK',self.rng.uniform(1.,3.)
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
            speed *= min(1.,.35+.65*ratio+.3*distance)
        elif self.state == 'LUNGE':
            target,speed = self.destination,self.config.lunge_speed
        elif self.state == 'APPROACH' and perceived:
            # Run toward a moving toy from afar; commit only after aiming.
            target = self._aim_point(perceived)
        elif self.state == 'RETURN':
            target,speed = self.destination,self.config.return_speed
        aim = self._aim_point(perceived) if perceived and self.state in ('TARGET','WAIT_NEAR','OBSERVE') else None
        self._move(target,speed,dt,lunge=self.state=='LUNGE',aim=aim)
        self.time += dt
        return dict(t=self.time,x=self.x,y=self.y,vx=self.vx,vy=self.vy,
                    heading=self.heading,look=self.look,state=self.state,
                    strategy=self.strategy,slip_proxy=self.slipping,
                    target_visible=visible,target_in_memory=perceived is not None,
                    destination=self.destination,event=self.event,
                    observation_spot=self.observation_spot,
                    lunge_mode=self.lunge_mode,
                    launch_info=self.launch_info if self.state=='LUNGE' else {},
                    **self.bbox())
