"""2D projectile physics for the virtual ball, in screen pixels (y grows downward)."""
import math
from dataclasses import dataclass, field

import numpy as np

RIM_RADIUS = 4.0
RIM_RESTITUTION = 0.55
BOARD_RESTITUTION = 0.80
MAX_SUBSTEP = 1.0 / 240.0


@dataclass
class Hoop:
    x: float
    y: float
    half_width: float
    direction: int          # +1: ball travels toward +x, so the backboard is on the right
    board_height: float

    @property
    def front_rim(self):
        return np.array([self.x - self.direction * self.half_width, self.y])

    @property
    def back_rim(self):
        return np.array([self.x + self.direction * self.half_width, self.y])

    @property
    def board_x(self):
        return self.x + self.direction * (self.half_width + 6.0)


@dataclass
class Ball:
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    age: float = 0.0
    result: str = None       # None while undecided, then "make" or "miss"
    rim_touches: int = 0
    board_touch: bool = False
    alive: bool = True
    trail: list = field(default_factory=list)

    @property
    def swish(self):
        return self.result == "make" and self.rim_touches == 0 and not self.board_touch


def launch_velocity(start, target, angle_deg, gravity):
    """Velocity that carries a projectile from start to target at the given launch angle.

    With horizontal distance d, height gain h (screen-up positive) and angle theta:
        v^2 = g d^2 / (2 cos^2(theta) (d tan(theta) - h))
    Returns None when the angle is too flat to reach the target.
    """
    dx = target[0] - start[0]
    d = abs(dx)
    h = start[1] - target[1]
    theta = math.radians(angle_deg)
    denom = 2.0 * math.cos(theta) ** 2 * (d * math.tan(theta) - h)
    if d < 1e-6 or denom <= 0:
        return None
    v = math.sqrt(gravity * d * d / denom)
    return np.array([math.copysign(v * math.cos(theta), dx), -v * math.sin(theta)])


def min_feasible_angle(start, target, margin_deg=8.0):
    d = abs(target[0] - start[0])
    h = start[1] - target[1]
    return math.degrees(math.atan2(h, max(d, 1e-6))) + margin_deg


def _collide_point(ball, point, restitution):
    delta = ball.pos - point
    dist = np.linalg.norm(delta)
    min_dist = ball.radius + RIM_RADIUS
    if dist >= min_dist or dist < 1e-9:
        return False
    n = delta / dist
    ball.pos = point + n * min_dist
    vn = float(np.dot(ball.vel, n))
    if vn < 0:
        ball.vel = ball.vel - (1.0 + restitution) * vn * n
        ball.vel *= 0.92
    return True


def step(ball, hoop, dt, gravity, bounds, max_age=5.0):
    """Advance the ball, resolving rim/backboard contacts and make/miss."""
    if not ball.alive:
        return
    n_sub = max(1, int(math.ceil(dt / MAX_SUBSTEP)))
    h = dt / n_sub
    for _ in range(n_sub):
        prev = ball.pos.copy()
        ball.vel[1] += gravity * h
        ball.pos = ball.pos + ball.vel * h
        ball.age += h

        for rim in (hoop.front_rim, hoop.back_rim):
            if _collide_point(ball, rim, RIM_RESTITUTION):
                ball.rim_touches += 1

        board_top = hoop.y - hoop.board_height
        board_bottom = hoop.y + 15.0
        prev_lead = prev[0] + hoop.direction * ball.radius
        lead = ball.pos[0] + hoop.direction * ball.radius
        crossed = ((prev_lead - hoop.board_x) * hoop.direction < 0
                   <= (lead - hoop.board_x) * hoop.direction)
        if crossed and board_top <= ball.pos[1] <= board_bottom and ball.vel[0] * hoop.direction > 0:
            ball.pos[0] = hoop.board_x - hoop.direction * ball.radius
            ball.vel[0] = -ball.vel[0] * BOARD_RESTITUTION
            ball.board_touch = True

        if ball.result is None:
            lo = min(hoop.front_rim[0], hoop.back_rim[0]) + 0.3 * ball.radius
            hi = max(hoop.front_rim[0], hoop.back_rim[0]) - 0.3 * ball.radius
            if prev[1] < hoop.y <= ball.pos[1] and ball.vel[1] > 0 and lo < ball.pos[0] < hi:
                ball.result = "make"
            elif ball.vel[1] > 0 and ball.pos[1] > hoop.y + 3 * ball.radius:
                ball.result = "miss"

    ball.trail.append(ball.pos.copy())
    del ball.trail[:-12]

    width, height = bounds
    off = (ball.pos[1] > height + ball.radius * 2 or ball.pos[0] < -ball.radius * 4
           or ball.pos[0] > width + ball.radius * 4)
    if off or ball.age > max_age:
        if ball.result is None:
            ball.result = "miss"
        ball.alive = False
