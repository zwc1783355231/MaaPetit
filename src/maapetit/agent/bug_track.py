"""Follow the two track borders at overhead pitch using edge geometry and colour cues."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from maapetit.agent.img_types import Frame


DEFAULT_STRAIGHT_SECONDS = 35


@dataclass(frozen=True)
class Rail:
    # Rectified lateral position x = slope*y + offset.
    slope: float
    offset: float
    support: int


@dataclass(frozen=True)
class TrackView:
    offset: float  # positive when the runner is left of the track centre
    yaw: float     # degrees to turn right
    width: float
    paired: bool = True


@dataclass(frozen=True)
class Motion:
    forward: bool = False
    yaw: float = 0.0
    turned: bool = False
    forced: bool = False
    failure: str = ""


def _edge_geometry(frame: Frame, *, vs: float, hs: float) -> tuple[list[Rail], float | None]:
    """Fit long boundaries from contrast, including low-saturation snow and shade."""
    # Keep all three channels: adjacent surfaces can have the same brightness.
    blurred = cv2.GaussianBlur(frame, (5, 5), 1.1)
    edges = cv2.Canny(blurred, 20, 48, L2gradient=True)
    edges[:86] = edges[680:] = 0
    edges[:, :150] = edges[:, 1130:] = 0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 64, minLineLength=160, maxLineGap=28)
    if lines is None:
        return [], None

    # Compare at the player's feet. A projected vertical wall fans out towards
    # the camera, so its slope in raw screen coordinates is not the walk heading.
    candidates: list[Rail] = []
    upper_lip = False
    wall_edges: list[float] = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4).tolist():
        # The transverse lip and face both continue towards the right exit.
        if x1 > 640 + 90 * hs and abs(y1 - y0) < (x1 - x0) * 0.12:
            row = 360 + (y0 - 360 + (640 - x0) * (y1 - y0) / (x1 - x0)) / vs
            if 135 < row < 188 and x0 < 640 + 310 * hs and x1 > 640 + 170 * hs:
                upper_lip = True
            if 228 < row < 272 and x0 < 640 + 50 * hs:
                wall_edges.append(row)
        span = abs(y1 - y0)
        if span < 160 * vs or max(y0, y1) < 315:
            continue
        a = (y0 - 360) / vs - 90
        b = (y1 - 360) / vs - 90
        dx = (x1 - x0) / (b - a) / hs
        offset = (x0 - 640) / hs - dx * a
        slope = dx - 0.00076 * offset
        if 40 < abs(offset) < 365 and abs(slope) < 0.85:
            candidates.append(Rail(slope, offset, round(span / (6 * vs))))

    # Multiple segments often describe the two edges of one raised strip.
    # Collapse them before pairing, so changing shadows cannot switch sides.
    result: list[Rail] = []
    candidates.sort(key=lambda rail: rail.support, reverse=True)
    while candidates:
        seed = candidates[0]
        group: list[Rail] = []
        rest: list[Rail] = []
        for r in candidates:
            if abs(r.offset - seed.offset) <= 46 and abs(r.slope - seed.slope) < 0.065:
                group.append(r)
            else:
                rest.append(r)
        candidates = rest
        weight = sum(r.support for r in group)
        result.append(Rail(
            sum(r.slope * r.support for r in group) / weight,
            sum(r.offset * r.support for r in group) / weight,
            min(100, weight),
        ))
    wall = min(wall_edges) if upper_lip and wall_edges else None
    return result, wall


def _colour_rails(mask: Frame, *, vs: float, hs: float) -> list[Rail]:
    # The stripe can be slim or double. Use run centres rather than either
    # edge of a stripe. Reject large solid patches, including wooden buildings.
    rows = mask[::6]
    edges = np.diff(np.pad(rows > 0, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    line, start = np.nonzero(edges == 1)
    _, end = np.nonzero(edges == -1)
    keep = (end - start >= 4) & (end - start <= 75)
    x = (start[keep] + end[keep] - 1) * 0.5
    y = line[keep] * 6
    # Perspective from the two rails: width grows by ~0.31 px per row at
    # 415 px foot-level width. Project to a plane before fitting parallel lines.
    y = (y - 360) / vs - 90
    scale = 1.0 + y * 0.00076
    x, y = (x - 640) / (hs * scale), y / scale

    # Vote for straight lines in slope/intercept space. Refit their inliers,
    # tolerating short gaps from the character, butterflies and cast shadows.
    slopes = np.arange(-0.90, 0.91, 0.03)
    result: list[Rail] = []
    for _ in range(5):
        if len(y) < 13:
            break
        bins = np.rint((x - slopes[:, None] * y) / 16).astype(np.int32)
        counts = np.bincount((bins + 256 + np.arange(len(slopes))[:, None] * 512).ravel(),
                             minlength=len(slopes) * 512)
        row, col = divmod(int(counts.argmax()), 512)
        slope, offset = float(slopes[row]), float(col - 256) * 16
        good = np.abs(x - slope * y - offset) < 13
        if int(good.sum()) < 13:
            break
        if float(np.ptp(y[good])) > 85:
            slope, offset = (float(v) for v in np.polyfit(y[good], x[good], 1))
            good = np.abs(x - slope * y - offset) < 11
            if int(good.sum()) >= 13:
                result.append(Rail(slope, offset, int(good.sum())))
        x, y = x[~good], y[~good]
    return result


def _corner_anchor(mask: Frame, rails: list[Rail], vs: float, hs: float) -> tuple[float, float] | None:
    """Locate the L-shaped wall and open right exit. The vegetation is irrelevant."""
    outer = next((r for r in rails if r.support >= 32 and -350 < r.offset < -85
                  and abs(r.slope) < 0.24), None)
    if outer is None:
        return None

    def wall_rows(x0: int, x1: int) -> Frame:
        strip = mask[:, 640 + round(x0 * hs):640 + round(x1 * hs)]
        return np.mean(strip > 0, axis=1)

    # The cliff crosses the lane and continues above the outgoing straight.
    # Follow its leading edge, not the swaying tree crowns or running animation.
    centre = wall_rows(-120, 120)
    exit_side = wall_rows(196, 334)
    if float(exit_side[round(360 + 54 * vs):round(360 + 136 * vs)].mean()) > 0.34:
        return None

    def leading_edge(coverage: Frame) -> float | None:
        edges = np.flatnonzero(np.diff(np.pad((coverage > 0.60).astype(np.int8), (1, 1))))
        for start, end in edges.reshape(-1, 2):
            height = 360 + (start - 360) / vs
            if 195 < height < 285 and end - start >= 23 * vs:
                return float(height)
        return None

    front, right = leading_edge(centre), leading_edge(exit_side)
    if front is None or right is None or abs(front - right) > 38:
        return None
    return outer.offset, (front + right) / 2


def _paired_lane(rails: list[Rail]) -> TrackView | None:
    # In the rectified view, both inner borders are about 420 px apart at
    # normal zoom. Reject the more distant curb, pavement seams and UI.
    best = None
    best_score = -math.inf
    for left in rails:
        if left.offset >= 0:
            continue
        for right in rails:
            if right.offset <= 0 or abs(left.slope - right.slope) > 0.075:
                continue
            slope = (left.slope + right.slope) / 2
            width = (right.offset - left.offset) / math.hypot(1, 0.78 * slope)
            if not 360 < width < 480 or max(left.support, right.support) < 46:
                continue
            score = min(left.support, right.support) - abs(width - 420) - 200 * abs(left.slope - right.slope)
            if score > best_score:
                best_score = score
                best = TrackView((left.offset + right.offset) / 2, -math.degrees(math.atan(0.78 * slope)), width)
    return best


def _single_rail(rails: list[Rail]) -> TrackView | None:
    # Entering the corner, the right rail ends before the left. Also allow
    # a partial view just after rotating, while the trees obscure one side.
    for rail in rails:
        if rail.support >= 32 and 65 < abs(rail.offset) < 355 and abs(rail.slope) < 0.45:
            return TrackView(0, -math.degrees(math.atan(0.78 * rail.slope)), 0, paired=False)
    return None


def track_mask(frame: Frame) -> Frame:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 78, 48], np.uint8), np.array([30, 255, 255], np.uint8))
    # Blue ambient light shifts the exposed soil across the red hue seam
    # and reduces saturation. Keep the red-green contrast to exclude snow.
    faded = cv2.inRange(hsv, np.array([0, 24, 48], np.uint8), np.array([30, 255, 255], np.uint8))
    red = cv2.inRange(hsv, np.array([165, 24, 48], np.uint8), np.array([179, 255, 255], np.uint8))
    contrast = cv2.subtract(frame[:, :, 2], frame[:, :, 1])
    mask = cv2.bitwise_or(mask, cv2.bitwise_or(faded, red, mask=(contrast >= 11).astype(np.uint8)))
    mask[:86] = mask[683:] = 0
    mask[:, :140] = mask[:, 1140:] = 0
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def observe_track(
    frame: Frame, vs: float, hs: float, *, armed: bool,
) -> tuple[TrackView | None, tuple[float, float] | None]:
    edges, wall = _edge_geometry(frame, vs=vs, hs=hs)
    lane = _paired_lane(edges)
    if lane is not None:
        return lane, None
    if armed and wall is not None:
        # Require the outer edge on the left and a clear exit on the right.
        outer = [r for r in edges if -350 < r.offset < -85 and r.support >= 32 and abs(r.slope) < 0.24]
        closed = any(70 < r.offset < 325 and abs(r.slope) < 0.24 and r.support >= 32 for r in edges)
        if outer and not closed:
            return None, (min(outer, key=lambda r: abs(r.offset + 210)).offset, wall)
    # At the bend the inner border ends. Use the cliff colour to check for
    # the horizontal wall and the open right exit, or recover a faint stripe.
    mask = track_mask(frame)
    coloured = _colour_rails(mask, vs=vs, hs=hs)
    if armed:
        anchor = _corner_anchor(mask, coloured + edges, vs, hs)
        if anchor is not None:
            return None, anchor
    return _paired_lane(coloured) or _single_rail(coloured), None


class TrackFollower:
    """Prefer visual corners, with a per-leg limit on actual forward movement."""

    def __init__(self, straight_seconds: int = DEFAULT_STRAIGHT_SECONDS) -> None:
        self.straight_seconds = straight_seconds
        self._walked = 0.0
        self._forward_since: float | None = None
        self.armed = True
        self.partial_since: float | None = None
        self.lost_since: float | None = None
        self.anchor: tuple[float, float] | None = None
        self.stable_since = 0.0
        self.samples = 0
        self.last_sample = float("-inf")
        self.next_trim = 0.0
        self.last_lane: TrackView | None = None

    def _reset_stall(self) -> None:
        # Eating, net swings and blocked HUDs invalidate any prior stall evidence.
        self.anchor = None
        self.samples = 0

    def _end_forward(self, now: float) -> None:
        if self._forward_since is not None:
            self._walked += max(0.0, now - self._forward_since)
            self._forward_since = None

    def pause(self, now: float | None = None) -> None:
        # Preserve the current leg through net swings, food and focus loss.
        if now is not None:
            self._end_forward(now)
        self._forward_since = None
        self._reset_stall()
        self.partial_since = self.lost_since = None
        self.last_lane = None

    def step(self, frame: Frame, now: float, vs: float = 1.0, hs: float = 1.0) -> Motion:
        self._end_forward(now)
        plan = self._follow(frame, now, vs, hs)
        if plan.turned or self._walked >= self.straight_seconds:
            # Both paths share the same turn, reset and re-arm policy. Give
            # a confirmed corner priority if it coincides with the deadline.
            self.pause()
            self.armed = False
            self._walked = 0.0
            self.next_trim = 0.0
            return Motion(yaw=90, turned=True, forced=not plan.turned)
        if plan.forward:
            self._forward_since = now
        return plan

    def _follow(self, frame: Frame, now: float, vs: float, hs: float) -> Motion:
        lane, anchor = observe_track(frame, vs, hs, armed=self.armed)
        if anchor is not None:
            self.lost_since = self.partial_since = None
            self.last_lane = None
            if self.anchor is None or now - self.last_sample > 0.35 or math.dist(anchor, self.anchor) > 5:
                self.anchor = anchor
                self.stable_since = now
                self.samples = 0
            self.samples += 1
            self.last_sample = now
            if self.samples >= 5 and now - self.stable_since >= 0.45:
                return Motion(yaw=90, turned=True)
            return Motion(forward=True)

        self._reset_stall()
        previous, self.last_lane = self.last_lane, lane
        if lane is None:
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since > 1.8:
                return Motion(failure="未找到跑道边线，请确认站位和视角。")
            # The view is briefly occluded immediately after leaving the trees.
            return Motion(forward=not self.armed and now - self.lost_since < 0.45)
        self.lost_since = None
        if not lane.paired:
            if self.partial_since is None:
                self.partial_since = now
            # An unrecognised corner often leaves just the outer border.
            # Let the leg timer cover it, but still check that a completed
            # turn led onto a new straight before arming another corner.
            if not self.armed and now - self.partial_since > 3:
                return Motion(failure="右转后未能确认下一段跑道，请检查站位和视角。")
            # Never steer towards an estimated centre from one border alone.
            if not self.armed and abs(lane.yaw) > 5 and now >= self.next_trim:
                self.next_trim = now + 0.25
                return Motion(yaw=0.45 * lane.yaw)
            return Motion(forward=True)
        self.partial_since = None
        self.armed = True
        # Keep W held. Full-strength A/D pulses outlast the frame that requested
        # them and used to carry us across the centre before the next observation.
        # Aim a little down the lane, blending the required angle back to zero
        # as we reach its centre. Require two consistent lateral observations.
        offset = 0.0
        if previous and previous.paired and previous.offset * lane.offset > 0:
            offset = (previous.offset + lane.offset) * 0.5
        deadband = max(14, lane.width * 0.04)
        miss = max(0.0, abs(offset) - deadband)
        aim = math.copysign(min(8.0, math.degrees(math.atan2(miss, 530))), offset)
        error = lane.yaw + aim
        yaw = 0.0
        if abs(error) > 1.1 and now >= self.next_trim:
            yaw = max(-10.0, min(10.0, error * 0.62))
            self.next_trim = now + 0.22
        return Motion(forward=abs(lane.yaw) < 12, yaw=yaw)
