"""Locate the same net silhouette in the dark radial menu and the white action HUD."""
from __future__ import annotations

import math

import cv2
import numpy as np

from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_vision import FishingVision, WHEEL_CENTER_XY
from maapetit.agent.game_view import hud_roi
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.controller import ForegroundInput, relative_camera


def _net_shape() -> Frame:
    # The slanted rim, small butterfly and diagonal handle distinguish this
    # glyph from the neighbouring axe. No background or player image is stored.
    shape = np.zeros((48, 48), np.uint8)
    outline = np.array([(7, 10), (12, 6), (20, 4), (28, 5), (31, 8), (30, 11),
                        (24, 16), (22, 24), (16, 23), (9, 17)], np.int32)
    cv2.fillPoly(shape, [outline], (255,))
    cv2.polylines(shape, [np.array([(9, 10), (15, 12), (20, 16), (22, 22)], np.int32)], False, (0,), 1)
    cv2.circle(shape, (7, 26), 3, (255,), -1)
    cv2.line(shape, (25, 27), (41, 43), (255,), 3)
    return shape


_NET = _net_shape()


def _match(mask: Frame, vs: float, hs: float) -> tuple[float, tuple[int, int]]:
    best = 0.0
    centre = (0, 0)
    for scale in (1.0, 1.06, 0.94):
        size = round(48 * hs * scale), round(48 * vs * scale)
        tpl = cv2.resize(_NET, size, interpolation=cv2.INTER_AREA)
        if mask.shape[0] < size[1] or mask.shape[1] < size[0]:
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(mask, tpl, cv2.TM_CCOEFF_NORMED))
        if score > best:
            best, centre = float(score), (x + size[0] // 2, y + size[1] // 2)
    return best, centre


def net_equipped(frame: Frame, vs: float = 1.0, hs: float = 1.0) -> bool:
    x, y, w, h = hud_roi((1104, 616, 90, 92), hs)
    hsv = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
    for cutoff in (195, 245):
        mask = ((hsv[:, :, 2] >= cutoff) & (hsv[:, :, 1] < 60)).astype(np.uint8) * 255
        if _match(mask, vs, hs)[0] >= 0.68:
            return True
    # Snow can fill the entire white mask. The action glyph is warm ivory.
    ivory = cv2.inRange(frame[y:y+h, x:x+w], np.array([204, 221, 223], np.uint8),
                        np.array([222, 239, 241], np.uint8))
    return _match(ivory, vs, hs)[0] >= 0.68


def wheel_net(frame: Frame, vs: float = 1.0, hs: float = 1.0) -> tuple[int, int] | None:
    # Search all slots so a different tool count or ordering remains usable.
    x, y = 400, 120
    patch = frame[y:600, x:880]
    mask = cv2.inRange(patch, np.zeros(3, np.uint8), np.full(3, 135, np.uint8))
    score, (u, v) = _match(mask, vs, hs)
    cx, cy = x + u, y + v
    if score < 0.68 or not 120 < math.hypot((cx - 640) / hs, (cy - 360) / vs) < 202:
        return None
    return cx, cy


def ensure_net(rt: Runtime, adapter: ForegroundInput, hud: FishingVision, frame: Frame) -> bool:
    vs, hs = rt.capture_vertical_scale, rt.capture_horizontal_scale
    if net_equipped(frame, vs, hs):
        return True
    for attempt in range(2):
        with adapter.pressed("tool_ring"):
            rt.sleep(0.32)
            slot = wheel_net(rt.capture(), vs, hs)
            if slot is None:
                rt.sleep(0.2)
                slot = wheel_net(rt.capture(), vs, hs)
            if slot is None:
                rt.log("未在工具轮盘中识别到捕虫网，请确认已解锁并放入轮盘。")
                return False
            cx, cy = WHEEL_CENTER_XY
            dx, dy = round((slot[0] - cx) / hs), round((slot[1] - cy) / vs)
            adapter.check()
            if not relative_camera(rt.controller, dx, dy, humanize=False):
                return False
            rt.sleep(0.16)
            selected = rt.capture()
            if not hud.is_wheel_slot_highlighted(selected, slot):
                rt.move(*slot)
                rt.sleep(0.14)
            if attempt and wheel_net(rt.capture(), vs, hs) is not None:
                rt.click(*slot, post_delay=0.12)
        rt.sleep(0.42)
        after = rt.capture()
        # Some controllers keep the menu open after the binding is released.
        remaining = wheel_net(after, vs, hs)
        if remaining is not None:
            rt.click(*remaining, post_delay=0.4)
            after = rt.capture()
        if net_equipped(after, vs, hs) and hud.is_tool_visible(after):
            rt.log("已通过工具轮盘装备捕虫网。")
            return True
        if not hud.is_tool_visible(after):
            break
    rt.log("未确认捕虫网已装备，停止巡逻。请手动装备后重试。")
    return False
