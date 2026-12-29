"""Offline arena geometry and task tests. No live input and no player screenshots."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from maapetit.agent import bug_track
from maapetit.agent.action import bug_patrol as patrol
from maapetit.agent.action import pond_calibration
from maapetit.agent.action.pond_route import BASE_PPD, TURN_CHUNK
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.stamina import FoodStatus, StaminaReady, StaminaStopped, StaminaTrigger
from maapetit.agent.task_control import TaskStopped

BROWN = (56, 95, 150)
GOLD = (81, 158, 219)
SNOW = (201, 231, 237)
GRASS = (77, 161, 91)


def straight(*, turf=SNOW, offset=0, slope=0, width=16, vs=1.0):
    frame = np.full((720, 1280, 3), turf, np.uint8)
    for sign, colour in [(-1, BROWN), (1, GOLD)]:
        points = []
        for row in (0, 719):
            dy = (row - 360) / vs - 90
            x = (offset + sign * 210) * (1 + dy * 0.00076) + slope * dy
            points.append((round(640 + x), row))
        cv2.line(frame, *points, colour, width)
    return frame


def corner(slot, dy=0, vs=1.0, trunks=3):
    frame = np.full((720, 1280, 3), GRASS, np.uint8)
    def row(y):
        return round(360 + (y + dy - 360) * vs)
    cv2.rectangle(frame, (380, row(247)), (1139, row(307)), BROWN, -1)
    cv2.line(frame, (380, row(247)), (300, 720), BROWN, 32)
    for n in range(trunks):
        x = 490 + n * 99 + slot * 99
        cv2.rectangle(frame, (x - 27, row(378)), (x + 27, row(452)), BROWN, -1)
    return frame


@pytest.mark.parametrize("vs,hs", [(1.0, 1.0), (0.9, 1.0), (1.0, 0.76)])
@pytest.mark.parametrize("grayscale", [False, True])
def test_cool_snow_edges_reject_road_seams_and_shadow(monkeypatch, vs, hs, grayscale):
    # Geometry and muted BGR values from the cold-light failure. No game image
    # is stored. The extra lines are a curb, cast shadow and outer wall.
    frame = np.full((720, 1280, 3), (247, 227, 215), np.uint8)
    for offset, colour, thickness in [
        (-328, (42, 42, 42), 13), (140, (202, 162, 100), 4),
        (338, (47, 47, 47), 7), (-201, (151, 141, 179), 9), (211, (101, 110, 132), 17),
    ]:
        points = []
        for row in (0, 719):
            dy = (row - 360) / vs - 90
            x = offset * (1 + 0.00076 * dy) + 0.086 * dy
            points.append((round(640 + x * hs), row))
        cv2.line(frame, *points, colour, thickness)
    if grayscale:
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    # A usable edge pair must not depend on a colour mask.
    monkeypatch.setattr(bug_track, 'track_mask', Mock(side_effect=AssertionError('unexpected fallback')))
    lane, anchor = bug_track.observe_track(frame, vs, hs, armed=True)
    assert anchor is None and lane is not None and lane.paired
    assert lane.width == pytest.approx(412, abs=12)
    assert abs(lane.offset) < 14
    assert -4.6 < lane.yaw < -3.0
    plan = bug_track.TrackFollower().step(frame, 0, vs, hs)
    assert plan.forward and -3 < plan.yaw < 0 and not plan.turned


def test_gray_corner_requires_cross_wall_and_stable_open_exit():
    frame = np.full((720, 1280, 3), 185, np.uint8)
    cv2.line(frame, (370, 188), (285, 710), (60, 60, 60), 13)
    cv2.line(frame, (380, 161), (1140, 163), (62, 62, 62), 6)
    cv2.line(frame, (375, 244), (1110, 241), (46, 46, 46), 9)
    assert not bug_track.track_mask(frame).any()
    track = bug_track.TrackFollower()
    decisions = [track.step(frame, i / 10) for i in range(6)]
    assert all(p.forward for p in decisions[:-1])
    assert decisions[-1].turned and decisions[-1].yaw == 90
    cv2.line(frame, (810, 210), (900, 680), (42, 42, 42), 9)
    assert bug_track.observe_track(frame, 1, 1, armed=True)[1] is None


@pytest.mark.parametrize("vs", [1.0, 0.9])
@pytest.mark.parametrize("turf,width", [(SNOW, 14), (GRASS, 42)])
def test_static_straight_is_never_a_corner(turf, width, vs):
    track = bug_track.TrackFollower()
    image = straight(turf=turf, width=width, vs=vs)
    for now in (0, .1, .2, .3, .4, .5, 4, 10):
        assert track.step(image, now, vs) == bug_track.Motion(forward=True)


def test_steering_separates_heading_and_lateral_error():
    for direction in (-1, 1):
        t = bug_track.TrackFollower()
        image = straight(offset=direction * 45)
        assert t.step(image, 0) == bug_track.Motion(forward=True)
        plan = t.step(image, 0.1)
        assert plan.forward and 0 < plan.yaw * direction < 3
        assert not t.step(image, 0.2).yaw
        assert t.step(straight(slope=-direction * .12), .4).yaw * direction > 0
        assert not t.step(straight(slope=.32), .7).forward


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("vs", [1.0, 0.9])
def test_wall_must_stop_moving_then_only_one_clockwise_turn(slot, vs):
    t = bug_track.TrackFollower()
    for n, dy in enumerate((-15, -11, -7, -4, -2, 0)):
        assert not t.step(corner(slot, dy, vs), n * .1, vs).turned
    image = corner(slot, vs=vs)
    t.pause()
    for n in range(5):
        assert t.step(image, 1 + n * .1, vs).forward
    assert t.step(image, 1.5, vs) == bug_track.Motion(yaw=90, turned=True)
    for n in range(8):
        assert not t.step(image, 1.6 + n * .1, vs).turned
    assert t.step(straight(vs=vs), 2.5, vs).forward
    assert t.armed


def test_no_tree_species_or_trunk_template_required():
    track = bug_track.TrackFollower()
    image = corner(0, trunks=0)
    assert sum(track.step(image, n / 10).turned for n in range(7)) == 1


def test_no_right_exit_or_blank_scene_will_not_turn():
    t = bug_track.TrackFollower()
    blocked = corner(0)
    blocked[400:510, 810:990] = BROWN
    for n in range(8):
        assert not t.step(blocked, n * .1).turned
    blank = np.zeros((720, 1280, 3), np.uint8)
    assert not t.step(blank, 1).forward
    assert t.step(blank, 3).failure


def make_run(stats=False):
    rt = Mock(stopped=False, capture_vertical_scale=1.0, capture_horizontal_scale=1.0,
              display_profile=DisplayProfile.WINDOWED, frame_viewport=SimpleNamespace(content_size=(1280,720)))
    rt._foreground_input.return_value.generation = 0
    run = patrol.BugPatrol(rt, auto_eat=True, record_harvest=stats)
    run.hud = Mock(tool_tab_ready=True)
    run.dialogue = Mock()
    run.dialogue.detect.return_value = None
    run.motion = Mock()
    run.stamina = Mock()
    run.stamina.metrics.grace_until = 0
    run.stamina.vision.inspect.return_value = FoodStatus(True, False, True)
    return run


@pytest.mark.parametrize("profile", [{"ppd": 18.734538}, {}])
def test_turn_reuses_six_pond_calibration_once(monkeypatch, profile):
    run = make_run()
    reader = Mock(return_value=profile)
    monkeypatch.setattr(pond_calibration, "load_profile", reader)
    run._load_sensitivity()
    reader.assert_called_once_with(("pond", 1280, 720))
    camera = Mock(return_value=True)
    monkeypatch.setattr(patrol, "relative_camera", camera)
    for n in range(6):
        run._poll(corner(0), n * .1)
    moves = [call.args[1] for call in camera.call_args_list]
    assert sum(moves) == round(90 * profile.get("ppd", BASE_PPD))
    assert all(0 < dx <= TURN_CHUNK for dx in moves)
    run.motion.release_all.assert_called()
    assert all(call.args == (1.0, 0) for call in run.motion.move.call_args_list)


def test_actual_prompt_clicks_with_cooldown_and_never_credits_an_attempt(monkeypatch):
    run = make_run()
    run.stats = Mock()
    frame = straight()
    root = Path(__file__).resolve().parents[1]
    icon = cv2.imdecode(np.fromfile(root / "resource/image/exploration/bug_catch_icon.png", np.uint8), -1)
    h, w = icon.shape[:2]
    frame[216:216+h, 600:600+w] = icon[:, :, :3]
    clock = Mock(return_value=1.0)
    monkeypatch.setattr(patrol.task_time, "monotonic", clock)
    run._poll(frame, 1.0)
    run._poll(frame, 1.2)
    run.input.click_mouse.assert_called_once_with(0, seconds=0.05)
    run.stats.activity.assert_called_once_with("insect")
    run.stats.observe_toast.assert_called_once()
    assert run.swings == 1
    run._poll(frame, 1.8)
    assert run.swings == 2


@pytest.mark.parametrize("toast", [False, True])
def test_eat_before_swing_and_stop_propagates(toast):
    run = make_run()
    frame = straight()
    run.net = Mock()
    run.stamina.vision.inspect.return_value = FoodStatus(True, not toast, True, toast)
    run.stamina.ensure.return_value = StaminaReady(frame, eats_added=1, released=True)
    run._poll(frame, 10)
    assert run.stamina.ensure.call_args.kwargs["trigger"] == (StaminaTrigger.TOAST if toast else StaminaTrigger.HUNGER)
    run.input.click_mouse.assert_not_called()
    run.motion.move.assert_not_called()
    run.stamina.ensure.return_value = StaminaStopped(frame)
    with pytest.raises(TaskStopped):
        run._poll(frame, 11)


def test_stop_releases_and_finishes(monkeypatch):
    run = make_run()
    run.stats = Mock()
    run.rt.check_stopped.side_effect = TaskStopped("stop")
    monkeypatch.setattr(patrol, "pitch_to_top_down", Mock())
    monkeypatch.setattr(run, "_load_sensitivity", Mock())
    monkeypatch.setattr(patrol, "ensure_net", Mock(return_value=True))
    with pytest.raises(TaskStopped):
        run.run()
    run.motion.release_all.assert_called_once()
    run.stats.finish_all.assert_called_once_with(status="stopped", reason="")


def test_straight_timer_uses_forward_time_across_interruptions(monkeypatch):
    track = bug_track.TrackFollower(straight_seconds=12)
    lane = bug_track.TrackView(0, 0, 420)
    monkeypatch.setattr(bug_track, 'observe_track', lambda *a, **kw: (lane, None))
    assert track.step(None, 0).forward
    track.pause(5)
    track.pause(36)  # the HUD is still blocked
    assert track.step(None, 40).forward
    lane = bug_track.TrackView(0, 16, 420)
    assert not track.step(None, 44).forward  # stop to correct heading after 9 s
    lane = bug_track.TrackView(0, 0, 420)
    assert track.step(None, 61).forward
    assert track.step(None, 63.99).forward
    assert track.step(None, 64) == bug_track.Motion(yaw=90, turned=True, forced=True)
    assert not track.armed
    assert track.step(None, 65).forward
    assert track.armed and track.step(None, 76.9).forward
    assert track.step(None, 77).forced


def test_visual_corner_wins_at_deadline_and_resets_timer(monkeypatch):
    track = bug_track.TrackFollower(straight_seconds=10)
    lane = bug_track.TrackView(0, 0, 420)
    view = (lane, None)
    monkeypatch.setattr(bug_track, 'observe_track', lambda *a, **kw: view)
    assert track.step(None, 0).forward
    view = (None, (-210, 245))
    for now in [9.5, 9.6, 9.7, 9.8, 9.9]:
        assert track.step(None, now).forward
    assert track.step(None, 10) == bug_track.Motion(yaw=90, turned=True)
    view = (lane, None)
    assert track.step(None, 10.3).forward
    assert track.step(None, 20).forward
    assert track.step(None, 20.4).forced


def test_timeout_turns_once_with_one_border_and_reuses_calibration(monkeypatch):
    run = make_run()
    run.stats = Mock()
    run.ppd = 18.734538
    run.net.detect = Mock(return_value=None)
    camera = Mock(return_value=True)
    monkeypatch.setattr(patrol, 'relative_camera', camera)
    lane = bug_track.TrackView(0, 0, 420)
    monkeypatch.setattr(bug_track, 'observe_track', lambda *a, **kw: (lane, None))
    frame = straight()
    run._poll(frame, 0)
    lane = bug_track.TrackView(0, 0, 0, paired=False)
    for now in (9, 15, 20, 34.99):
        run._poll(frame, now)
        assert not run.failure and not run.turns
    run._poll(frame, 35)
    run._poll(frame, 35.35)
    assert not run.failure and run.turns == 1
    assert sum(c.args[1] for c in camera.call_args_list) == round(90 * run.ppd)
    run.stats.count_patrol.assert_called_once_with('turns')
    assert any('强制右转' in call.args[0] for call in run.rt.log.call_args_list)


def test_net_swing_pauses_but_does_not_restart_straight_limit(monkeypatch):
    run = make_run()
    run._clock = lambda: 7.0
    monkeypatch.setattr(patrol.task_time, 'monotonic', run._clock)
    run.net.detect = Mock(side_effect=[None, True, None, None, None, None])
    run._rotate = Mock()
    frame = straight()
    for now in (0, 7, 18, 31, 45.99):
        run._poll(frame, now)
    run._rotate.assert_not_called()
    run._poll(frame, 46)
    run._rotate.assert_called_once_with(90)
    assert run.turns == 1 and run.swings == 1


def test_registered_entry_and_option_overrides():
    root = Path(__file__).resolve().parents[1]
    def load(path):
        return json.loads((root / path).read_text(encoding="utf-8"))
    assert "tasks/BugPatrol.json" in load("interface.json")["import"]
    cfg = load("tasks/BugPatrol.json")
    task, = cfg["task"]
    entry = task["entry"]
    assert load("resource/pipeline/bug_patrol.json")[entry]["custom_action"] == "maapetit.bug_patrol"
    assert load("resource/i18n/zh_cn.json")[task["label"][1:]] == "摆烂捕虫"
    assert "BugPatrol_StraightSeconds" in task["option"]
    for name in task["option"]:
        opt = cfg["option"][name]
        if name == "BugPatrol_StraightSeconds":
            field, = opt["inputs"]
            params = load("resource/pipeline/bug_patrol.json")[entry]["custom_action_param"]
            assert int(field["default"]) == params["straight_seconds"] == bug_track.DEFAULT_STRAIGHT_SECONDS
            assert opt["pipeline_override"][entry]["custom_action_param"]["straight_seconds"] == "{straight_seconds}"
            continue
        assert opt["default_case"] == ("No" if name.endswith("Screenshot") else "Yes")
        for case in opt["cases"]:
            param = case["pipeline_override"][entry]["custom_action_param"]
            assert list(param.values()) == [case["name"] == "Yes"]


def test_only_advance_confirmed_insect_dialogue_after_a_swing(monkeypatch):
    run = make_run()
    run.last_swing = 3.0
    run.stats = Mock()
    run.dialogue.detect.return_value = SimpleNamespace(kind="teardrop")
    from maapetit.agent.harvest_vision import CreatureCatchObservation
    from maapetit.agent.fishing_vision import CatchOcrResult
    read = Mock(side_effect=[None, SimpleNamespace(kind="fish"), CreatureCatchObservation("亮朽木甲", "insect", "gold")])
    finish = Mock(return_value=CatchOcrResult())
    monkeypatch.setattr(patrol, "finish_catch_dialogue", finish)
    monkeypatch.setattr(patrol, "read_creature_dialogue", read)
    frame = straight()
    run._poll(frame, 4)
    run._poll(frame, 4.5)
    run.rt.press_key.assert_not_called()
    run._poll(frame, 5)
    finish.assert_called_once()
    assert run.stats.observe_dialogue.call_args.kwargs["observation"].is_new
    run.stats.observe_dialogue.assert_called_once()
    run.motion.move.assert_not_called()


def test_harvest_records_only_confirmed_insects_and_deduplicates(tmp_path, monkeypatch):
    from maapetit.agent.harvest_vision import CreatureCatchObservation
    from maapetit.agent.resident_harvest import ResidentHarvestCoordinator

    coord = ResidentHarvestCoordinator(harvest_stats_on=True, only_kind="insect", root=tmp_path)
    monkeypatch.setattr(coord, "activity", Mock())
    monkeypatch.setattr(coord, "resolve_account_key", Mock(return_value=None))
    frame = straight()
    rt = Mock()
    fish = CreatureCatchObservation("草鱼", "fish", "common")
    insect = CreatureCatchObservation("独角仙", "insect", "common", is_new=True, source="dialogue")
    monkeypatch.setattr(coord.watcher, "observe_toast", Mock(return_value=[fish]))
    assert not coord.observe_toast(rt, frame, 3)
    assert coord.fishing_tracker is None
    assert coord.insect_catches == 0
    coord.observe_dialogue(rt, frame, 4, observation=insect)
    coord.observe_dialogue(rt, frame, 4.1, observation=insect)
    assert coord.insect_catches == 1
    assert coord.insect_tracker is not None and coord.insect_tracker.catches == 1
    coord.finish_all()


def test_trunks_can_merge_with_character_and_have_short_visible_bases():
    frame = corner(1)
    frame[370:409, 530:860] = GRASS
    cv2.rectangle(frame, (567, 373), (645, 414), BROWN, -1)
    cv2.rectangle(frame, (622, 390), (642, 469), BROWN, -1)
    track = bug_track.TrackFollower()
    plans = [track.step(frame, j / 10) for j in range(7)]
    assert sum(plan.turned for plan in plans) == 1
    assert plans[5].yaw == 90


def test_oscillating_offsets_keep_w_down_without_strafing(monkeypatch):
    run = make_run()
    run.ppd = 18.735
    camera = Mock()
    monkeypatch.setattr(patrol, "relative_camera", camera)
    for i in range(14):
        run._poll(straight(offset=35 if i % 2 else -35), 2 + i * .1)
    camera.assert_not_called()
    assert len(run.motion.move.call_args_list) == 14
    assert all(c.args == (1.0, 0.0) for c in run.motion.move.call_args_list)


def test_equip_from_ring_and_verify(monkeypatch):
    from contextlib import nullcontext
    from maapetit.agent import bug_net
    run = make_run()
    run.input.pressed.return_value = nullcontext()
    run.hud.is_wheel_slot_highlighted.return_value = True
    ring = np.full((720, 1280, 3), 221, np.uint8)
    ring[308:356, 782:830][bug_net._NET > 0] = (45, 60, 80)
    equipped = straight()
    equipped[646:694, 1126:1174][bug_net._NET > 0] = (250, 250, 250)
    run.rt.capture.side_effect = [ring, ring, equipped]
    camera = Mock(return_value=True)
    monkeypatch.setattr(bug_net, "relative_camera", camera)
    assert bug_net.ensure_net(run.rt, run.input, run.hud, straight())
    run.input.pressed.assert_called_once_with("tool_ring")
    camera.assert_called_once_with(run.rt.controller, 166, -28, humanize=False)
    assert bug_net.ensure_net(run.rt, run.input, run.hud, equipped)
    run.input.pressed.assert_called_once()


def test_unknown_tool_ring_does_not_start_patrol(monkeypatch):
    from contextlib import nullcontext
    run = make_run()
    run.input.pressed.return_value = nullcontext()
    run.rt.capture.return_value = straight()
    pitch = Mock()
    monkeypatch.setattr(patrol, "pitch_to_top_down", pitch)
    assert run.run() is False
    run.rt.click.assert_not_called()
    pitch.assert_not_called()
    run.motion.move.assert_not_called()
    run.motion.release_all.assert_called_once()


@pytest.mark.parametrize("start", [-115.0, 120.0])
@pytest.mark.parametrize("delay", [1, 2, 3])
def test_straight_feedback_handles_delayed_camera_response(monkeypatch, start, delay):
    # Feed back the motion sent by the controller, including a lag of several frames.
    track = bug_track.TrackFollower()
    monkeypatch.setattr(bug_track, "observe_track", lambda *a, **kw: (bug_track.TrackView(x, heading, 420), None))
    x, heading = start, 0.0
    queued = [0.0] * delay
    for i in range(90):
        heading -= queued.pop(0)
        decision = track.step(None, i / 10)
        queued.append(decision.yaw)
        assert decision.forward and not decision.turned
        x += 41 * math.sin(math.radians(heading))
        if i >= 60:
            assert abs(x) < 26
            assert abs(heading) < 1.5


def test_net_message_from_actual_failure_log():
    from maapetit.agent.harvest_vision import extract_creature_dialogue_info
    obs = extract_creature_dialogue_info(["呼、哈……网到了——", "是会蛀木的亮朽木甲。"])
    assert obs and obs.kind == "insect" and obs.name == "亮朽木甲"
    assert extract_creature_dialogue_info(["你喜欢亮朽木甲吗？"]) is None


@pytest.mark.parametrize("last_page, radiant, new", [
    ("它的名字叫亮朽木甲。", False, True),
    ("焕发了新光彩！", True, False),
    ("第一次网到了亮朽木甲的焕彩个体！", True, True),
])
def test_showcase_two_pages_after_toast(tmp_path, monkeypatch, last_page, radiant, new):
    from maapetit.agent import fishing_vision as fv
    from maapetit.agent.img_types import OCRHit
    from maapetit.agent.resident_harvest import ResidentHarvestCoordinator

    run = make_run()
    rt = run.rt
    first, second, idle = straight(), straight(), straight()
    first[700:, 1140:] = second[700:, 1140:] = 255
    run.last_swing, run.swings = 1.0, 1
    run.screenshot_dir = tmp_path / 'images'
    coord = ResidentHarvestCoordinator(harvest_stats_on=True, only_kind='insect', root=tmp_path)
    run.stats = coord
    monkeypatch.setattr(coord, 'activity', Mock())
    monkeypatch.setattr(coord, 'resolve_account_key', Mock(return_value=None))
    coord.begin_patrol(rt, first, auto_eat=True, calibrated=True)
    coord.count_patrol("swings")
    coord.count_patrol("turns", 4)
    coord.count_patrol("eats")
    emit = Mock()
    monkeypatch.setattr(patrol, 'emit_radiant_catch', emit)
    monkeypatch.setattr(fv, 'capture_original_frame', lambda *args: None)
    initial = [OCRHit('是会蛀木的亮朽木甲。', (533, 608, 204, 26), .996),
               OCRHit('呼、哈……网到了——', (534, 574, 210, 21), .873)]
    rt.ocr.side_effect = [initial, initial, [OCRHit(last_page, (534, 574, 210, 21))]]
    rt.capture.side_effect = [second, idle]
    hit = patrol.DialogueHit('teardrop', 'test', 1, 1)
    run.dialogue.detect.side_effect = lambda img, **kw: None if img is idle else hit
    # Use the real watcher's toast match window and persist a single initial receipt.
    from maapetit.agent.harvest_vision import CreatureCatchObservation, _RecentCatchRecord
    origin = _RecentCatchRecord(ts=1.3, name='亮朽木甲', kind='insect', radiant_marked=False, new_marked=False)
    coord.watcher._recent_catches.append(origin)
    coord._apply_observation(rt, CreatureCatchObservation('亮朽木甲','insect','gold',origin=origin), first)
    run._settle_insect(first, hit, 1.6)
    run._settle_insect(first, hit, 3.0)
    assert rt.press_key.call_count == 2
    assert emit.call_count == int(radiant)
    if radiant:
        assert emit.call_args.kwargs['mode'] == 'bug_patrol'
    tracker = coord.insect_tracker
    assert tracker.mode == 'bug_patrol' and tracker.catches == 1
    assert tracker.new_catches == int(new) and tracker.radiant_catches == int(radiant)
    coord.finish_all(status='stopped')
    entry = tracker.committed
    assert entry['meta']['swings'] == 1 and entry['meta']['turns'] == 4 and entry['meta']['eats'] == 1
    assert entry['status'] == 'stopped'
    files = list(run.screenshot_dir.glob('*.png'))
    assert len(files) == int(radiant)
    if files:
        saved = cv2.imdecode(np.fromfile(files[0], np.uint8), cv2.IMREAD_COLOR)
        assert not saved[700:,1140:].any()
