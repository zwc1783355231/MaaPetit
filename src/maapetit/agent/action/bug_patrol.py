"""Rectangular insect patrol. The shared runtime owns all input and cancellation."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from maa.custom_action import CustomAction

from maapetit.agent.bug_net import ensure_net
from maapetit.agent.bug_track import DEFAULT_STRAIGHT_SECONDS, TrackFollower
from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.client_events import emit_radiant_catch
from maapetit.agent.daily.exploration import DialogueDetector, DialogueHit, Exploration
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.fishing_vision import (
    FishingVision, finish_catch_dialogue, radiant_screenshot_dir, wait_for_catch_dialogue_settle,
)
from maapetit.agent.game_view import DisplayProfile
from maapetit.agent.harvest_vision import read_creature_dialogue
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation.controller import relative_camera
from maapetit.agent.navigation.motion import ForegroundMotionDriver, pitch_to_top_down
from maapetit.agent.registration import agent_action
from maapetit.agent.resident_harvest import ResidentHarvestCoordinator
from maapetit.agent.stamina import (
    StaminaReady, StaminaService, StaminaStopped, StaminaTrigger, ToolIdlePolicy,
)
from maapetit.agent.task_control import TaskStopped, active_clock, task_time
from maapetit.agent.tongs_vision import BugNetVision
from maapetit.agent.ui_overlays import has_blocking_popup_cue, is_map_overlay_frame


class BugPatrol:
    def __init__(
        self, rt: Runtime, *, auto_eat: bool, record_harvest: bool, screenshot_dir: Path | None = None,
        straight_seconds: int = DEFAULT_STRAIGHT_SECONDS,
    ):
        self.rt = rt
        self._clock = active_clock()
        self.screenshot_dir = screenshot_dir
        self.calibrated = False
        self.next_dialogue = 0.0
        self.handled_swing = -1
        self.discoveries = self.radiants = 0
        self.input = rt._foreground_input()
        self.motion = ForegroundMotionDriver(rt, self.input)
        self.net = BugNetVision()
        self.track = TrackFollower(straight_seconds)
        self.hud = FishingVision(
            fullscreen=rt.display_profile == DisplayProfile.FULLSCREEN,
            horizontal_scale_fn=lambda: rt.capture_horizontal_scale,
        )
        self.dialogue = DialogueDetector(
            vertical_scale_fn=lambda: rt.capture_vertical_scale,
            horizontal_scale_fn=lambda: rt.capture_horizontal_scale,
        )
        self.stamina = StaminaService(rt, auto_eat=auto_eat)
        self.policy = ToolIdlePolicy(
            label="摆烂捕虫", release_controls=self._stop_walking,
            is_idle=lambda img: self.hud.is_tool_visible(img),
            dialogue=lambda img: self.dialogue.detect(img, include_waiting=True) is not None,
        )
        self.stats = ResidentHarvestCoordinator(
            harvest_stats_on=record_harvest, only_kind="insect", clock=self._clock,
            log_fn=lambda text: rt.log(text, detail=True),
        ) if record_harvest else None
        self.ppd = 0.0
        self.turns = 0
        self.swings = 0
        self.last_swing = float("-inf")
        self.next_stats = self.next_food = 0.0
        self.blocked_since: float | None = None
        self.failure = ""

    def _stop_walking(self) -> None:
        self.motion.release_all()
        self.track.pause(self._clock())

    def _load_sensitivity(self) -> None:
        # The device profile key depends on the first valid capture's viewport.
        from maapetit.agent.action.pond_calibration import load_profile, profile_key
        from maapetit.agent.action.pond_route import BASE_PPD

        profile = load_profile(profile_key(self.rt))
        self.ppd = float(profile.get("ppd", BASE_PPD))
        self.calibrated = "ppd" in profile
        source = "双排六池校准" if self.calibrated else "六池默认值，建议先做双排六池转向校准"
        self.rt.log(f"摆烂捕虫使用{source}，每度 {self.ppd:.3f}，顺时针右转 90° 输入 {round(90 * self.ppd)}。")

    def _rotate(self, degrees: float) -> None:
        from maapetit.agent.action.pond_route import TURN_CHUNK, TURN_GAP

        remaining = round(degrees * self.ppd)
        generation = self.input.generation
        while remaining:
            self.rt.check_stopped()
            self.input.check()
            piece = max(-TURN_CHUNK, min(TURN_CHUNK, remaining))
            if generation != self.input.generation or not relative_camera(self.rt.controller, piece, 0, humanize=False):
                self.failure = "视角调整中断，请重新对准跑道。"
                return
            remaining -= piece
            if remaining:
                self.rt.sleep(TURN_GAP)
        if degrees == 90:
            self.rt.sleep(0.12)

    def _recover(self, frame: Frame, now: float) -> bool:
        if now < self.next_food:
            return False
        self.next_food = now + 0.35
        status = self.stamina.vision.inspect(frame)
        if status.low_stamina_toast and now >= self.stamina.metrics.grace_until:
            trigger = StaminaTrigger.TOAST
        elif status.hud_visible and status.hunger_zero:
            trigger = StaminaTrigger.HUNGER
        else:
            self.stamina.observe_recovery(status.hud_visible)
            return False
        result = self.stamina.ensure(frame, policy=self.policy, trigger=trigger)
        if isinstance(result, StaminaStopped):
            raise TaskStopped(result.stop_reason)
        if not isinstance(result, StaminaReady):
            self.failure = result.stop_reason
            return True
        if self.stats and result.eats_added:
            self.stats.count_patrol("eats", result.eats_added)
        return result.released or result.eats_added > 0

    def _catch_page(self, frame: Frame) -> DialogueHit | None:
        hit = self.dialogue.detect(frame, include_waiting=True)
        return hit if hit and hit.kind in ("typing", "teardrop") else None

    def _settle_insect(self, frame: Frame, hit: DialogueHit, now: float) -> None:
        # Only a recent swing followed by a catalogued insect catch can enter
        # the shared multi-page flow. Never advance choices or an NPC greeting.
        if (hit.kind not in ("typing", "teardrop") or now - self.last_swing > 12
                or now < self.next_dialogue or self.handled_swing == self.swings):
            return
        self.next_dialogue = now + 0.45
        settled, page = wait_for_catch_dialogue_settle(self.rt, self._catch_page, frame, hit)
        if page is None:
            return
        obs = read_creature_dialogue(self.rt, settled)
        if not obs or obs.kind != "insect":
            return
        info = finish_catch_dialogue(
            self.rt, self.hud, self._catch_page, dialogue_frame=settled,
            detect_radiant=True, screenshot_dir=self.screenshot_dir, mask_screenshot_uid=True,
        )
        self.rt.check_stopped()
        self.handled_swing = self.swings
        radiant = obs.is_radiant or info.is_radiant
        # Like fishing, a normal showcase is a discovery; a radiant variant
        # of a known species needs an explicit first-time cue.
        is_new = obs.is_new or info.has_new_cue or not radiant
        confirmed = replace(obs, is_new=is_new, is_radiant=radiant)
        if self.stats:
            # Match against the toast at dialogue entry, before page reading
            # consumed part of the watcher's short deduplication window.
            self.stats.observe_dialogue(self.rt, settled, now, observation=confirmed)
        self.discoveries += int(is_new)
        self.radiants += int(radiant)
        if radiant:
            emit_radiant_catch(mode="bug_patrol", fish_name=obs.name, cast_index=self.swings)
        tags = ("【新图鉴】" if is_new else "") + ("【焕彩】" if radiant else "")
        self.rt.log(f"第 {self.swings} 次挥网捕获{tags}{obs.name}。")
        self.blocked_since = None

    def _poll(self, frame: Frame, now: float) -> None:
        if self.stats and now >= self.next_stats:
            self.next_stats = now + Exploration.HARVEST_STATS_INTERVAL
            self.stats.retry_activity(now)
            self.stats.observe_toast(self.rt, frame, now)

        hit = self.dialogue.detect(frame, include_waiting=True)
        if hit or not self.hud.is_tool_visible(frame) or is_map_overlay_frame(frame) or has_blocking_popup_cue(frame):
            self._stop_walking()
            if self.blocked_since is None:
                self.blocked_since = now
            if now - self.blocked_since > 15:
                self.failure = "未能恢复到可操作的游戏画面。"
                return
            if hit:
                self._settle_insect(frame, hit, now)
            return
        self.blocked_since = None
        if self.stats:
            self.stats.reset_dialogue_sig()
        if self._recover(frame, now):
            return
        if now - self.last_swing >= Exploration.AUTO_BUG_COOLDOWN and self.net.detect(frame):
            self._stop_walking()
            if self.input.click_mouse(0, seconds=0.05):
                self.last_swing = task_time.monotonic()
                self.swings += 1
                if self.stats:
                    self.stats.count_patrol("swings")
                    self.stats.activity("insect")
            return
        if now - self.last_swing < 0.35:
            return

        plan = self.track.step(frame, now, self.rt.capture_vertical_scale, self.rt.capture_horizontal_scale)
        if plan.failure:
            self.failure = plan.failure
            return
        if not plan.forward:
            self.motion.release_all()
        else:
            self.motion.move(1.0, 0.0)
        if plan.yaw:
            self._rotate(plan.yaw)
        if plan.turned and not self.failure:
            self.turns += 1
            if self.stats:
                self.stats.count_patrol("turns")
            if plan.forced:
                self.rt.log(f"本段累计直行已达 {self.track.straight_seconds} 秒，未识别到直角，已强制右转 90°（第 {self.turns} 次转弯）。")
            else:
                self.rt.log(f"摆烂捕虫已转过 {self.turns} 个直角。", detail=True)

    def run(self) -> bool:
        if not self.net.ready or not self.hud.tool_tab_ready or not self.stamina.vision.ready:
            self.rt.log("缺少捕虫、工具栏或体力识别模板，请检查游戏资源。")
            return False
        self.rt.log(f"摆烂捕虫已启动，单段直行上限 {self.track.straight_seconds} 秒，手动停止可结束巡逻。")
        status = "interrupted"
        try:
            frame = self.rt.capture()
            if not self.hud.is_tool_visible(frame):
                self.rt.log("请先回到游戏画面并面向直道。")
                return False
            if not ensure_net(self.rt, self.input, self.hud, frame):
                return False
            self._load_sensitivity()
            if self.stats:
                self.stats.begin_patrol(self.rt, frame, auto_eat=self.stamina.auto_eat, calibrated=self.calibrated)
            pitch_to_top_down(self.rt, self.input)
            while not self.failure:
                self.rt.check_stopped()
                start = task_time.monotonic()
                generation = self.input.generation
                frame = self.rt.capture()
                self.input.check()
                if generation != self.input.generation or not self.input.foreground():
                    self._stop_walking()
                else:
                    self._poll(frame, task_time.monotonic())
                if self.failure:
                    break
                self.rt.sleep(max(0.01, Exploration.AUTO_BUG_INTERVAL - (task_time.monotonic() - start)))
            self._stop_walking()
            self.rt.log(f"摆烂捕虫停止：{self.failure}")
            return False
        except TaskStopped:
            status = "stopped"
            raise
        finally:
            self.motion.release_all()
            summary = f"摆烂捕虫结束，共完成 {self.turns} 次转弯，挥网 {self.swings} 次"
            if self.stats:
                self.stats.finish_all(status=status, reason=self.failure)
                summary += f"，确认捕获 {self.stats.insect_catches} 只"
            summary += f"，新图鉴 {self.discoveries} 种，焕彩 {self.radiants} 只"
            self.rt.log(summary + "。", after_stop=True)


@agent_action("maapetit.bug_patrol")
class BugPatrolAction(CustomAction):
    def run(self, context, argv) -> bool:
        opts = parse_custom_param(argv.custom_action_param)
        runtime = Runtime(context)
        limit = str(opts.get("straight_seconds", DEFAULT_STRAIGHT_SECONDS)).strip()
        if not (limit.isascii() and limit.isdecimal() and 1 <= len(limit) <= 3 and int(limit) > 0):
            runtime.log("单段直行上限须为 1 至 999 秒的整数。")
            return False
        directory = None
        if opts.get("auto_radiant_screenshot") is True:
            try:
                path = str(opts.get("radiant_screenshot_dir") or "").strip()
                directory = radiant_screenshot_dir(path or "screenshots/insect")
            except (OSError, RuntimeError, ValueError) as exc:
                runtime.log(f"焕彩截图目录无效，本次不保存截图：{exc}")
        return BugPatrol(
            runtime, screenshot_dir=directory, straight_seconds=int(limit),
            auto_eat=opts.get("auto_eat", True) is True,
            record_harvest=opts.get("record_harvest", True) is True,
        ).run()
