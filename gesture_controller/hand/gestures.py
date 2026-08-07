# gesture_controller/hand/gestures.py
# Gesture recognition and hand controller.
# authors : fateme, amir shamani
from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Callable, Optional

import cv2
import numpy as np
import pyautogui
from PIL import Image

from ..core.config import (
    FIST_HOLD_SECONDS,
    GESTURE_COOLDOWN,
    GESTURE_STABLE_FRAMES,
    MOUSE_EDGE_MARGIN,
    MOUSE_SMOOTH,
    PINCH_FAR,
    PINCH_NEAR,
    SHOTS_DIR,
    SWIPE_THRESHOLD_PX,
    VOLUME_STEP_DB,
)
from ..core.state import AppState, ControlMode
from .tracker import _lm_float

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0.02


# ---------------------------------------------------------------------------
# Palm helpers
# ---------------------------------------------------------------------------

def _palm_size(lm) -> float:
    return float(np.hypot(
        _lm_float(lm, 0, "x") - _lm_float(lm, 9, "x"),
        _lm_float(lm, 0, "y") - _lm_float(lm, 9, "y"),
    ))


def finger_up(lm, tip: int, pip: int, threshold_ratio: float = 0.50) -> bool:
    """Return True if finger is extended (tip above pip by threshold*palm)."""
    palm = _palm_size(lm)
    return (_lm_float(lm, pip, "y") - _lm_float(lm, tip, "y")) > (palm * threshold_ratio)


def thumb_direction(lm) -> tuple[bool, bool]:
    """Return (thumb_up, thumb_down)."""
    tip_y   = _lm_float(lm, 4, "y")
    ip_y    = _lm_float(lm, 3, "y")
    mcp_y   = _lm_float(lm, 2, "y")
    wrist_y = _lm_float(lm, 0, "y")
    palm    = _palm_size(lm)
    margin  = palm * 0.35
    up   = (ip_y - tip_y) > margin and tip_y < wrist_y
    down = (tip_y - mcp_y) > margin
    return up, down


def hand_metrics(lm, w: int, h: int) -> dict:
    palm = _palm_size(lm)
    thumb_up, thumb_down = thumb_direction(lm)
    index_up  = finger_up(lm, 8,  6)
    middle_up = finger_up(lm, 12, 10)
    ring_up   = finger_up(lm, 16, 14)
    pinky_up  = finger_up(lm, 20, 18)

    x_thumb   = int(_lm_float(lm, 4, "x") * w)
    y_thumb   = int(_lm_float(lm, 4, "y") * h)
    x_index   = int(_lm_float(lm, 8, "x") * w)
    y_index   = int(_lm_float(lm, 8, "y") * h)
    pinch_dist = float(np.hypot(x_index - x_thumb, y_index - y_thumb))
    palm_x    = int(_lm_float(lm, 9, "x") * w)
    palm_y    = int(_lm_float(lm, 9, "y") * h)

    two_up     = index_up and middle_up and not ring_up and not pinky_up
    only_index = index_up and not middle_up and not ring_up and not pinky_up
    five_up    = index_up and middle_up and ring_up and pinky_up

    # FIX: was `< palm * 0.20` for all four fingers — a loosely relaxed hand
    # (fingers slightly curled, not an intentional fist) can satisfy this
    # easily, especially while transitioning between gestures or lowering
    # the hand. Tightened to 0.10: the fingertip must end up clearly BELOW
    # (or at most barely above) the pip joint, which only happens with an
    # actual closed fist, not a relaxed hand.
    folded = sum(
        1 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
        if (_lm_float(lm, pip, "y") - _lm_float(lm, tip, "y")) < palm * 0.10
    )
    thumb_folded = (_lm_float(lm, 4, "y") - _lm_float(lm, 3, "y")) > -(palm * 0.15)
    fist  = folded >= 4 and thumb_folded
    shaka = pinky_up and thumb_up and not index_up and not middle_up and not ring_up

    return dict(
        thumb_up=thumb_up, thumb_down=thumb_down,
        index_up=index_up, middle_up=middle_up, ring_up=ring_up, pinky_up=pinky_up,
        pinch_dist=pinch_dist, palm_x=palm_x, palm_y=palm_y,
        index_tip=(x_index, y_index),
        two_up=two_up, only_index=only_index, five_up=five_up,
        fist=fist, shaka=shaka, palm_size=palm,
    )


# ---------------------------------------------------------------------------
# Gesture controller
# ---------------------------------------------------------------------------

class GestureController:
    def __init__(
        self,
        state: AppState,
        vol_iface,
        vmin: float,
        vmax: float,
        speaker,
        log_action: Callable[[str], None],
    ) -> None:
        self.state   = state
        self.vol     = vol_iface
        self.vmin    = vmin
        self.vmax    = vmax
        self.speaker = speaker
        self.log     = log_action
        self._stable: dict[str, int] = defaultdict(int)

        # Local copies of swipe histories (not shared — only used on main thread)
        self._x_hist: deque = deque(maxlen=10)
        self._y_hist: deque = deque(maxlen=10)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _gesture_stable(self, key: str, active: bool) -> bool:
        self._stable[key] = (self._stable[key] + 1) if active else 0
        return self._stable[key] >= GESTURE_STABLE_FRAMES

    def can_act(self, key: str, cooldown: float = GESTURE_COOLDOWN) -> bool:
        """Check and record a cooldown timestamp (main-thread only — no lock needed)."""
        now = time.monotonic()
        # gesture_cooldowns is only accessed from the main thread, no lock needed
        if now - self.state.gesture_cooldowns.get(key, 0.0) < cooldown:
            return False
        self.state.gesture_cooldowns[key] = now
        return True

    def _set_mode(self, mode: ControlMode) -> None:
        """Mode switch entry point used by keyboard shortcuts and gestures."""
        with self.state.lock:
            self.state.mode = mode
            if mode == ControlMode.HAND:
                self.state.mouse_mode = False
                self.state.mouse_control_enabled = False
                self.state.smooth_mouse = None
                self.state.fist_hold_start = None
        print(f"[Mode] switched to {mode.value}")

    # -------------------------------------------------------------------------
    # Main processing loop (called from main thread every frame)
    # -------------------------------------------------------------------------

    def process(self, lm, frame: np.ndarray) -> str:
        h, w, _ = frame.shape
        g    = hand_metrics(lm, w, h)
        lang = self.state.user_lang

        # --- Mode switch via thumb gesture -----------------------------------
        if self._gesture_stable("tv", g["thumb_up"] and not g["index_up"]) \
                and self.can_act("mode_sw", 1.2):
            self._set_mode(ControlMode.VOICE)
            self.speaker.say("Voice mode" if lang == "en" else "حالت صوتی")
            return "SWITCH -> VOICE"

        if self._gesture_stable("th", g["thumb_down"] and not g["index_up"]) \
                and self.can_act("mode_sw", 1.2):
            self._set_mode(ControlMode.HAND)
            self.speaker.say("Hand mode" if lang == "en" else "حالت دستی")
            return "SWITCH -> HAND"

        # --- Read mouse flag under lock (written by voice thread) ------------
        with self.state.lock:
            mouse_enabled = self.state.mouse_control_enabled

        # --- Pinch volume (index only, mouse off) ----------------------------
        if g["only_index"] and not mouse_enabled and g["pinch_dist"] < PINCH_FAR:
            from ..utils.volume import set_volume_level
            level = float(np.interp(
                g["pinch_dist"], [PINCH_NEAR, PINCH_FAR], [self.vmin, self.vmax]
            ))
            pct = set_volume_level(self.vol, self.vmin, self.vmax, level)
            self._draw_vol_bar(frame, pct)
            return f"VOLUME {pct}%"

        # --- Mouse control ---------------------------------------------------
        if mouse_enabled and g["only_index"] and g["pinch_dist"] >= PINCH_FAR:
            with self.state.lock:
                self.state.mouse_mode = True
            self._move_mouse(g["index_tip"], w, h)
            return "MOUSE"

        if not g["only_index"]:
            with self.state.lock:
                self.state.mouse_mode = False

        # --- Play / Pause ----------------------------------------------------
        if self._gesture_stable("fu", g["five_up"]) and self.can_act("play_pause"):
            pyautogui.press("playpause")
            self.log("PLAY/PAUSE")
            return "PLAY/PAUSE"

        # --- Screenshot ------------------------------------------------------
        with self.state.lock:
            shot_armed = self.state.screenshot_armed
        if self._gesture_stable("two", g["two_up"]) and shot_armed and self.can_act("shot"):
            self._save_shot(frame)
            with self.state.lock:
                self.state.screenshot_armed = False
            return "SCREENSHOT"
        if not g["two_up"]:
            with self.state.lock:
                self.state.screenshot_armed = True

        # --- Mute (Shaka) ----------------------------------------------------
        if self._gesture_stable("shaka", g["shaka"]) and self.can_act("mute"):
            from ..utils.volume import toggle_mute
            muted = toggle_mute(self.vol)
            label = "MUTE ON" if muted else "MUTE OFF"
            self.log(label)
            return label

        # --- Fist — exit after hold -----------------------------------------
        if g["fist"]:
            now = time.monotonic()
            with self.state.lock:
                is_new_hold = self.state.fist_hold_start is None
                if is_new_hold:
                    self.state.fist_hold_start = now
                hold_start = self.state.fist_hold_start
            if is_new_hold:
                # FIX: warn the user a fist was detected and the exit
                # countdown has started, so an accidental/relaxed fist can
                # be cancelled (just open the hand) before the program
                # actually closes with no further confirmation.
                lang = self.state.user_lang
                self.speaker.say(
                    "Hold fist to exit" if lang == "en" else "برای خروج مشت را نگه دارید"
                )
            held = now - hold_start
            if held >= FIST_HOLD_SECONDS and self.can_act("exit", 1.5):
                with self.state.lock:
                    self.state.exit_requested = True
                return "EXIT"
            remaining = max(0.0, FIST_HOLD_SECONDS - held)
            return f"EXIT HOLD {remaining:.1f}s"

        with self.state.lock:
            self.state.fist_hold_start = None

        # --- Horizontal swipe ------------------------------------------------
        self._x_hist.append(g["palm_x"])
        if len(self._x_hist) == self._x_hist.maxlen:
            dx = self._x_hist[-1] - self._x_hist[0]
            if dx > SWIPE_THRESHOLD_PX and self.can_act("swipe_h"):
                pyautogui.press("right")
                self._x_hist.clear()
                self.log("NEXT SLIDE")
                return "NEXT SLIDE"
            if dx < -SWIPE_THRESHOLD_PX and self.can_act("swipe_h"):
                pyautogui.press("left")
                self._x_hist.clear()
                self.log("PREV SLIDE")
                return "PREV SLIDE"

        # --- Vertical swipe --------------------------------------------------
        self._y_hist.append(g["palm_y"])
        if len(self._y_hist) == self._y_hist.maxlen:
            dy = self._y_hist[-1] - self._y_hist[0]
            if dy > SWIPE_THRESHOLD_PX and self.can_act("swipe_v"):
                pyautogui.scroll(-3)
                self._y_hist.clear()
                return "SCROLL DOWN"
            if dy < -SWIPE_THRESHOLD_PX and self.can_act("swipe_v"):
                pyautogui.scroll(3)
                self._y_hist.clear()
                return "SCROLL UP"

        return "-"

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _move_mouse(self, tip: tuple[int, int], w: int, h: int) -> None:
        sw, sh = pyautogui.size()
        m  = MOUSE_EDGE_MARGIN
        tx = np.interp(tip[0], [0, w], [m, sw - m])
        ty = np.interp(tip[1], [0, h], [m, sh - m])
        with self.state.lock:
            if self.state.smooth_mouse is None:
                self.state.smooth_mouse = (tx, ty)
            else:
                ox, oy = self.state.smooth_mouse
                tx = ox + (tx - ox) * MOUSE_SMOOTH
                ty = oy + (ty - oy) * MOUSE_SMOOTH
                self.state.smooth_mouse = (tx, ty)
        try:
            pyautogui.moveTo(int(tx), int(ty))
        except Exception as exc:
            self.log(f"MOUSE SKIP: {exc}")

    def _save_shot(self, frame: np.ndarray) -> None:
        SHOTS_DIR.mkdir(parents=True, exist_ok=True)
        path = SHOTS_DIR / f"shot_{int(time.time())}.png"
        try:
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path)
            self.log(f"SHOT -> {path.name}")
        except Exception as exc:
            self.log(f"SHOT FAIL: {exc}")

    @staticmethod
    def _draw_vol_bar(frame: np.ndarray, percent: int) -> None:
        bw = int(percent * 2)
        cv2.rectangle(frame, (20, 150), (220, 175), (60,  60,  60), -1)
        cv2.rectangle(frame, (20, 150), (20 + bw, 175), (0, 200, 80), -1)
        cv2.putText(
            frame, f"{percent}%", (230, 170),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )