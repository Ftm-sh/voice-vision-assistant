# gesture_controller/core/executor.py
# Executes voice and gesture commands.
# authors : fateme, amir shamani
from __future__ import annotations

import time
from typing import Callable, Optional

import pyautogui

from .state import AppState, ControlMode
from .config import VOICE_COMMAND_COOLDOWN, VOLUME_STEP_DB
from ..voice.commands import match_voice_command
from ..hand.gestures import GestureController
from ..utils.volume import change_volume, toggle_mute


class CommandExecutor:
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
        self.gestures = GestureController(
            state, vol_iface, vmin, vmax, speaker, log_action
        )

    # -------------------------------------------------------------------------
    # Voice entry point — called from VoiceListener thread
    # -------------------------------------------------------------------------

    def run_voice(self, text: str, detected_lang: str) -> None:
        """Process a recognised voice utterance (thread-safe)."""
        if not text or len(text.strip()) < 2:
            return
        
        with self.state.lock:
            self.state.last_voice_heard = text

        print(f"[Voice] heard: {text!r}  lang={detected_lang}")
        
        action = match_voice_command(text, detected_lang)

        print(f"[DEBUG] matched={action}")

        # Primary match
        
        # Fallback to other language
        if not action:
            alt_lang = "fa" if detected_lang == "en" else "en"
            action = match_voice_command(text, alt_lang)
        if not action:
            print(f"[Voice] no command matched for: {text!r}")
            with self.state.lock:
                self.state.last_voice_label = "?"
            return

        # Per-command cooldown (thread-safe read + write under lock)
        now = time.monotonic()
        with self.state.lock:
            last = self.state.voice_cooldowns.get(action, 0.0)
            if now - last < VOICE_COMMAND_COOLDOWN:
                return
            self.state.voice_cooldowns[action] = now

        label = self._dispatch(action)
        if label:
            with self.state.lock:
                self.state.last_voice_label = label
            self.log(f"VOICE: {label}")

    # -------------------------------------------------------------------------
    # Action dispatcher
    # -------------------------------------------------------------------------

    def _dispatch(self, action: str) -> Optional[str]:
        lang = self.state.user_lang

        if action == "hand_mode":
            self._switch_mode(ControlMode.HAND)
            self.speaker.say("Hand mode" if lang == "en" else "حالت دستی")
            return "HAND MODE"

        if action == "voice_mode":
            self._switch_mode(ControlMode.VOICE)
            self.speaker.say("Voice mode" if lang == "en" else "حالت صوتی")
            return "VOICE MODE"

        if action == "next_slide":
            pyautogui.press("right")
            return "NEXT SLIDE"

        if action == "prev_slide":
            pyautogui.press("left")
            return "PREV SLIDE"

        if action == "volume_up":
            pct = change_volume(self.vol, self.vmin, self.vmax, VOLUME_STEP_DB)
            return f"VOL {pct}%"

        if action == "volume_down":
            pct = change_volume(self.vol, self.vmin, self.vmax, -VOLUME_STEP_DB)
            return f"VOL {pct}%"

        if action == "screenshot":
            with self.state.lock:
                frame = self.state.frame
            if frame is not None:
                self.gestures._save_shot(frame)
            return "SCREENSHOT"

        if action == "play_pause":
            pyautogui.press("playpause")
            return "PLAY/PAUSE"

        if action == "mute":
            toggle_mute(self.vol)
            return "MUTE"

        if action == "scroll_up":
            pyautogui.scroll(3)
            return "SCROLL UP"

        if action == "scroll_down":
            pyautogui.scroll(-3)
            return "SCROLL DOWN"

        if action == "mouse_mode":
            with self.state.lock:
                self.state.mouse_control_enabled = True
                self.state.mouse_mode = True
            self.speaker.say("Mouse mode" if lang == "en" else "حالت ماوس")
            return "MOUSE MODE"

        if action == "exit":
            with self.state.lock:
                self.state.exit_requested = True
            return "EXIT"

        return None

    # -------------------------------------------------------------------------
    # Mode switching (single authoritative path, always under lock)
    # -------------------------------------------------------------------------

    def _switch_mode(self, mode: ControlMode) -> None:
        """Switch control mode — always goes through here for consistency."""
        with self.state.lock:
            self.state.mode = mode
            if mode == ControlMode.HAND:
                # Reset mouse state when going back to hand mode
                self.state.mouse_mode = False
                self.state.mouse_control_enabled = False
                self.state.smooth_mouse = None
                self.state.fist_hold_start = None
        print(f"[Mode] switched to {mode.value}")
