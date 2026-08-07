# gesture_controller/core/state.py
# Shared application state — single instance passed between all modules.
# authors : fateme , amir shamani
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class ControlMode(str, Enum):
    HAND  = "HAND"
    VOICE = "VOICE"


@dataclass
class AppState:
    # --- Current mode --------------------------------------------------------
    mode: ControlMode = ControlMode.HAND
    user_lang: str = "en"
    exit_requested: bool = False

    # --- Gesture -------------------------------------------------------------
    last_gesture_action: float = 0.0
    gesture_cooldowns: dict = field(default_factory=dict)
    screenshot_armed: bool = True
    fist_hold_start: Optional[float] = None

    # --- Mouse ---------------------------------------------------------------
    mouse_mode: bool = False
    mouse_control_enabled: bool = False
    smooth_mouse: Optional[tuple[float, float]] = None
    x_hist: deque = field(default_factory=lambda: deque(maxlen=10))
    y_hist: deque = field(default_factory=lambda: deque(maxlen=10))

    # --- Voice ---------------------------------------------------------------
    voice_cooldowns: dict = field(default_factory=dict)
    last_voice_label: str = "-"
    last_voice_heard: str = "-"

    # --- Speaker lock --------------------------------------------------------
    # When True only commands from the enrolled speaker are executed.
    speaker_lock_enabled: bool = True
    active_speaker_name: str = "-"

    # --- Action log ----------------------------------------------------------
    action_log: deque = field(default_factory=lambda: deque(maxlen=5))

    # --- Current camera frame ------------------------------------------------
    frame: Optional[np.ndarray] = None

    # --- Thread-safety lock --------------------------------------------------
    # All fields above must be accessed under this lock (except frame which
    # is guarded separately via copy-on-write semantics in the main loop).
    lock: threading.Lock = field(default_factory=threading.Lock)
