# gesture_controller/utils/hud.py
# Draws the heads-up display (HUD) onto the camera frame.
#
# Persian text is NOT rendered with cv2.putText (OpenCV does not support
# right-to-left / Arabic glyph shaping and prints garbage boxes).
# All user-visible strings are in ASCII/Latin so they render correctly on
# any platform without extra font dependencies.
#authors : fateme, amir shamani
from __future__ import annotations

import cv2
import numpy as np

from ..core.state import AppState, ControlMode


# ---------------------------------------------------------------------------
# Help line constants (ASCII only — no RTL)
# ---------------------------------------------------------------------------

HUD_HELP_LINES = [
    "Thumb-UP: voice mode  |  Thumb-DOWN: hand mode",
    "Pinch+index: volume   |  M key: mouse",
    "2 fingers: screenshot |  5 fingers: play/pause",
    "Shaka: mute           |  Fist 2s: exit",
    "Swipe <->: slides     |  Swipe up/dn: scroll",
    "ESC: quit  H: hand  V: voice  S: screenshot  L: spk-lock",
]


# ---------------------------------------------------------------------------
# Main draw function
# ---------------------------------------------------------------------------

def draw_hud(
    frame: np.ndarray,
    state: AppState,
    gesture_action: str,
    speaker_score: float = 0.0,
    speaker_rejected: bool = False,
) -> None:
    h, w, _ = frame.shape

    with state.lock:
        mode       = state.mode.value
        voice_lbl  = state.last_voice_label
        heard      = state.last_voice_heard
        log        = list(state.action_log)
        spk_name   = state.active_speaker_name
        spk_locked = state.speaker_lock_enabled

    # --- Top bar (mode indicator) -------------------------------------------
    bar_color = (0, 255, 120) if mode == "HAND" else (0, 220, 255)
    cv2.rectangle(frame, (0, 0), (w, 28), (30, 30, 30), -1)
    cv2.putText(
        frame, f"MODE: {mode}",
        (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bar_color, 2
    )

    # --- Gesture label -------------------------------------------------------
    cv2.putText(
        frame, f"GESTURE: {gesture_action}",
        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
    )

    # --- Last voice command --------------------------------------------------
    cv2.putText(
        frame, f"VOICE: {voice_lbl}",
        (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2
    )

    # --- Last heard text (ASCII-safe truncation) -----------------------------
    if heard and heard != "-":
        # Replace non-ASCII chars with '?' so cv2.putText doesn't crash
        safe = "".join(c if ord(c) < 128 else "?" for c in heard)
        short = safe[:33] + "..." if len(safe) > 36 else safe
        cv2.putText(
            frame, f"HEARD: {short}",
            (12, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 120), 1
        )

    # --- Speaker lock indicator ---------------------------------------------
    if spk_locked:
        bar_c = (0, 200, 80) if not speaker_rejected else (0, 60, 200)
        bar_w = int(speaker_score * 120)
        cv2.rectangle(frame, (12, 112), (132, 126), (60, 60, 60), -1)
        cv2.rectangle(frame, (12, 112), (12 + bar_w, 126), bar_c, -1)
        ok    = "OK" if not speaker_rejected else "REJECT"
        label = f"SPK [{spk_name[:10]}] {ok} {speaker_score:.2f}"
        cv2.putText(
            frame, label,
            (138, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.38, bar_c, 1
        )
    else:
        cv2.putText(
            frame, "SPK: OFF (all voices)",
            (12, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1
        )

    # --- Help lines at bottom -----------------------------------------------
    y0 = h - 20 - len(HUD_HELP_LINES) * 18
    for i, line in enumerate(HUD_HELP_LINES):
        cv2.putText(
            frame, line,
            (10, y0 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1
        )

    # --- Action log (right side) --------------------------------------------
    for i, entry in enumerate(reversed(log)):
        safe_entry = "".join(c if ord(c) < 128 else "?" for c in entry)
        cv2.putText(
            frame, safe_entry,
            (w - 290, 30 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 255, 180), 1
        )
