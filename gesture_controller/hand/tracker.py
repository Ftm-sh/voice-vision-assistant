# gesture_controller/hand/tracker.py
# MediaPipe hand tracking — supports both legacy and Tasks-API backends.
# authors : fateme, amir shamani
from __future__ import annotations

from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.config import (
    HAND_DETECT_CONFIDENCE,
    HAND_TRACK_CONFIDENCE,
    HAND_MIN_HANDEDNESS,
    HAND_MIN_SKIN_RATIO,
    HAND_MAX_PINK_RATIO,
    HAND_MIN_VISIBILITY,
    HAND_CONFIRM_FRAMES,
    HAND_MAX_BOX_FRAC,
    HAND_MODEL_PATH,
    HAND_MODEL_URL,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


@dataclass
class _HandLandmarksWrap:
    landmark: list


@dataclass
class HandProcessResult:
    multi_hand_landmarks: Optional[list[_HandLandmarksWrap]] = None


# ---------------------------------------------------------------------------
# Landmark helpers
# ---------------------------------------------------------------------------

def _lm_float(lm, idx: int, attr: str, default: float = 0.5) -> float:
    v = getattr(lm[idx], attr, default)
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _normalize_landmarks(lm) -> list:
    from types import SimpleNamespace
    return [
        SimpleNamespace(
            x=_lm_float(lm, i, "x", 0.5),
            y=_lm_float(lm, i, "y", 0.5),
            z=_lm_float(lm, i, "z", 0.0),
            visibility=_lm_float(lm, i, "visibility", 1.0),
        )
        for i in range(21)
    ]


def draw_hand_landmarks(frame: np.ndarray, hand_landmarks: list) -> None:
    h, w, _ = frame.shape
    for i, j in HAND_CONNECTIONS:
        p1, p2 = hand_landmarks[i], hand_landmarks[j]
        cv2.line(
            frame,
            (int(p1.x * w), int(p1.y * h)),
            (int(p2.x * w), int(p2.y * h)),
            (0, 255, 0), 2
        )
    for lm in hand_landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 120, 255), -1)


# ---------------------------------------------------------------------------
# Quality filter
# ---------------------------------------------------------------------------

def _patch_around(frame: np.ndarray, x: int, y: int, r: int = 12) -> np.ndarray:
    h, w = frame.shape[:2]
    patch = frame[max(0, y-r):min(h, y+r), max(0, x-r):min(w, x+r)]
    return patch if patch.size else np.empty((0, 0, 3), dtype=frame.dtype)


def _color_ratios(patch: np.ndarray) -> tuple[float, float]:
    if patch.size == 0 or patch.shape[0] < 3 or patch.shape[1] < 3:
        return 0.0, 0.0
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    skin  = (
        (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
        (ycrcb[:, :, 2] >= 77)  & (ycrcb[:, :, 2] <= 127)
    ).mean()
    hsv   = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    pink  = (
        (hsv[:, :, 0] >= 135) & (hsv[:, :, 0] <= 175) &
        (hsv[:, :, 1] >= 45)  & (hsv[:, :, 2] >= 60)
    ).mean()
    return float(skin), float(pink)


def _hand_geometry_ok(lm, w: int, h: int) -> bool:
    xs = [_lm_float(lm, i, "x", 0.5) * w for i in range(21)]
    ys = [_lm_float(lm, i, "y", 0.5) * h for i in range(21)]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    if bw < 25 or bh < 25:
        return False
    if bw > w * HAND_MAX_BOX_FRAC or bh > h * HAND_MAX_BOX_FRAC:
        return False
    aspect = bw / max(bh, 1.0)
    if aspect > 2.4 or aspect < 0.30:
        return False
    vis = [_lm_float(lm, i, "visibility", 1.0) for i in range(21)]
    if float(np.mean(vis)) < HAND_MIN_VISIBILITY:
        return False
    palm   = np.hypot(
        _lm_float(lm, 0, "x") - _lm_float(lm, 9, "x"),
        _lm_float(lm, 0, "y") - _lm_float(lm, 9, "y"),
    )
    spread = np.hypot(
        _lm_float(lm, 4, "x") - _lm_float(lm, 20, "x"),
        _lm_float(lm, 4, "y") - _lm_float(lm, 20, "y"),
    )
    if palm < 0.03 or spread / max(palm, 1e-6) < 0.30:
        return False
    return True


class HandQualityFilter:
    def __init__(self, strict: bool = True) -> None:
        self.strict  = strict
        self._streak = 0
        self._armed  = False

    def reset(self) -> None:
        self._streak = 0
        self._armed  = False

    def accept(
        self,
        lm,
        frame_bgr: np.ndarray,
        handedness_score: Optional[float] = None,
    ) -> bool:
        if not _hand_geometry_ok(lm, frame_bgr.shape[1], frame_bgr.shape[0]):
            self._streak = 0
            return False
        if handedness_score is not None and handedness_score < HAND_MIN_HANDEDNESS:
            self._streak = 0
            return False
        if self.strict:
            skins, pinks = [], []
            for idx in (0, 5, 9, 13):
                cx = int(_lm_float(lm, idx, "x", 0.5) * frame_bgr.shape[1])
                cy = int(_lm_float(lm, idx, "y", 0.5) * frame_bgr.shape[0])
                s, p = _color_ratios(_patch_around(frame_bgr, cx, cy))
                skins.append(s)
                pinks.append(p)
            skin = float(np.mean(skins))
            pink = float(np.mean(pinks))
            if pink > HAND_MAX_PINK_RATIO and skin < HAND_MIN_SKIN_RATIO:
                self._streak = 0
                self._armed  = False
                return False
            if skin < HAND_MIN_SKIN_RATIO:
                self._streak = 0
                self._armed  = False
                return False
        self._streak += 1
        if self._streak >= HAND_CONFIRM_FRAMES:
            self._armed = True
            return True
        return self._armed and self._streak >= 1


# ---------------------------------------------------------------------------
# Main tracker
# ---------------------------------------------------------------------------

class HandTracker:
    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = HAND_DETECT_CONFIDENCE,
        min_tracking_confidence: float  = HAND_TRACK_CONFIDENCE,
        strict_filter: bool = True,
    ) -> None:
        self._backend    = "tasks"
        self._legacy     = None
        self._landmarker = None
        self._frame_ts   = 0
        self._filter     = HandQualityFilter(strict=strict_filter)

        import mediapipe as mp
        if hasattr(mp, "solutions"):
            self._backend = "legacy"
            mp_hands = mp.solutions.hands
            self._legacy = mp_hands.Hands(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._draw_legacy = mp.solutions.drawing_utils.draw_landmarks
            self._legacy_conn = mp_hands.HAND_CONNECTIONS
            return

        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        if not HAND_MODEL_PATH.is_file():
            self._download_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp

    def _download_model(self) -> None:
        import urllib.request
        print(f"[Tracker] Downloading hand model -> {HAND_MODEL_PATH}")
        HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print("[Tracker] Download complete")

    def process(
        self,
        rgb_frame: np.ndarray,
        bgr_frame: Optional[np.ndarray] = None,
    ) -> HandProcessResult:
        if bgr_frame is None:
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        if self._backend == "legacy":
            res = self._legacy.process(rgb_frame)
            if not res.multi_hand_landmarks:
                self._filter.reset()
                return HandProcessResult()
            best = self._pick(
                [h.landmark for h in res.multi_hand_landmarks],
                [None] * len(res.multi_hand_landmarks),
                bgr_frame,
            )
            return HandProcessResult(
                multi_hand_landmarks=[_HandLandmarksWrap(landmark=best)] if best else None
            )

        if not rgb_frame.flags["C_CONTIGUOUS"]:
            rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        self._frame_ts += 33
        result = self._landmarker.detect_for_video(mp_img, self._frame_ts)
        if not result.hand_landmarks:
            self._filter.reset()
            return HandProcessResult()

        scores = []
        if getattr(result, "handedness", None):
            for hd in result.handedness:
                try:
                    scores.append(float(hd[0].score))
                except Exception:
                    scores.append(None)
        else:
            scores = [None] * len(result.hand_landmarks)

        best = self._pick(result.hand_landmarks, scores, bgr_frame)
        return HandProcessResult(
            multi_hand_landmarks=[_HandLandmarksWrap(landmark=best)] if best else None
        )

    def _pick(self, lm_sets, scores, bgr) -> Optional[list]:
        candidates = []
        for i, lm in enumerate(lm_sets):
            s = scores[i] if i < len(scores) else None
            if self._filter.accept(lm, bgr, s):
                candidates.append((s if s is not None else 0.5, lm))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return _normalize_landmarks(candidates[0][1])

    def draw(self, frame: np.ndarray, hand) -> None:
        if self._backend == "legacy":
            self._draw_legacy(frame, hand, self._legacy_conn)
        else:
            draw_hand_landmarks(frame, hand.landmark)

    def close(self) -> None:
        if self._legacy:
            self._legacy.close()
        if self._landmarker:
            self._landmarker.close()
