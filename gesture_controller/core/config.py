# gesture_controller/core/config.py
# All project constants in one place
# authors : fateme, amir shamani

from pathlib import Path

# --- Paths -------------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent.parent
SHOTS_DIR   = BASE_DIR / "shots"
MODELS_DIR  = BASE_DIR / "models"
PROFILE_DIR = BASE_DIR / "speaker_profiles"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

# --- Camera ------------------------------------------------------------------
CAM_WIDTH  = 640
CAM_HEIGHT = 480

# --- Hand detection quality -------------------------------------------------
HAND_DETECT_CONFIDENCE = 0.75
HAND_TRACK_CONFIDENCE  = 0.65
HAND_MIN_HANDEDNESS    = 0.65
HAND_MIN_SKIN_RATIO    = 0.08
HAND_MAX_PINK_RATIO    = 0.50
HAND_MIN_VISIBILITY    = 0.40
HAND_CONFIRM_FRAMES    = 2
HAND_MAX_BOX_FRAC      = 0.55

# --- Gesture -----------------------------------------------------------------
GESTURE_COOLDOWN      = 0.40
GESTURE_STABLE_FRAMES = 3
SWIPE_THRESHOLD_PX    = 90
PINCH_NEAR, PINCH_FAR = 30, 120
# FIX: was 2.0. A relaxed or resting hand (e.g. lowering the arm after a
# swipe, or just pausing near the camera edge) can easily satisfy the fist
# condition for a second or two without the user intending to make a fist
# at all. At 2.0s this was enough to accidentally close the entire program
# with NO confirmation step — reported as the app "crashing" during normal
# hand-mode use. 3.5s gives a real, deliberate held fist time to register
# while making accidental triggers from a brief resting pose much less
# likely. Combined with the stricter fold detection in gestures.py, this
# should only fire on an intentional, fully-closed fist held still.
FIST_HOLD_SECONDS     = 3.5

# --- Mouse -------------------------------------------------------------------
MOUSE_SMOOTH      = 0.25
MOUSE_EDGE_MARGIN = 60

# --- Voice -------------------------------------------------------------------
VOLUME_STEP_DB         = 4.0
VOICE_COMMAND_COOLDOWN = 0.50
VOICE_PHRASE_LIMIT     = 6
VOICE_LISTEN_TIMEOUT   = 8

# Minimum fuzzy-match score for voice command acceptance.
# Raised from 0.55 → 0.65 to reduce false positives.
VOICE_MATCH_THRESHOLD  = 0.65

# --- Speaker Verification ---------------------------------------------------
# FIX: was 8. That was sized for the old free-form "say a long sentence"
# enrollment. The new guided enrollment asks for short command phrases
# ("next slide", "بعدی", "volume up"...), so 8s meant waiting through most
# of a long timeout window after every single short phrase. 4s is enough
# for any of the command phrases while keeping enrollment fast.
ENROLL_DURATION_SEC          = 4
# FIX: was 3. With guided enrollment (see speaker_id.py), this number meant
# only the FIRST 3 of the 26 command phrases (13 commands x 2 languages)
# ever got a real recorded sample — every other command's verification had
# nothing to compare against for that specific phrase, which is almost
# certainly why some commands were recognised reliably and others weren't.
# None means "use every phrase in the guided list" (recommended). Set a
# specific number only if you want a quicker, partial enrollment.
ENROLL_NUM_UTTERANCES        = None
# FIX (round 2): was 0.92. That value was tuned against a CLEAN, close-mic
# test signal and correctly rejected impostors there — but realistic testing
# with classroom background noise and normal speaking distance from the mic
# (not pressed right up against it) showed the ENROLLED speaker's own score
# regularly drops to 0.90-0.93 and below, well under 0.92. Since listener.py
# rejects silently (no console message) when speaker verification fails,
# this looked indistinguishable from "the command wasn't recognised" —
# which is almost certainly what's behind reports like "only 2 commands
# ever work": most utterances ARE being said and WOULD be recognised by
# commands.py, but never even reach it because verify() rejected the audio
# first.
#
# 0.88 keeps the same separation from a *different* speaker at close range
# (impostor scores stay in the 0.78-0.86 band in testing) while no longer
# rejecting the real speaker at normal classroom distance/noise. It will
# NOT fully cover the extreme case of the speaker being far from the mic in
# a very loud room — no MFCC+cosine system without a learned embedding model
# (e.g. ECAPA-TDNN/x-vector) can reliably do that. For best results: keep
# the microphone within roughly 1-1.5 m of the speaker, or use a clip-on/
# headset mic instead of relying on a laptop's built-in mic across a room.
#
# If you still see real commands silently dropped, check the console for
# "[VoiceListener] speaker rejected (score=...)" — this version adds that
# message back so rejections are visible instead of silent. Lower toward
# 0.84 if the correct speaker is still rejected too often; raise toward
# 0.90 if other people's voices start being accepted.
SPEAKER_SIMILARITY_THRESHOLD = 0.88
AUDIO_FRAME_SR  = 16000
AUDIO_N_MFCC    = 40
AUDIO_HOP_LENGTH = 512