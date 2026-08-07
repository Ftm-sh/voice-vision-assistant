# gesture_controller/__main__.py
# Main entry point.  Run with:
#   python -m gesture_controller
# or after package install:
#   gesture-controller
#
# Flow:
#   1. Parse arguments
#   2. Speaker enrollment / profile loading
#   3. Start VoiceListener
#   4. Camera main loop
#authors : fateme,amir shamani
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .core.config import CAM_HEIGHT, CAM_WIDTH, SPEAKER_SIMILARITY_THRESHOLD
from .core.executor import CommandExecutor
from .core.state import AppState, ControlMode
from .hand.tracker import HandTracker
from .utils.hud import draw_hud
from .utils.volume import init_volume
from .voice.listener import VoiceListener
from .voice.speaker_id import ProfileManager, SpeakerEnroller, SpeakerVerifier
from .voice.tts import SpeechWorker


# ---------------------------------------------------------------------------
# Speaker setup
# ---------------------------------------------------------------------------

def setup_speaker(args, speaker: SpeechWorker) -> SpeakerVerifier | None:
    """
    Three modes:
      --no-speaker-lock     Accept all voices
      --speaker-profile X   Load saved profile X
      (default)             Interactive enrollment
    """
    if args.no_speaker_lock:
        print("[Setup] Speaker lock disabled — all voices accepted")
        return None

    profiles = ProfileManager.list_profiles()

    # --- Load from named profile -------------------------------------------
    if args.speaker_profile:
        name = args.speaker_profile
        if name not in profiles:
            avail = profiles or ["(none)"]
            print(f"[Setup] Profile '{name}' not found. Available: {avail}")
            sys.exit(1)
        verifier = ProfileManager.load(name, threshold=args.speaker_threshold)
        print(f"[Setup] Profile '{name}' loaded (threshold={verifier.threshold:.2f})")
        speaker.say(f"Profile {name} loaded")
        return verifier

    # --- Choose from existing profiles ------------------------------------
    if profiles:
        print("\nAvailable speaker profiles:")
        for i, p in enumerate(profiles, 1):
            print(f"  {i}. {p}")
        print("  n. New enrollment")
        choice = input("Select (number or n): ").strip().lower()
        if choice != "n":
            try:
                idx  = int(choice) - 1
                name = profiles[idx]
                verifier = ProfileManager.load(name, threshold=args.speaker_threshold)
                print(f"[Setup] Profile '{name}' loaded")
                return verifier
            except (ValueError, IndexError):
                print("[Setup] Invalid choice — starting new enrollment")

    # --- New enrollment ---------------------------------------------------
    speaker_name = input("Speaker name (e.g. teacher): ").strip() or "user"
    enroller     = SpeakerEnroller(speaker_name)

    def status(msg: str) -> None:
        print(msg)
        speaker.say(msg)

    print("\n" + "=" * 55)
    print("Voice Enrollment Guide:")
    print("  - Speak in a reasonably quiet environment")
    print("  - You'll be asked to say each command phrase one at a time")
    print("    (e.g. 'next slide', 'بعدی', 'volume up', ...)")
    print("  - Say it naturally, as you would when using the app")
    print("  - If it's not recognised, you'll be asked to repeat it")
    print("=" * 55 + "\n")

    try:
        profile = enroller.enroll(on_status=status, num_utterances=args.enroll_count)
    except RuntimeError as exc:
        print(f"[Setup] Enrollment failed: {exc}")
        sys.exit(1)

    verifier = SpeakerVerifier(profile, threshold=args.speaker_threshold)

    save = input("\nSave profile? (y/n): ").strip().lower()
    if save == "y":
        path = verifier.save_profile()
        print(f"[Setup] Saved: {path}")

    return verifier


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gesture & Voice Controller — hand and voice control with speaker verification"
    )
    p.add_argument("--camera", type=int, default=0,
                   help="Camera index (default: 0)")
    p.add_argument("--lang", choices=["en", "fa"], default="en",
                   help="Interface language (default: en)")
    p.add_argument("--mode", choices=["hand", "voice"], default="hand",
                   help="Initial control mode (default: hand)")

    g = p.add_argument_group("Speaker Verification")
    g.add_argument("--no-speaker-lock", action="store_true",
                   help="Accept all voices (disable speaker filter)")
    g.add_argument("--speaker-profile", type=str, default=None,
                   help="Name of a saved profile to load directly")
    g.add_argument("--speaker-threshold", type=float,
                   default=SPEAKER_SIMILARITY_THRESHOLD,
                   help=f"Cosine similarity threshold 0..1 (default {SPEAKER_SIMILARITY_THRESHOLD})")
    g.add_argument("--enroll-count", type=int, default=None,
                   help="Limit guided enrollment to the first N phrases "
                        "(default: all 13 commands x 2 languages = 26 phrases)")

    p.add_argument("--relaxed-hand", action="store_true",
                   help="Disable skin-colour filter (use if hand not detected)")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args    = parse_args()
    state   = AppState()
    speaker = SpeechWorker()
    state.user_lang = args.lang

    def log_action(label: str) -> None:
        # Safe for all encodings: only ASCII in log labels
        print(f"[Action] {label}")
        with state.lock:
            state.action_log.append(label)

    # --- Volume interface --------------------------------------------------
    try:
        vol_iface, vmin, vmax = init_volume()
    except Exception as exc:
        print(f"[Warning] Volume control unavailable: {exc}")
        vol_iface, vmin, vmax = None, -65.0, 0.0

    executor = CommandExecutor(state, vol_iface, vmin, vmax, speaker, log_action)

    # --- Speaker verification setup ---------------------------------------
    verifier = setup_speaker(args, speaker)
    if verifier:
        state.speaker_lock_enabled = True
        state.active_speaker_name  = verifier.profile_name
        print(f"[Setup] Speaker lock ON: '{verifier.profile_name}' "
              f"(threshold={verifier.threshold:.2f})")
    else:
        state.speaker_lock_enabled = False
        state.active_speaker_name  = "ALL"

    # --- Voice listener ---------------------------------------------------
    listener = VoiceListener(
        on_command=executor.run_voice,
        verifier=verifier,
        user_lang=args.lang,
        speaker=speaker,
    )

    # --- Initial mode -----------------------------------------------------
    state.mode = ControlMode.VOICE if args.mode == "voice" else ControlMode.HAND
    mode_msg   = "Voice mode ready" if state.mode == ControlMode.VOICE else "Hand mode ready"
    print(f"[Setup] {mode_msg}")
    speaker.say(mode_msg)

    listener.start()

    # --- Camera -----------------------------------------------------------
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if not cap.isOpened():
        print(f"[Error] Cannot open camera {args.camera}")
        return 1

    try:
        hands = HandTracker(
            max_num_hands=1,
            strict_filter=not args.relaxed_hand,
        )
    except Exception as exc:
        print(f"[Error] MediaPipe init failed: {exc}")
        cap.release()
        return 1

    window = "Gesture & Voice Controller"
    print("\nRunning...  ESC=quit  H=hand  V=voice  M=mouse  S=shot  L=speaker-lock")
    if verifier:
        print(f"  Speaker filter: ON — only '{verifier.profile_name}' accepted")
    else:
        print("  Speaker filter: OFF — all voices accepted")

    try:
        while True:
            # --- Check exit flag -----------------------------------------
            with state.lock:
                if state.exit_requested:
                    break

            # --- Capture frame -------------------------------------------
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)

            # Store a copy for voice-triggered screenshot (written under lock)
            with state.lock:
                state.frame = frame.copy()

            # --- Hand tracking -------------------------------------------
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb, frame)

            gesture_action = "-"
            hand_detected  = bool(res.multi_hand_landmarks)

            with state.lock:
                current_mode = state.mode

            if current_mode == ControlMode.HAND and hand_detected:
                hand = res.multi_hand_landmarks[0]
                hands.draw(frame, hand)
                try:
                    gesture_action = executor.gestures.process(hand.landmark, frame)
                except Exception as exc:
                    gesture_action = "ERR"
                    print(f"[Gesture] error: {exc}")

            if current_mode == ControlMode.HAND and not hand_detected:
                with state.lock:
                    state.fist_hold_start = None
                cv2.putText(
                    frame, "No valid hand detected",
                    (12, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 255), 2
                )

            # --- HUD -----------------------------------------------------
            spk_score    = listener.last_score
            spk_rejected = listener.last_rejected
            draw_hud(frame, state, gesture_action, spk_score, spk_rejected)

            cv2.imshow(window, frame)

            # --- Keyboard shortcuts --------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                          # ESC
                break
            elif key in (ord("h"), ord("H")):
                executor.gestures._set_mode(ControlMode.HAND)
                log_action("KEY -> HAND")
            elif key in (ord("v"), ord("V")):
                executor.gestures._set_mode(ControlMode.VOICE)
                log_action("KEY -> VOICE")
            elif key in (ord("m"), ord("M")):
                with state.lock:
                    state.mouse_control_enabled = not state.mouse_control_enabled
                    on = state.mouse_control_enabled
                log_action("MOUSE " + ("ON" if on else "OFF"))
            elif key in (ord("s"), ord("S")):
                executor.gestures._save_shot(frame)
                log_action("KEY -> SHOT")
            elif key in (ord("l"), ord("L")):
                with state.lock:
                    state.speaker_lock_enabled = not state.speaker_lock_enabled
                    new_state = state.speaker_lock_enabled
                if new_state and verifier:
                    listener.set_verifier(verifier)
                    log_action("SPK LOCK ON")
                else:
                    listener.set_verifier(None)
                    log_action("SPK LOCK OFF")

    except KeyboardInterrupt:
        print("\n[Main] KeyboardInterrupt — shutting down")
    finally:
        with state.lock:
            state.exit_requested = True
        listener.stop()
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        speaker.say("Goodbye")
        speaker.stop(timeout=2.0)

    print("[Main] Exit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())