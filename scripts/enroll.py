#!/usr/bin/env python
"""
scripts/enroll.py
Standalone speaker enrollment tool.
Usage: python scripts/enroll.py --name teacher --samples 5
authors : fateme, amir shamani
"""
import argparse
import sys
from pathlib import Path

# Allow running from repo root without install
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gesture_controller.voice.speaker_id import SpeakerEnroller, SpeakerVerifier
from gesture_controller.voice.tts import SpeechWorker


def main() -> None:
    p = argparse.ArgumentParser(description="Speaker enrollment")
    p.add_argument("--name",    type=str, default="user",
                   help="Speaker name (used as profile filename)")
    p.add_argument("--samples", type=int, default=None,
                   help="Limit to the first N guided phrases (default: all "
                        "13 commands x 2 languages = 26 phrases)")
    p.add_argument("--duration", type=float, default=8.0,
                   help="Max seconds per utterance")
    p.add_argument("--threshold", type=float, default=0.70,
                   help="Verification threshold (0..1)")
    args = p.parse_args()

    speaker = SpeechWorker()
    enroller = SpeakerEnroller(args.name)

    def status(msg: str) -> None:
        print(msg)
        speaker.say(msg)

    sample_desc = f"{args.samples} phrases" if args.samples else "all command phrases"
    print(f"\nEnrolling '{args.name}' with {sample_desc} (English + Persian)")
    print("=" * 50)

    try:
        profile = enroller.enroll(
            on_status=status,
            num_utterances=args.samples,
            duration=args.duration,
        )
    except RuntimeError as exc:
        print(f"[!] Enrollment failed: {exc}")
        sys.exit(1)

    verifier = SpeakerVerifier(profile, threshold=args.threshold)
    path = verifier.save_profile()
    print(f"\nProfile saved to: {path}")
    print(f"Use with: --speaker-profile {args.name}")

    speaker.stop()


if __name__ == "__main__":
    main()