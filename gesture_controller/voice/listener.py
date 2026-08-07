# gesture_controller/voice/listener.py
# VoiceListener — continuous audio capture in a background thread.
#
# Architecture:
#   - One persistent Microphone context (opened once in start())
#   - A single background thread runs the listen → verify → decode pipeline
#   - Speaker verifier can be swapped at runtime (set_verifier is thread-safe)
#   - Graceful shutdown via threading.Event
#authors : fateme, amir shamani
from __future__ import annotations

import re
import threading
import time
from typing import Callable, Optional

import speech_recognition as sr

from ..core.config import (
    AUDIO_FRAME_SR,
    VOICE_LISTEN_TIMEOUT,
    VOICE_PHRASE_LIMIT,
)
from .speaker_id import SpeakerVerifier


def detect_language(text: str) -> str:
    """Detect language from the *content* of a string (script-based)."""
    fa = len(re.findall(r"[\u0600-\u06ff]", text))
    en = len(re.findall(r"[a-zA-Z]", text))
    return "fa" if fa > en else "en"


class VoiceListener:
    """
    Background thread for speech recognition.

    Parameters
    ----------
    on_command(text, lang)
        Callback invoked when a verified command is recognised.
    verifier
        If None all voices are accepted.
    user_lang
        Preferred language: "fa" or "en".
    speaker
        SpeechWorker used to suppress listening while TTS is playing.
    """

    def __init__(
        self,
        on_command: Callable[[str, str], None],
        verifier: Optional[SpeakerVerifier] = None,
        user_lang: str = "en",
        speaker=None,
    ) -> None:
        self._recognizer = sr.Recognizer()
        self._recognizer.dynamic_energy_threshold = True
        self._recognizer.energy_threshold = max(200, self._recognizer.energy_threshold - 100)
        self._recognizer.pause_threshold = 0.6
        self._recognizer.non_speaking_duration = 0.4

        self._on_command = on_command
        self._user_lang  = user_lang
        self._speaker    = speaker

        # Verifier can be changed at runtime — protect with a lock
        self._verifier_lock = threading.Lock()
        self._verifier: Optional[SpeakerVerifier] = verifier

        self._stop   = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="VoiceListener"
        )

        # Public stats (read by main thread for HUD — stale reads are fine)
        self.last_score: float    = 0.0
        self.last_rejected: bool  = False

    # -------------------------------------------------------------------------
    # Control
    # -------------------------------------------------------------------------

    def start(self) -> None:
        """Calibrate ambient noise, then start the background thread."""
        try:
            with sr.Microphone(sample_rate=AUDIO_FRAME_SR) as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=1.0)
            print("[VoiceListener] ambient calibration done")
        except Exception as exc:
            print(f"[VoiceListener] calibration failed (non-fatal): {exc}")
        self._thread.start()

    def stop(self) -> None:
        """Signal the background thread to exit."""
        self._stop.set()

    def set_verifier(self, verifier: Optional[SpeakerVerifier]) -> None:
        """Swap the verifier at runtime (thread-safe)."""
        with self._verifier_lock:
            self._verifier = verifier

    # -------------------------------------------------------------------------
    # Background loop
    # -------------------------------------------------------------------------

    def _loop(self) -> None:
        # Import here (not at module scope) to avoid a circular import
        # between listener.py and commands.py.
        from .commands import match_voice_command

        while not self._stop.is_set():

            if self._speaker and self._speaker.is_speaking():
                time.sleep(0.15)
                continue

            audio = self._record_once()
            if audio is None:
                continue

            # --- 1) speaker verification (before wasting STT calls) ----------
            with self._verifier_lock:
                verifier = self._verifier

            if verifier is not None:
                accepted = verifier.verify(audio)
                self.last_score = verifier.last_score
                self.last_rejected = not accepted
                if not accepted:
                    # FIX: this used to "continue" silently. From the
                    # outside, a rejected speaker and an unrecognised
                    # command looked IDENTICAL (nothing printed either
                    # way), which made it impossible to tell whether a
                    # missed command was a speech-recognition problem or
                    # a speaker-verification problem. Print the score so
                    # it's diagnosable from the console alone.
                    print(
                        f"[VoiceListener] speaker rejected "
                        f"(score={self.last_score:.3f}, "
                        f"threshold={verifier.threshold:.3f})"
                    )
                    continue
            else:
                self.last_score = 1.0
                self.last_rejected = False

            # --- 2) decode: get BOTH language candidates ---------------------
            candidates = self._decode_candidates(audio)
            if not candidates:
                continue

            # --- 3) pick whichever candidate actually matches a command ------
            # FIX: previously this blindly preferred whatever was tagged "fa",
            # even when the text was just a Persian *transliteration* of
            # English words (e.g. "next slide" -> "نکس اسلاید"). That made
            # every English command unmatchable. Now we try every candidate
            # through the matcher and keep the one that resolves to an action.
            # If none match a command, fall back to the candidate whose
            # script (Latin vs Persian) actually agrees with its own tag —
            # that's the best guess for logging/HUD purposes.
            chosen_text, chosen_lang = None, None
            for text, tag in candidates:
                text = text.strip()
                if len(text) < 2:
                    continue
                if match_voice_command(text, tag) is not None:
                    chosen_text, chosen_lang = text, tag
                    break

            if chosen_text is None:
                # No candidate matched a command — still report the most
                # plausible one (content-based language detection, not the
                # API's language tag) so the caller can log a useful miss.
                for text, _tag in candidates:
                    text = text.strip()
                    if len(text) >= 2:
                        chosen_text = text
                        chosen_lang = detect_language(text)
                        break

            if not chosen_text:
                continue

            chosen_text = re.sub(r"\s+", " ", chosen_text).strip()

            # --- 4) send to executor ------------------------------------------
            try:
                self._on_command(chosen_text, chosen_lang)
            except Exception as exc:
                print(f"[VoiceListener] on_command error: {exc}")

    def _record_once(self) -> Optional[sr.AudioData]:
        """Open mic, record one phrase, return AudioData or None."""
        try:
            # Open a fresh Microphone context per recording to avoid
            # device descriptor leaks on long sessions.
            with sr.Microphone(sample_rate=AUDIO_FRAME_SR) as source:
                return self._recognizer.listen(
                    source,
                    timeout=VOICE_LISTEN_TIMEOUT,
                    phrase_time_limit=VOICE_PHRASE_LIMIT,
                )
        except sr.WaitTimeoutError:
            return None
        except OSError as exc:
            # Microphone device error — back off to avoid spinning
            print(f"[VoiceListener] mic error: {exc}")
            time.sleep(1.0)
            return None
        except Exception as exc:
            print(f"[VoiceListener] record error: {exc}")
            time.sleep(0.2)
            return None

    def _decode_candidates(self, audio: sr.AudioData) -> list[tuple[str, str]]:
        """
        Run Google STT in both en-US and fa-IR and return ALL successful
        results (not just one). The order tried is based on user_lang, but
        both are always attempted — Google's *language tag* on the request
        does not guarantee the returned text is actually in that language
        (it will happily transliterate English speech into Persian script
        when asked with fa-IR, and vice versa). The actual decision of which
        candidate to use is made later by trying each one against the
        command matcher.
        """
        order = (
            [("en-US", "en"), ("fa-IR", "fa")]
            if self._user_lang == "en"
            else [("fa-IR", "fa"), ("en-US", "en")]
        )

        results: list[tuple[str, str]] = []
        for lang_code, tag in order:
            try:
                t = self._recognizer.recognize_google(audio, language=lang_code)
                if t and t.strip():
                    results.append((t.strip(), tag))
            except sr.UnknownValueError:
                continue
            except sr.RequestError as exc:
                print(f"[VoiceListener] STT request error ({lang_code}): {exc}")
                continue
            except Exception as exc:
                print(f"[VoiceListener] STT unexpected error ({lang_code}): {exc}")
                continue

        return results