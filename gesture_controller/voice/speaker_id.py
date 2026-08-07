# gesture_controller/voice/speaker_id.py
# Speaker verification using MFCC embeddings.
#
# How it works:
#   Enrollment:
#     - Record N utterances from the target speaker
#     - Extract MFCC features from each utterance
#     - Average embeddings into a "voice fingerprint" (centroid)
#
#   Verification:
#     - Extract embedding from incoming audio
#     - Compute cosine similarity to the enrolled centroid
#     - Accept if similarity >= threshold
#
# MFCC captures vocal tract characteristics (throat length, mouth/nasal
# shape) which are unique per person and stable in noisy environments.
#authors : fateme,amir shamani
from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import librosa
    _LIBROSA_OK = True
except ImportError:
    _LIBROSA_OK = False

import speech_recognition as sr

from .commands import VOICE_COMMANDS, match_voice_command

from ..core.config import (
    AUDIO_FRAME_SR,
    AUDIO_HOP_LENGTH,
    AUDIO_N_MFCC,
    ENROLL_DURATION_SEC,
    ENROLL_NUM_UTTERANCES,
    PROFILE_DIR,
    SPEAKER_SIMILARITY_THRESHOLD,
)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _audio_bytes_to_array(audio_data: sr.AudioData) -> np.ndarray:
    """Convert SpeechRecognition AudioData → float32 numpy array."""
    raw = audio_data.get_wav_data(convert_rate=AUDIO_FRAME_SR, convert_width=2)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def extract_embedding(audio: np.ndarray, sample_rate: int = AUDIO_FRAME_SR) -> Optional[np.ndarray]:
    """
    Extract a normalised embedding vector from a raw audio array.
    Returns None if the clip is too short or silent.
    """
    if not _LIBROSA_OK:
        raise ImportError("librosa is not installed: pip install librosa")

    if len(audio) < sample_rate * 0.3:
        return None

    # Trim leading/trailing silence
    audio, _ = librosa.effects.trim(audio, top_db=20)
    if len(audio) < sample_rate * 0.2:
        return None

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=AUDIO_N_MFCC,
        hop_length=AUDIO_HOP_LENGTH,
    )

    # FIX (root cause of "no discrimination between voices"):
    # MFCC coefficient 0 is essentially log-energy / overall loudness, not
    # vocal-tract timbre. Its magnitude is roughly two orders of magnitude
    # larger than the higher-order coefficients that actually encode speaker
    # identity. Once the full vector is L2-normalised, that single huge
    # coefficient dominates every cosine-similarity comparison, making any
    # two speakers (or even speech vs. near-silence) score almost identically
    # close to 1.0 — which is exactly the symptom reported ("doesn't
    # distinguish between voices, runs everyone's command"). Dropping c0
    # before building the feature vector lets the remaining coefficients
    # (which DO carry formant/timbre information) actually drive the
    # similarity score.
    mfcc = mfcc[1:]

    # Concatenate temporal mean + std → 2×(N_MFCC-1) vector
    emb  = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    norm = np.linalg.norm(emb)
    if norm < 1e-9:
        return None
    return emb / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two pre-normalised vectors."""
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# Guided enrollment phrase list
# ---------------------------------------------------------------------------
#
# Why this exists:
#   The original enrollment asked the speaker to say arbitrary sentences
#   ("say anything naturally"). That has two problems:
#     1. The acoustic content of those sentences has nothing to do with the
#        actual command words the speaker will say later (e.g. "next slide",
#        "اسکرول پایین"), so verification later compares against a voice
#        fingerprint that never heard those specific sounds.
#     2. Some commands always recognised fine, others rarely did — because
#        the enrollment sentences happened to share more phonetic overlap
#        with some command words than others.
#
#   This builds ONE canonical phrase per command, in English AND Persian,
#   straight from VOICE_COMMANDS — so the list never goes stale if commands
#   are added/renamed later. The enrollment loop (see SpeakerEnroller.enroll)
#   asks the speaker to say each one, runs it through the SAME matcher used
#   at runtime (match_voice_command), and only accepts the sample if it
#   actually resolves to the expected action — exactly the same partial/
#   fuzzy tolerance used live (e.g. "نکس اسلا" still resolves to
#   "next_slide"), so a half-finished or slightly garbled utterance is
#   recognised and accepted rather than forcing a perfect recording.

def build_enrollment_phrases() -> list[tuple[str, str, str]]:
    """
    Returns a list of (action, lang, phrase) tuples: one English and one
    Persian canonical phrase for every action currently defined in
    VOICE_COMMANDS.
    """
    items: list[tuple[str, str, str]] = []
    for action, phrases in VOICE_COMMANDS.items():
        en_phrase = next((p for p in phrases if p.isascii()), None)
        fa_phrase = next((p for p in phrases if not p.isascii()), None)
        if en_phrase:
            items.append((action, "en", en_phrase))
        if fa_phrase:
            items.append((action, "fa", fa_phrase))
    return items


# ---------------------------------------------------------------------------
# Speaker profile
# ---------------------------------------------------------------------------

class SpeakerProfile:
    """Stores the voice fingerprint (centroid) of a single speaker."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._embeddings: list[np.ndarray] = []
        self._centroid: Optional[np.ndarray] = None

    def add_embedding(self, emb: np.ndarray) -> None:
        self._embeddings.append(emb)
        self._recompute_centroid()

    def _recompute_centroid(self) -> None:
        stack = np.stack(self._embeddings, axis=0)
        c = stack.mean(axis=0)
        n = np.linalg.norm(c)
        self._centroid = c / n if n > 1e-9 else c

    @property
    def centroid(self) -> Optional[np.ndarray]:
        return self._centroid

    @property
    def num_samples(self) -> int:
        return len(self._embeddings)

    def similarity(self, emb: np.ndarray) -> float:
        if self._centroid is None:
            return 0.0
        return cosine_similarity(self._centroid, emb)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"name": self.name, "embeddings": self._embeddings}, f)

    @classmethod
    def load(cls, path: Path) -> "SpeakerProfile":
        with open(path, "rb") as f:
            data = pickle.load(f)
        profile = cls(data["name"])
        for emb in data["embeddings"]:
            profile.add_embedding(emb)
        return profile


# ---------------------------------------------------------------------------
# Enrollment
# ---------------------------------------------------------------------------

class SpeakerEnroller:
    """
    Guided enrollment: walks the speaker through saying every command
    phrase (English + Persian), verifying each one with the same matcher
    used at runtime, and retrying automatically when the wrong phrase (or
    nothing recognisable) was heard.
    """

    # How many times to retry a single phrase before giving up and moving on
    MAX_RETRIES_PER_PHRASE = 3

    def __init__(self, speaker_name: str = "user") -> None:
        self.name = speaker_name
        self._recognizer = sr.Recognizer()
        self._recognizer.dynamic_energy_threshold = True
        self._recognizer.pause_threshold = 0.6

    def enroll(
        self,
        on_status: Optional[callable] = None,
        num_utterances: Optional[int] = None,
        duration: float = ENROLL_DURATION_SEC,
        phrases: Optional[list[tuple[str, str, str]]] = None,
    ) -> SpeakerProfile:
        """
        Guided interactive enrollment.

        Parameters
        ----------
        on_status(msg)
            Called with progress / instruction messages (also used for TTS).
        num_utterances
            If given, only the first N phrases from the list are used
            (handy for a quick enrollment). If None, ALL command phrases
            are used (recommended — covers every command at least once).
        duration
            Max seconds to wait for each utterance.
        phrases
            Override the phrase list (mainly for testing). Defaults to
            build_enrollment_phrases(), i.e. one EN + one FA phrase per
            command currently defined in VOICE_COMMANDS.
        """
        profile = SpeakerProfile(self.name)
        say = on_status or print

        phrase_list = phrases if phrases is not None else build_enrollment_phrases()
        if num_utterances is not None:
            phrase_list = phrase_list[:num_utterances]

        total = len(phrase_list)
        say(
            f"Enrolling speaker '{self.name}' — {total} command phrases "
            f"(English + Persian, one per command)"
        )

        try:
            with sr.Microphone(sample_rate=AUDIO_FRAME_SR) as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=1.5)
            say("Ambient noise calibration done.")
        except Exception as exc:
            say(f"Calibration warning: {exc}")

        recorded = 0
        skipped: list[str] = []

        for i, (action, lang, phrase) in enumerate(phrase_list, start=1):
            say(f"\n[{i}/{total}] Please say: \"{phrase}\"")

            accepted_this_phrase = False
            for attempt in range(1, self.MAX_RETRIES_PER_PHRASE + 1):
                say(f"Listening... (up to {duration:.0f}s)")
                try:
                    with sr.Microphone(sample_rate=AUDIO_FRAME_SR) as source:
                        audio = self._recognizer.listen(
                            source,
                            timeout=duration + 3,
                            phrase_time_limit=duration,
                        )
                except sr.WaitTimeoutError:
                    say("  [!] Silence detected — please try again")
                    continue
                except Exception as exc:
                    say(f"  [!] Recording error: {exc}")
                    continue

                # Run the SAME speech-to-text + matcher pipeline used live,
                # so a partial/garbled utterance (e.g. "نکس اسلا") is
                # tolerated exactly the same way it would be during normal
                # use, rather than enrollment requiring perfect diction.
                heard_text, heard_lang = self._recognize(audio, lang)
                if not heard_text:
                    say(
                        "  [!] Could not understand — please say "
                        f"\"{phrase}\" again"
                    )
                    continue

                matched_action = match_voice_command(heard_text, heard_lang)
                if matched_action != action:
                    say(
                        f"  [!] Heard {heard_text!r}, which sounds like "
                        f"{matched_action or 'nothing recognisable'} — "
                        f"expected \"{phrase}\". Please try again."
                    )
                    continue

                # Matched correctly — extract the voice embedding from this
                # exact recording and accept it.
                samples = _audio_bytes_to_array(audio)
                emb = extract_embedding(samples)
                if emb is None:
                    say("  [!] Audio too short or too quiet — please try again")
                    continue

                profile.add_embedding(emb)
                recorded += 1
                accepted_this_phrase = True
                say(f"  [+] Recognised correctly — sample {recorded} recorded")
                break

            if not accepted_this_phrase:
                say(
                    f"  [-] Skipping \"{phrase}\" after "
                    f"{self.MAX_RETRIES_PER_PHRASE} failed attempts"
                )
                skipped.append(phrase)

        if profile.num_samples == 0:
            raise RuntimeError("No samples recorded — enrollment failed")

        say(f"\nEnrollment complete ({profile.num_samples}/{total} phrases recorded)")
        if skipped:
            say(
                f"  Skipped {len(skipped)} phrase(s) — you can re-run "
                f"enrollment later to add them: {', '.join(skipped)}"
            )
        return profile

    def _recognize(self, audio: sr.AudioData, expected_lang: str) -> tuple[Optional[str], str]:
        """
        Speech-to-text for one enrollment sample. Tries the EXPECTED
        language first (since we know which phrase we asked for), then
        falls back to the other language — mirroring the same dual-
        language tolerance VoiceListener uses live, so enrollment doesn't
        require the speaker to enunciate more precisely than they will
        need to in normal use.
        """
        order = (
            [("fa-IR", "fa"), ("en-US", "en")]
            if expected_lang == "fa"
            else [("en-US", "en"), ("fa-IR", "fa")]
        )
        for lang_code, tag in order:
            try:
                text = self._recognizer.recognize_google(audio, language=lang_code)
                if text and text.strip():
                    return text.strip(), tag
            except sr.UnknownValueError:
                continue
            except sr.RequestError:
                continue
        return None, expected_lang


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

class SpeakerVerifier:
    """
    Verifies that incoming audio comes from the enrolled speaker.
    Thread-safe: verify() can be called from any thread.
    """

    def __init__(
        self,
        profile: SpeakerProfile,
        threshold: float = SPEAKER_SIMILARITY_THRESHOLD,
    ) -> None:
        self._profile   = profile
        self.threshold  = threshold
        self._last_score: float = 0.0
        self._lock = threading.Lock()

    @property
    def last_score(self) -> float:
        with self._lock:
            return self._last_score

    @property
    def profile_name(self) -> str:
        return self._profile.name

    def verify(self, audio_data: sr.AudioData) -> bool:
        """Return True if audio matches the enrolled profile."""
        try:
            samples = _audio_bytes_to_array(audio_data)
            emb = extract_embedding(samples)
            if emb is None:
                with self._lock:
                    self._last_score = 0.0
                return False
            centroid = self._profile.centroid
            if centroid is not None and centroid.shape != emb.shape:
                # FIX: profiles saved before the embedding-format fix (which
                # dropped MFCC coefficient 0) have a different vector length
                # than profiles created now. Without this check, np.dot raises
                # a confusing ValueError on every single utterance, which the
                # broad except below would silently swallow as score=0.0
                # forever (i.e. speaker lock would reject EVERYONE, including
                # the real enrolled speaker). Surface this clearly once so
                # the actual fix (re-enroll) is obvious.
                print(
                    "[SpeakerVerifier] profile embedding size "
                    f"({centroid.shape[0]}) does not match current extractor "
                    f"output ({emb.shape[0]}). This profile was saved with an "
                    "older version of extract_embedding(). Re-run enrollment "
                    "(scripts/enroll.py or the interactive setup) to create a "
                    "fresh profile."
                )
                with self._lock:
                    self._last_score = 0.0
                return False
            score = self._profile.similarity(emb)
            with self._lock:
                self._last_score = score
            return score >= self.threshold
        except Exception as exc:
            print(f"[SpeakerVerifier] error: {exc}")
            with self._lock:
                self._last_score = 0.0
            return False

    def save_profile(self, name: Optional[str] = None) -> Path:
        fname = (name or self._profile.name).replace(" ", "_") + ".pkl"
        path  = PROFILE_DIR / fname
        self._profile.save(path)
        print(f"[SpeakerVerifier] profile saved: {path}")
        return path

    @classmethod
    def load(cls, path: Path, threshold: float = SPEAKER_SIMILARITY_THRESHOLD) -> "SpeakerVerifier":
        profile = SpeakerProfile.load(path)
        return cls(profile, threshold)


# ---------------------------------------------------------------------------
# Profile manager
# ---------------------------------------------------------------------------

class ProfileManager:
    """List, load and delete saved speaker profiles."""

    @staticmethod
    def list_profiles() -> list[str]:
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        return [p.stem for p in sorted(PROFILE_DIR.glob("*.pkl"))]

    @staticmethod
    def load(name: str, threshold: float = SPEAKER_SIMILARITY_THRESHOLD) -> SpeakerVerifier:
        path = PROFILE_DIR / f"{name}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Profile '{name}' not found: {path}")
        return SpeakerVerifier.load(path, threshold)

    @staticmethod
    def delete(name: str) -> None:
        path = PROFILE_DIR / f"{name}.pkl"
        if path.is_file():
            path.unlink()
            print(f"[ProfileManager] profile '{name}' deleted")