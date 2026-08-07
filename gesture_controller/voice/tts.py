# gesture_controller/voice/tts.py
# Text-to-Speech worker in a dedicated thread.
# authors : fateme, amir shamani
from __future__ import annotations

import queue
import threading
import time


_SENTINEL = object()   # poison pill for graceful shutdown


class SpeechWorker:
    """
    Queues TTS requests; processes them sequentially in a daemon thread.
    pyttsx3.runAndWait() is blocking and must never be called from the
    main thread or the voice listener thread.
    """

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._speaking = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="TTS"
        )
        self._thread.start()

    def say(self, text: str) -> None:
        """Queue a TTS message (non-blocking)."""
        if text:
            self._q.put(text)

    def is_speaking(self) -> bool:
        return self._speaking.is_set()

    def stop(self, timeout: float = 2.0) -> None:
        """Send shutdown signal and wait for the thread to finish."""
        self._q.put(_SENTINEL)
        self._thread.join(timeout=timeout)

    def _run(self) -> None:
        # Import pyttsx3 inside the thread that will use it —
        # some backends (espeak, nsss) are not safe to initialise
        # from the main thread and then use from another.
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.setProperty("volume", 0.9)
        except Exception as exc:
            print(f"[TTS] init failed — TTS disabled: {exc}")
            # Drain the queue silently
            while True:
                item = self._q.get()
                if item is _SENTINEL:
                    return

        while True:
            item = self._q.get()
            if item is _SENTINEL:
                break
            try:
                self._speaking.set()
                engine.say(item)
                engine.runAndWait()
            except Exception as exc:
                print(f"[TTS] error: {exc}")
            finally:
                self._speaking.clear()
                time.sleep(0.10)
