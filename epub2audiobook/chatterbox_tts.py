"""Chatterbox (Resemble AI) wrapper with the same interface as KokoroEngine. English only.

A Chatterbox "voice" is the path of a short reference recording to clone; an empty voice means the
narrator that ships with the model.
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.util
import logging
import re
import subprocess
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from .audio import SAMPLE_RATE, find_ffmpeg, trim_silence, wav_duration
from .tts import resolve_device
from .voices import LANGUAGES

log = logging.getLogger(__name__)

INSTALL_HINT = "uv pip install --python .venv chatterbox-tts==0.1.7 --override chatterbox-overrides.txt"
MAX_CHARS = 300      # longer chunks make the model drift
_ATTEMPTS = 3
DEFAULTS = {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8}
VOICES_DIR = Path.home() / ".epub2audiobook" / "voices"


def saved_voices() -> list[str]:
    return sorted(p.stem for p in VOICES_DIR.glob("*.wav"))


def find_voice(voice: str) -> Optional[Path]:
    """The recording for `voice`: a path to an audio file, or the name of a saved voice."""
    for p in (Path(voice), VOICES_DIR / f"{voice}.wav"):
        if p.is_file():
            return p
    return None


def save_voice(name: str, recording: str | Path, start: str = "0", seconds: float = 30.0) -> Path:
    """Cut a short clip out of `recording` and keep it under `name`. Works for both Chatterbox models."""
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("a voice name can only contain letters, digits, - and _")
    dst = VOICES_DIR / f"{name}.wav"
    if dst.exists():
        raise ValueError(f"voice {name!r} already exists; delete {dst} to replace it")
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    try:
        r = subprocess.run([find_ffmpeg() or "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", start,
                            "-t", str(seconds), "-i", str(recording), "-vn", "-ac", "1", "-c:a", "pcm_s16le",
                            "-f", "wav", str(tmp)], capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError(f"could not read the recording: {r.stderr.strip()}")
        got = wav_duration(tmp)
        if got <= 5.5:  # Turbo refuses 5 seconds or less
            raise ValueError(f"the clip is only {got:.1f} seconds long; at least 6 are needed, 10-15 are better")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def problem(lang: str) -> Optional[str]:
    """Why Chatterbox cannot narrate a book in `lang` (Kokoro code) here, or None if it can."""
    if lang not in {"a", "b"}:
        return f"Chatterbox only narrates English here, not {LANGUAGES[lang]}; use Kokoro."
    if importlib.util.find_spec("chatterbox") is None:
        return f"Chatterbox is not installed. Run:\n  {INSTALL_HINT}"
    return None


def convert_options(engine: str, voice: str, settings: dict[str, float]) -> dict:
    """ConvertOptions fields for Chatterbox. The GUI and the command line share them, so that either can
    resume what the other started. `settings` are the DEFAULTS that were changed."""
    # the recording's content, so that replacing the file does not reuse chapters in the old voice
    clip = hashlib.sha1(Path(voice).read_bytes()).hexdigest() if voice else ""
    return {"voice": voice, "max_chars": MAX_CHARS, "engine_key": repr((engine, sorted(settings.items()), clip))}


def _silence_library() -> None:
    """Chatterbox prints and draws a tqdm bar for every chunk, which would drown our own progress line."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")
    for name in ("huggingface_hub", "huggingface_hub.utils._http", "huggingface_hub.file_download", "chatterbox"):
        logging.getLogger(name).setLevel(logging.ERROR)
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    for name in ("chatterbox.models.t3.t3", "chatterbox.models.s3gen.flow_matching"):
        mod = importlib.import_module(name)
        mod.tqdm = lambda it, *a, **k: it
        mod.print = lambda *a, **k: None


def _length_error(text: str, seconds: float) -> float:
    """0 when `seconds` is a believable reading time for `text`, else how far outside the range it is."""
    shortest, longest = len(text) / 30.0, 2.0 + len(text) / 7.0
    return max(0.0, shortest - seconds, seconds - longest)


def change_tempo(a: np.ndarray, speed: float) -> np.ndarray:
    """Change speaking speed without changing pitch (Chatterbox has no speed control of its own)."""
    if a.size == 0 or abs(speed - 1.0) < 1e-3:
        return a
    raw = ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1"]
    out = subprocess.run([find_ffmpeg() or "ffmpeg", "-hide_banner", "-loglevel", "error", *raw, "-i", "pipe:0",
                          "-af", f"atempo={speed}", *raw, "pipe:1"],
                         input=a.astype("<f4").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").astype(np.float32)


class ChatterboxEngine:
    """Thread-safe (serialised) text-to-speech using Chatterbox or Chatterbox Turbo."""

    def __init__(self, device: Optional[str] = "auto", turbo: bool = False, **settings: float):
        self.name = "Chatterbox Turbo" if turbo else "Chatterbox"
        self.device = resolve_device(device)
        self.turbo = turbo
        self.configure(**settings)
        self._model = None
        self._builtin_conds = None
        self._voice = ""
        self._lock = threading.Lock()
        # cuDNN keeps about 1 MB of RAM for every passage length it meets, separately for each thread, and does not free
        # it when the thread ends. Conversions each have their own thread, so generate in one that outlives them.
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chatterbox")

    def configure(self, **settings: float) -> None:
        """Set the sampling controls (see DEFAULTS); whatever is left out goes back to its default."""
        args = {**DEFAULTS, **settings}
        self._gen_args = {"temperature": args["temperature"]} if self.turbo else args   # Turbo has only that one

    def _prepare(self, voice: str) -> None:
        """Load the model if needed and condition it on `voice`. Call with the lock held."""
        if self._model is None:
            try:
                if self.turbo:
                    from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
                else:
                    from chatterbox.tts import ChatterboxTTS as Model
            except ImportError as e:
                raise RuntimeError(f"Chatterbox is not usable ({e}). Install it with:\n  {INSTALL_HINT}") from e
            _silence_library()
            self._model = Model.from_pretrained(self.device)
            if self.turbo:  # with numpy 2 its loudness step turns the recording into float64, which the model rejects
                norm = self._model.norm_loudness
                self._model.norm_loudness = lambda *a, **k: norm(*a, **k).astype(np.float32)
            self._builtin_conds = self._model.conds
            self._voice = ""
        if voice != self._voice:
            if voice:
                self._model.prepare_conditionals(voice)
            else:
                self._model.conds = self._builtin_conds
            self._voice = voice

    def warm_up(self, lang: str, voice: str) -> None:
        with self._lock:
            self._prepare(voice)

    def synthesize(self, text: str, voice: str, lang: str, speed: float = 1.0) -> np.ndarray:
        """Return float32 mono audio at 24 kHz for `text` (empty array if there is nothing to say)."""
        text = text.strip()
        if not any(c.isalnum() for c in text):  # the model babbles when given only punctuation
            return np.zeros(0, dtype=np.float32)
        return change_tempo(self._thread.submit(self._generate, text, voice).result(), speed)

    def _generate(self, text: str, voice: str) -> np.ndarray:
        import torch
        best, best_err = np.zeros(0, dtype=np.float32), float("inf")
        with self._lock:
            self._prepare(voice)
            # Sampling occasionally cuts a chunk short or rambles on; the length gives that away.
            for _ in range(_ATTEMPTS):
                with torch.inference_mode():    # the watermark step tracks gradients, leaking 10 MB of RAM per passage
                    a = self._model.generate(text, **self._gen_args).cpu().numpy().astype(np.float32).reshape(-1)
                err = _length_error(text, trim_silence(a).size / SAMPLE_RATE)
                if err < best_err:
                    best, best_err = a, err
                if err == 0:
                    break
                log.info("implausible length for %r, sampling again", text[:60])
        return best

    def release(self) -> None:
        with self._lock:
            self._model = self._builtin_conds = None
            self._voice = ""
        gc.collect()  # the model is part of reference cycles; without this its GPU memory stays in use
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
