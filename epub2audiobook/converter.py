"""Conversion orchestrator: book + selected chapters + options -> chaptered M4B.

Pipeline per chapter: synthesize (GPU) -> WAV -> AAC (.m4a, background ffmpeg, overlapped with the
next chapter's synthesis). The final step is a stream-copy mux of the chapter files, which takes
seconds. Runs synchronously in the calling thread; the GUI runs it in a worker thread and passes
callbacks + a cancel event.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from . import __version__
from .audio import (SAMPLE_RATE, build_m4b, chime, encode_chapter_aac, fade_edges, find_ffmpeg, fmt_hms,
                    level_gain, normalize_level, prepare_cover, rms_of, silence, trim_silence, write_wav_parts)
from .chatterbox_tts import ChatterboxEngine
from .epub_parser import Book, Chapter
from .pronounce import respell
from .textproc import chunk_paragraph, normalize_text
from .tts import KokoroEngine
from .voices import default_voice

log = logging.getLogger(__name__)


class CancelledError(Exception):
    pass


# Chapter-marker title for the opening credits, per Kokoro language
CREDITS_TITLE = {"a": "Opening credits", "b": "Opening credits", "e": "Créditos iniciales", "f": "Générique",
                 "h": "प्रारंभिक श्रेय", "i": "Titoli di testa", "p": "Créditos iniciais", "j": "オープニングクレジット",
                 "z": "片头字幕"}
_WRITTEN_BY = {"a": "Written by {}.", "b": "Written by {}.", "e": "Escrito por {}.", "f": "Écrit par {}.",
               "h": "लेखक: {}.", "i": "Scritto da {}.", "p": "Escrito por {}.", "j": "著者、{}。", "z": "作者：{}。"}
_AND = {"a": " and ", "b": " and ", "e": " y ", "f": " et ", "h": " और ", "i": " e ", "p": " e ", "j": "、", "z": "、"}


def credits_author_line(authors: list[str], lang: str) -> str:
    names = [a.strip() for a in authors if a.strip()]
    if not names:
        return ""
    if len(names) == 1:
        joined = names[0]
    else:
        joined = ", ".join(names[:-1]) + _AND.get(lang, " and ") + names[-1]
    return _WRITTEN_BY.get(lang, _WRITTEN_BY["a"]).format(joined)


@dataclass
class ConvertOptions:
    output_path: str
    voice: str = "af_heart"
    lang: str = "a"
    speed: float = 1.0
    device: str = "auto"
    bitrate: str = "64k"
    max_chars: int = 350
    read_titles: bool = True
    read_credits: bool = True      # opening credits: title, subtitle, "written by <authors>"
    keep_work_files: bool = False
    work_dir: Optional[str] = None
    encode_workers: int = 0        # 0 = auto (half the CPUs, 1..4)
    # pauses in seconds (what makes it feel like a human reading)
    pause_chunk: float = 0.15
    pause_para: float = 0.55
    pause_heading: float = 1.0
    pause_break: float = 1.3
    pause_chapter_start: float = 0.7
    pause_chapter_end: float = 1.2
    target_rms_db: float = -20.0
    engine_key: str = ""           # whatever else shapes the audio (engine, its settings); "" = Kokoro
    pronunciations: dict[str, str] = field(default_factory=dict)   # see pronounce.py

    def cache_key(self) -> str:
        d = asdict(self)
        for k in ("output_path", "device", "bitrate", "keep_work_files", "work_dir", "encode_workers",
                  "pronunciations"):   # these only matter to the chapters that contain them, see _cache_key
            d.pop(k, None)
        if not self.engine_key:    # keep chapters cached before this field existed valid
            d.pop("engine_key")
        d["v"] = __version__
        return repr(sorted(d.items()))


# around footnotes, in seconds (the pause of the paragraph before adds to it)
PAUSE_CHIME = 0.1          # between a chime and the footnote; the chime itself fades out
PAUSE_AFTER_NOTE = 0.2

ProgressCb = Callable[[float, str], None]
LogCb = Callable[[str], None]
ChapterCb = Callable[[int, str], None]   # (chapter.index or 0 for credits, state) state: synth|encode|done|cached


class Converter:
    def __init__(self, book: Book, chapters: list[Chapter], options: ConvertOptions,
                 on_progress: Optional[ProgressCb] = None, on_log: Optional[LogCb] = None,
                 cancel_event: Optional[threading.Event] = None, engine: Optional[KokoroEngine | ChatterboxEngine] = None,
                 on_chapter: Optional[ChapterCb] = None):
        self.book = book
        self.chapters = chapters
        self.opt = options
        self._progress = on_progress or (lambda f, m: None)
        self._log = on_log or (lambda m: log.info(m))
        self._chapter_cb = on_chapter or (lambda i, s: None)
        self._cancel = cancel_event or threading.Event()
        self.engine = engine or KokoroEngine(options.device)
        self.total_chars = 0
        self.done_chars = 0
        self._reused_chars = 0         # part of done_chars that came from an earlier run
        self._passages: Optional[Path] = None
        self._t0 = 0.0
        self._encode_lock = threading.Lock()
        self._encoded = 0
        self._encode_total = 0

    # ------------------------------------------------------------------
    def _check_cancel(self):
        if self._cancel.is_set():
            raise CancelledError()

    def _report(self, msg: str):
        frac = (self.done_chars / self.total_chars) if self.total_chars else 0.0
        elapsed = time.time() - self._t0
        eta = ""
        fresh = self.done_chars - self._reused_chars
        if fresh > 0.02 * self.total_chars and elapsed > 5:
            remaining = elapsed * max(0, self.total_chars - self.done_chars) / fresh
            eta = f"  (ETA {fmt_hms(remaining)})"
        self._progress(frac * 0.90, msg + eta)

    # ------------------------------------------------------------------
    def run(self) -> str:
        opt = self.opt
        if not self.chapters:
            raise ValueError("No chapters selected.")
        if not find_ffmpeg():
            raise RuntimeError("ffmpeg not found on PATH. Install it (winget install Gyan.FFmpeg) and restart.")
        out_path = Path(opt.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        work_dir = Path(opt.work_dir) if opt.work_dir else out_path.parent / (out_path.stem + "_work")
        work_dir.mkdir(parents=True, exist_ok=True)
        self._passages = work_dir / "passages"
        self._passages.mkdir(exist_ok=True)
        self._t0 = time.time()

        self.total_chars = sum(ch.chars + len(ch.title) for ch in self.chapters)
        self.done_chars = self._reused_chars = 0
        voice = opt.voice
        if not voice and isinstance(self.engine, KokoroEngine):
            voice = default_voice(opt.lang)
        workers = opt.encode_workers or max(1, min(4, (os.cpu_count() or 2) // 2))

        self._log(f"Book: {self.book.title} — {self.book.author or 'unknown author'}")
        self._log(f"Language: {opt.lang}  Voice: {voice or 'built-in'}  Speed: {opt.speed}  Chapters: {len(self.chapters)}  "
                  f"AAC {opt.bitrate} ({workers} encoder thread{'s' if workers > 1 else ''})")
        self._progress(0.0, f"Loading {self.engine.name} model…")
        self.engine.warm_up(opt.lang, voice)
        self._log(f"{self.engine.name} loaded on {self.engine.device.upper()}")

        # (index, title, m4a_path, duration) in playback order; futures fill in durations
        items: list[tuple[int, str, Path, float]] = []
        futures: list[Future] = []
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aac")
        try:
            jobs: list[tuple[int, str, Chapter | None]] = []
            if opt.read_credits:
                jobs.append((0, CREDITS_TITLE.get(opt.lang, CREDITS_TITLE["a"]), None))
            jobs += [(ch.index, ch.title, ch) for ch in self.chapters]
            self._encode_total = len(jobs)

            for n, (idx, title, ch) in enumerate(jobs, 1):
                self._check_cancel()
                key = self._cache_key(voice, ch)
                base = work_dir / f"ch{idx:03d}_{key}"
                m4a = base.with_suffix(".m4a")
                wav = base.with_suffix(".wav")
                if m4a.exists() and m4a.stat().st_size > 500:
                    self._log(f"[{n}/{len(jobs)}] {title}: reusing cached audio")
                    reused = (ch.chars + len(ch.title)) if ch else 0
                    self.done_chars += reused
                    self._reused_chars += reused
                    self._chapter_cb(idx, "cached")
                    with self._encode_lock:
                        self._encoded += 1
                    items.append((idx, title, m4a, _duration_of(m4a, wav)))
                    self._report(f"Chapter {n}/{len(jobs)} cached")
                    continue

                t_ch = time.time()
                reused_before = self._reused_chars
                self._chapter_cb(idx, "synth")
                if ch is None:
                    self._log(f"[{n}/{len(jobs)}] Opening credits: " + " / ".join(
                        x for x in (self.book.title, self.book.subtitle, self.book.author) if x))
                    self._progress(0.0, "Opening credits…")
                    parts = self._synthesize_credits(voice)
                else:
                    self._log(f"[{n}/{len(jobs)}] {title} ({ch.words} words)")
                    parts = self._synthesize_chapter(ch, voice, n, len(jobs))
                if not (wav.exists() and wav.stat().st_size > 1000):
                    tmp = wav.with_suffix(".part.wav")
                    write_wav_parts(tmp, parts, level_gain(parts, opt.target_rms_db))
                    tmp.replace(wav)
                dur = sum(p.size for p in parts) / SAMPLE_RATE
                del parts
                _return_freed_memory()
                spent = time.time() - t_ch
                if ch is not None and self._reused_chars > reused_before:
                    pct = 100 * (self._reused_chars - reused_before) / max(1, ch.chars)
                    self._log(f"    {min(pct, 100):.0f}% of this chapter was reused from an earlier run")
                self._log(f"    {dur / 60:.1f} min of audio in {spent:.0f}s ({dur / max(spent, 0.01):.1f}x realtime)")
                items.append((idx, title, m4a, dur))
                self._chapter_cb(idx, "encode")
                futures.append(pool.submit(self._encode_job, idx, title, wav, m4a, dur))

            self._check_cancel()
            # wait for the background encoders
            pending = [f for f in futures if not f.done()]
            if pending:
                self._log(f"Waiting for {len(pending)} chapter encode(s) to finish…")
            for f in futures:
                while not f.done():
                    self._check_cancel()
                    with self._encode_lock:
                        k = self._encoded
                    self._progress(0.90 + 0.05 * k / max(1, self._encode_total),
                                   f"Encoding chapters to AAC: {k}/{self._encode_total} done")
                    try:
                        f.result(timeout=0.5)
                    except TimeoutError:
                        pass
                    except Exception:
                        break
                f.result()  # re-raise encode errors
        except BaseException:
            # wait for the encodes in progress: a new run of this book would use the files they write and delete
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)

        self._check_cancel()
        self._progress(0.95, "Assembling M4B…")
        cover = prepare_cover(self.book.cover_bytes, self.book.cover_ext, work_dir, find_ffmpeg()) if self.book.cover_bytes else None
        build_m4b([(str(p), t, d) for _, t, p, d in items], out_path, title=self.book.title, author=self.book.author,
                  year=self.book.year, cover_path=cover, bitrate=opt.bitrate, work_dir=work_dir,
                  on_progress=lambda f, m: self._progress(0.95 + 0.05 * f, m), on_log=self._log)
        total = time.time() - self._t0
        total_audio = sum(d for _, _, _, d in items)
        self._log(f"Done in {fmt_hms(total)}: {fmt_hms(total_audio)} of audio, {len(items)} chapters -> {out_path}")
        if not opt.keep_work_files:
            shutil.rmtree(work_dir, ignore_errors=True)
        self._progress(1.0, "Finished")
        return str(out_path)

    # ------------------------------------------------------------------
    def _cache_key(self, voice: str, ch: Chapter | None) -> str:
        opt = self.opt
        if ch is None:
            payload = "credits" + self.book.title + self.book.subtitle + self.book.author
            texts = [self.book.title, self.book.subtitle, self.book.author]
        else:
            payload = ch.title + "\x1e".join(b.kind + ":" + b.text for b in ch.blocks)
            texts = [ch.title] + [b.text for b in ch.blocks]
        if opt.pronunciations:
            plain = [normalize_text(t, opt.lang) for t in texts]
            spoken = [respell(t, opt.pronunciations) for t in plain]
            if spoken != plain:
                payload += "\x1d" + "\x1e".join(spoken)
        return hashlib.sha1((opt.cache_key() + voice + opt.bitrate + payload).encode("utf-8")).hexdigest()[:12]

    def _encode_job(self, idx: int, title: str, wav: Path, m4a: Path, dur: float) -> None:
        t0 = time.time()
        encode_chapter_aac(wav, m4a, self.opt.bitrate)
        spent = time.time() - t0
        with self._encode_lock:
            self._encoded += 1
            k, n = self._encoded, self._encode_total
        self._log(f"    encoded '{title[:40]}' to AAC in {spent:.1f}s ({dur / max(spent, 0.01):.0f}x)  [{k}/{n}]")
        self._chapter_cb(idx, "done")
        if not self.opt.keep_work_files:
            try:
                wav.unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------
    def _say(self, text: str, voice: str) -> np.ndarray:
        return self._synth(respell(text, self.opt.pronunciations), voice)

    def _passage_file(self, text: str, voice: str) -> Optional[Path]:
        """Where the audio of one passage is kept, so that an interrupted chapter can be resumed."""
        if self._passages is None:
            return None
        opt = self.opt
        # engine_key already identifies a cloned voice by content, so its path does not matter
        key = repr((opt.engine_key or voice, opt.lang, opt.speed, __version__, text))
        return self._passages / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:20] + ".flac")

    def _synth(self, text: str, voice: str) -> np.ndarray:
        """Synthesize one chunk (or reuse it) with graceful degradation on failure."""
        opt = self.opt
        saved = self._passage_file(text, voice)
        if saved and saved.exists():
            try:
                a, _ = sf.read(str(saved), dtype="float32")
                self._reused_chars += len(text)
                return a
            except Exception as e:
                log.warning("cannot read %s (%s), synthesizing again", saved, e)
        try:
            a = self.engine.synthesize(text, voice, opt.lang, opt.speed)
        except Exception as e:  # e.g. OOM or G2P hiccup: split and retry
            self._log(f"    warning: synthesis failed ({type(e).__name__}: {str(e)[:80]}), retrying in halves")
            if len(text) < 40:
                return np.zeros(0, dtype=np.float32)
            mid = text.rfind(" ", 0, len(text) // 2 + 20)
            mid = mid if mid > 0 else len(text) // 2
            left = self._synth(text[:mid].strip(), voice)
            right = self._synth(text[mid:].strip(), voice)
            return np.concatenate([left, silence(opt.pause_chunk), right]) if left.size or right.size else left
        a = fade_edges(trim_silence(a))
        if saved and a.size:
            tmp = saved.with_suffix(".part")
            sf.write(str(tmp), a, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            tmp.replace(saved)
        return a

    def _synthesize_credits(self, voice: str) -> list[np.ndarray]:
        """Opening credits like a professional audiobook: title, subtitle, 'written by' authors."""
        lang = self.opt.lang
        parts: list[np.ndarray] = [silence(0.8)]
        lines = [normalize_text(self.book.title, lang, is_heading=True)]
        if self.book.subtitle:
            lines.append(normalize_text(self.book.subtitle, lang, is_heading=True))
        if self.book.authors:
            lines.append(credits_author_line(self.book.authors, lang))
        for i, line in enumerate(lines):
            self._check_cancel()
            a = self._say(line, voice)
            if a.size:
                parts += [a, silence(1.0 if i < len(lines) - 1 else 1.8)]
        return parts

    def _synthesize_chapter(self, ch: Chapter, voice: str, n: int, total: int) -> list[np.ndarray]:
        opt = self.opt
        parts: list[np.ndarray] = [silence(opt.pause_chapter_start)]
        blocks = ch.blocks
        label = f"Chapter {n}/{total}: {ch.title[:40]}"
        first_is_heading = bool(blocks) and blocks[0].kind == "heading"
        if opt.read_titles and not first_is_heading and ch.title:
            self._check_cancel()
            a = self._say(normalize_text(ch.title, opt.lang, is_heading=True), voice)
            if a.size:
                parts += [a, silence(opt.pause_heading)]
            self.done_chars += len(ch.title)
        chunk_count = 0
        chimes: dict[int, bool] = {}       # index in parts -> closing; made at the end, to match the chapter's loudness
        for bi, b in enumerate(blocks):
            self._check_cancel()
            note = b.kind == "note"
            block_start = len(parts)
            if b.kind == "break":
                parts.append(silence(opt.pause_break))
                continue
            text = normalize_text(b.text, opt.lang, is_heading=(b.kind == "heading"))
            if not text:
                self.done_chars += len(b.text)
                continue
            if b.kind == "heading":
                a = self._say(text, voice)
                if a.size:
                    parts += [a, silence(opt.pause_heading)]
                self.done_chars += len(b.text)
                self._report(label)
                continue
            chunks = chunk_paragraph(text, opt.lang, opt.max_chars)
            for ci, chunk in enumerate(chunks):
                self._check_cancel()
                a = self._say(chunk, voice)
                if a.size:
                    parts.append(a)
                    parts.append(silence(opt.pause_chunk if ci < len(chunks) - 1 else opt.pause_para))
                chunk_count += 1
                self.done_chars += len(chunk)
                if chunk_count % 4 == 0:
                    self._report(label)
            if note and len(parts) > block_start:
                if not b.continued:
                    chimes[block_start] = False
                    parts[block_start:block_start] = [silence(0), silence(PAUSE_CHIME)]
                if bi + 1 == len(blocks) or blocks[bi + 1].kind != "note":
                    parts[-1] = silence(PAUSE_CHIME * 2)
                    chimes[len(parts)] = True
                    parts += [silence(0), silence(PAUSE_AFTER_NOTE)]
        if chimes:
            loudness = rms_of(parts)
            for i, closing in chimes.items():
                parts[i] = chime(loudness, closing)
        parts.append(silence(opt.pause_chapter_end))
        return parts


def _return_freed_memory() -> None:
    """glibc keeps most of a finished chapter's memory (gigabytes, if it is a whole book) unless told to return it."""
    if sys.platform == "linux":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):   # not glibc
            pass


def _duration_of(m4a: Path, wav: Path) -> float:
    """Duration of a cached chapter: from its WAV if still there, else via ffprobe."""
    try:
        if wav.exists():
            from .audio import wav_duration
            return wav_duration(wav)
    except Exception:
        pass
    try:
        import subprocess
        ffprobe = str(Path(find_ffmpeg() or "ffmpeg").with_name("ffprobe" + (".exe" if os.name == "nt" else "")))
        out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(m4a)],
                             capture_output=True, text=True, creationflags=0x08000000 if os.name == "nt" else 0)
        return float(out.stdout.strip())
    except Exception:
        return 0.0


def preview_audio(book_lang: str, voice: str, text: str, speed: float = 1.0,
                  engine: Optional[KokoroEngine | ChatterboxEngine] = None, max_chars: int = 350,
                  pronunciations: Optional[dict[str, str]] = None) -> np.ndarray:
    """Synthesize a short sample (used by the GUI preview)."""
    engine = engine or KokoroEngine("auto")
    parts: list[np.ndarray] = []
    for chunk in chunk_paragraph(normalize_text(text, book_lang), book_lang, max_chars)[:3]:
        a = engine.synthesize(respell(chunk, pronunciations or {}), voice, book_lang, speed)
        if a.size:
            parts += [fade_edges(trim_silence(a)), silence(0.15)]
    if not parts:
        return silence(0.5)
    return normalize_level(np.concatenate(parts))
