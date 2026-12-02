"""Command-line interface (handy for batch jobs and for testing without the GUI)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import threading
from pathlib import Path

from .chatterbox_tts import (INSTALL_HINT, MAX_CHARS as CHATTERBOX_MAX_CHARS, VOICES_DIR, ChatterboxEngine,
                             find_voice, save_voice, saved_voices)
from .converter import CancelledError, ConvertOptions, Converter
from .epub_parser import detect_language_from_text, load_book
from .pronounce import PRONUNCIATIONS_FILE, load_rules, parse_rules
from .voices import LANGUAGES, VOICES, default_voice, iso_to_kokoro


def parse_ranges(spec: str, n: int) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a) if a else 1
            b = int(b) if b else n
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 1 <= i <= n)


def main(argv=None):
    p = argparse.ArgumentParser(prog="epub2audiobook", description="Convert an EPUB into a chaptered M4B audiobook with Kokoro or Chatterbox TTS.")
    p.add_argument("epub", nargs="?", help="input .epub file")
    p.add_argument("-o", "--output", help="output .m4b (default: next to the epub)")
    p.add_argument("-l", "--list", action="store_true", help="list detected sections and exit")
    p.add_argument("--dump-text", metavar="N", type=int, help="print the extracted narration text of section N and exit")
    p.add_argument("-c", "--chapters", help="sections to narrate, e.g. '5-25,27' (default: smart selection)")
    p.add_argument("--all", action="store_true", help="narrate every section")
    p.add_argument("-e", "--engine", default="kokoro", choices=["kokoro", "chatterbox", "chatterbox-turbo"],
                   help="speech engine (default: kokoro). Chatterbox is English only, much slower, and can clone a voice")
    p.add_argument("--lang", choices=sorted(LANGUAGES), help="Kokoro language code (default: from EPUB metadata)")
    p.add_argument("-v", "--voice", help="Kokoro voice id (default: best voice for the language), or for Chatterbox a "
                   "saved voice name or a recording to clone, 10-30 seconds of clean speech (default: its built-in voice)")
    p.add_argument("--save-voice", metavar="NAME", help="keep a clip of the -v recording as a Chatterbox voice and exit; "
                   "afterwards use it with -v NAME")
    p.add_argument("--voice-start", metavar="TIME", default="0", help="with --save-voice: where the clip starts, "
                   "in seconds or as mm:ss (default: 0)")
    p.add_argument("--voice-length", metavar="SEC", type=float, default=30.0, help="with --save-voice: clip length (default: 30)")
    p.add_argument("-s", "--speed", type=float, default=1.0)
    p.add_argument("--say", metavar="WRITTEN=SPOKEN", action="append", default=[],
                   help="respell a word that is pronounced wrong, e.g. --say Wyrd=Weird (repeatable; "
                   f"put words for every book in {PRONUNCIATIONS_FILE}, one per line)")
    p.add_argument("--exaggeration", type=float, help="chatterbox only: expressiveness, 0.25-2 (default: 0.5)")
    p.add_argument("--cfg-weight", type=float, help="chatterbox only: 0-1, lower is slower paced (default: 0.5)")
    p.add_argument("--temperature", type=float, help="chatterbox and chatterbox-turbo: randomness (default: 0.8)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--bitrate", default="64k")
    p.add_argument("--no-titles", action="store_true", help="do not announce chapter titles")
    p.add_argument("--no-credits", action="store_true", help="skip the opening credits (title, subtitle, author)")
    p.add_argument("--keep", action="store_true", help="keep per-chapter WAV work files")
    p.add_argument("--work-dir")
    p.add_argument("--voices", action="store_true", help="list available voices and exit")
    args = p.parse_args(argv)

    if args.save_voice:
        if not args.voice or not Path(args.voice).is_file():
            p.error("--save-voice needs -v with an existing recording")
        try:
            clip = save_voice(args.save_voice, args.voice, args.voice_start, args.voice_length)
        except ValueError as e:
            p.error(str(e))
        print(f"Saved {clip}\nListen to it, then use it with: -e chatterbox -v {args.save_voice}")
        return 0

    try:
        pronunciations = {**load_rules(), **parse_rules(args.say)}
    except ValueError as e:
        p.error(str(e))

    if args.engine != "chatterbox" and (args.exaggeration is not None or args.cfg_weight is not None):
        p.error("--exaggeration and --cfg-weight need --engine chatterbox")
    if args.engine == "kokoro" and args.temperature is not None:
        p.error("--temperature needs --engine chatterbox or chatterbox-turbo")
    if args.engine != "kokoro":
        if args.voice and not find_voice(args.voice):
            p.error(f"--voice: {args.voice!r} is neither a recording nor a saved voice "
                    f"(saved: {', '.join(saved_voices()) or 'none'})")
        if not 0.5 <= args.speed <= 2.0:
            p.error("--speed must be between 0.5 and 2 with Chatterbox")

    if args.voices:
        if args.engine != "kokoro":
            print(f"Saved voices ({VOICES_DIR}):")
            for name in saved_voices():
                print(f"     {name}")
            print("Without -v the built-in voice is used. Add voices with --save-voice.")
            return 0
        for code, name in LANGUAGES.items():
            print(f"{code}  {name}")
            for vid, label in VOICES[code]:
                print(f"     {vid:14s} {label}")
        return 0

    if not args.epub:
        p.error("an .epub file is required")
    book = load_book(args.epub)
    lang = args.lang or book.kokoro_lang
    if not lang:
        guess = detect_language_from_text(book.chapters)
        lang = iso_to_kokoro(guess)
        if lang:
            print(f"Language detected from text: {guess} -> {LANGUAGES[lang]}")
    if not lang:
        print(f"Language {book.language_iso!r} is not supported by Kokoro; pass --lang.", file=sys.stderr)
        return 2

    print(f"{book.title} — {book.author}  [{book.language_iso} -> {LANGUAGES[lang]}]")
    if args.list or args.dump_text:
        if args.dump_text:
            ch = book.chapters[args.dump_text - 1]
            for b in ch.blocks:
                print("* * *" if b.kind == "break" else (f"## {b.text}" if b.kind == "heading" else b.text))
                print()
            return 0
        print(f"{'#':>3}  {'sel':3}  {'type':14} {'words':>7}  title")
        for ch in book.chapters:
            print(f"{ch.index:>3}  {'[x]' if ch.include_default else '[ ]'}  {ch.kind:14} {ch.words:>7}  {ch.title}")
        return 0

    if args.all:
        chapters = list(book.chapters)
    elif args.chapters:
        idx = set(parse_ranges(args.chapters, len(book.chapters)))
        chapters = [c for c in book.chapters if c.index in idx]
    else:
        chapters = [c for c in book.chapters if c.include_default]
    if not chapters:
        print("No chapters selected.", file=sys.stderr)
        return 2

    engine = None  # Converter's default: Kokoro
    engine_opts = {}
    if args.engine == "kokoro":
        voice = args.voice or default_voice(lang)
    else:
        if lang not in {"a", "b"}:
            print(f"Chatterbox only narrates English here, not {LANGUAGES[lang]}; use --engine kokoro.", file=sys.stderr)
            return 2
        if importlib.util.find_spec("chatterbox") is None:
            print(f"Chatterbox is not installed. Run:\n  {INSTALL_HINT}", file=sys.stderr)
            return 2
        voice = str(find_voice(args.voice)) if args.voice else ""
        settings = {k: v for k, v in (("exaggeration", args.exaggeration), ("cfg_weight", args.cfg_weight),
                                      ("temperature", args.temperature)) if v is not None}
        engine = ChatterboxEngine(args.device, turbo=args.engine == "chatterbox-turbo", **settings)
        # the recording's content, so that replacing the file does not reuse chapters in the old voice
        clip = hashlib.sha1(Path(voice).read_bytes()).hexdigest() if voice else ""
        engine_opts = {"max_chars": CHATTERBOX_MAX_CHARS,
                       "engine_key": repr((args.engine, sorted(settings.items()), clip))}
    out = args.output or str(Path(args.epub).with_suffix(".m4b"))
    opts = ConvertOptions(output_path=out, voice=voice, lang=lang, speed=args.speed, device=args.device,
                          bitrate=args.bitrate, read_titles=not args.no_titles, read_credits=not args.no_credits,
                          keep_work_files=args.keep,
                          work_dir=args.work_dir, pronunciations=pronunciations, **engine_opts)

    def on_progress(frac, msg):
        print(f"\r{frac * 100:5.1f}%  {msg:<70}", end="", flush=True)

    def on_log(msg):
        print("\r" + " " * 80 + "\r" + msg, flush=True)

    cancel = threading.Event()
    try:
        Converter(book, chapters, opts, on_progress, on_log, cancel, engine).run()
    except KeyboardInterrupt:
        cancel.set()
        print("\nInterrupted.")
        return 130
    except CancelledError:
        return 130
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
