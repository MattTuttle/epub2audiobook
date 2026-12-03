# epub2audiobook — EPUB → M4B audiobook with Kokoro TTS

Turn any EPUB e-book into a chaptered **M4B audiobook** (AAC, cover art, metadata) narrated by the
free, high-quality [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) neural voices. Runs fully
offline on your own PC. wxPython GUI plus a command-line interface.

**Narration languages:** English (US/UK), Spanish, French, Italian, Portuguese (BR), Hindi, Japanese,
Mandarin Chinese — 54 voices. The language is detected from the book.

![GUI](docs/screenshot.png)

**Hear it** — the opening credits and the first lines of a chapter, exactly as the app produces
them (English, voice `af_heart`, default settings; short excerpt from *Unlearn Your Pain* by
Howard Schubiner, used for demonstration only). Also available as
[MP3](docs/sample_en_af_heart.mp3) / [MP4](docs/sample_en_af_heart.mp4).

https://github.com/user-attachments/assets/d7159dc1-c76a-4f7b-99f8-bb99cad2c0a2

## Features

- **Smart text extraction.** Reads the EPUB in reading order and skips what a human narrator would
  skip: cover, title and copyright pages, table of contents, index, glossary, bibliography, endnotes,
  "also by" and ad pages. Inside the text it strips footnote/endnote markers, page numbers,
  page-break anchors, figures, captions and repeated running headers. Every section is listed with its
  detected type so you can tick or untick anything, and double-click to see exactly what will be read.
- **Footnotes where they belong,** if you want them: each is read after the sentence with its marker, between two
  soft chimes. Good for novels with jokes in the footnotes, less so for books full of citations.
- **Human-like continuity.** One consistent voice, sentence-aware chunking, and controlled pauses
  (short between sentences, longer between paragraphs, headings and scene breaks). Opening credits
  ("Title. Subtitle. Written by …", localized) and chapter titles are read like a professional
  production.
- **Fast.** Runs on NVIDIA GPUs (about 60x realtime on an RTX 3080: a 12-hour book in ~15 minutes)
  or on CPU. Chapters are AAC-encoded in the background while the next one is synthesized; the final
  M4B assembly takes seconds. Finished chapters are cached, so a cancelled run resumes.
- **Proper M4B.** Chapter markers (QuickTime and Nero formats), title/author/year, embedded cover,
  and the Apple "audiobook" atoms (`stik`, `M4B` brand) so Apple Books, BookPlayer and friends treat
  it as a book.
- **Built-in test player** to check chapters, cover, tags and audio on the PC before copying the file
  to your phone.

## Requirements

| | |
|---|---|
| OS | Windows 10/11 (primary target). macOS and Linux work too, see below. |
| Python | **3.10, 3.11 or 3.12** — Kokoro does not support 3.13 yet. The setup script installs a private 3.12 for you. |
| ffmpeg | any recent build (tested with **ffmpeg 8.0**, `winget install Gyan.FFmpeg`) |
| GPU (optional) | NVIDIA with ≥ 4 GB VRAM for CUDA acceleration. Without a GPU it runs on CPU, roughly 3–8x realtime. |
| Disk | ~6 GB for the virtual environment with CUDA PyTorch (~1.5 GB CPU-only), plus ~330 MB for the Kokoro model downloaded on first use |

Tested configuration: Windows 11, Python 3.12.11, PyTorch 2.11.0 (CUDA 12.8), kokoro 0.9.4,
misaki 0.9.4, wxPython 4.3.1, ffmpeg 8.0, RTX 3080 Laptop 16 GB. Exact package versions are in
`requirements-lock.txt`.

## Installation on Windows

1. **Get the code.** Either `git clone https://github.com/vr-marco/epub2audiobook.git`
   or download the ZIP from GitHub and extract it, e.g. to `C:\Users\<you>\epub2audiobook`.

2. **Run the setup script.** Open *PowerShell* in that folder (right-click the folder → "Open in
   Terminal") and run:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass -Force
   .\setup.ps1
   ```

   The script:
   - installs [`uv`](https://docs.astral.sh/uv/) via winget if missing (a small tool that manages
     Python versions and packages; nothing else is installed system-wide),
   - downloads a private **Python 3.12** and creates `.venv` inside the project folder,
   - installs **PyTorch with CUDA 12.8** (~2.5 GB) — use `.\setup.ps1 -Cpu` if you have no NVIDIA
     GPU (much smaller download),
   - installs Kokoro, wxPython and the other Python packages (`-Locked` uses the exact tested
     versions from `requirements-lock.txt`),
   - installs **ffmpeg** via winget if it is not on your PATH.

   Expect 5–15 minutes depending on your connection. If winget is not available on your machine,
   install [ffmpeg](https://www.gyan.dev/ffmpeg/builds/) and [uv](https://docs.astral.sh/uv/getting-started/installation/)
   manually and re-run the script.

3. **Launch:** double-click `run_gui.bat`, or drag an `.epub` file onto it. The first preview or
   conversion downloads the Kokoro model (~330 MB) from Hugging Face; after that everything is offline.

### Manual installation (if you prefer not to use the script)

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
winget install --id Gyan.FFmpeg -e
.venv\Scripts\python.exe -m epub2audiobook
```

With a classic Python 3.12 install instead of uv: `py -3.12 -m venv .venv`, then use
`.venv\Scripts\python.exe -m pip install …` with the same package lists.

### macOS / Linux

Same steps with `uv` (or `python3.12 -m venv .venv`), `pip install torch torchaudio` (default
index: CPU on Linux, Metal/CPU on macOS) and ffmpeg from Homebrew/apt. Launch with
`.venv/bin/python -m epub2audiobook`. espeak-ng is bundled by the `espeakng-loader` package, so no
system install is needed.

### As a command, without a project folder (Linux, uv)

This puts `epub2audiobook` in `~/.local/bin`, with both engines. Run it in this folder, and again (it replaces
the installed copy) after changing the code; the folder is not needed to run the command.

```sh
uv tool install . --reinstall --python 3.12 --torch-backend cu128 --overrides chatterbox-overrides.txt \
  --with chatterbox-tts==0.1.7 --with "setuptools<81" \
  --with "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

To add it to the applications menu (the full path is filled in because desktop sessions often do not have
`~/.local/bin` in their `PATH`):

```sh
install -Dm644 linux/epub2audiobook.svg -t ~/.local/share/icons/hicolor/scalable/apps
sed "s|^Exec=|Exec=$HOME/.local/bin/|" linux/epub2audiobook.desktop > ~/.local/share/applications/epub2audiobook.desktop
```

Remove it with `uv tool uninstall epub2audiobook`, and delete those two files.

## Using the GUI

1. **EPUB file** → pick your book. Cover, title, author, detected language and the section list appear.
2. Review the ticked sections. The *Type* column shows why something is skipped by default
   (`toc`, `endnotes`, `index`, …). *Smart selection* restores the defaults. Double-click a section
   (or *Show extracted text…*) to see the exact narration text.
3. Choose the **Engine**: Kokoro, or [Chatterbox](#chatterbox) if it is installed. Chatterbox shows its own
   controls and an **Add a voice…** button, which saves a clip of a recording as a voice to clone.
   Then choose **Language** (auto-detected), **Voice** (ordered by quality, letter grades from the Kokoro
   authors), **Speed**, **Device** (Auto uses the GPU when available) and **AAC bitrate**
   (64k is plenty for speech; 128k roughly doubles the file size).
4. **Preview voice** plays a sample from the selected section. If a word sounds wrong, respell it under
   **Pronunciations…**
5. **Convert to M4B.** The status line shows progress and ETA, the *Status* column tracks each
   chapter (synthesizing → encoding → done), and the log shows details. *Cancel* keeps everything
   finished so far, so the next run with the same settings continues there.
6. **Several books:** set up a book, press **Add to queue**, and load the next one. **Start queue** converts them one
   after another, each with the settings it was added with. You can also add books while a conversion is running.
   Adding a book again replaces its settings. If a book fails, the queue goes on with the next; *Cancel* stops the
   whole queue, and *Start queue* continues it. The queue is not kept when you close the program.
7. When finished, **Test in player** opens the M4B in the built-in player. Its *Checks* line confirms
   chapters, cover, tags and the Apple audiobook flag.

Settings (voice per language, speed, bitrate, …) are remembered in `%USERPROFILE%\.epub2audiobook.json`.

## Getting the M4B onto an iPhone

iOS cannot import an audiobook into Apple Books from the phone itself (Files, AirDrop and iCloud
Drive only *play* the file). Options:

- **Recommended:** the free, open-source [BookPlayer](https://apps.apple.com/us/app/bookplayer/id1138219998)
  app. Put the `.m4b` in iCloud Drive (or drop it into BookPlayer's folder with the Apple Devices app
  → *Files* tab) and import it from Files. Chapters, cover, resume and sleep timer all work.
- **Apple Books via a Mac:** drag the `.m4b` into Books, then Finder → iPhone → *Audiobooks* → Sync.
- **Apple Books via Windows:** only iTunes for Windows can sync audiobooks, and it stops working if
  the Apple Devices / Apple Music / Apple TV apps are installed (the Apple Devices app has no audiobook
  support). Paid tools such as iMazing can push audiobooks into Books instead.

Android: any audiobook player that reads M4B (Smart AudioBook Player, Voice, Listen Audiobook Player).

## Command line

```powershell
.venv\Scripts\python.exe -m epub2audiobook book.epub --list           # show sections & smart selection
.venv\Scripts\python.exe -m epub2audiobook book.epub --dump-text 10   # show extracted text of section 10
.venv\Scripts\python.exe -m epub2audiobook book.epub -o out.m4b       # convert with smart selection
.venv\Scripts\python.exe -m epub2audiobook book.epub -c 8-31 -v af_bella -s 1.05 --bitrate 64k
.venv\Scripts\python.exe -m epub2audiobook --voices book.epub         # list voices per language
.venv\Scripts\python.exe -m epub2audiobook --play out.m4b             # open the test player
.venv\Scripts\python.exe -m epub2audiobook --fix-tags old.m4b         # add Apple audiobook atoms to an existing file
.venv\Scripts\python.exe -m epub2audiobook book.epub --help
```

### Footnotes

`--footnotes` (*Read footnotes* in the GUI) reads each footnote after the sentence it belongs to, with a rising chime
before it and a falling one after it. Without it footnotes are skipped. `--list` shows how many were found, and
`--dump-text N --footnotes` shows where they go. Only footnotes whose marker links to them can be found.

### Fixing pronunciations

Respell a word the way it should sound: `--say Wyrd=Weird`. For words that come up in many books, put one
`written = spoken` per line in `~/.epub2audiobook/pronunciations.txt` (*Pronunciations…* in the GUI edits this file). Whole words match in any
capitalisation; the chapter names in the finished file keep the original spelling.

### Interrupted conversions

Every finished passage is saved in `<output>_work`, so running the same command again continues where it
stopped, even in the middle of a chapter. After a pronunciation change only the affected passages are made
again. The folder is deleted when the book is finished, unless you pass `--keep` (*Keep work files when finished* in the GUI).

### Chatterbox

[Chatterbox](https://github.com/resemble-ai/chatterbox) is an optional second engine: more expressive
than Kokoro and able to clone a voice from a short recording, but English only and far slower. Add it
to the existing environment (this needs `uv`; plain pip cannot relax Chatterbox's outdated version pins):

```sh
uv pip install --python .venv chatterbox-tts==0.1.7 --override chatterbox-overrides.txt
```

```sh
.venv/bin/python -m epub2audiobook book.epub -e chatterbox                  # built-in voice
.venv/bin/python -m epub2audiobook book.epub -e chatterbox-turbo            # smaller, faster model
.venv/bin/python -m epub2audiobook book.epub -e chatterbox -v narrator.wav  # clone a voice
.venv/bin/python -m epub2audiobook book.epub -e chatterbox --exaggeration 0.7 --cfg-weight 0.3
```

To keep a voice, save a clip of it once and use it by name from then on, with either model:

```sh
.venv/bin/python -m epub2audiobook -v interview.flac --voice-start 12:30 --save-voice narrator
.venv/bin/python -m epub2audiobook book.epub -e chatterbox-turbo -v narrator
.venv/bin/python -m epub2audiobook -e chatterbox --voices       # list saved voices
```

Pick 10-30 seconds where only that person speaks, without music or applause. The models take the delivery from the
first 6-15 seconds, so start on a good passage, and do not pass a whole programme to `-v`. Clone only people who agreed
to it. Saved clips are in `~/.epub2audiobook/voices`. The models
(about 3-4 GB each) download on first use and need about 4 GB of VRAM. Chatterbox puts an inaudible
watermark in everything it generates. Try one short section first (`-c 8`) to judge voice and speed.

## Project layout

| File | Purpose |
|---|---|
| `epub2audiobook/epub_parser.py` | EPUB → chapters/blocks; section classification; note/page-number/header stripping |
| `epub2audiobook/footnotes.py` | finding footnotes by their links and placing them in the text |
| `epub2audiobook/textproc.py` | text normalisation (note markers, typography, roman numerals) and sentence-aware chunking |
| `epub2audiobook/pronounce.py` | respelling of mispronounced words |
| `epub2audiobook/tts.py` | Kokoro engine wrapper (device selection, per-language pipelines) |
| `epub2audiobook/chatterbox_tts.py` | optional Chatterbox engine wrapper (voice cloning, tempo, retry of bad takes) |
| `epub2audiobook/audio.py` | silence trimming/pauses/levelling, per-chapter AAC encoding, M4B mux with chapters/cover, Apple audiobook tagging |
| `epub2audiobook/converter.py` | orchestration: credits, chapters, overlapped encoding, progress/cancel, per-chapter cache |
| `epub2audiobook/gui.py` | wxPython application |
| `epub2audiobook/player.py` | built-in M4B test player (ffprobe/ffmpeg + sounddevice) |
| `epub2audiobook/cli.py`, `app.py` | command-line interface and entry-point dispatcher |
| `setup.ps1`, `run_gui.bat` | Windows setup and launcher |
| `linux/` | desktop entry and icon |

## Troubleshooting

- **"kokoro requires Python <3.13"** — you are using Python 3.13. Use the setup script (it installs
  3.12 privately) or `py -3.12`.
- **"ffmpeg not found"** — install it (`winget install Gyan.FFmpeg`) and open a new terminal so the
  PATH change is picked up; the status bar at the bottom of the GUI shows which ffmpeg is used.
- **CUDA not used** (status bar says "Compute: CPU") — the CPU build of PyTorch is installed. Re-run
  `setup.ps1` without `-Cpu`, or update your NVIDIA driver (CUDA 12.8 needs a driver from 2025 or newer).
- **First conversion is slow to start** — the Kokoro model and the voice files are being downloaded
  from Hugging Face. Set an `HF_TOKEN` environment variable for faster downloads (optional).
- **Mispronounced names/words** — Kokoro uses a dictionary plus espeak-ng fallback. Speed changes do
  not affect pronunciation; see "Fixing pronunciations" for respelling them.

## Roadmap / ideas

- Kokoro voice blending (mix two voices into a custom one).
- A second TTS engine for languages Kokoro lacks (German, Russian, Korean, …), e.g. Qwen3-TTS.
- Batch conversion of several EPUBs on the command line (the GUI has a queue).

## Credits & license

MIT License (see `LICENSE`). Built on [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
(Apache 2.0) by hexgrad, [misaki](https://github.com/hexgrad/misaki), [espeak-ng](https://github.com/espeak-ng/espeak-ng),
[ffmpeg](https://ffmpeg.org/), [wxPython](https://wxpython.org/), [ebooklib](https://github.com/aerkalov/ebooklib),
[mutagen](https://mutagen.readthedocs.io/) and [sounddevice](https://python-sounddevice.readthedocs.io/).
Only convert books you are allowed to make personal copies of.
