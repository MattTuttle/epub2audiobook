"""wxPython GUI for the EPUB -> M4B converter."""
from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import threading
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import wx
import wx.adv

from . import __version__, chatterbox_tts
from .audio import find_ffmpeg, open_in_explorer, write_wav
from .chatterbox_tts import ChatterboxEngine, find_voice, save_voice, saved_voices
from .converter import CancelledError, ConvertOptions, Converter, preview_audio
from .epub_parser import Book, Chapter, detect_language_from_text, load_book
from .player import PlayerFrame
from .pronounce import load_rules, load_text, save_text
from .tts import KokoroEngine, device_description
from .voices import LANGUAGES, VOICES, default_voice, iso_to_kokoro

SETTINGS_FILE = Path.home() / ".epub2audiobook.json"
WORDS_PER_MIN = 155  # Kokoro at speed 1.0, roughly
LEFT_COL_DIP = 300   # width of the left (book + narration) column in DIP

ENGINES = {"kokoro": "Kokoro (fast)", "chatterbox": "Chatterbox (slow)",
           "chatterbox-turbo": "Chatterbox Turbo"}
# Chatterbox sampling controls: key -> (label, min, max, tooltip)
CB_CONTROLS = {
    "exaggeration": ("Expressive:", 0.25, 2.0, "How expressive the reading is. Lower is calmer (default 0.5)."),
    "cfg_weight": ("Pacing:", 0.0, 1.0, "Lower is slower paced (default 0.5)."),
    "temperature": ("Randomness:", 0.05, 2.0, "How much the delivery varies between sentences (default 0.8)."),
}

STATUS_TEXT = {"synth": "synthesizing…", "encode": "encoding…", "done": "✓ done", "cached": "✓ cached"}
JOB_STATUS = {"waiting": "waiting", "running": "converting…", "done": "✓ done", "cancelled": "cancelled", "failed": "✗ failed"}


@dataclass
class Job:
    """A book in the queue, with everything needed to convert it whatever happens in the window meanwhile."""
    source: Book            # as loaded in the window, to tell whether its chapters are the ones on show
    book: Book              # a copy with only the chapters to narrate, see snapshot()
    options: ConvertOptions
    engine_request: tuple[str, str, dict[str, float]]
    voice_label: str
    state: str = "waiting"  # a JOB_STATUS key
    error: str = ""

    @property
    def output_key(self) -> str:
        return os.path.normcase(os.path.abspath(self.options.output_path))


def snapshot(book: Book, chapters: list[Chapter]) -> Book:
    """Book.use_footnotes swaps the blocks of the loaded chapters; these copies keep the ones they have now."""
    return replace(book, chapters=[copy.copy(ch) for ch in chapters])


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text("utf-8"))
    except Exception:
        return {}


def save_settings(d: dict) -> None:
    try:
        SETTINGS_FILE.write_text(json.dumps(d, indent=2), "utf-8")
    except Exception:
        pass


def _wrap_text(win: wx.Window, text: str, width: int) -> str:
    """Word-wrap `text` to `width` pixels using the window's font (never wider than the longest word)."""
    dc = wx.ClientDC(win)
    dc.SetFont(win.GetFont())
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = (cur + " " + word) if cur else word
            if dc.GetTextExtent(cand).width <= width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return "\n".join(lines)


def fmt_minutes(m: float) -> str:
    if m < 1:
        return f"{int(m * 60)}s"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h {mm:02d}m" if h else f"{mm}m"


class TextPreviewDialog(wx.Dialog):
    def __init__(self, parent, title: str, text: str):
        super().__init__(parent, title=f"Extracted text — {title}", size=parent.FromDIP(wx.Size(760, 560)),
                         style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        s = wx.BoxSizer(wx.VERTICAL)
        tc = wx.TextCtrl(self, value=text, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2)
        tc.SetFont(wx.Font(wx.FontInfo(11)))
        s.Add(tc, 1, wx.EXPAND | wx.ALL, self.FromDIP(8))
        s.Add(self.CreateButtonSizer(wx.OK), 0, wx.ALIGN_RIGHT | wx.ALL, self.FromDIP(8))
        self.SetSizer(s)


class AddVoiceDialog(wx.Dialog):
    """Save a clip of a recording as a voice that Chatterbox can clone."""

    def __init__(self, parent):
        super().__init__(parent, title="Add a voice")
        d = self.FromDIP
        self.saved_name: Optional[str] = None
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(wx.StaticText(self, label="Pick 10-30 seconds where only one person speaks, without music or applause.\n"
                                        "The first 6-15 seconds set the delivery. Clone only people who agreed to it."),
              0, wx.ALL, d(10))
        g = wx.FlexGridSizer(0, 2, d(6), d(8))
        g.AddGrowableCol(1, 1)

        def row(label, ctrl):
            g.Add(wx.StaticText(self, label=label), 0, wx.ALIGN_CENTER_VERTICAL)
            g.Add(ctrl, 1, wx.EXPAND)
            return ctrl
        self.recording = row("Recording:", wx.FilePickerCtrl(
            self, message="Choose a recording", style=wx.FLP_OPEN | wx.FLP_FILE_MUST_EXIST | wx.FLP_USE_TEXTCTRL,
            wildcard="Audio and video|*.wav;*.flac;*.mp3;*.m4a;*.m4b;*.ogg;*.opus;*.mp4;*.mkv;*.webm|All files|*"))
        self.voice_name = row("Voice name:", wx.TextCtrl(self))
        self.start = row("Start at (sec or mm:ss):", wx.TextCtrl(self, value="0"))
        self.length = row("Length (sec):", wx.SpinCtrl(self, min=6, max=60, initial=30))
        self.recording.SetMinSize(d(wx.Size(380, -1)))
        s.Add(g, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, d(10))
        s.Add(self.CreateButtonSizer(wx.OK | wx.CANCEL), 0, wx.EXPAND | wx.ALL, d(10))
        self.SetSizerAndFit(s)
        self.Bind(wx.EVT_BUTTON, self._on_ok, id=wx.ID_OK)

    def _on_ok(self, evt):
        name, recording = self.voice_name.GetValue().strip(), self.recording.GetPath()
        try:
            if not os.path.isfile(recording):
                raise ValueError("choose a recording first")
            save_voice(name, recording, self.start.GetValue().strip() or "0", self.length.GetValue())
        except (ValueError, OSError) as e:
            wx.MessageBox(f"The voice was not saved: {e}", "Add a voice", wx.ICON_ERROR, self)
            return
        self.saved_name = name
        evt.Skip()


class PronunciationsDialog(wx.Dialog):
    """Edit the pronunciations file, which the command line uses too."""

    def __init__(self, parent):
        super().__init__(parent, title="Pronunciations", style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        d = self.FromDIP
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(wx.StaticText(self, label="Respell words the way they should sound, one per line: Wyrd = Weird\n"
                                        "This applies to every book and every engine."), 0, wx.ALL, d(10))
        self.text = wx.TextCtrl(self, value=load_text(), style=wx.TE_MULTILINE, size=d(wx.Size(460, 280)))
        self.text.SetFont(wx.Font(wx.FontInfo(11).Family(wx.FONTFAMILY_TELETYPE)))
        s.Add(self.text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, d(10))
        s.Add(self.CreateButtonSizer(wx.OK | wx.CANCEL), 0, wx.EXPAND | wx.ALL, d(10))
        self.SetSizerAndFit(s)
        self.Bind(wx.EVT_BUTTON, self._on_save, id=wx.ID_OK)

    def _on_save(self, _):
        try:
            save_text(self.text.GetValue())
        except (ValueError, OSError) as e:
            wx.MessageBox(f"Not saved: {e}", "Pronunciations", wx.ICON_ERROR, self)
            return
        self.EndModal(wx.ID_OK)


class MainFrame(wx.Frame):
    def __init__(self):
        super().__init__(None, title=f"EPUB → Audiobook v{__version__}")
        self.SetSize(self.FromDIP(wx.Size(1240, 860)))
        self.SetMinSize(self.FromDIP(wx.Size(1000, 700)))
        self.book: Optional[Book] = None
        self.engine: Optional[KokoroEngine | ChatterboxEngine] = None
        self._engine_spec: Optional[tuple[str, str]] = None   # (engine, device) that self.engine was made for
        self.worker: Optional[threading.Thread] = None
        self.jobs: list[Job] = []
        self._job: Optional[Job] = None        # the one being converted
        self._queue_rows: list[Job] = []       # self.jobs as last shown
        self._run: list[Job] = []              # those converted since the queue was started
        self._working = False                  # loading a book or making a preview
        self.cancel_event = threading.Event()
        self.settings = load_settings()
        self._preview_sound: Optional[wx.adv.Sound] = None
        self._player: Optional[PlayerFrame] = None
        self._last_output: Optional[str] = None
        self._build_ui()
        self.CreateStatusBar()
        self.SetStatusText(f"Compute: {device_description()}   •   ffmpeg: {find_ffmpeg() or 'NOT FOUND'}")
        self.Centre()
        self.Bind(wx.EVT_CLOSE, self.on_close)
        if not find_ffmpeg():
            wx.CallAfter(wx.MessageBox, "ffmpeg was not found on PATH.\nInstall it (e.g. `winget install Gyan.FFmpeg`) "
                         "and restart, otherwise the M4B cannot be produced.", "ffmpeg missing", wx.ICON_WARNING)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        d = self.FromDIP
        panel = wx.Panel(self)
        root = wx.BoxSizer(wx.VERTICAL)

        # --- file rows
        grid = wx.FlexGridSizer(2, 2, d(6), d(8))
        grid.AddGrowableCol(1, 1)
        grid.Add(wx.StaticText(panel, label="EPUB file:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.epub_picker = wx.FilePickerCtrl(panel, message="Choose an EPUB", wildcard="EPUB files (*.epub)|*.epub|All files|*.*",
                                             style=wx.FLP_OPEN | wx.FLP_FILE_MUST_EXIST | wx.FLP_USE_TEXTCTRL)
        self.epub_picker.SetInitialDirectory(self.settings.get("last_epub_dir", str(Path.home())))
        grid.Add(self.epub_picker, 1, wx.EXPAND)
        grid.Add(wx.StaticText(panel, label="Output M4B:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.out_picker = wx.FilePickerCtrl(panel, message="Save audiobook as", wildcard="M4B audiobook (*.m4b)|*.m4b",
                                            style=wx.FLP_SAVE | wx.FLP_OVERWRITE_PROMPT | wx.FLP_USE_TEXTCTRL)
        grid.Add(self.out_picker, 1, wx.EXPAND)
        root.Add(grid, 0, wx.EXPAND | wx.ALL, d(10))
        self.epub_picker.Bind(wx.EVT_FILEPICKER_CHANGED, self.on_epub_chosen)

        # --- middle: left (scrollable) info/settings, right chapters
        mid = wx.BoxSizer(wx.HORIZONTAL)
        self.left = wx.ScrolledWindow(panel, style=wx.VSCROLL)
        self.left.SetScrollRate(0, d(10))
        self.left.SetMinSize(wx.Size(d(LEFT_COL_DIP), -1))
        left = wx.BoxSizer(wx.VERTICAL)

        info_sz = wx.StaticBoxSizer(wx.VERTICAL, self.left, "Book")
        ib = info_sz.GetStaticBox()
        self.cover = wx.StaticBitmap(ib, size=d(wx.Size(120, 176)))
        self.cover.SetBitmap(wx.Bitmap(d(wx.Size(120, 176))))
        info_sz.Add(self.cover, 0, wx.ALIGN_CENTER | wx.ALL, d(4))
        self.lbl_title = wx.StaticText(ib, label="No book loaded")
        self.lbl_title.SetFont(self.lbl_title.GetFont().Bold())
        self.lbl_author = wx.StaticText(ib, label="")
        self.lbl_lang = wx.StaticText(ib, label="")
        self._wrap_labels = [self.lbl_title, self.lbl_author, self.lbl_lang]
        for l in self._wrap_labels:
            info_sz.Add(l, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, d(6))
        left.Add(info_sz, 0, wx.EXPAND | wx.BOTTOM, d(8))

        set_sz = wx.StaticBoxSizer(wx.VERTICAL, self.left, "Narration")
        sb = set_sz.GetStaticBox()
        g = wx.FlexGridSizer(0, 2, d(6), d(6))
        g.AddGrowableCol(1, 1)
        g.Add(wx.StaticText(sb, label="Engine:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.engine_choice = wx.Choice(sb, choices=list(ENGINES.values()))
        self._engine_ids = list(ENGINES)
        engine = self.settings.get("engine", "kokoro")
        self.engine_choice.SetSelection(self._engine_ids.index(engine) if engine in ENGINES else 0)
        g.Add(self.engine_choice, 1, wx.EXPAND)
        g.Add(wx.StaticText(sb, label="Language:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.lang_choice = wx.Choice(sb, choices=list(LANGUAGES.values()))
        self._lang_codes = list(LANGUAGES.keys())
        g.Add(self.lang_choice, 1, wx.EXPAND)
        g.Add(wx.StaticText(sb, label="Voice:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.voice_choice = wx.Choice(sb, choices=[])
        g.Add(self.voice_choice, 1, wx.EXPAND)
        self.btn_add_voice = wx.Button(sb, label="Add a voice…")
        self._add_voice_gap = wx.StaticText(sb, label="")
        g.Add(self._add_voice_gap, 0)
        g.Add(self.btn_add_voice, 1, wx.EXPAND)
        self.cb_controls: dict[str, tuple[wx.StaticText, wx.SpinCtrlDouble]] = {}
        for key, (label, lo, hi, tip) in CB_CONTROLS.items():
            lbl = wx.StaticText(sb, label=label)
            spin = wx.SpinCtrlDouble(sb, min=lo, max=hi, inc=0.05,
                                     initial=float(self.settings.get(key, chatterbox_tts.DEFAULTS[key])))
            spin.SetDigits(2)
            lbl.SetToolTip(tip)
            spin.SetToolTip(tip)
            g.Add(lbl, 0, wx.ALIGN_CENTER_VERTICAL)
            g.Add(spin, 0)
            self.cb_controls[key] = (lbl, spin)
        g.Add(wx.StaticText(sb, label="Speed:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.speed = wx.SpinCtrlDouble(sb, min=0.6, max=1.5, inc=0.05, initial=float(self.settings.get("speed", 1.0)))
        self.speed.SetDigits(2)
        g.Add(self.speed, 0)
        g.Add(wx.StaticText(sb, label="Device:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.device_choice = wx.Choice(sb, choices=["Auto", "CUDA (GPU)", "CPU"])
        self.device_choice.SetSelection({"auto": 0, "cuda": 1, "cpu": 2}.get(self.settings.get("device", "auto"), 0))
        g.Add(self.device_choice, 1, wx.EXPAND)
        g.Add(wx.StaticText(sb, label="AAC bitrate:"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.bitrate_choice = wx.Choice(sb, choices=["48k", "64k", "96k", "128k"])
        self.bitrate_choice.SetStringSelection(self.settings.get("bitrate", "64k"))
        g.Add(self.bitrate_choice, 1, wx.EXPAND)
        for c in (self.engine_choice, self.lang_choice, self.voice_choice, self.device_choice, self.bitrate_choice):
            c.SetMinSize(d(wx.Size(120, -1)))   # sizer uses this instead of the (wide) best size; EXPAND fills the column
        set_sz.Add(g, 0, wx.EXPAND | wx.ALL, d(4))
        self.chk_credits = wx.CheckBox(sb, label="Read opening credits (title, subtitle, author)")
        self.chk_credits.SetValue(self.settings.get("read_credits", True))
        self.chk_titles = wx.CheckBox(sb, label="Announce chapter titles")
        self.chk_titles.SetValue(self.settings.get("read_titles", True))
        self.chk_notes = wx.CheckBox(sb, label="Read footnotes")
        self.chk_notes.SetToolTip("Reads each footnote after the sentence it belongs to, between two chimes.")
        self.chk_notes.SetValue(self.settings.get("read_footnotes", False))
        self.chk_notes.Bind(wx.EVT_CHECKBOX, self.on_footnotes)
        self.chk_keep = wx.CheckBox(sb, label="Keep work files when finished")
        self.chk_keep.SetToolTip("Then, after a pronunciation is fixed, converting again only redoes the passages with that word.")
        self.chk_keep.SetValue(self.settings.get("keep_work_files", False))
        for c in (self.chk_credits, self.chk_titles, self.chk_notes, self.chk_keep):
            set_sz.Add(c, 0, wx.LEFT | wx.RIGHT | wx.TOP, d(4))
        self.btn_pronounce = wx.Button(sb, label="Pronunciations…")
        set_sz.Add(self.btn_pronounce, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, d(4))
        prow = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_preview = wx.Button(sb, label="▶ Preview voice")
        self.btn_stop_preview = wx.Button(sb, label="■", size=d(wx.Size(36, -1)))
        prow.Add(self.btn_preview, 1, wx.RIGHT, d(4))
        prow.Add(self.btn_stop_preview, 0)
        set_sz.Add(prow, 0, wx.EXPAND | wx.ALL, d(4))
        left.Add(set_sz, 0, wx.EXPAND | wx.BOTTOM, d(8))

        self.btn_player = wx.Button(self.left, label="Play / test an M4B…")
        left.Add(self.btn_player, 0, wx.EXPAND)
        self.left.SetSizer(left)
        mid.Add(self.left, 0, wx.EXPAND | wx.RIGHT, d(10))

        ch_sz = wx.StaticBoxSizer(wx.VERTICAL, panel, "Chapters (tick the ones to narrate; double-click to see the text)")
        cb = ch_sz.GetStaticBox()
        self.list = wx.ListCtrl(cb, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        self.list.EnableCheckBoxes(True)
        cols = [("#", 46, wx.LIST_FORMAT_RIGHT), ("Title", 400, wx.LIST_FORMAT_LEFT), ("Type", 110, wx.LIST_FORMAT_LEFT),
                ("Words", 70, wx.LIST_FORMAT_RIGHT), ("Est.", 64, wx.LIST_FORMAT_RIGHT), ("Status", 110, wx.LIST_FORMAT_LEFT)]
        for i, (name, w, fmt) in enumerate(cols):
            self.list.InsertColumn(i, name, width=d(w), format=fmt)
        ch_sz.Add(self.list, 1, wx.EXPAND | wx.ALL, d(4))
        brow = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_all = wx.Button(cb, label="Select all")
        self.btn_none = wx.Button(cb, label="Select none")
        self.btn_smart = wx.Button(cb, label="Smart selection")
        self.btn_show = wx.Button(cb, label="Show extracted text…")
        for b in (self.btn_all, self.btn_none, self.btn_smart):
            brow.Add(b, 0, wx.RIGHT, d(4))
        brow.AddStretchSpacer()
        brow.Add(self.btn_show, 0)
        ch_sz.Add(brow, 0, wx.EXPAND | wx.ALL, d(4))
        self.lbl_selection = wx.StaticText(cb, label="")
        ch_sz.Add(self.lbl_selection, 0, wx.LEFT | wx.BOTTOM, d(6))
        mid.Add(ch_sz, 1, wx.EXPAND)
        root.Add(mid, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, d(10))

        # --- bottom: progress + log
        prow2 = wx.BoxSizer(wx.HORIZONTAL)
        self.gauge = wx.Gauge(panel, range=1000)
        prow2.Add(self.gauge, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, d(8))
        self.btn_add = wx.Button(panel, label="Add to queue")
        self.btn_add.SetToolTip("Adds this book with the current settings. If a conversion is running, it follows by itself.")
        self.btn_convert = wx.Button(panel, label="Convert to M4B")
        self.btn_convert.SetToolTip("Adds this book to the queue and starts the queue.")
        self.btn_convert.SetFont(self.btn_convert.GetFont().Bold())
        self.btn_cancel = wx.Button(panel, label="Cancel")
        self.btn_cancel.Disable()
        prow2.Add(self.btn_add, 0, wx.RIGHT, d(4))
        prow2.Add(self.btn_convert, 0, wx.RIGHT, d(4))
        prow2.Add(self.btn_cancel, 0)
        root.Add(prow2, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, d(10))
        self.lbl_status = wx.StaticText(panel, label="Load an EPUB to begin.")
        root.Add(self.lbl_status, 0, wx.LEFT | wx.RIGHT | wx.TOP, d(10))
        bottom = wx.BoxSizer(wx.HORIZONTAL)
        q_sz = wx.StaticBoxSizer(wx.VERTICAL, panel, "Queue (double-click a finished book to play it)")
        qb = q_sz.GetStaticBox()
        self.queue = wx.ListCtrl(qb, style=wx.LC_REPORT | wx.LC_SINGLE_SEL, size=wx.Size(d(480), d(110)))
        for i, (name, w) in enumerate([("Book", 220), ("Voice", 130), ("Status", 100)]):
            self.queue.InsertColumn(i, name, width=d(w))
        q_sz.Add(self.queue, 1, wx.EXPAND | wx.ALL, d(4))
        qrow = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_start = wx.Button(qb, label="Start queue")
        self.btn_start.SetToolTip("Converts the waiting books, and tries cancelled and failed ones again.")
        self.btn_up = wx.Button(qb, label="▲", size=d(wx.Size(36, -1)))
        self.btn_up.SetToolTip("Move up")
        self.btn_down = wx.Button(qb, label="▼", size=d(wx.Size(36, -1)))
        self.btn_down.SetToolTip("Move down")
        self.btn_remove = wx.Button(qb, label="Remove")
        self.btn_clear = wx.Button(qb, label="Clear finished")
        for b in (self.btn_start, self.btn_up, self.btn_down, self.btn_remove, self.btn_clear):
            qrow.Add(b, 0, wx.RIGHT, d(4))
        q_sz.Add(qrow, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, d(4))
        bottom.Add(q_sz, 0, wx.EXPAND | wx.RIGHT, d(10))
        self.log = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL, size=wx.Size(-1, d(120)))
        self.log.SetFont(wx.Font(wx.FontInfo(9).Family(wx.FONTFAMILY_TELETYPE)))
        bottom.Add(self.log, 1, wx.EXPAND)
        root.Add(bottom, 0, wx.EXPAND | wx.ALL, d(10))
        panel.SetSizer(root)

        # events
        self.engine_choice.Bind(wx.EVT_CHOICE, self.on_engine_changed)
        self.btn_add_voice.Bind(wx.EVT_BUTTON, self.on_add_voice)
        self.btn_pronounce.Bind(wx.EVT_BUTTON, self.on_pronunciations)
        self.lang_choice.Bind(wx.EVT_CHOICE, self.on_lang_changed)
        self.btn_all.Bind(wx.EVT_BUTTON, lambda e: self._set_all(True))
        self.btn_none.Bind(wx.EVT_BUTTON, lambda e: self._set_all(False))
        self.btn_smart.Bind(wx.EVT_BUTTON, lambda e: self._smart_select())
        self.btn_show.Bind(wx.EVT_BUTTON, self.on_show_text)
        self.list.Bind(wx.EVT_LIST_ITEM_CHECKED, lambda e: self._update_selection_label())
        self.list.Bind(wx.EVT_LIST_ITEM_UNCHECKED, lambda e: self._update_selection_label())
        self.list.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self.on_show_text)
        self.btn_preview.Bind(wx.EVT_BUTTON, self.on_preview)
        self.btn_stop_preview.Bind(wx.EVT_BUTTON, lambda e: self._stop_preview())
        self.btn_player.Bind(wx.EVT_BUTTON, lambda e: self.open_player(self._last_output))
        self.btn_add.Bind(wx.EVT_BUTTON, lambda e: self._enqueue("Add to queue"))
        self.btn_convert.Bind(wx.EVT_BUTTON, self.on_convert)
        self.btn_start.Bind(wx.EVT_BUTTON, self.on_start_queue)
        self.btn_up.Bind(wx.EVT_BUTTON, lambda e: self._move_job(-1))
        self.btn_down.Bind(wx.EVT_BUTTON, lambda e: self._move_job(1))
        self.btn_remove.Bind(wx.EVT_BUTTON, self.on_remove_job)
        self.btn_clear.Bind(wx.EVT_BUTTON, self.on_clear_finished)
        self.queue.Bind(wx.EVT_LIST_ITEM_SELECTED, lambda e: self._update_enabled())
        self.queue.Bind(wx.EVT_LIST_ITEM_DESELECTED, lambda e: self._update_enabled())
        self.queue.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self.on_job_activated)
        self.btn_cancel.Bind(wx.EVT_BUTTON, self.on_cancel)
        self.speed.Bind(wx.EVT_SPINCTRLDOUBLE, lambda e: self._update_selection_label())
        self.left.Bind(wx.EVT_SIZE, self._on_left_size)

        self._set_lang(self.settings.get("lang", "a"), voice=self.settings.get("voice"))
        self._show_engine_controls()
        self._update_enabled()

    # ------------------------------------------------------------------ helpers
    def _log(self, msg: str):
        self.log.AppendText(msg + "\n")

    def _on_left_size(self, evt):
        evt.Skip()
        wx.CallAfter(self._rewrap)

    def _rewrap(self):
        if not self:
            return
        width = self.left.GetClientSize().width - self.FromDIP(28)
        if width < 60:
            return
        for l in self._wrap_labels:
            text = getattr(l, "_full_text", l.GetLabel())
            l._full_text = text
            l.SetLabel(_wrap_text(l, text, width))
            l.SetMinSize(wx.Size(width, -1))
        self.left.Layout()
        self.left.FitInside()

    def _set_wrapped(self, label: wx.StaticText, text: str):
        label._full_text = text
        label.SetLabel(text)
        self._rewrap()

    def _set_lang(self, code: str, voice: Optional[str] = None):
        if code not in self._lang_codes:
            code = "a"
        self.lang_choice.SetSelection(self._lang_codes.index(code))
        self._fill_voices(code, voice)

    def _fill_voices(self, code: str, voice: Optional[str] = None):
        """`voice` is a Kokoro voice id; Chatterbox remembers its own voice, whatever the language."""
        self.voice_choice.Clear()
        if self.current_engine() != "kokoro":
            names = saved_voices()
            self._voice_ids = [""] + names
            self.voice_choice.Append("Built-in voice")
            for name in names:
                self.voice_choice.Append(name)
            last = self.settings.get("chatterbox_voice", "")
            self.voice_choice.SetSelection(self._voice_ids.index(last) if last in self._voice_ids else 0)
            return
        self._voice_ids = [v for v, _ in VOICES[code]]
        for v, label in VOICES[code]:
            self.voice_choice.Append(f"{label}  [{v}]")
        sel = self._voice_ids.index(voice) if voice in self._voice_ids else 0
        self.voice_choice.SetSelection(sel)

    def current_engine(self) -> str:
        return self._engine_ids[max(0, self.engine_choice.GetSelection())]

    def _chatterbox_settings(self) -> dict[str, float]:
        """The sampling controls that apply to the current engine and differ from their default."""
        out = {}
        for key, (_, spin) in self.cb_controls.items():
            value = round(spin.GetValue(), 2)
            if value != chatterbox_tts.DEFAULTS[key] and self._control_applies(key):
                out[key] = value
        return out

    def _control_applies(self, key: str) -> bool:
        engine = self.current_engine()
        return engine == "chatterbox" or (engine == "chatterbox-turbo" and key == "temperature")

    def _show_engine_controls(self):
        chatterbox = self.current_engine() != "kokoro"
        self.btn_add_voice.Show(chatterbox)
        self._add_voice_gap.Show(chatterbox)
        for key, ctrls in self.cb_controls.items():
            for c in ctrls:
                c.Show(self._control_applies(key))
        self.left.Layout()
        self.left.FitInside()

    def on_engine_changed(self, _):
        self._fill_voices(self.current_lang(), self.settings.get(f"voice_{self.current_lang()}"))
        self._show_engine_controls()

    def on_add_voice(self, _):
        with AddVoiceDialog(self) as dlg:
            if dlg.ShowModal() == wx.ID_OK and dlg.saved_name:
                self.settings["chatterbox_voice"] = dlg.saved_name
                self._fill_voices(self.current_lang())
                self._log(f"Saved voice '{dlg.saved_name}'. Use Preview voice to hear it.")

    def on_pronunciations(self, _):
        with PronunciationsDialog(self) as dlg:
            dlg.ShowModal()

    def _narration_options(self, title: str) -> Optional[dict]:
        """ConvertOptions fields for the chosen engine, voice and pronunciations; None (after telling why) if
        they cannot be used."""
        engine, lang = self.current_engine(), self.current_lang()
        try:
            opts = {"lang": lang, "speed": float(self.speed.GetValue()), "device": self.current_device(),
                    "pronunciations": load_rules()}
            if engine == "kokoro":
                return {**opts, "voice": self.current_voice()}
            if why := chatterbox_tts.problem(lang):
                raise ValueError(why)
            name = self.current_voice()
            path = find_voice(name) if name else None
            if name and not path:
                raise ValueError(f"The saved voice {name!r} no longer exists.")
            return {**opts, **chatterbox_tts.convert_options(engine, str(path or ""), self._chatterbox_settings())}
        except (ValueError, OSError) as e:
            wx.MessageBox(str(e), title, wx.ICON_ERROR)
            return None

    def current_lang(self) -> str:
        return self._lang_codes[max(0, self.lang_choice.GetSelection())]

    def current_voice(self) -> str:
        i = self.voice_choice.GetSelection()
        return self._voice_ids[i] if 0 <= i < len(self._voice_ids) else default_voice(self.current_lang())

    def current_device(self) -> str:
        return ["auto", "cuda", "cpu"][max(0, self.device_choice.GetSelection())]

    def on_lang_changed(self, _):
        self._fill_voices(self.current_lang(), self.settings.get(f"voice_{self.current_lang()}"))

    def _engine_request(self) -> tuple[str, str, dict[str, float]]:
        """What _get_engine needs to know; call this in the GUI thread."""
        return self.current_engine(), self.current_device(), self._chatterbox_settings()

    def _get_engine(self, request: tuple[str, str, dict[str, float]]) -> KokoroEngine | ChatterboxEngine:
        name, device, settings = request
        if self.engine is None or self._engine_spec != (name, device):
            if self.engine is not None:
                self.engine.release()   # two models may not fit on the GPU together
            self.engine = KokoroEngine(device) if name == "kokoro" else ChatterboxEngine(device, name == "chatterbox-turbo")
            self._engine_spec = (name, device)
        if isinstance(self.engine, ChatterboxEngine):
            self.engine.configure(**settings)
        return self.engine

    def _selected_chapters(self) -> list[Chapter]:
        if not self.book:
            return []
        # While a book is being loaded, ticking a row gets us here before all rows exist, and asking the generic
        # (Linux/macOS) list control about a missing row crashes the process.
        rows = min(self.list.GetItemCount(), len(self.book.chapters))
        return [self.book.chapters[i] for i in range(rows) if self.list.IsItemChecked(i)]

    def _set_all(self, value: bool):
        for i in range(self.list.GetItemCount()):
            self.list.CheckItem(i, value)
        self._update_selection_label()

    def _smart_select(self):
        if not self.book:
            return
        for i, ch in enumerate(self.book.chapters):
            self.list.CheckItem(i, ch.include_default)
        self._update_selection_label()

    def _update_selection_label(self):
        chs = self._selected_chapters()
        words = sum(c.words for c in chs)
        est = words / (WORDS_PER_MIN * float(self.speed.GetValue() or 1.0))
        self.lbl_selection.SetLabel(f"{len(chs)} chapters selected — {words:,} words — about {fmt_minutes(est)} of audio")

    def _set_status_col(self, job: Job, chapter_index: int, state: str):
        """chapter_index is Chapter.index (1-based); 0 = opening credits (not in the list)."""
        if self.book is not job.source or chapter_index <= 0:
            return
        row = chapter_index - 1
        if 0 <= row < self.list.GetItemCount():
            self.list.SetItem(row, 5, STATUS_TEXT.get(state, state))
            if state in ("synth", "encode"):
                self.list.EnsureVisible(row)

    def _busy(self, busy: bool):
        """While a book is being loaded or a preview made. A conversion only blocks what would disturb it."""
        self._working = busy
        self._update_enabled()

    def _update_enabled(self):
        for w in (self.epub_picker, self.out_picker, self.btn_add, self.btn_all, self.btn_none,
                  self.btn_smart, self.lang_choice, self.voice_choice, self.speed, self.device_choice, self.bitrate_choice,
                  self.chk_titles, self.chk_credits, self.chk_notes, self.chk_keep, self.engine_choice, self.btn_add_voice,
                  self.btn_pronounce, *(spin for _, spin in self.cb_controls.values())):
            w.Enable(not self._working)
        idle = not self._working and self._job is None
        self.btn_convert.Enable(idle)
        self.btn_preview.Enable(idle)       # it needs the engine, and may need another one
        self.btn_start.Enable(idle and any(j.state != "done" for j in self.jobs))
        self.btn_cancel.Enable(self._job is not None and not self.cancel_event.is_set())
        i = self.queue.GetFirstSelected()
        self.btn_up.Enable(i > 0)
        self.btn_down.Enable(0 <= i < len(self.jobs) - 1)
        self.btn_remove.Enable(0 <= i < len(self.jobs) and self.jobs[i] is not self._job)
        self.btn_clear.Enable(any(j.state == "done" for j in self.jobs))

    def _set_status(self, msg: str):
        """For everything but the conversion itself, whose progress is not to be overwritten."""
        if self._job is None:
            self.lbl_status.SetLabel(msg)

    # ------------------------------------------------------------------ load
    def on_epub_chosen(self, _):
        path = self.epub_picker.GetPath()
        if not path or not os.path.exists(path):
            return
        self.settings["last_epub_dir"] = str(Path(path).parent)
        self._set_status("Parsing EPUB…")
        self._busy(True)
        self.btn_cancel.Disable()

        def work():
            try:
                book = load_book(path)
                iso_guess = detect_language_from_text(book.chapters) if not book.kokoro_lang else None
                wx.CallAfter(self._book_loaded, book, iso_guess)
            except Exception as e:
                wx.CallAfter(self._load_failed, e)

        threading.Thread(target=work, daemon=True).start()

    def _load_failed(self, e: Exception):
        self._busy(False)
        self._set_status("Failed to load EPUB.")
        self._log("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
        wx.MessageBox(f"Could not read this EPUB:\n{e}", "Error", wx.ICON_ERROR)

    def _book_loaded(self, book: Book, iso_guess: Optional[str]):
        self.book = book
        book.use_footnotes(self.chk_notes.GetValue())
        self._busy(False)
        self._set_wrapped(self.lbl_title, book.title + (f": {book.subtitle}" if book.subtitle else ""))
        self._set_wrapped(self.lbl_author, book.author)
        lang = book.kokoro_lang
        note = f"Language: {book.language_iso or '?'}"
        if not lang and iso_guess:
            lang = iso_to_kokoro(iso_guess)
            note += f" (detected: {iso_guess})"
        if lang:
            self._set_lang(lang, voice=self.settings.get(f"voice_{lang}"))
            note += f" → {LANGUAGES[lang]}"
        else:
            note += " — not supported by Kokoro, pick a language manually"
        self._set_wrapped(self.lbl_lang, note)
        # cover
        tw, th = self.FromDIP(wx.Size(120, 176)).Get()
        bmp = wx.Bitmap(tw, th)
        if book.cover_bytes:
            try:
                img = wx.Image(io.BytesIO(book.cover_bytes))
                if img.IsOk():
                    sc = min(tw / img.GetWidth(), th / img.GetHeight())
                    img = img.Scale(max(1, int(img.GetWidth() * sc)), max(1, int(img.GetHeight() * sc)), wx.IMAGE_QUALITY_HIGH)
                    bmp = wx.Bitmap(img)
            except Exception:
                pass
        self.cover.SetBitmap(bmp)
        # chapters
        self.list.DeleteAllItems()
        for i, ch in enumerate(book.chapters):
            idx = self.list.InsertItem(i, str(ch.index))
            self.list.SetItem(idx, 1, ch.title)
            self.list.SetItem(idx, 2, ch.kind)
            self._set_length_cols(idx, ch)
            self.list.CheckItem(idx, ch.include_default)
            if not ch.include_default:
                self.list.SetItemTextColour(idx, wx.Colour(130, 130, 130))
        self._update_selection_label()
        safe = "".join(c for c in book.title if c not in '<>:"/\\|?*').strip() or "audiobook"
        out_dir = self.settings.get("last_out_dir") or str(Path(book.path).parent)
        self.out_picker.SetPath(str(Path(out_dir) / f"{safe}.m4b"))
        skipped = [c.title for c in book.chapters if not c.include_default]
        self._log(f"Loaded '{book.title}': {len(book.chapters)} sections, {sum(c.words for c in book.chapters):,} words. "
                  f"Skipping by default: {len(skipped)} ({', '.join(s[:25] for s in skipped[:8])}{'…' if len(skipped) > 8 else ''})")
        if book.footnotes:
            self._log(f"This book has {book.footnotes} footnotes. 'Read footnotes' decides whether they are read.")
        self._set_status("Review the chapter selection, then convert the book or add it to the queue.")
        self.Layout()
        self._rewrap()

    def _set_length_cols(self, row: int, ch: Chapter):
        self.list.SetItem(row, 3, f"{ch.words:,}")
        self.list.SetItem(row, 4, fmt_minutes(ch.words / WORDS_PER_MIN))

    def on_footnotes(self, _):
        if not self.book:
            return
        self.book.use_footnotes(self.chk_notes.GetValue())
        for row, ch in enumerate(self.book.chapters):
            self._set_length_cols(row, ch)
        self._update_selection_label()

    def on_show_text(self, _):
        i = self.list.GetFirstSelected()
        if not self.book or i < 0:
            wx.MessageBox("Select a chapter in the list first.", "Show text", wx.ICON_INFORMATION)
            return
        ch = self.book.chapters[i]
        lines = []
        for b in ch.blocks:
            lines.append(f"\n{b.as_text()}\n" if b.kind in ("break", "heading") else b.as_text() + "\n")
        TextPreviewDialog(self, ch.title, "\n".join(lines) or "(no narratable text)").ShowModal()

    # ------------------------------------------------------------------ preview
    def on_preview(self, _):
        if not self.book:
            wx.MessageBox("Load an EPUB first.", "Preview", wx.ICON_INFORMATION)
            return
        i = self.list.GetFirstSelected()
        chs = self._selected_chapters()
        ch = self.book.chapters[i] if i >= 0 else (chs[0] if chs else None)
        text = " ".join(b.text for b in ch.blocks if b.kind == "para")[:600] if ch else ""
        if not text:
            text = "This is a preview of the selected voice, reading a short sample so you can judge its tone and pacing."
        opts = self._narration_options("Preview")
        if opts is None:
            return
        request = self._engine_request()
        self._stop_preview()
        self._busy(True)
        self.btn_cancel.Disable()
        self.lbl_status.SetLabel(f"Synthesizing preview with {self.voice_choice.GetStringSelection()}… (first run downloads the model)")

        def work():
            try:
                audio = preview_audio(opts["lang"], opts["voice"], text, opts["speed"], self._get_engine(request),
                                      opts.get("max_chars", ConvertOptions.max_chars), opts["pronunciations"])
                tmp = Path(tempfile.gettempdir()) / "epub2audiobook_preview.wav"
                write_wav(tmp, audio)
                wx.CallAfter(self._play_preview, tmp)
            except Exception as e:
                wx.CallAfter(self._preview_failed, e)

        threading.Thread(target=work, daemon=True).start()

    def _play_preview(self, path: Path):
        self._busy(False)
        self.lbl_status.SetLabel("Playing preview…")
        self._preview_sound = wx.adv.Sound(str(path))
        if self._preview_sound.IsOk():
            self._preview_sound.Play(wx.adv.SOUND_ASYNC)
        else:
            self.lbl_status.SetLabel("Could not play preview (wx.adv.Sound).")

    def _stop_preview(self):
        try:
            wx.adv.Sound.Stop()
        except Exception:
            pass

    def _preview_failed(self, e: Exception):
        self._busy(False)
        self.lbl_status.SetLabel("Preview failed.")
        self._log("ERROR: " + "".join(traceback.format_exception(type(e), e, e.__traceback__)).strip())

    # ------------------------------------------------------------------ player
    def open_player(self, path: Optional[str] = None):
        if self._player and self._player:
            try:
                self._player.Raise()
                if path:
                    self._player.load(path)
                return
            except RuntimeError:
                self._player = None
        self._player = PlayerFrame(self, path if path and os.path.exists(path) else None)
        self._player.Bind(wx.EVT_WINDOW_DESTROY, self._player_closed)
        self._player.Show()
        if not path:
            wx.CallAfter(self._player._on_open, None)

    def _player_closed(self, evt):
        if evt.GetEventObject() is self._player:
            self._player = None
        evt.Skip()

    # ------------------------------------------------------------------ queue
    def _show_queue(self, select: Optional[Job] = None):
        """Fill the list from self.jobs, keeping `select` (default: what was selected) selected."""
        i = self.queue.GetFirstSelected()
        if select is None and 0 <= i < len(self._queue_rows):
            select = self._queue_rows[i]
        self._queue_rows = list(self.jobs)
        self.queue.DeleteAllItems()
        for row, job in enumerate(self.jobs):
            self.queue.InsertItem(row, job.book.title)
            self.queue.SetItem(row, 1, job.voice_label)
            self.queue.SetItem(row, 2, JOB_STATUS[job.state])
            if job is select:
                self.queue.Select(row)
                self.queue.EnsureVisible(row)
        self._update_enabled()

    def _move_job(self, step: int):
        i = self.queue.GetFirstSelected()
        if 0 <= i < len(self.jobs) and 0 <= i + step < len(self.jobs):
            self.jobs[i], self.jobs[i + step] = self.jobs[i + step], self.jobs[i]
            self._show_queue()

    def on_remove_job(self, _):
        i = self.queue.GetFirstSelected()
        if 0 <= i < len(self.jobs) and self.jobs[i] is not self._job:
            del self.jobs[i]
            self._show_queue(self.jobs[min(i, len(self.jobs) - 1)] if self.jobs else None)

    def on_clear_finished(self, _):
        self.jobs = [j for j in self.jobs if j.state != "done"]
        self._show_queue()

    def on_job_activated(self, evt):
        job = self.jobs[evt.GetIndex()]
        if job.state == "done":
            self.open_player(job.options.output_path)

    def _enqueue(self, title: str) -> bool:
        """Put the loaded book in the queue with the current settings; False (after telling why) if it cannot be."""
        if not self.book:
            wx.MessageBox("Load an EPUB first.", title, wx.ICON_INFORMATION)
            return False
        chapters = self._selected_chapters()
        if not chapters:
            wx.MessageBox("No chapters are selected.", title, wx.ICON_INFORMATION)
            return False
        out = self.out_picker.GetPath()
        if not out:
            wx.MessageBox("Choose an output file.", title, wx.ICON_INFORMATION)
            return False
        if not out.lower().endswith(".m4b"):
            out += ".m4b"
        narration = self._narration_options(title)
        if narration is None:
            return False
        request = self._engine_request()
        lang = self.current_lang()
        opts = ConvertOptions(output_path=out, **narration, bitrate=self.bitrate_choice.GetStringSelection() or "64k",
                              read_titles=self.chk_titles.GetValue(), read_credits=self.chk_credits.GetValue(),
                              keep_work_files=self.chk_keep.GetValue())
        job = Job(self.book, snapshot(self.book, chapters), opts, request, self.voice_choice.GetStringSelection())
        same = next((j for j in self.jobs if j.output_key == job.output_key), None)
        if same and (same is self._job or os.path.abspath(same.book.path) != os.path.abspath(job.book.path)):
            what = "is being converted to" if same is self._job else "in the queue has"
            wx.MessageBox(f"'{same.book.title}' {what} the same output file:\n{out}\n\nChoose another output file.",
                          title, wx.ICON_INFORMATION)
            return False
        if request[0] == "kokoro":
            self.settings.update({"voice": opts.voice, f"voice_{lang}": opts.voice})
        else:
            self.settings["chatterbox_voice"] = self.current_voice()
            self.settings.update({k: round(spin.GetValue(), 2) for k, (_, spin) in self.cb_controls.items()})
        self.settings.update({"engine": request[0], "lang": lang, "speed": opts.speed,
                              "device": opts.device, "bitrate": opts.bitrate, "read_titles": opts.read_titles,
                              "read_credits": opts.read_credits, "read_footnotes": self.chk_notes.GetValue(),
                              "keep_work_files": opts.keep_work_files,
                              "last_out_dir": str(Path(out).parent)})
        save_settings(self.settings)
        if same:    # the same book again: the new settings replace the old ones
            self.jobs[self.jobs.index(same)] = job
        else:
            self.jobs.append(job)
        self._show_queue(job)
        done = "Updated in the queue" if same else "Added to the queue"
        self._log(f"{done}: '{job.book.title}' ({len(chapters)} chapters) -> {out}")
        self._set_status(f"{done}. Load another book, or start the queue.")
        return True

    # ------------------------------------------------------------------ convert
    def on_convert(self, _):
        if self._enqueue("Convert"):
            self._start_queue()

    def on_start_queue(self, _):
        for job in self.jobs:
            if job.state in ("cancelled", "failed"):
                job.state = "waiting"
        self._start_queue()

    def _start_queue(self):
        self._stop_preview()
        self.cancel_event.clear()
        self._run = []
        self._next_job()

    def _next_job(self):
        """Convert the first waiting book; once there is none, the queue is finished."""
        job = self._job = next((j for j in self.jobs if j.state == "waiting"), None)
        if job is None:
            self._show_queue()
            self._queue_finished()
            return
        job.state, job.error = "running", ""
        self._run.append(job)
        self._show_queue()
        self.gauge.SetValue(0)
        if self.book is job.source:
            for row in range(self.list.GetItemCount()):
                self.list.SetItem(row, 5, "")
        self._log("=" * 60)

        def on_progress(frac: float, msg: str):
            wx.CallAfter(self._on_progress, job, frac, msg)

        def on_log(msg: str):
            wx.CallAfter(self._log, msg)

        def on_chapter(idx: int, state: str):
            wx.CallAfter(self._set_status_col, job, idx, state)

        def work():
            try:
                job.options.pronunciations = load_rules()   # they may have been corrected while the book was waiting
                Converter(job.book, job.book.chapters, job.options, on_progress, on_log, self.cancel_event,
                          self._get_engine(job.engine_request), on_chapter=on_chapter).run()
                wx.CallAfter(self._job_ended, job, "done")
            except CancelledError:
                wx.CallAfter(self._job_ended, job, "cancelled")
            except Exception as e:
                wx.CallAfter(self._job_ended, job, "failed", str(e) or type(e).__name__, traceback.format_exc().strip())

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def on_cancel(self, _):
        self.cancel_event.set()
        self.lbl_status.SetLabel("Cancelling…")
        self._update_enabled()

    def _on_progress(self, job: Job, frac: float, msg: str):
        if job is not self._job or self.cancel_event.is_set():
            return
        self.gauge.SetValue(int(max(0.0, min(1.0, frac)) * 1000))
        waiting = sum(j.state == "waiting" for j in self.jobs)
        self.lbl_status.SetLabel(f"{job.book.title[:40]}: {msg}" + (f"   •   {waiting} more in the queue" if waiting else ""))

    def _job_ended(self, job: Job, state: str, error: str = "", details: str = ""):
        job.state, job.error = state, error
        if state == "done":
            self._last_output = job.options.output_path
        elif state == "failed":
            self._log("ERROR: " + details)
        if not self.cancel_event.is_set():
            self._next_job()
            return
        self._job = None
        self._show_queue()
        self._log("Cancelled by user.")
        self.lbl_status.SetLabel("Cancelled. Everything finished so far is kept; Start queue continues there.")

    def _queue_finished(self):
        done = [j for j in self._run if j.state == "done"]
        failed = [j for j in self._run if j.state == "failed"]
        self.RequestUserAttention()
        if failed:
            summary = f"{len(done)} of {len(self._run)} audiobooks created." if len(self._run) > 1 else "Conversion failed."
            self.lbl_status.SetLabel(summary)
            wx.MessageBox(summary + "\n\n" + "\n".join(f"'{j.book.title}' failed: {j.error}" for j in failed),
                          "Error", wx.ICON_ERROR)
            return
        self.gauge.SetValue(1000)
        outputs = [j.options.output_path for j in done]
        self.lbl_status.SetLabel(f"Done: {outputs[0]}" if len(outputs) == 1 else f"Done: {len(outputs)} audiobooks created.")
        dlg = wx.MessageDialog(self, ("Audiobook" if len(outputs) == 1 else f"{len(outputs)} audiobooks") + " created:\n"
                               + "\n".join(outputs), "Finished", wx.YES_NO | wx.CANCEL | wx.ICON_INFORMATION)
        dlg.SetYesNoCancelLabels("▶ Test in player", "Open folder", "Close")
        r = dlg.ShowModal()
        dlg.Destroy()
        if r == wx.ID_YES:
            self.open_player(outputs[-1])
        elif r == wx.ID_NO:
            open_in_explorer(outputs[-1])

    def on_close(self, evt):
        if self.worker and self.worker.is_alive():
            if wx.MessageBox("A conversion is running. Cancel it and quit? The queue is not saved.", "Quit",
                             wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
                return
            self.cancel_event.set()
        elif any(j.state == "waiting" for j in self.jobs):
            if wx.MessageBox("There are books waiting in the queue, which is not saved. Quit anyway?", "Quit",
                             wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
                return
        save_settings(self.settings)
        self._stop_preview()
        if self._player:
            try:
                self._player.Close()
            except Exception:
                pass
        self.Destroy()


def main(epub_path: Optional[str] = None):
    app = wx.App(False)
    frame = MainFrame()
    frame.Show()
    if epub_path and os.path.exists(epub_path):
        frame.epub_picker.SetPath(os.path.abspath(epub_path))
        wx.CallAfter(frame.on_epub_chosen, None)
    app.MainLoop()


if __name__ == "__main__":
    main()
