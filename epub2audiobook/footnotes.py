"""Footnotes: find them by following the links from their markers, and place them after the sentence they belong to.

Publishers name and nest footnote markup in countless ways, but a marker is always a short link ("*", "12") to a
note that starts with the same marker. While the text is extracted, each marker is replaced by a token that survives
cleaning; afterwards `strip_tokens` removes the tokens and `place_notes` turns them into "note" blocks.
"""
from __future__ import annotations

import copy
import posixpath
import re
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Tag

from .textproc import split_sentences

_MARK_RE = re.compile(r"[\[(]?\s*(\d{1,3}|[*†‡§¶]{1,5})\s*[\])]?\.?")
_LEADING_MARK_RE = re.compile(r"^\s*(?:[*†‡§¶]+|[\[(]?\d{1,3}[\]).]+)\s*")
_INNER_MARK_RE = re.compile(r"(?<=\S)\s?[*†‡§¶]{1,3}(?=[\s.,;:!?]|$)")
_TOKEN_RE = re.compile(r"\s*(\d+)")
_BLOCKS = ["p", "div", "li", "dd", "dt", "td", "blockquote", "section", "aside", "article", "body",
           "h1", "h2", "h3", "h4", "h5", "h6"]
_NOTE_TYPES = {"footnote", "endnote", "rearnote", "doc-footnote", "doc-endnote"}


@dataclass
class Notes:
    """The notes of a book. Number n is the n-th marker; its text is in `elements[n]`."""
    elements: list[list[Tag]] = field(default_factory=list)
    files: set[str] = field(default_factory=set)        # documents that hold nothing but notes


def _types(tag: Tag) -> set[str]:
    return set(f"{tag.get('epub:type', '')} {tag.get('role', '')}".lower().split())


def _block_of(tag: Tag) -> Tag:
    return tag if tag.name in _BLOCKS else (tag.find_parent(_BLOCKS) or tag)


def _mark(text: str) -> Optional[str]:
    m = _MARK_RE.fullmatch(text.strip())
    return m.group(1) if m else None


def _has_text_before(tag: Tag, block: Tag) -> bool:
    for s in tag.previous_elements:
        if s is block:
            return False
        if isinstance(s, NavigableString) and s.strip():
            return True
    return False


def _note_at(soup: BeautifulSoup, anchor: str, mark: str) -> Optional[Tag]:
    """The block holding the note that `anchor` points to, or None if it is not a note (a page, a chapter...)."""
    el = soup.find(id=anchor) or soup.find("a", attrs={"name": anchor})
    if el is None:
        return None
    block = _block_of(el)
    if block.name == "body":
        return None
    text = block.get_text().strip()
    starts_with_mark = text.startswith(mark) and not text[len(mark):len(mark) + 1].isdigit()
    if text and (starts_with_mark or _NOTE_TYPES & (_types(el) | _types(block))):
        return block
    return None


def mark_notes(docs: dict[str, BeautifulSoup]) -> Notes:
    """Replace the footnote markers in `docs` (file name -> document) by tokens, and take out the notes."""
    notes = Notes()
    found: list[tuple[str, Tag, str, Tag]] = []         # (file of the marker, marker, file of the note, note)
    for name, soup in docs.items():
        for a in soup.find_all("a", href=True):
            mark = _mark(a.get_text())
            href, _, anchor = str(a["href"]).partition("#")
            if not mark or not anchor:
                continue
            # a note starts with a link back to its marker, which looks the same
            if not _has_text_before(a, _block_of(a)) and "noteref" not in str(a.get("epub:type", "")):
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(href))) if href else name
            note = _note_at(docs[target], unquote(anchor), mark) if target in docs else None
            if note is not None and a not in note.descendants:
                found.append((name, a, target, note))

    # A file that starts with a note holds only notes; there, a note goes on until the next one starts.
    starts: dict[str, list[Tag]] = {}
    for _, _, target, note in found:
        if not any(note is n for n in starts.setdefault(target, [])):
            starts[target].append(note)
    parts: dict[int, list[Tag]] = {id(n): [n] for ns in starts.values() for n in ns}
    for target, ns in starts.items():
        body = docs[target].body or docs[target]
        current: Optional[Tag] = None
        is_note_file = True
        for s in body.find_all(string=True):
            if not s.strip():
                continue
            owner = next((n for n in ns if any(p is n for p in s.parents)), None)
            if owner is not None:
                current = owner
            elif current is None:
                if _block_of(s.parent).name not in {"h1", "h2", "h3"}:
                    is_note_file = False
                    break
            else:
                block = _block_of(s.parent)
                if block.name != "body" and not any(n in block.descendants for n in ns) \
                        and not any(p is b for b in parts[id(current)] for p in s.parents):
                    parts[id(current)].append(block)
        if is_note_file:
            notes.files.add(target)
        else:
            for n in ns:
                parts[id(n)] = [n]

    for _, a, _, note in found:
        outer, text = a, a.get_text().strip()
        while outer.parent is not None and outer.parent.name not in _BLOCKS and outer.parent.get_text().strip() == text:
            outer = outer.parent                        # the <sup> or <span> around the link
        outer.replace_with(f"{len(notes.elements)}")
        notes.elements.append(parts[id(note)])
    # copies, because documents lose everything marked as a footnote when they are cleaned
    taken = notes.elements
    notes.elements = [[_unmarked_copy(el) for el in els] for els in taken]
    for (_, _, target, _), els in zip(found, taken):
        if target not in notes.files:
            for el in els:
                el.extract()
    return notes


def _unmarked_copy(el: Tag) -> Tag:
    el = copy.copy(el)
    for tag in [el, *el.find_all(True)]:
        if tag.name == "aside":
            tag.name = "div"
        if re.search("note", " ".join(str(tag.get(k, "")) for k in ("class", "id", "epub:type", "role")), re.I):
            for k in ("class", "id", "epub:type", "role"):
                tag.attrs.pop(k, None)
    return el


def strip_tokens(text: str) -> str:
    return _TOKEN_RE.sub("", text).strip()


def clean_note(text: str) -> tuple[str, bool]:
    """Note text without markers, and whether it started with one."""
    out = _LEADING_MARK_RE.sub("", text)
    return _INNER_MARK_RE.sub("", out).strip(), out != text


def place_notes(blocks: list, texts: Callable[[int], list[str]], lang: str, make_note: Callable[[str, bool], object],
                make_para: Callable[[str], object]) -> list:
    """Replace the tokens in `blocks` by note blocks, each after the sentence (or heading) with its marker.

    `texts` gives the paragraphs of a note. `make_note(text, continued)` creates a block; a further paragraph of the
    same note is `continued`.
    """
    out: list = []

    def add_note(n: int, above: frozenset[int]):
        if n in above:
            return
        for i, raw in enumerate(texts(n)):
            # a later paragraph with its own marker is a note on the note
            text, marked = clean_note(strip_tokens(raw))
            if text:
                out.append(make_note(text, i > 0 and not marked))
            for m in _TOKEN_RE.finditer(raw):
                add_note(int(m.group(1)), above | {n})

    for b in blocks:
        marks: list[tuple[int, int]] = []               # (position in the text without tokens, note)
        removed = 0
        for m in _TOKEN_RE.finditer(b.text):
            marks.append((m.start() - removed, int(m.group(1))))
            removed += len(m.group(0))
        if not marks:
            out.append(b)
            continue
        text = _TOKEN_RE.sub("", b.text)
        if b.kind != "para":
            b = copy.copy(b)
            b.text = text.strip()
            out.append(b)
            for _, n in marks:
                add_note(n, frozenset())
            continue
        start = end = 0
        for sentence in split_sentences(text, lang):
            end = text.index(sentence, end) + len(sentence)
            here = [n for pos, n in marks if pos <= end]
            if not here:
                continue
            marks = marks[len(here):]
            if text[start:end].strip():
                out.append(make_para(text[start:end].strip()))
            for n in here:
                add_note(n, frozenset())
            start = end
        if text[start:].strip():
            out.append(make_para(text[start:].strip()))
        for _, n in marks:
            add_note(n, frozenset())
    return out
