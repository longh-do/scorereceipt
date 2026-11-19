"""Reference checker: does every BibTeX entry resolve to a real, matching publication?

    from scorereceipt.refcheck import check_bibtex, parse_bibtex
    results = check_bibtex("paper.bib", sources=[my_source])     # list[RefResult]

Status per entry: ``resolved`` (a source returned a record whose title matches), ``mismatch`` (a record was found
by DOI or search but its title differs), ``not_found`` or ``error``.

A source is a function ``(entry: BibEntry) -> list[Candidate]``. The built-in network sources (Crossref, OpenAlex,
DBLP, the ACL Anthology, Semantic Scholar) are planned for milestone H6 and raise ``NotImplementedError`` for now;
pass your own functions to use the checker today. Shared limits when they land: Semantic Scholar at most 0.1
request/s from this code, OpenAlex within the shared daily budget; prefer Crossref, DBLP and the ACL Anthology.

The BibTeX parser has no dependencies: it handles nested braces, quoted values, ``#`` concatenation of plain
strings, comments and line breaks, which is enough for the bibliographies these papers produce.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MATCH_THRESHOLD = 0.92


class BibEntry(BaseModel):
    key: str
    kind: str  # article, inproceedings, misc, ...
    fields: dict[str, str] = Field(default_factory=dict)

    @property
    def title(self) -> str | None:
        return self.fields.get("title")

    @property
    def doi(self) -> str | None:
        doi = self.fields.get("doi")
        return doi.strip().removeprefix("https://doi.org/").removeprefix("http://dx.doi.org/") if doi else None

    @property
    def year(self) -> str | None:
        return self.fields.get("year")


class Candidate(BaseModel):
    source: str
    title: str
    doi: str | None = None
    url: str | None = None
    year: str | None = None


class RefResult(BaseModel):
    key: str
    title: str | None
    status: Literal["resolved", "mismatch", "not_found", "error"]
    source: str | None = None
    matched_title: str | None = None
    similarity: float | None = None
    doi: str | None = None
    url: str | None = None
    note: str | None = None


Source = Callable[[BibEntry], list[Candidate]]


def _value_end(text: str, i: int) -> tuple[str, int]:
    """Parse one BibTeX value starting at text[i]; returns (value, index after it)."""
    parts: list[str] = []
    while True:
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i >= len(text):
            break
        ch = text[i]
        if ch == "{":
            depth, j = 1, i + 1
            while j < len(text) and depth:
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                j += 1
            parts.append(text[i + 1:j - 1])
            i = j
        elif ch == '"':
            j = i + 1
            depth = 0
            while j < len(text) and not (text[j] == '"' and depth == 0):
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                j += 1
            parts.append(text[i + 1:j])
            i = j + 1
        else:
            m = re.match(r"[^,#}\s]+", text[i:])
            parts.append(m.group(0) if m else "")
            i += len(m.group(0)) if m else 1
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i < len(text) and text[i] == "#":
            i += 1
            continue
        break
    return "".join(parts), i


def parse_bibtex(text: str) -> list[BibEntry]:
    entries: list[BibEntry] = []
    for m in re.finditer(r"@([A-Za-z]+)\s*([{(])", text):
        kind = m.group(1).lower()
        if kind in ("comment", "preamble", "string"):
            continue
        i = m.end()
        km = re.match(r"\s*([^,\s]+)\s*,", text[i:])
        if not km:
            continue
        key = km.group(1)
        i += km.end()
        fields: dict[str, str] = {}
        while i < len(text):
            fm = re.match(r"\s*([A-Za-z][A-Za-z0-9_\-:]*)\s*=\s*", text[i:])
            if not fm:
                break
            name = fm.group(1).lower()
            i += fm.end()
            value, i = _value_end(text, i)
            fields[name] = re.sub(r"\s+", " ", value).strip()
            while i < len(text) and text[i] in " \t\r\n,":
                i += 1
            if i < len(text) and text[i] in "})":
                break
        entries.append(BibEntry(key=key, kind=kind, fields=fields))
    return entries


def normalise_title(title: str) -> str:
    t = unicodedata.normalize("NFKD", title)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\\[a-zA-Z]+\s*", " ", t)  # LaTeX commands
    t = re.sub(r"[{}$\\]", "", t).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_similarity(a: str, b: str) -> float:
    na, nb = normalise_title(a), normalise_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _not_yet(name: str) -> Source:
    def source(entry: BibEntry) -> list[Candidate]:
        raise NotImplementedError(f"the {name} source is planned for H6")

    source.__name__ = name
    return source


BUILTIN_SOURCES: dict[str, Source] = {name: _not_yet(name) for name in ("crossref", "openalex", "dblp", "acl", "s2")}


def check_entry(entry: BibEntry, sources: Sequence[Source], threshold: float = MATCH_THRESHOLD) -> RefResult:
    best: tuple[float, Candidate] | None = None
    errors: list[str] = []
    for source in sources:
        try:
            cands = source(entry)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001 - one failing source should not stop the others
            errors.append(f"{getattr(source, '__name__', 'source')}: {type(e).__name__}")
            continue
        for c in cands:
            # a DOI hit with a different title is reported as a mismatch, which is what an author needs to see
            sim = title_similarity(entry.title or "", c.title)
            if best is None or sim > best[0]:
                best = (sim, c)
        if best and best[0] >= threshold:
            break
    if best is None:
        status = "error" if errors else "not_found"
        return RefResult(key=entry.key, title=entry.title, status=status, note="; ".join(errors) or None)
    sim, c = best
    status = "resolved" if sim >= threshold else "mismatch"
    return RefResult(key=entry.key, title=entry.title, status=status, source=c.source, matched_title=c.title,
                     similarity=round(sim, 4), doi=c.doi, url=c.url)


def check_bibtex(path: Path | str, *, sources: Sequence[str | Source] = ("crossref", "openalex", "dblp", "acl", "s2"),
                 cache_dir: Path | None = None, threshold: float = MATCH_THRESHOLD) -> list[RefResult]:
    """Check every entry of a .bib file against the given sources (names of built-ins or functions)."""
    del cache_dir  # used by the network sources in H6
    funcs = [BUILTIN_SOURCES[s] if isinstance(s, str) else s for s in sources]
    entries = parse_bibtex(Path(path).read_text(errors="replace"))
    return [check_entry(e, funcs, threshold) for e in entries]
