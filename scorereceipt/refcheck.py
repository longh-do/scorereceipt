"""Reference checker: does every BibTeX entry resolve to a real work whose title, authors and year match?

    from scorereceipt.refcheck import check_bibtex
    results = check_bibtex("paper.bib", network=True)        # list[RefResult], one per entry

From the shell: ``scorereceipt refcheck paper.bib`` prints a table and writes ``paper.refcheck.json``.

Status per entry:

- ``verified``: a record matches the entry's DOI, arXiv id or ACL Anthology id, or its title, and agrees on the
  year and on the first author's surname (an arXiv version and a venue version may differ by one year);
- ``resolved``: a matching record was found and nothing differs, but the record lacks the year or the authors, so
  those were not confirmed;
- ``mismatch``: the work was found but ``differs`` lists fields that disagree (title, year, authors, venue, doi);
  ``note`` says how;
- ``reachable``: no record matches, but the entry's URL loads; the page does not carry the cited title, so a person
  should check that it is the cited page (``note`` gives the page's own title);
- ``not_found``: no source has a matching record; ``error``: no source could be asked.

Entries that are not references (``@comment``, ``@string``, ``@preamble`` and IEEEtran's ``@IEEEtranBSTCTL``
control entry) are skipped.

The cited version decides. A record reached through the entry's DOI, arXiv id or anthology id outranks one found
by title, and a venue version by the same first author outranks a preprint, so the arXiv record's one-year slack
cannot hide a wrong year or venue. A venue is compared only when both sides name a venue this module recognises
(``_VENUES``: the main NLP, ML, vision, IR, HCI, SE and security venues) and neither is a preprint server. A DOI
that leads to another work makes the entry a mismatch on ``doi``.

Sources (``SOURCES``) are functions ``(entry) -> list[Candidate]``; ``check_entry`` asks them in order and stops
at the first that verifies the entry. Default order (``DEFAULT_SOURCES``):

- ``crossref``: the DOI's record, else a bibliographic query (title and first author);
- ``openalex``: free calls only, no key: the work of the DOI (or arXiv DOI), else title autocomplete and the
  records of its closest hits. Keyless *search* is billed to a $0.10/day budget shared by everyone on the network
  and is often throttled, so it is not used;
- ``datacite``: the DataCite record of the DOI or arXiv DOI (arXiv, Zenodo and other DOIs Crossref does not hold),
  keyless; it confirms new arXiv papers that OpenAlex has not indexed yet, also while arXiv's API is throttling;
- ``dblp``: the search API. Since November 2026 it answers with a bot check (HTTP 202, Anubis); the client then
  skips dblp for the rest of the run and never tries to pass the check;
- ``acl``: the ACL Anthology's BibTeX for an anthology id (from a URL or a 10.18653 DOI), else dblp and crossref;
- ``arxiv``: the export API, by arXiv id, else a title phrase search;
- ``s2``: Semantic Scholar's graph API, by DOI, arXiv id or ACL id, else the best title match. The key is read
  from ``SEMANTIC_SCHOLAR_API_KEY`` or ``S2_API_KEY``;
- ``web``: for an entry with a URL and no DOI, arXiv or ACL id (documentation, a repository, a web page): the page
  must load and contain the cited title; such an entry can be ``resolved``, not ``verified``, and a page that loads
  without the title makes it ``reachable``. The URL is the ``url`` field, else the first ``\\url{...}``,
  ``\\href{...}`` or bare link in ``howpublished`` or ``note``.

Politeness (``RefClient``): one HTTP client, one request at a time, User-Agent ``scorereceipt-refcheck/0.1`` with
no contact address (so no Crossref "polite pool"). At least 10 s between Semantic Scholar requests (0.1
request/s: a key's rate is shared by everyone who uses it), 3 s for arXiv (its API terms), 1 s for every other
host, also across runs (``pacing.json`` in the cache). Retries on 429 and 5xx with backoff, honouring Retry-After up to 60 s. A host
that answers 401/403, a bot check or HTML, or keeps failing is skipped for the rest of the run. Answers (200 and
404) are cached as JSON under ``~/.cache/scorereceipt/refcheck/<host>/``, so a re-run costs no request; delete a
host's folder to ask it again.

Network access is opt-in. A built-in source called without a client raises ``NetworkDisabled``, a
``NotImplementedError`` as the pre-H6 stubs raised, so a unit test cannot reach the network by accident. Your own
source functions need no client: ``check_bibtex("paper.bib", sources=[my_source])``.

The BibTeX parser has no dependencies: it handles nested braces, quoted values, ``#`` concatenation of plain
strings, comments and line breaks, which is enough for the bibliographies these papers produce.
"""
from __future__ import annotations

import email.utils
import hashlib
import html
import json
import os
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal, NoReturn, Self
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel, Field

MATCH_THRESHOLD = 0.92
# A title this similar counts as the same work only with the same first author and year (then "title" differs),
# and a record reached by the entry's DOI or arXiv id needs at least this much, or the identifier is wrong.
NEAR_THRESHOLD = 0.80


class BibEntry(BaseModel):
    key: str
    kind: str  # article, inproceedings, misc, ...
    fields: dict[str, str] = Field(default_factory=dict)

    @property
    def title(self) -> str | None:
        return self.fields.get("title")

    @property
    def doi(self) -> str | None:
        return clean_doi(self.fields.get("doi"))

    @property
    def year(self) -> str | None:
        return self.fields.get("year")


class Candidate(BaseModel):
    """One record a source returned."""

    source: str
    title: str
    doi: str | None = None
    url: str | None = None
    year: str | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None
    arxiv_id: str | None = None
    acl_id: str | None = None
    alt_titles: list[str] = Field(default_factory=list)  # e.g. Crossref's title without its subtitle
    alt_years: list[str] = Field(default_factory=list)  # e.g. Crossref's print and online years
    page: bool = False  # a web page that loaded (the web source), not a bibliographic record


class RefResult(BaseModel):
    key: str
    title: str | None
    status: Literal["verified", "resolved", "mismatch", "reachable", "not_found", "error"]
    source: str | None = None  # the source of the best record
    matched_title: str | None = None
    similarity: float | None = None  # of the titles, 0 to 1
    doi: str | None = None  # of the best record
    url: str | None = None
    note: str | None = None
    matched_by: str | None = None  # "doi", "arxiv id", "acl id" or "title"
    differs: list[str] = Field(default_factory=list)  # for a mismatch: title, year, authors, venue, doi
    candidate: Candidate | None = None  # the best record
    tried: list[str] = Field(default_factory=list)  # sources that answered, in order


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


NOT_REFERENCES = ("comment", "preamble", "string", "ieeetranbstctl")  # entry types that cite nothing


def parse_bibtex(text: str) -> list[BibEntry]:
    entries: list[BibEntry] = []
    for m in re.finditer(r"@([A-Za-z]+)\s*([{(])", text):
        kind = m.group(1).lower()
        if kind in NOT_REFERENCES:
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


# ---------------------------------------------------------------------------------------------------------------
# Identifiers, names, years and venues

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi\.org/|doi:\s*)", re.IGNORECASE)
_ARXIV_NEW = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_ARXIV_OLD = re.compile(r"\b([a-z][a-z\-]*(?:\.[a-z]{2})?/\d{7})(?:v\d+)?(?!\d)", re.IGNORECASE)
_ACL_ID = re.compile(r"(?:aclanthology\.org/|aclweb\.org/anthology/(?:[a-z]/[a-z]\d\d/)?|10\.18653/v1/)"
                     r"([a-z]\d{2}-\d{4}|\d{4}\.[a-z0-9]+(?:-[a-z0-9]+)*\.\d+)", re.IGNORECASE)


def clean_doi(value: str | None) -> str | None:
    """'https://doi.org/10.1/X.' -> '10.1/X'; None when the value is not a DOI."""
    if not value:
        return None
    doi = _DOI_PREFIX.sub("", value.strip()).strip().rstrip(".")
    return doi if doi.startswith("10.") and "/" in doi else None


def arxiv_id_of(entry: BibEntry) -> str | None:
    """The arXiv id an entry names: eprint, an arxiv.org URL, 'arXiv:XXXX', CoRR 'abs/XXXX', or an arXiv DOI."""
    f = entry.fields
    eprint = f.get("eprint", "")
    prefix = (f.get("archiveprefix") or f.get("eprinttype") or "").lower()
    if eprint and prefix in ("", "arxiv"):
        m = _ARXIV_NEW.search(eprint) or (_ARXIV_OLD.search(eprint) if prefix else None)
        if m:
            return m.group(1)
    text = " ".join(f.get(k, "") for k in ("url", "doi", "journal", "volume", "note", "howpublished", "publisher"))
    if re.search(r"arxiv|\bcorr\b|10\.48550", text, re.IGNORECASE):
        m = _ARXIV_NEW.search(text) or _ARXIV_OLD.search(text)
        if m:
            return m.group(1)
    return None


def _norm_acl_id(anthology_id: str) -> str:
    old_style = re.fullmatch(r"[a-z]\d{2}-\d{4}", anthology_id, re.IGNORECASE)
    return anthology_id.upper() if old_style else anthology_id.lower()


def acl_id_of(entry: BibEntry) -> str | None:
    """The ACL Anthology id an entry names through an anthology URL or a 10.18653/v1 DOI ('N19-1423')."""
    m = _ACL_ID.search(" ".join(entry.fields.get(k, "") for k in ("url", "doi", "howpublished", "note")))
    return _norm_acl_id(m.group(1)) if m else None


_LINK_COMMAND = re.compile(r"\\(?:url|href)\s*\{\s*([^}\s]+)\s*\}")
_BARE_LINK = re.compile(r"https?://[^\s{}\\]+")


def url_of(entry: BibEntry) -> str | None:
    """The web address an entry cites: its ``url`` field, else the first ``\\url{...}``, ``\\href{...}`` or bare
    link in ``howpublished`` or ``note``; LaTeX escapes such as ``\\_`` undone."""
    for name in ("url", "howpublished", "note"):
        value = re.sub(r"\\([_%#&~$])", r"\1", entry.fields.get(name, ""))
        m = _LINK_COMMAND.search(value)
        if m and m.group(1).startswith(("http://", "https://")):
            return m.group(1)
        m = _BARE_LINK.search(value)
        if m:
            return m.group(0) if name == "url" else m.group(0).rstrip(".,;")
    return None


def _record_acl_id(cand: Candidate) -> str | None:
    if cand.acl_id:
        return _norm_acl_id(cand.acl_id)
    m = _ACL_ID.search(cand.doi or "")
    return _norm_acl_id(m.group(1)) if m else None


def _shared_id(entry: BibEntry, cand: Candidate) -> str | None:
    """'doi', 'arxiv id' or 'acl id' when the record carries the same identifier as the entry."""
    if entry.doi and cand.doi and entry.doi.lower() == cand.doi.lower():
        return "doi"
    aid = arxiv_id_of(entry)
    if aid and cand.arxiv_id and aid.lower() == re.sub(r"v\d+$", "", cand.arxiv_id).lower():
        return "arxiv id"
    anthology_id = acl_id_of(entry)
    if anthology_id and anthology_id == _record_acl_id(cand):
        return "acl id"
    return None


def _year(value: Any) -> int | None:
    m = re.search(r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)", str(value or ""))
    return int(m.group(1)) if m else None


_ACCENT_SYMBOL = re.compile(r"\\[`'^\"~=.]\s*\{?\s*([A-Za-z])\s*\}?")  # \'e, \"{u}
_ACCENT_LETTER = re.compile(r"\\[uvHcdbrtk](?:\s*\{\s*([A-Za-z])\s*\}|\s+([A-Za-z]))")  # \c{c}, \v s
_LATEX_LETTER = re.compile(r"\\(ss|ae|oe|aa|o|l|i|j)(?![A-Za-z])", re.IGNORECASE)  # \ss, \o, \l
_PLAIN_LETTERS = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ß": "ss",
                                "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "þ": "th", "Þ": "Th", "ı": "i"})
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _fold(text: str) -> str:
    """Lowercase ASCII words: LaTeX accents and diacritics removed, everything else a space."""
    t = _ACCENT_SYMBOL.sub(r"\1", text)
    t = _ACCENT_LETTER.sub(lambda m: m.group(1) or m.group(2), t)
    t = _LATEX_LETTER.sub(r"\1", t).translate(_PLAIN_LETTERS)
    t = re.sub(r"[{}]", "", t)  # case protection: "North {A}merican" -> "North American"
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    t = re.sub(r"\\[A-Za-z]+", " ", t)
    return " ".join(re.sub(r"[^A-Za-z0-9]+", " ", t).lower().split())


def _split_names(field_value: str) -> list[str]:
    """'A and B and others' -> ['A', 'B', 'others']; an 'and' inside braces does not split."""
    names, depth, start, i = [], 0, 0, 0
    low = field_value.lower()
    while i < len(field_value):
        ch = field_value[i]
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth == 0 and low.startswith(" and ", i):
            names.append(field_value[start:i])
            i += 5
            start = i
            continue
        i += 1
    names.append(field_value[start:])
    return [n.strip() for n in names if n.strip()]


def _surname(name: str) -> str:
    """'Vaswani, Ashish' -> 'Vaswani'; 'Ashish Vaswani' -> 'Vaswani'; '{OpenAI}' -> 'OpenAI'."""
    name = name.strip()
    if name.startswith("{") and name.endswith("}") and name.count("{") == 1:  # a corporate author, kept whole
        return name[1:-1]
    depth = 0
    for i, ch in enumerate(name):
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            return name[:i].strip()
    words = [w for w in name.split() if _fold(w) not in _NAME_SUFFIXES]
    return words[-1] if words else ""


def _name_tokens(name: str) -> set[str]:
    return {t for t in _fold(name).split() if t not in _NAME_SUFFIXES and not t.isdigit()}


_VENUES = [  # (key, pattern on folded text); the first match wins, so chapters and Findings come before "acl"
    ("preprint", r"\barxiv\b|\bcorr\b|\bbiorxiv\b|\bmedrxiv\b|\bssrn\b"),
    ("naacl", r"\bnaacl\b|north american chapter"),
    ("eacl", r"\beacl\b|european chapter"),
    ("aacl", r"\baacl\b|asia pacific chapter"),
    ("tacl", r"\btacl\b|transactions of the association for computational linguistics"),
    ("emnlp", r"\bemnlp\b|empirical methods in natural language processing"),
    ("coling", r"\bcoling\b|international conference on computational linguistics"),
    ("lrec", r"\blrec\b|language resources and evaluation"),
    ("acl", r"\bacl\b|association for computational linguistics"),
    ("neurips", r"\bneurips\b|\bnips\b|neural information processing systems"),
    ("icml", r"\bicml\b|international conference on machine learning"),
    ("iclr", r"\biclr\b|international conference on learning representations"),
    ("colm", r"\bcolm\b|conference on language modeling"),
    ("aaai", r"\baaai\b"),
    ("ijcai", r"\bijcai\b|international joint conference on artificial intelligence"),
    ("cvpr", r"\bcvpr\b|computer vision and pattern recognition"),
    ("iccv", r"\biccv\b|international conference on computer vision"),
    ("eccv", r"\beccv\b|european conference on computer vision"),
    ("tmlr", r"\btmlr\b|transactions on machine learning research"),
    ("jmlr", r"\bjmlr\b|journal of machine learning research"),
    ("kdd", r"\bkdd\b|knowledge discovery and data mining"),
    ("sigir", r"\bsigir\b|research and development in information retrieval"),
    ("www", r"\bwww\b|the web conference|world wide web conference"),
    ("chi", r"\bchi\b|human factors in computing systems"),
    ("icse", r"\bicse\b|international conference on software engineering"),
    ("fse", r"\bfse\b|foundations of software engineering"),
    ("usenix security", r"\busenix security\b"),
    ("ccs", r"\bccs\b|computer and communications security"),
]


def _venue_key(venue: str | None) -> str | None:
    """A short key for a venue this module recognises ('neurips', 'preprint', ...); None for workshops and others."""
    text = _fold(venue or "")
    if not text or "workshop" in text:
        return None
    return next((key for key, pattern in _VENUES if re.search(pattern, text)), None)


def _entry_venue(entry: BibEntry) -> str | None:
    f = entry.fields
    if f.get("booktitle") or f.get("journal"):
        return f.get("booktitle") or f.get("journal")
    return next((f[k] for k in ("howpublished", "publisher") if re.search(r"arxiv|\bcorr\b", f.get(k, ""), re.IGNORECASE)),
                None)


def _is_preprint_entry(entry: BibEntry) -> bool:
    venue = _entry_venue(entry)
    return _venue_key(venue) == "preprint" if venue else arxiv_id_of(entry) is not None


def _is_preprint_record(cand: Candidate) -> bool:
    return (cand.source == "arxiv" or _venue_key(cand.venue) == "preprint"
            or (cand.doi or "").lower().startswith("10.48550/"))


def _clean_title(text: str | None) -> str:
    """A record's title without HTML tags, entities and the trailing full stop dblp adds."""
    t = html.unescape(re.sub(r"<[^>]+>", "", text or ""))
    return " ".join(t.split()).rstrip(".")


def _query_title(entry: BibEntry) -> str:
    return normalise_title(entry.title or "")


# ---------------------------------------------------------------------------------------------------------------
# HTTP: one client for every source

USER_AGENT = "scorereceipt-refcheck/0.1"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "scorereceipt" / "refcheck"
HOST_INTERVALS = {"api.semanticscholar.org": 10.0, "export.arxiv.org": 3.0}  # seconds between two requests
DEFAULT_INTERVAL = 1.0
MAX_WAIT = 60.0  # a longer Retry-After skips the host for the run instead of waiting


class SourceUnavailable(RuntimeError):
    """A source could not be asked (bot check, 401/403, rate limit, retries used up); the checker notes it."""


class NetworkDisabled(NotImplementedError):
    """A built-in source was called without a RefClient. Network access is opt-in."""


@dataclass
class Page:
    status: int  # 200, or 404 for "no such record"
    text: str = ""

    def json(self) -> Any:
        try:
            return json.loads(self.text) if self.text else {}
        except ValueError as e:
            raise SourceUnavailable("the answer is not JSON") from e


def _cache_key(url: str, params: dict | None) -> str:
    query = urlencode(sorted((params or {}).items()))
    return hashlib.sha256(f"{url}?{query}".encode()).hexdigest()[:40]


def _retry_after(r: httpx.Response) -> float | None:
    value = r.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


class RefClient:
    """The HTTP client every built-in source uses: per-host pacing, retries with backoff, a JSON cache.

    ``cache_dir=None`` keeps answers in memory only. ``transport``, ``env``, ``sleep`` and ``clock`` exist for
    tests (``httpx.MockTransport``, no real key, no real waiting).
    """

    def __init__(self, *, cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
                 transport: httpx.BaseTransport | None = None, intervals: dict[str, float] | None = None,
                 retries: int = 3, timeout: float = 30.0, env: dict[str, str] | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time):
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.intervals = {**HOST_INTERVALS, **(intervals or {})}
        self.retries = retries
        self.sleep, self.clock = sleep, clock
        env = os.environ if env is None else env
        self.s2_key = env.get("SEMANTIC_SCHOLAR_API_KEY") or env.get("S2_API_KEY") or None
        self.requests = 0  # requests sent over the network
        self.cache_hits = 0  # answers read from the cache folder
        self.skipped: dict[str, str] = {}  # host -> why it is skipped for the rest of the run
        self._last: dict[str, float] = {}
        self._memo: dict[str, Page] = {}
        self._http = httpx.Client(transport=transport, timeout=httpx.Timeout(timeout, connect=10.0),
                                  headers={"User-Agent": USER_AGENT}, follow_redirects=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def bind(self, name: str) -> Source:
        """The built-in source ``name`` as a function ``(entry) -> list[Candidate]`` that uses this client."""
        if name not in SOURCES:
            raise ValueError(f"unknown source {name!r}; choose from {', '.join(SOURCES)}")
        fn = SOURCES[name]

        def source(entry: BibEntry) -> list[Candidate]:
            return fn(entry, self)

        source.__name__ = name
        return source

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, *,
            html_ok: bool = False) -> Page:
        """GET a URL. 200 and 404 come back as a Page and are cached; anything else raises SourceUnavailable.

        Headers (the Semantic Scholar key) are neither part of the cache key nor stored. An HTML answer means a bot
        check from a data API, unless ``html_ok`` (the ``web`` source reads web pages).
        """
        key = _cache_key(url, params)
        if key in self._memo:
            return self._memo[key]
        host = httpx.URL(url).host
        page = self._read_cache(host, key)
        if page is not None:
            self.cache_hits += 1
        else:
            page = self._fetch(host, url, params, headers, html_ok)
            self._write_cache(host, key, url, params, page)
        self._memo[key] = page
        return page

    def _fetch(self, host: str, url: str, params: dict | None, headers: dict | None,
               html_ok: bool = False) -> Page:
        if host in self.skipped:
            raise SourceUnavailable(f"{host} skipped for this run ({self.skipped[host]})")
        problem = "no answer"
        for attempt in range(self.retries + 1):
            self._wait_turn(host)
            wait: float | None = None
            try:
                r = self._http.get(url, params=params, headers=headers)
            except httpx.TransportError as e:  # timeouts, refused connections
                problem = type(e).__name__
            else:
                self.requests += 1
                if r.status_code == 404:
                    return Page(404)
                if r.status_code in (200, 202) and "html" in r.headers.get("content-type", "") and not (
                        html_ok and r.status_code == 200):
                    self._skip(host, f"bot check or web page instead of data (HTTP {r.status_code})")
                if r.status_code == 200:
                    return Page(200, r.text)
                if r.status_code in (401, 403):
                    self._skip(host, f"HTTP {r.status_code}")
                if r.status_code != 429 and r.status_code < 500:
                    raise SourceUnavailable(f"{host}: HTTP {r.status_code}")
                problem, wait = f"HTTP {r.status_code}", _retry_after(r)
            if attempt == self.retries:
                break
            wait = 2.0 * 2 ** attempt if wait is None else wait
            if wait > MAX_WAIT:
                problem += f", asked to wait {wait:.0f} s"
                break
            self.sleep(wait)
        self._skip(host, problem)

    def _skip(self, host: str, why: str) -> NoReturn:
        self.skipped[host] = why
        raise SourceUnavailable(f"{host}: {why}; skipped for the rest of this run")

    def _wait_turn(self, host: str) -> None:
        """Sleep until this host's interval has passed since the last request to it (from any run)."""
        gap = self.intervals.get(host, DEFAULT_INTERVAL)
        last = max(self._last.get(host, 0.0), self._pacing().get(host, 0.0))
        wait = min(gap, last + gap - self.clock())
        if wait > 0:
            self.sleep(wait)
        self._last[host] = now = self.clock()
        if self.cache_dir:
            pacing = {**self._pacing(), host: now}
            self._atomic_write(self.cache_dir / "pacing.json", json.dumps(pacing))

    def _pacing(self) -> dict[str, float]:
        if not self.cache_dir:
            return {}
        try:
            return json.loads((self.cache_dir / "pacing.json").read_text())
        except (OSError, ValueError):
            return {}

    def _read_cache(self, host: str, key: str) -> Page | None:
        if not self.cache_dir:
            return None
        try:
            record = json.loads((self.cache_dir / host / f"{key}.json").read_text())
            return Page(int(record["status"]), record.get("text", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(self, host: str, key: str, url: str, params: dict | None, page: Page) -> None:
        if not self.cache_dir:
            return
        record = {"url": url, "params": params or {}, "status": page.status,
                  "fetched": datetime.now(UTC).isoformat(timespec="seconds"), "text": page.text}
        self._atomic_write(self.cache_dir / host / f"{key}.json", json.dumps(record, ensure_ascii=False))

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(text)
        tmp.replace(path)


def _need_client(client: RefClient | None) -> RefClient:
    if client is None:
        raise NetworkDisabled("the built-in sources make network requests: call check_bibtex(..., network=True) "
                              "or pass client=RefClient()")
    return client


# ---------------------------------------------------------------------------------------------------------------
# Sources: (entry, client) -> list[Candidate]; RefClient.bind(name) turns one into (entry) -> list[Candidate]

CROSSREF_FIELDS = "DOI,title,subtitle,author,issued,published-print,published-online,container-title,event,type,URL"
OPENALEX_FIELDS = "id,doi,display_name,publication_year,authorships,primary_location,type"
S2_FIELDS = "title,year,authors,venue,externalIds,publicationVenue"


def _crossref_year(item: dict, key: str) -> str | None:
    parts = ((item.get(key) or {}).get("date-parts") or [[None]])[0]
    return str(parts[0]) if parts and parts[0] else None


def _crossref_candidate(item: dict) -> Candidate:
    main = _clean_title((item.get("title") or [""])[0])
    subtitle = _clean_title((item.get("subtitle") or [""])[0])
    authors = [" ".join(filter(None, (a.get("given"), a.get("family")))) or a.get("name", "")
               for a in item.get("author") or []]
    years = [_crossref_year(item, k) for k in ("published-print", "published-online", "published")]
    year = _crossref_year(item, "issued")
    venue = (item.get("container-title") or [None])[0] or (item.get("event") or {}).get("name")
    return Candidate(source="crossref", title=f"{main}: {subtitle}" if subtitle else main,
                     alt_titles=[main] if subtitle else [], doi=item.get("DOI"), url=item.get("URL"), year=year,
                     alt_years=sorted({y for y in years if y and y != year}), authors=[a for a in authors if a],
                     venue=venue)


def crossref(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """Crossref: the record of the entry's DOI; else (or when Crossref does not know the DOI) a bibliographic
    query with the title and the first author's surname, top 5."""
    client = _need_client(client)
    doi = entry.doi
    if doi and not doi.lower().startswith("10.48550/"):  # arXiv DOIs are registered with DataCite
        page = client.get(f"https://api.crossref.org/works/{quote(doi, safe='/')}")
        if page.status == 200:
            return [_crossref_candidate(page.json().get("message") or {})]
    if not _query_title(entry):
        return []
    first = _split_names(entry.fields.get("author", ""))
    query = " ".join([_query_title(entry), _fold(_surname(first[0])) if first else ""]).strip()
    page = client.get("https://api.crossref.org/works",
                      {"query.bibliographic": query, "rows": 5, "select": CROSSREF_FIELDS})
    if page.status != 200:
        return []
    return [_crossref_candidate(item) for item in (page.json().get("message") or {}).get("items") or []]


def _dblp_candidate(info: dict) -> Candidate:
    authors = (info.get("authors") or {}).get("author") or []
    authors = [authors] if isinstance(authors, dict) else authors
    names = [re.sub(r"\s+\d{4}$", "", a.get("text", "")) for a in authors]  # "Wei Wang 0001" -> "Wei Wang"
    venue = info.get("venue")
    venue = " ".join(venue) if isinstance(venue, list) else venue
    ee = info.get("ee") or []
    links = [ee] if isinstance(ee, str) else ee
    arxiv = next((m.group(1) for link in links if (m := re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", link))), None)
    if not arxiv and venue == "CoRR":
        m = _ARXIV_NEW.search(info.get("volume", "")) or _ARXIV_OLD.search(info.get("volume", ""))
        arxiv = m.group(1) if m else None
    return Candidate(source="dblp", title=_clean_title(info.get("title")), year=info.get("year"),
                     authors=[n for n in names if n], venue=venue, doi=clean_doi(info.get("doi")), arxiv_id=arxiv,
                     url=info.get("url") or (links[0] if links else None))


def dblp(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """dblp's publication search, top 5 by title. Answers with a bot check at present (see the module notes)."""
    client = _need_client(client)
    if not _query_title(entry):
        return []
    page = client.get("https://dblp.org/search/publ/api", {"q": _query_title(entry), "format": "json", "h": 5})
    if page.status != 200:
        return []
    hits = ((page.json().get("result") or {}).get("hits") or {}).get("hit") or []
    return [_dblp_candidate(hit.get("info") or {}) for hit in hits]


_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _arxiv_candidates(feed: str) -> list[Candidate]:
    try:
        root = ElementTree.fromstring(feed)
    except ElementTree.ParseError as e:
        raise SourceUnavailable("arxiv: unreadable answer") from e
    out = []
    for item in root.findall("a:entry", _ATOM):
        m = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", item.findtext("a:id", "", _ATOM))
        if not m:  # the API reports a malformed id as an entry titled "Error"
            continue
        aid = m.group(1)
        authors = [" ".join(a.findtext("a:name", "", _ATOM).split()) for a in item.findall("a:author", _ATOM)]
        out.append(Candidate(source="arxiv", title=_clean_title(item.findtext("a:title", "", _ATOM)),
                             year=item.findtext("a:published", "", _ATOM)[:4] or None, authors=authors,
                             venue="arXiv", arxiv_id=aid, doi=f"10.48550/arXiv.{aid}",
                             url=f"https://arxiv.org/abs/{aid}"))
    return out


def arxiv(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """arXiv's export API: the record of the entry's arXiv id, else a phrase search in titles (top 3)."""
    client = _need_client(client)
    aid = arxiv_id_of(entry)
    if aid:
        params: dict[str, Any] = {"id_list": aid, "max_results": 1}
    elif _query_title(entry):
        params = {"search_query": f'ti:"{_query_title(entry)}"', "max_results": 3}
    else:
        return []
    page = client.get("https://export.arxiv.org/api/query", params)
    return _arxiv_candidates(page.text) if page.status == 200 else []


def acl(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """The ACL Anthology's BibTeX for the entry's anthology id; without an id, dblp and crossref (which index the
    Anthology), whose records keep their own source names."""
    client = _need_client(client)
    anthology_id = acl_id_of(entry)
    if anthology_id:
        page = client.get(f"https://aclanthology.org/{anthology_id}.bib")
        records = parse_bibtex(page.text) if page.status == 200 else []
        if not records:
            return []
        f = records[0].fields
        return [Candidate(source="acl", title=_clean_title(re.sub(r"[{}]", "", f.get("title", ""))),
                          year=f.get("year"), authors=_split_names(f.get("author", "")),
                          venue=re.sub(r"[{}]", "", f.get("booktitle") or f.get("journal") or "") or None,
                          doi=clean_doi(f.get("doi")), url=f.get("url"), acl_id=anthology_id)]
    found: list[Candidate] = []
    failures = []
    for fallback in (dblp, crossref):
        try:
            found += fallback(entry, client)
        except SourceUnavailable as e:
            failures.append(str(e))
    if len(failures) == 2:
        raise SourceUnavailable("no anthology id, and " + "; ".join(failures))
    return found


def _openalex_candidate(work: dict) -> Candidate:
    doi = clean_doi(work.get("doi"))
    location = work.get("primary_location") or {}
    venue = (location.get("source") or {}).get("display_name") or location.get("raw_source_name")
    authors = [(a.get("author") or {}).get("display_name") or a.get("raw_author_name") or ""
               for a in work.get("authorships") or []]
    arxiv_doi = re.match(r"10\.48550/arxiv\.(.+)$", doi or "", re.IGNORECASE)
    year = work.get("publication_year")
    return Candidate(source="openalex", title=_clean_title(work.get("display_name") or work.get("title")),
                     year=str(year) if year else None, authors=[a for a in authors if a], venue=venue, doi=doi,
                     arxiv_id=arxiv_doi.group(1) if arxiv_doi else None, url=work.get("id"))


def openalex(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """OpenAlex, keyless and free calls only: the work of the entry's DOI or arXiv DOI; else title autocomplete,
    then the full records of the close titles whose first author (the autocomplete hint) is the entry's, or of the
    closest one when none is."""
    client = _need_client(client)
    aid = arxiv_id_of(entry)
    doi = entry.doi or (f"10.48550/arXiv.{aid}" if aid else None)
    if doi:
        page = client.get(f"https://api.openalex.org/works/doi:{quote(doi, safe='/')}", {"select": OPENALEX_FIELDS})
        if page.status == 200:
            return [_openalex_candidate(page.json())]
    if not _query_title(entry):
        return []
    page = client.get("https://api.openalex.org/autocomplete/works", {"q": _query_title(entry)})
    hits = [h for h in (page.json().get("results") or [] if page.status == 200 else [])
            if title_similarity(entry.title or "", h.get("display_name") or "") >= NEAR_THRESHOLD]
    names = _split_names(entry.fields.get("author", ""))
    wanted = set(_fold(_surname(names[0])).split()) if names else set()
    same_author = [h for h in hits if wanted and wanted <= _name_tokens((h.get("hint") or "").split(",")[0])]
    out = []
    for hit in same_author[:3] or hits[:1]:
        work_id = str(hit.get("id", "")).rsplit("/", 1)[-1]
        work = client.get(f"https://api.openalex.org/works/{work_id}", {"select": OPENALEX_FIELDS})
        if work.status == 200:
            out.append(_openalex_candidate(work.json()))
    return out


def _datacite_candidate(attrs: dict) -> Candidate:
    doi = clean_doi(attrs.get("doi"))
    titles = [_clean_title(t.get("title")) for t in attrs.get("titles") or [] if t.get("title")]
    authors = []
    for c in attrs.get("creators") or []:
        name = " ".join(filter(None, (c.get("givenName"), c.get("familyName"))))
        if not name:  # an organisation, or a person given only as "Family, Given"
            family, _, given = (c.get("name") or "").partition(", ")
            name = f"{given} {family}".strip()
        authors.append(name)
    publisher = attrs.get("publisher")
    arxiv_doi = re.match(r"10\.48550/arxiv\.(.+)$", doi or "", re.IGNORECASE)
    year = attrs.get("publicationYear")
    return Candidate(source="datacite", title=titles[0] if titles else "", alt_titles=titles[1:],
                     year=str(year) if year else None, authors=[a for a in authors if a],
                     venue=publisher.get("name") if isinstance(publisher, dict) else publisher, doi=doi,
                     arxiv_id=arxiv_doi.group(1) if arxiv_doi else None, url=attrs.get("url"))


def datacite(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """DataCite's REST API, keyless: the record of the entry's DOI, or of its arXiv DOI (DataCite registers arXiv's
    DOIs, so this confirms an arXiv id without arXiv's own API). Entries without either cost no request."""
    client = _need_client(client)
    aid = arxiv_id_of(entry)
    doi = entry.doi or (f"10.48550/arXiv.{aid}" if aid else None)
    if not doi:
        return []
    page = client.get(f"https://api.datacite.org/dois/{quote(doi, safe='/')}")
    if page.status != 200:
        return []
    return [_datacite_candidate((page.json().get("data") or {}).get("attributes") or {})]


def _s2_candidate(paper: dict) -> Candidate:
    ids = paper.get("externalIds") or {}
    venue = paper.get("venue") or (paper.get("publicationVenue") or {}).get("name")
    pid = paper.get("paperId")
    return Candidate(source="s2", title=_clean_title(paper.get("title")),
                     year=str(paper["year"]) if paper.get("year") else None,
                     authors=[a.get("name", "") for a in paper.get("authors") or [] if a.get("name")],
                     venue=venue or None, doi=clean_doi(ids.get("DOI")), arxiv_id=ids.get("ArXiv"),
                     acl_id=ids.get("ACL"), url=f"https://www.semanticscholar.org/paper/{pid}" if pid else None)


def s2(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """Semantic Scholar: the paper of the entry's DOI, arXiv id or ACL id, else the best title match.
    At most one request per 10 s from this client (``HOST_INTERVALS``), so a shared key keeps room for others."""
    client = _need_client(client)
    headers = {"x-api-key": client.s2_key} if client.s2_key else None
    api = "https://api.semanticscholar.org/graph/v1/paper"
    doi, aid, anthology_id = entry.doi, arxiv_id_of(entry), acl_id_of(entry)
    if doi and not doi.lower().startswith("10.48550/"):
        ref = f"DOI:{doi}"
    else:
        ref = f"ARXIV:{aid}" if aid else f"ACL:{anthology_id}" if anthology_id else None
    if ref:
        page = client.get(f"{api}/{quote(ref, safe='/:')}", {"fields": S2_FIELDS}, headers)
        if page.status == 200:
            return [_s2_candidate(page.json())]
    if not _query_title(entry):
        return []
    page = client.get(f"{api}/search/match", {"query": _query_title(entry), "fields": S2_FIELDS}, headers)
    return [_s2_candidate(p) for p in page.json().get("data") or []] if page.status == 200 else []


_PYPI_PROJECT = re.compile(r"^https?://pypi\.org/project/([A-Za-z0-9._-]+)/?")


def _page_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", markup)
    return html.unescape(re.sub(r"<[^>]+>", " ", markup))


def web(entry: BibEntry, client: RefClient | None = None) -> list[Candidate]:
    """A cited web page (an entry with a URL, see ``url_of``, and no DOI, arXiv or ACL id): does it load, and does
    it carry the title?

    The record's title is the cited one when the page's text contains the cited title, or its main part before a
    colon (case, accents and punctuation aside); otherwise it is the page's own ``<title>``, which then fails to
    match and makes the entry ``reachable``. Pages give no year or authors, so a match is ``resolved`` at best.
    """
    url = url_of(entry)
    if not url or entry.doi or arxiv_id_of(entry) or acl_id_of(entry):
        return []
    client = _need_client(client)
    pypi = _PYPI_PROJECT.match(url)
    if pypi:  # PyPI answers browsers' page requests with a bot check; its JSON API is open
        page = client.get(f"https://pypi.org/pypi/{pypi.group(1)}/json")
        if page.status != 200:
            return []
        info = page.json().get("info") or {}
        raw, page_title = f"{info.get('name', '')} {info.get('summary', '')}", info.get("name") or url
    else:
        page = client.get(url, html_ok=True)
        if page.status != 200:
            return []
        raw = _page_text(page.text or "")
        found = re.search(r"(?is)<title[^>]*>(.*?)</title>", page.text or "")
        page_title = html.unescape(found.group(1)).strip() if found else "(page without a title)"
    text = normalise_title(raw)
    cited = entry.title or ""
    parts = [normalise_title(cited), normalise_title(cited.split(":", 1)[0])]
    # A one-word name counts only when it is distinctive (six letters or more, e.g. a package name).
    if any(p and (len(p.split()) >= 2 or len(p) >= 6) and f" {p} " in f" {text} " for p in parts):
        return [Candidate(source="web", title=_clean_title(re.sub(r"[{}]", "", cited)), url=url, page=True)]
    return [Candidate(source="web", title=page_title, url=url, page=True)]


SOURCES: dict[str, Callable[..., list[Candidate]]] = {
    "crossref": crossref, "openalex": openalex, "datacite": datacite, "dblp": dblp, "acl": acl, "arxiv": arxiv,
    "s2": s2, "web": web}
DEFAULT_SOURCES = ("crossref", "openalex", "datacite", "dblp", "acl", "arxiv", "s2", "web")
# The five sources of the pre-H6 interface, under the name it gave them (arxiv was added later: see SOURCES).
BUILTIN_SOURCES: dict[str, Callable[..., list[Candidate]]] = {
    name: SOURCES[name] for name in ("crossref", "openalex", "dblp", "acl", "s2")}


# ---------------------------------------------------------------------------------------------------------------
# Matching

_STATUS_RANK = {"verified": 2, "resolved": 1, "mismatch": 0}


@dataclass
class _Match:
    cand: Candidate
    similarity: float | None  # None when the entry has no title
    by: str | None  # "doi", "arxiv id" or "acl id"; None when found by title
    differs: list[str] = field(default_factory=list)
    unconfirmed: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    wrong_id: bool = False  # the entry's identifier leads to a work with another title
    venue_version: bool = False  # by the same first author, at a venue that could be compared with the entry's

    @property
    def status(self) -> str:
        return "mismatch" if self.differs else "resolved" if self.unconfirmed else "verified"

    def rank(self) -> tuple:
        # The cited version decides. A record reached by the entry's identifier, then a venue version of the
        # work, outranks other versions, so an arXiv record (one year of slack, no venue) cannot hide a wrong year
        # or venue that the venue version shows. Then status, fewer differences, closer title.
        return (self.by is not None, self.venue_version, _STATUS_RANK[self.status], -len(self.differs),
                self.similarity or 0.0)


def _check_year(entry: BibEntry, cand: Candidate) -> tuple[bool | None, str]:
    claimed = _year(entry.fields.get("year") or entry.fields.get("date"))
    if claimed is None:
        return None, ""
    found = sorted({y for y in map(_year, [cand.year, *cand.alt_years]) if y})
    if not found:
        return None, "the record gives no year"
    slack = 1 if _is_preprint_entry(entry) or _is_preprint_record(cand) else 0  # arXiv version vs venue version
    if any(abs(claimed - y) <= slack for y in found):
        return True, ""
    return False, f"year: bib {claimed}, record {'/'.join(map(str, found))}"


def _check_first_author(entry: BibEntry, cand: Candidate) -> tuple[bool | None, str]:
    names = _split_names(entry.fields.get("author", ""))
    if not names or names[0].lower() == "others":
        return None, ""
    surname = _surname(names[0])
    wanted = [t for t in _fold(surname).split() if t not in _NAME_SUFFIXES]
    if not wanted:
        return None, ""
    if not cand.authors:
        return None, "the record lists no authors"
    if set(wanted) <= _name_tokens(cand.authors[0]):
        return True, ""
    return False, f"first author: bib {surname}, record {cand.authors[0]}"


def _check_venue(entry: BibEntry, cand: Candidate) -> tuple[bool | None, str]:
    venue = _entry_venue(entry)
    a, b = _venue_key(venue), _venue_key(cand.venue)
    if not a or not b or "preprint" in (a, b):
        return None, ""
    return (True, "") if a == b else (False, f"venue: bib {venue}, record {cand.venue}")


def _compare(entry: BibEntry, cand: Candidate, threshold: float) -> _Match | None:
    """How a record relates to an entry; None when it is another work."""
    sim = None
    if entry.title:
        sim = max(title_similarity(entry.title, t) for t in [cand.title, *cand.alt_titles])
    by = _shared_id(entry, cand)
    if by and sim is not None and sim < NEAR_THRESHOLD:
        return _Match(cand, sim, by, ["title"], details=[f"the bib's {by} leads to «{cand.title}»"], wrong_id=True)
    year_ok, year_note = _check_year(entry, cand)
    author_ok, author_note = _check_first_author(entry, cand)
    near_and_same_people = sim is not None and sim >= NEAR_THRESHOLD and year_ok and author_ok
    if not by and (sim is None or (sim < threshold and not near_and_same_people)):
        return None
    venue_ok, venue_note = _check_venue(entry, cand)
    match = _Match(cand, sim, by, venue_version=venue_ok is not None and author_ok is not False)
    if sim is not None and sim < threshold:
        match.differs.append("title")
        match.details.append(f"title: record has «{cand.title}»")
    for name, ok, note in (("year", year_ok, year_note), ("authors", author_ok, author_note),
                           ("venue", venue_ok, venue_note)):
        if ok is False:
            match.differs.append(name)
            match.details.append(note)
        elif ok is None and note:  # the entry gives it, the record does not
            match.unconfirmed.append(name)
            match.details.append(f"not confirmed: {note}")
    return match


def _verdict(entry: BibEntry, matches: list[_Match], wrong_ids: list[_Match], tried: list[str],
             errors: list[str], closest: tuple[float, Candidate] | None,
             page: Candidate | None = None) -> RefResult:
    best = max(matches, key=_Match.rank, default=None)
    if best is None and wrong_ids:
        best = max(wrong_ids, key=lambda m: m.similarity or 0.0)
    if best is None and page is not None:
        note = (f"the cited URL loads, but the page does not carry the cited title (page title «{page.title}»); "
                "check by hand that it is the cited page")
        return RefResult(key=entry.key, title=entry.title, status="reachable", source=page.source,
                         matched_title=page.title, url=page.url, note=note, candidate=page, tried=tried)
    if best is None:
        notes = [f"not found by {', '.join(tried)}" if tried else "no source could be asked"]
        if errors:
            notes.append("unavailable: " + "; ".join(errors))
        if closest and closest[0] >= 0.5:
            notes.append(f"closest title: «{closest[1].title}» ({closest[1].source}, {closest[0]:.2f})")
        if not (entry.doi or arxiv_id_of(entry) or acl_id_of(entry) or url_of(entry)):
            notes.append("the entry gives no DOI, arXiv id or URL, so only title searches were possible")
        status = "error" if errors and not tried else "not_found"
        return RefResult(key=entry.key, title=entry.title, status=status, note="; ".join(notes), tried=tried)
    differs, details = list(best.differs), list(best.details)
    if wrong_ids and not best.wrong_id and not best.by:
        wrong = wrong_ids[0]
        differs.append(wrong.by.split()[0] if wrong.by else "doi")  # "doi", "arxiv" or "acl"
        details.append(f"the bib's {wrong.by} leads to «{wrong.cand.title}» ({wrong.cand.source})")
    elif entry.doi and best.by != "doi" and not best.wrong_id:
        details.append(f"no record carries the bib's doi {entry.doi}")
    status = "mismatch" if differs else best.status
    if errors and status != "verified":
        details.append("unavailable: " + "; ".join(errors))
    c = best.cand
    return RefResult(key=entry.key, title=entry.title, status=status, source=c.source, matched_title=c.title,
                     similarity=round(best.similarity, 4) if best.similarity is not None else None, doi=c.doi,
                     url=c.url, note="; ".join(details) or None, matched_by=best.by or "title", differs=differs,
                     candidate=c, tried=tried)


def check_entry(entry: BibEntry, sources: Sequence[Source], threshold: float = MATCH_THRESHOLD) -> RefResult:
    """Ask the sources in order until one verifies the entry; return the best record found."""
    if not (entry.title or entry.doi or arxiv_id_of(entry) or acl_id_of(entry) or url_of(entry)):
        return RefResult(key=entry.key, title=None, status="not_found",
                         note="nothing to look up: no title, DOI, arXiv id, ACL Anthology id or URL")
    matches: list[_Match] = []
    wrong_ids: list[_Match] = []
    tried: list[str] = []
    errors: list[str] = []
    closest: tuple[float, Candidate] | None = None
    page: Candidate | None = None  # the cited web page, when it loaded without the cited title
    for source in sources:
        name = getattr(source, "__name__", "source")
        try:
            cands = source(entry)
        except NotImplementedError:
            raise
        except Exception as e:  # noqa: BLE001 - one failing source should not stop the others
            errors.append(f"{name}: {e}" if isinstance(e, SourceUnavailable) else f"{name}: {type(e).__name__}")
            continue
        tried.append(name)
        for c in cands:
            m = _compare(entry, c, threshold)
            if m is None and c.page:
                page = page or c
            elif m is None:
                sim = title_similarity(entry.title or "", c.title)
                if closest is None or sim > closest[0]:
                    closest = (sim, c)
            elif m.wrong_id:
                wrong_ids.append(m)
            else:
                matches.append(m)
        result = _verdict(entry, matches, wrong_ids, tried, errors, closest, page)
        if result.status == "verified":
            return result
    return _verdict(entry, matches, wrong_ids, tried, errors, closest, page)


def check_bibtex(path: Path | str, *, sources: Sequence[str | Source] = DEFAULT_SOURCES,
                 cache_dir: Path | None = None, threshold: float = MATCH_THRESHOLD, network: bool = False,
                 client: RefClient | None = None,
                 on_result: Callable[[RefResult], None] | None = None) -> list[RefResult]:
    """Check every entry of a .bib file against the given sources (names of built-ins or functions).

    Built-in sources need network access: pass ``network=True`` (a client caching in ``cache_dir``, default
    ``~/.cache/scorereceipt/refcheck``) or your own ``client``. ``on_result`` is called after each entry.
    """
    entries = parse_bibtex(Path(path).read_text(errors="replace"))
    own = RefClient(cache_dir=cache_dir or DEFAULT_CACHE_DIR) if client is None and network else None
    active = client or own
    try:
        funcs: list[Source] = []
        for s in sources:
            if not isinstance(s, str):
                funcs.append(s)
            elif active is not None:
                funcs.append(active.bind(s))
            elif s in SOURCES:
                funcs.append(SOURCES[s])  # raises NetworkDisabled when called
            else:
                raise ValueError(f"unknown source {s!r}; choose from {', '.join(SOURCES)}")
        results = []
        for entry in entries:
            results.append(check_entry(entry, funcs, threshold))
            if on_result:
                on_result(results[-1])
        return results
    finally:
        if own:
            own.close()
