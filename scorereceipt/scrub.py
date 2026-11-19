"""Release scrubber: take secrets, workspace ids, local paths and private names out of files before release.

Harbor writes agent settings to disk as given, so every job folder holds the real value of each request
header (for Anthropic, the workspace id) in ``config.json``, ``lock.json`` and ``trajectory.json``; logs and
tracebacks hold paths under the home directory. Nothing below ``results/`` may be published before it has
passed through this module::

    from scorereceipt.scrub import find_leaks, scrub_tree

    report = scrub_tree("results/pilot/jobs", "release/pilot", deny_words=["acme"])
    print(report)                                              # what was written, copied as is, left out
    assert not find_leaks("release/pilot", deny_words=["acme"])

Three kinds of replacement are made, in this order:

1. Exact values. ``extra`` maps a string to its replacement. When ``extra`` is ``None`` (the default) it is
   ``secret_values()``: every value in the environment whose variable NAME looks secret becomes
   ``<ENV:NAME>``. Pass ``extra={}`` to switch exact values off.
2. ``DEFAULT_PATTERNS``, a list of ``(compiled pattern, replacement)``: Anthropic workspace ids, API-key
   shapes (``sk-ant-``, ``sk-``, ``dtn_``, ``e2b_``, ``hf_``, ``bl_``, ``tk_``, ``fw_``, ``wandb_v1_``), long
   tokens after ``Bearer``, home folders (``/Users/<name>/`` and ``/home/<name>/`` become ``~/``) and e-mail
   addresses. Append to the list to add a pattern; nothing a replacement writes may match a pattern again.
3. ``deny_words``: private project or company names. Each is matched as a whole word (not inside a longer
   run of letters and digits), in any letter case, and becomes ``<redacted>``.

Functions:

* ``secret_values(env=None, min_len=12)``: the exact values to hide, taken from the environment.
* ``scrub_text(text, extra=None)``: steps 1 and 2 on one string.
* ``scrub_tree(src, dst, extra=None, deny_words=())``: copy a folder tree with all three steps applied to
  the contents of text files and to file and folder names; returns a ``ScrubReport``.
* ``find_leaks(root, extra=None, deny_words=())``: every place in a tree that the steps above would still
  change, as ``Leak(path, line_no, kind, excerpt)``; an empty list means the tree is clean.

No function prints or logs. A matched value never appears in a ``ScrubReport`` or in a ``Leak``'s excerpt; a
``Leak``'s path is the real path, so it shows the value when a file or folder NAME is what leaks.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DEFAULT_PATTERNS",
    "MAX_BINARY_BYTES",
    "REDACTED",
    "SECRET_NAME_PARTS",
    "Leak",
    "ScrubReport",
    "find_leaks",
    "scrub_text",
    "scrub_tree",
    "secret_values",
]

MAX_BINARY_BYTES = 5 * 1024 * 1024  # scrub_tree copies a binary file only when it is smaller than this
REDACTED = "<redacted>"  # what a deny word becomes
SECRET_NAME_PARTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "WORKSPACE_ID", "CREDENTIAL")

_START = r"(?<![A-Za-z0-9])"  # a key starts where no letter or digit precedes it ("task-..." is not "sk-...")

# (pattern, replacement), applied in this order after the exact values. A replacement may use group
# references. The minimum lengths keep ordinary words and identifiers ("hf_hub_download") out.
DEFAULT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"wrkspc_[A-Za-z0-9]+"), "<ANTHROPIC_WORKSPACE_ID>"),
    (re.compile(_START + r"sk-ant-[A-Za-z0-9_-]{8,}"), "<API_KEY>"),  # Anthropic
    (re.compile(_START + r"sk-[A-Za-z0-9_-]{20,}"), "<API_KEY>"),  # OpenAI, and the hosts that copy its shape
    (re.compile(_START + r"wandb_v1_[A-Za-z0-9_-]{20,}"), "<API_KEY>"),  # Weights & Biases
    # Daytona, E2B, Hugging Face, Blaxel, Tinker, Fireworks
    (re.compile(_START + r"(?:dtn|e2b|hf|bl|tk|fw)_[A-Za-z0-9]{20,}"), "<API_KEY>"),
    # Long tokens after "Bearer": base64, base64url and JWT alphabets.
    (re.compile(r"\b(Bearer)\s+[A-Za-z0-9_.~+/=-]{20,}", re.IGNORECASE), r"\1 <TOKEN>"),
    # A home folder at the start of an absolute path; "https://host/home/page" is left alone.
    (re.compile(r"(?<![A-Za-z0-9._~-])/(?:Users|home)/[A-Za-z0-9._-]+(/?)"), r"~\1"),
    # The look-behind makes the search start once per run of characters, which keeps long blobs fast.
    (re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"), "<EMAIL>"),
]

# Name of each default replacement in reports and leaks; a pattern added later is named by its replacement.
_KINDS = {
    "<ANTHROPIC_WORKSPACE_ID>": "workspace_id",
    "<API_KEY>": "api_key",
    r"\1 <TOKEN>": "bearer_token",
    r"~\1": "home_path",
    "<EMAIL>": "email",
}
_NOT_LINE_BREAK = re.compile(r"[^\n]")
_SNIFF_BYTES = 8192


@dataclass(frozen=True)
class Leak:
    """One place where ``find_leaks`` found something that should have been scrubbed."""

    path: Path  # relative to the scanned root
    line_no: int  # 1-based line of the file; 0 when the leak is in the file or folder name (or a link target)
    kind: str  # secret_value, workspace_id, api_key, bearer_token, home_path, email or deny_word
    excerpt: str  # the text around the match, with every matched value overwritten by asterisks


@dataclass
class ScrubReport:
    """What ``scrub_tree`` did. Every path is relative to ``dst`` and already scrubbed."""

    src: Path
    dst: Path
    text_files: list[str] = field(default_factory=list)  # written after scrubbing
    changed: list[str] = field(default_factory=list)  # the text files in which something was replaced
    binary_files: list[str] = field(default_factory=list)  # not UTF-8 text, under 5 MB: copied unchanged
    skipped: list[str] = field(default_factory=list)  # not copied: binary files of 5 MB or more, links
    renamed: list[str] = field(default_factory=list)  # files and folders whose name was scrubbed (new path)
    replacements: Counter[str] = field(default_factory=Counter)  # kind -> replacements, contents and names

    def __str__(self) -> str:
        made = ", ".join(f"{kind} {n}" for kind, n in sorted(self.replacements.items())) or "none"
        return (
            f"scrubbed {self.src} -> {self.dst}: {len(self.text_files)} text files "
            f"({len(self.changed)} changed), {len(self.binary_files)} binary files copied as is, "
            f"{len(self.skipped)} skipped, {len(self.renamed)} renamed; replacements: {made}"
        )


@dataclass(frozen=True)
class _Rule:
    kind: str
    pattern: re.Pattern[str]
    replacement: str | Callable[[re.Match[str]], str]


def secret_values(env: Mapping[str, str] | None = None, min_len: int = 12) -> dict[str, str]:
    """Secret values in ``env`` (default: os.environ), each mapped to the placeholder ``<ENV:NAME>``.

    A value counts when its variable's name contains one of ``SECRET_NAME_PARTS`` (in any letter case) and
    the value is at least ``min_len`` characters long, so that short settings such as ``true`` are not
    replaced all over a file. When two variables share a value, the first name in alphabetical order is used.
    """
    env = os.environ if env is None else env
    found: dict[str, str] = {}
    for name in sorted(env):
        value = env[name]
        if len(value) >= min_len and any(part in name.upper() for part in SECRET_NAME_PARTS):
            found.setdefault(value, f"<ENV:{name}>")
    return found


def _any_of(words: Sequence[str]) -> str:
    """A pattern for any of ``words``; longer ones first, so a word that contains another one wins."""
    return "|".join(re.escape(word) for word in sorted(words, key=lambda word: (-len(word), word)))


def _rules(extra: Mapping[str, str] | None, deny_words: Sequence[str]) -> list[_Rule]:
    """The replacements to make, in order: exact values, default patterns, deny words."""
    exact = {value: new for value, new in (secret_values() if extra is None else extra).items() if value}
    if isinstance(deny_words, str):  # one word given without a list; never treat it as a list of letters
        deny_words = [deny_words]
    words = [word for word in deny_words if word.strip()]
    rules: list[_Rule] = []
    if exact:
        any_value = re.compile(_any_of(list(exact)))
        rules.append(_Rule("secret_value", any_value, lambda match: exact[match.group()]))
    rules += [_Rule(_KINDS.get(new, new), pattern, new) for pattern, new in DEFAULT_PATTERNS]
    if words:
        whole_word = re.compile(rf"(?<![A-Za-z0-9])(?:{_any_of(words)})(?![A-Za-z0-9])", re.IGNORECASE)
        rules.append(_Rule("deny_word", whole_word, lambda match: REDACTED))
    return rules


def _apply(text: str, rules: Sequence[_Rule], counts: Counter[str] | None = None) -> str:
    for rule in rules:
        text, n = rule.pattern.subn(rule.replacement, text)
        if n and counts is not None:
            counts[rule.kind] += n
    return text


def scrub_text(text: str, extra: Mapping[str, str] | None = None) -> str:
    """``text`` with exact values replaced first, then everything ``DEFAULT_PATTERNS`` matches.

    ``extra`` maps each exact value to its replacement; ``None`` means ``secret_values()`` of the current
    environment and ``{}`` means patterns only. Scrubbing a scrubbed text changes nothing.
    """
    return _apply(text, _rules(extra, ()))


def _decode(data: bytes) -> str | None:
    """The text of a UTF-8 file, or None when the bytes are not text."""
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _safe_name(name: str, rules: Sequence[_Rule], counts: Counter[str]) -> str:
    """A scrubbed file or folder name; a placeholder's ``<``, ``>`` and ``:`` are not kept in a name."""
    scrubbed = _apply(name, rules, counts)
    if scrubbed == name:
        return name
    return scrubbed.replace("<", "").replace(">", "").replace(":", "-")


def _unused(name: str, used: set[str]) -> str:
    """``name``, or ``name`` with -2, -3, ... before its suffix when another entry already took it."""
    candidate, n = name, 1
    while candidate in used:
        n += 1
        candidate = f"{Path(name).stem}-{n}{Path(name).suffix}"
    return candidate


def _copy_file(src_file: Path, dst_file: Path, rel: str, rules: Sequence[_Rule], report: ScrubReport) -> None:
    with src_file.open("rb") as handle:
        head = handle.read(_SNIFF_BYTES)
        if b"\0" in head and src_file.stat().st_size >= MAX_BINARY_BYTES:
            report.skipped.append(rel)  # a large binary file: do not even load it
            return
        data = head + handle.read()
    text = _decode(data)
    if text is None:
        if len(data) < MAX_BINARY_BYTES:
            dst_file.write_bytes(data)
            report.binary_files.append(rel)
        else:
            report.skipped.append(rel)
        return
    counts: Counter[str] = Counter()
    dst_file.write_bytes(_apply(text, rules, counts).encode("utf-8"))
    report.text_files.append(rel)
    if counts:
        report.changed.append(rel)
        report.replacements.update(counts)


def _copy_folder(src_dir: Path, dst_dir: Path, rel: Path, rules: Sequence[_Rule],
                 report: ScrubReport) -> None:
    used: set[str] = set()
    for entry in sorted(src_dir.iterdir(), key=lambda path: path.name):
        name = _unused(_safe_name(entry.name, rules, report.replacements), used)
        used.add(name)
        out = (rel / name).as_posix()
        if entry.is_symlink():  # a link may point outside the tree, and its target is a path
            report.skipped.append(out)
            continue
        if name != entry.name:
            report.renamed.append(out)
        if entry.is_dir():
            (dst_dir / name).mkdir()
            _copy_folder(entry, dst_dir / name, rel / name, rules, report)
        else:
            _copy_file(entry, dst_dir / name, out, rules, report)


def scrub_tree(src: Path | str, dst: Path | str, *, extra: Mapping[str, str] | None = None,
               deny_words: Sequence[str] = ()) -> ScrubReport:
    """Copy the folder ``src`` to ``dst`` with secrets, local paths and deny words removed.

    * A text file (valid UTF-8 without NUL bytes) is written with its contents scrubbed.
    * Any other file is binary: it is copied unchanged when smaller than 5 MB and left out otherwise. Binary
      files are NOT scrubbed, so look at ``report.binary_files`` before releasing them.
    * File and folder names are scrubbed too. A placeholder in a name loses its ``<``, ``>`` and ``:``; if
      two names become the same, the later one gets ``-2``, ``-3``, ... before its suffix.
    * Symbolic links are left out.

    ``dst`` must be missing or empty and must lie outside ``src``, so that it holds only what this call
    wrote. ``extra`` and ``deny_words`` are described in the module docstring.
    """
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise NotADirectoryError(f"not a folder: {src}")
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise FileExistsError(f"{dst} exists and is not empty; remove it first (old files may be unscrubbed)")
    if dst.resolve() == src.resolve() or src.resolve() in dst.resolve().parents:
        raise ValueError(f"the destination {dst} must be outside the source {src}")
    report = ScrubReport(src=src, dst=dst)
    dst.mkdir(parents=True, exist_ok=True)
    _copy_folder(src, dst, Path(), _rules(extra, deny_words), report)
    return report


def _hits(text: str, rules: Sequence[_Rule]) -> tuple[str, list[tuple[int, int, str]]]:
    """``text`` with every match overwritten by asterisks, and the matches as (start, end, kind).

    The overwritten text keeps its length and its line breaks, so positions stay true from rule to rule.
    """
    hits: list[tuple[int, int, str]] = []
    for rule in rules:

        def overwrite(match: re.Match[str], kind: str = rule.kind) -> str:
            hits.append((match.start(), match.end(), kind))
            return _NOT_LINE_BREAK.sub("*", match.group())

        text = rule.pattern.sub(overwrite, text)
    return text, sorted(hits)


def _excerpt(masked: str, start: int, end: int, context: int = 40) -> str:
    """Up to ``context`` characters of the line on each side of a match, the match shown as asterisks."""
    line_start = masked.rfind("\n", 0, start) + 1
    line_end = masked.find("\n", end)
    line_end = len(masked) if line_end < 0 else line_end
    before, after = masked[max(line_start, start - context):start], masked[end:min(line_end, end + context)]
    shown = before + "*" * min(end - start, 8) + after
    return "".join(char if char.isprintable() else " " if char.isspace() else "?" for char in shown).strip()


def _leaks_in(text: str, rel: Path, rules: Sequence[_Rule], *, is_name: bool = False) -> list[Leak]:
    masked, hits = _hits(text, rules)
    leaks: list[Leak] = []
    line_no, position = 1, 0
    for start, end, kind in hits:
        line_no += masked.count("\n", position, start)
        position = start
        leaks.append(Leak(rel, 0 if is_name else line_no, kind, _excerpt(masked, start, end)))
    return leaks


def _walk(root: Path) -> Iterator[Path]:
    """Every file and folder below ``root``, never following a link to a folder."""
    for folder, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            yield Path(folder) / name


def find_leaks(root: Path | str, *, extra: Mapping[str, str] | None = None,
               deny_words: Sequence[str] = ()) -> list[Leak]:
    """Everything below ``root`` (a folder, or one file) that ``scrub_tree`` would have replaced.

    Looks at file and folder names, at the targets of symbolic links and at the contents of every file.
    A file that is not UTF-8 text is searched byte for byte, which finds a secret stored in the clear
    inside a binary file but not one inside compressed data. ``extra`` and ``deny_words`` mean what they
    mean for ``scrub_tree``; pass the same values. Leaks are ordered by path, then by position in the file.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"nothing to scan: {root}")
    rules = _rules(extra, deny_words)
    leaks: list[Leak] = []
    for path in [root] if root.is_file() else _walk(root):
        rel = Path(path.name) if path == root else path.relative_to(root)
        leaks += _leaks_in(path.name, rel, rules, is_name=True)
        if path.is_symlink():
            leaks += _leaks_in(os.readlink(path), rel, rules, is_name=True)
        elif path.is_file():
            data = path.read_bytes()
            text = _decode(data)
            leaks += _leaks_in(data.decode("latin-1") if text is None else text, rel, rules)
    leaks.sort(key=lambda leak: (leak.path.parts, leak.line_no))  # stable: keeps the order within a line
    return leaks
