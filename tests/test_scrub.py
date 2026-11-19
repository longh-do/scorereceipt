"""Tests for scorereceipt.scrub (temporary folders only).

Every secret-shaped string below is put together at run time, so that this file itself contains nothing
the scrubber would change and the repository can be scanned with its own tool.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from scorereceipt import scrub
from scorereceipt.scrub import Leak, find_leaks, scrub_text, scrub_tree, secret_values

BODY = "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7cF0hL"  # 32 letters and digits


def key(prefix: str, body: str = BODY) -> str:
    return prefix + body


WORKSPACE = key("wrkspc" + "_", "01AbCdEfGhIjKlMnOpQrStUv")
ANTHROPIC_KEY = key("sk" + "-ant-api03-")
MAC_HOME = "/" + "Users/alice"
LINUX_HOME = "/" + "home/bob"
EMAIL = "alice.smith+test" + "@" + "mail.example.org"


# ---- patterns ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "secret, placeholder",
    [
        (WORKSPACE, "<ANTHROPIC_WORKSPACE_ID>"),
        (ANTHROPIC_KEY, "<API_KEY>"),
        (key("sk" + "-"), "<API_KEY>"),
        (key("sk" + "-proj-", "a1_B2-c3" * 6), "<API_KEY>"),
        (key("dtn" + "_"), "<API_KEY>"),
        (key("e2b" + "_"), "<API_KEY>"),
        (key("hf" + "_"), "<API_KEY>"),
        (key("bl" + "_"), "<API_KEY>"),
        (key("tk" + "_"), "<API_KEY>"),
        (key("fw" + "_"), "<API_KEY>"),
        (key("wandb" + "_v1_", "Ab1_cD2-eF3" * 5), "<API_KEY>"),
    ],
)
def test_each_key_shape_is_replaced_wherever_it_stands(secret, placeholder):
    for before, after in [('{"x": "', '"}'), ("KEY=", "\n"), ("(", ")"), ("", "")]:
        assert scrub_text(before + secret + after, extra={}) == before + placeholder + after


def test_bearer_tokens_are_replaced_and_the_word_bearer_is_kept():
    token = "eyJhbGciOi" + "JIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abc-DEF_123"
    assert scrub_text(f"Authorization: Bearer {token}", extra={}) == "Authorization: Bearer <TOKEN>"
    assert scrub_text(f"authorization: bearer   {token}\n", extra={}) == "authorization: bearer <TOKEN>\n"
    assert scrub_text("Authorization: Bearer " + ANTHROPIC_KEY, extra={}) == "Authorization: Bearer <API_KEY>"


def test_home_folders_become_a_tilde():
    assert scrub_text(f'"jobs_dir": "{MAC_HOME}/work/results"', extra={}) == '"jobs_dir": "~/work/results"'
    assert scrub_text(f"cd {LINUX_HOME}/ && ls", extra={}) == "cd ~/ && ls"
    assert scrub_text(f"file://{MAC_HOME}/a/b.json", extra={}) == "file://~/a/b.json"
    assert scrub_text(f"HOME={MAC_HOME}", extra={}) == "HOME=~"
    assert scrub_text(f"PATH=/usr/bin:{LINUX_HOME}/bin", extra={}) == "PATH=/usr/bin:~/bin"


@pytest.mark.parametrize(
    "text",
    ["https://example.org/home/dashboard/", "http://localhost:8080/Users/42/profile", "data/home/x/y.txt"],
)
def test_home_like_segments_inside_urls_and_relative_paths_are_left_alone(text):
    assert scrub_text(text, extra={}) == text


def test_email_addresses_are_replaced():
    assert scrub_text(f"Contact <{EMAIL}>, please.", extra={}) == "Contact <<EMAIL>>, please."
    versions = "pip install pkg@1.2.3 and actions/checkout@v4"
    assert scrub_text(versions, extra={}) == versions


@pytest.mark.parametrize(
    "text",
    [
        "task-management-of-long-running-evaluation-jobs",  # "sk-" inside a word
        "disk-usage-analysis-for-terminal-bench-tasks",
        "from huggingface_hub import hf_hub_download",
        "tbl_customersummaryreport2024v2 and gtk_window_new",
        "sk-learn",
        "The bearer of this token must wait.",
        "wrkspc" + "_ is the prefix of a workspace id",
        '{"reward": 1.0, "n_input_tokens": 46641, "started_at": "2026-11-12T08:14:06.209971Z"}',
        "sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a",
    ],
)
def test_ordinary_text_is_not_changed(text):
    assert scrub_text(text, extra={}) == text


def test_scrubbing_twice_changes_nothing_more():
    text = (
        f'{{"anthropic-workspace-id": "{WORKSPACE}", "x-api-key": "{ANTHROPIC_KEY}"}}\n'
        f"Authorization: Bearer {BODY}\nTraceback: File \"{MAC_HOME}/proj/run.py\"\nmail {EMAIL}\n"
    )
    extra = {"hunter2-hunter2": "<ENV:DB_PASSWORD>"}
    once = scrub_text(text + "password hunter2-hunter2\n", extra=extra)
    assert once == scrub_text(once, extra=extra)
    for secret in (WORKSPACE, ANTHROPIC_KEY, BODY, MAC_HOME, EMAIL, "hunter2"):
        assert secret not in once


def test_default_patterns_is_a_list_of_compiled_patterns_that_can_be_extended(monkeypatch):
    assert all(isinstance(p, re.Pattern) and isinstance(r, str) for p, r in scrub.DEFAULT_PATTERNS)
    longer = scrub.DEFAULT_PATTERNS + [(re.compile(r"proj-\d{4}"), "<PROJECT>")]
    monkeypatch.setattr(scrub, "DEFAULT_PATTERNS", longer)
    assert scrub_text("see proj-0042", extra={}) == "see <PROJECT>"


# ---- exact values ------------------------------------------------------------------------------------


def test_secret_values_picks_secret_looking_names_with_long_values():
    env = {
        "ANTHROPIC_API_KEY": ANTHROPIC_KEY,
        "ANTHROPIC_WORKSPACE_ID": WORKSPACE,
        "hf_token": key("hf" + "_"),  # lower-case names count too
        "DB_PASSWORD": "correct horse battery",
        "CLIENT_SECRET": "s3cr3t-s3cr3t-s3cr3t",
        "GOOGLE_APPLICATION_CREDENTIALS": "/etc/keys/service-account.json",
        "SHORT_TOKEN": "abc123",  # shorter than min_len
        "PATH": "/usr/local/bin:/usr/bin:/bin",  # not a secret name
        "EDITOR_SETTINGS": "a-long-harmless-value",
    }
    assert secret_values(env) == {
        ANTHROPIC_KEY: "<ENV:ANTHROPIC_API_KEY>",
        WORKSPACE: "<ENV:ANTHROPIC_WORKSPACE_ID>",
        key("hf" + "_"): "<ENV:hf_token>",
        "correct horse battery": "<ENV:DB_PASSWORD>",
        "s3cr3t-s3cr3t-s3cr3t": "<ENV:CLIENT_SECRET>",
        "/etc/keys/service-account.json": "<ENV:GOOGLE_APPLICATION_CREDENTIALS>",
    }
    assert secret_values(env, min_len=6)["abc123"] == "<ENV:SHORT_TOKEN>"
    shared = {"B_KEY": "same-value-twice", "A_KEY": "same-value-twice"}
    assert secret_values(shared) == {"same-value-twice": "<ENV:A_KEY>"}


def test_secret_values_reads_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv("SCORERECEIPT_TEST_API_KEY", "value-only-this-test-knows")
    assert secret_values()["value-only-this-test-knows"] == "<ENV:SCORERECEIPT_TEST_API_KEY>"
    assert scrub_text("key=value-only-this-test-knows;") == "key=<ENV:SCORERECEIPT_TEST_API_KEY>;"
    assert scrub_text("key=value-only-this-test-knows;", extra={}) == "key=value-only-this-test-knows;"


def test_exact_values_are_replaced_before_patterns_and_longest_first():
    extra = {
        WORKSPACE: "<ENV:ANTHROPIC_WORKSPACE_ID>",
        "opaque-host-key": "<ENV:HOST_KEY>",
        "opaque-host-key-2": "<ENV:HOST_KEY_2>",
    }
    text = f"ws={WORKSPACE} a=opaque-host-key b=opaque-host-key-2 other={key('wrkspc' + '_', 'ZZZ999')}"
    assert scrub_text(text, extra=extra) == (
        "ws=<ENV:ANTHROPIC_WORKSPACE_ID> a=<ENV:HOST_KEY> b=<ENV:HOST_KEY_2> other=<ANTHROPIC_WORKSPACE_ID>"
    )


# ---- trees -------------------------------------------------------------------------------------------


def make_tree(root: Path) -> Path:
    src = root / "src"
    (src / "job" / "trial").mkdir(parents=True)
    (src / "empty").mkdir()
    (src / "job" / "config.json").write_text(
        f'{{\n  "jobs_dir": "{MAC_HOME}/work/jobs",\n  "headers": {{"workspace": "{WORKSPACE}"}}\n}}'
    )
    log = f"start\r\nkey {ANTHROPIC_KEY} used by Acme Corp\r\ndone\r\n"
    (src / "job" / "trial" / "trial.log").write_bytes(log.encode())
    (src / "job" / "trial" / "reward.txt").write_text("1\n")
    (src / "job" / "notes-café.txt").write_text("naïve café, nothing secret\n", encoding="utf-8")
    (src / "job" / "image.bin").write_bytes(b"\x89PNG\x00\x01" + WORKSPACE.encode() + b"\x00")
    (src / "job" / "latin1.txt").write_bytes("caf\xe9 au lait".encode("latin-1"))
    (src / f"export-{WORKSPACE}").mkdir()
    (src / f"export-{WORKSPACE}" / "acme-report.txt").write_text("totals\n")
    return src


def test_scrub_tree_scrubs_text_files_and_copies_small_binaries(tmp_path):
    src, dst = make_tree(tmp_path), tmp_path / "out"
    report = scrub_tree(src, dst, extra={}, deny_words=["acme"])

    assert (dst / "job" / "config.json").read_text() == (
        '{\n  "jobs_dir": "~/work/jobs",\n  "headers": {"workspace": "<ANTHROPIC_WORKSPACE_ID>"}\n}'
    )
    scrubbed_log = b"start\r\nkey <API_KEY> used by <redacted> Corp\r\ndone\r\n"
    assert (dst / "job" / "trial" / "trial.log").read_bytes() == scrubbed_log
    assert (dst / "job" / "trial" / "reward.txt").read_text() == "1\n"
    assert (dst / "job" / "notes-café.txt").read_text(encoding="utf-8") == "naïve café, nothing secret\n"
    assert (dst / "empty").is_dir()
    # binary files (a NUL byte, or bytes that are not UTF-8) are copied byte for byte and listed
    assert (dst / "job" / "image.bin").read_bytes() == (src / "job" / "image.bin").read_bytes()
    assert (dst / "job" / "latin1.txt").read_bytes() == (src / "job" / "latin1.txt").read_bytes()
    assert report.binary_files == ["job/image.bin", "job/latin1.txt"]
    assert report.skipped == []
    assert sorted(report.changed) == ["job/config.json", "job/trial/trial.log"]
    assert set(report.changed) < set(report.text_files) and "job/trial/reward.txt" in report.text_files
    assert report.replacements == {"home_path": 1, "workspace_id": 2, "api_key": 1, "deny_word": 2}
    assert "2 binary files copied as is" in str(report) and WORKSPACE not in str(report)


def test_scrub_tree_scrubs_file_and_folder_names(tmp_path):
    src, dst = make_tree(tmp_path), tmp_path / "out"
    report = scrub_tree(src, dst, extra={}, deny_words=["acme"])
    assert (dst / "export-ANTHROPIC_WORKSPACE_ID" / "redacted-report.txt").read_text() == "totals\n"
    assert report.renamed == [
        "export-ANTHROPIC_WORKSPACE_ID",
        "export-ANTHROPIC_WORKSPACE_ID/redacted-report.txt",
    ]
    assert not [p for p in dst.rglob("*") if WORKSPACE in p.name or "acme" in p.name.lower()]


def test_scrub_tree_keeps_both_files_when_two_names_become_the_same(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / f"{key('wrkspc' + '_', 'AAA111')}.json").write_text("first")
    (src / f"{key('wrkspc' + '_', 'BBB222')}.json").write_text("second")
    scrub_tree(src, tmp_path / "out", extra={})
    written = {p.name: p.read_text() for p in (tmp_path / "out").iterdir()}
    assert written == {"ANTHROPIC_WORKSPACE_ID.json": "first", "ANTHROPIC_WORKSPACE_ID-2.json": "second"}


def test_scrub_tree_leaves_out_large_binaries_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(scrub, "MAX_BINARY_BYTES", 64)
    src = tmp_path / "src"
    src.mkdir()
    (src / "small.bin").write_bytes(b"\x00" * 63)
    (src / "large.bin").write_bytes(b"\x00" * 64)
    (src / "large-not-utf8.dat").write_bytes(b"\xff\xfe" * 40)
    (src / "long.txt").write_text("x" * 500)  # text is never left out for its size
    (tmp_path / "outside.txt").write_text(WORKSPACE)
    (src / "link.txt").symlink_to(tmp_path / "outside.txt")
    report = scrub_tree(src, tmp_path / "out", extra={})
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["long.txt", "small.bin"]
    assert report.binary_files == ["small.bin"]
    assert report.skipped == ["large-not-utf8.dat", "large.bin", "link.txt"]


def test_scrub_tree_refuses_a_destination_that_could_hold_old_files(tmp_path):
    src = make_tree(tmp_path)
    used = tmp_path / "used"
    used.mkdir()
    (used / "old.txt").write_text(WORKSPACE)
    with pytest.raises(FileExistsError):
        scrub_tree(src, used, extra={})
    with pytest.raises(ValueError):
        scrub_tree(src, src / "release", extra={})
    with pytest.raises(NotADirectoryError):
        scrub_tree(src / "job" / "config.json", tmp_path / "out", extra={})
    empty = tmp_path / "empty-is-fine"
    empty.mkdir()
    assert scrub_tree(src, empty, extra={}).text_files


def test_deny_words_are_whole_words_in_any_case(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "memo.txt").write_text(
        "Acme, ACME's plan; acme_internal and acme-prod; the Northwind Labs deal. "
        "acmeology, pacme, northwindlabs stay."
    )
    scrub_tree(src, tmp_path / "out", extra={}, deny_words=["acme", "Northwind Labs", " "])
    assert (tmp_path / "out" / "memo.txt").read_text() == (
        "<redacted>, <redacted>'s plan; <redacted>_internal and <redacted>-prod; the <redacted> deal. "
        "acmeology, pacme, northwindlabs stay."
    )
    # one word given as a plain string is one word, not a list of letters
    assert [leak.kind for leak in find_leaks(src, extra={}, deny_words="acme")] == ["deny_word"] * 4


# ---- leaks -------------------------------------------------------------------------------------------


def test_find_leaks_reports_path_line_kind_and_a_masked_excerpt(tmp_path):
    src = make_tree(tmp_path)
    leaks = find_leaks(src, extra={}, deny_words=["acme"])
    assert [(leak.path.as_posix(), leak.line_no, leak.kind) for leak in leaks] == [
        (f"export-{WORKSPACE}", 0, "workspace_id"),  # line 0: the name itself leaks
        (f"export-{WORKSPACE}/acme-report.txt", 0, "deny_word"),
        ("job/config.json", 2, "home_path"),
        ("job/config.json", 3, "workspace_id"),
        ("job/image.bin", 1, "workspace_id"),  # a binary file is searched byte for byte
        ("job/trial/trial.log", 2, "api_key"),
        ("job/trial/trial.log", 2, "deny_word"),
    ]
    assert all(isinstance(leak, Leak) and not leak.path.is_absolute() for leak in leaks)
    for leak in leaks:
        for secret in (WORKSPACE, ANTHROPIC_KEY, "alice", "Acme", "acme"):
            assert secret not in leak.excerpt
        assert "*" in leak.excerpt
    assert leaks[2].excerpt == '"jobs_dir": "********work/jobs",'
    assert leaks[5].excerpt == "key ******** used by **** Corp"


def test_find_leaks_masks_every_secret_on_the_line_not_only_the_reported_one(tmp_path):
    (tmp_path / "one-line.json").write_text(f'{{"a": "{WORKSPACE}", "b": "{ANTHROPIC_KEY}", "c": "{EMAIL}"}}')
    leaks = find_leaks(tmp_path, extra={})
    assert [leak.kind for leak in leaks] == ["workspace_id", "api_key", "email"]
    for leak in leaks:
        for secret in (WORKSPACE, ANTHROPIC_KEY, EMAIL, BODY[:12], "alice"):
            assert secret not in leak.excerpt


def test_find_leaks_finds_exact_values_and_counts_lines_after_a_multi_line_secret(tmp_path):
    pem = "-----BEGIN KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END KEY-----"
    (tmp_path / "dump.txt").write_text(f"first\n{pem}\nlast line has hunter2-hunter2\n")
    leaks = find_leaks(tmp_path, extra={pem: "<ENV:SIGNING_KEY>", "hunter2-hunter2": "<ENV:DB_PASSWORD>"})
    assert [(leak.line_no, leak.kind) for leak in leaks] == [(2, "secret_value"), (5, "secret_value")]
    assert leaks[1].excerpt == "last line has ********"


def test_a_scrubbed_tree_has_no_leaks(tmp_path):
    src, dst = make_tree(tmp_path), tmp_path / "out"
    (src / "job" / "image.bin").unlink()  # binary files are copied as they are, so this one would still leak
    extra = {"opaque-host-key": "<ENV:HOST_KEY>"}
    hosts = f"host key opaque-host-key\nmail {EMAIL}\nAuthorization: Bearer {BODY}\n"
    (src / "job" / "hosts.txt").write_text(hosts)
    scrub_tree(src, dst, extra=extra, deny_words=["acme"])
    assert len(find_leaks(src, extra=extra, deny_words=["acme"])) == 9
    assert find_leaks(dst, extra=extra, deny_words=["acme"]) == []


def test_find_leaks_accepts_one_file_and_rejects_a_missing_path(tmp_path):
    src = make_tree(tmp_path)
    leaks = find_leaks(src / "job" / "config.json", extra={})
    assert [(leak.path.as_posix(), leak.line_no, leak.kind) for leak in leaks] == [
        ("config.json", 2, "home_path"),
        ("config.json", 3, "workspace_id"),
    ]
    with pytest.raises(FileNotFoundError):
        find_leaks(tmp_path / "missing", extra={})


def test_find_leaks_does_not_follow_links_but_checks_where_they_point(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text(WORKSPACE)
    root = tmp_path / "root"
    root.mkdir()
    (root / "folder-link").symlink_to(tmp_path / "outside", target_is_directory=True)
    (root / "home-link").symlink_to(Path(MAC_HOME) / "data")
    leaks = find_leaks(root, extra={})
    home_link = [(leak.line_no, leak.kind) for leak in leaks if leak.path.name == "home-link"]
    assert home_link == [(0, "home_path")]
    assert not [leak for leak in leaks if leak.kind == "workspace_id"]
