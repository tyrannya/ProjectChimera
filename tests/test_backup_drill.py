"""R1-n's backup drill, and the four ways a backup lies.

A drill that only ever ran against a healthy archive would prove nothing about
the day the archive is wrong, so every test here has a twin: the round trip that
must pass, and a deliberately damaged restore that must be reported. The damage
is planted by editing the *restored* tree after extraction and re-running the
comparison, which is the same thing a corrupt archive, a partial write or a
silently dropped file would produce -- and it is checkable without needing a
genuinely broken tar.

The destination checks keep both source trees, existing archives, and nonempty
scratch directories out of the drill's write paths.

Nothing here touches a real recorder root; every tree is built under
``tmp_path``.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path

import pytest

from tools.backup_drill import (
    Source,
    archive,
    compare,
    digest_tree,
    drill,
    main,
    restore,
    unsafe_target,
)


def build_tree(root: Path) -> Path:
    """A miniature of the two real roots: nested dirs, binary and text, a log."""
    (root / "raw/2026-10-01").mkdir(parents=True)
    (root / "normalized").mkdir(parents=True)
    (root / "health").mkdir(parents=True)
    (root / "raw/2026-10-01/kline_1m.ndjson.gz").write_bytes(bytes(range(256)) * 8)
    (root / "normalized/kline_1m.parquet").write_bytes(b"PAR1" + b"\x00" * 512)
    (root / "health/heartbeat.json").write_text(
        '{"schema": "x", "heartbeat_ns": 1}', encoding="utf-8"
    )
    (root / "health/lifecycle.ndjson").write_text(
        '{"event": "recorder.up"}\n', encoding="utf-8"
    )
    (root / "manifest.json").write_text('{"day": "2026-10-01"}', encoding="utf-8")
    return root


@pytest.fixture
def roots(tmp_path: Path) -> tuple[list[Source], Path, Path]:
    recorder = build_tree(tmp_path / "live/data")
    state = tmp_path / "live/state"
    state.mkdir(parents=True)
    (state / "carry_ledger.json").write_text('{"positions": []}', encoding="utf-8")
    (state / "risk.json").write_text('{"equity": "1000000"}', encoding="utf-8")
    (state / "decisions.ndjson").write_text('{"kind": "DECISION"}\n', encoding="utf-8")
    sources = [Source("recorder-root", recorder), Source("state-dir", state)]
    return sources, tmp_path / "backup/drill.tar.gz", tmp_path / "restore"


# --------------------------------------------------------------------------- #
# the round trip
# --------------------------------------------------------------------------- #


def test_a_clean_round_trip_reports_nothing(roots: tuple[list[Source], Path, Path]) -> None:
    sources, archive_path, restore_to = roots
    assert drill(sources, archive_path, restore_to) == []
    assert archive_path.is_file()


def test_the_drill_verifies_the_archived_heartbeat_after_live_rotation(
    roots: tuple[list[Source], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, archive_path, restore_to = roots
    heartbeat = sources[0].path / "health/heartbeat.json"
    captured = heartbeat.read_bytes()
    updated = b'{"schema": "x", "heartbeat_ns": 2}'

    def restore_after_rotation(source_archive: Path, target: Path) -> Path:
        replacement = heartbeat.with_suffix(".tmp")
        replacement.write_bytes(updated)
        replacement.replace(heartbeat)
        return restore(source_archive, target)

    monkeypatch.setattr("tools.backup_drill.restore", restore_after_rotation)
    assert drill(sources, archive_path, restore_to) == []
    assert heartbeat.read_bytes() == updated
    assert (restore_to / "recorder-root/health/heartbeat.json").read_bytes() == captured


def test_the_drill_verifies_relative_directory_links(
    roots: tuple[list[Source], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, archive_path, restore_to = roots
    link = sources[0].path / "latest"
    try:
        link.symlink_to("normalized", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")

    def restore_without_link(source_archive: Path, target: Path) -> Path:
        restore(source_archive, target)
        extracted = target / "recorder-root/latest"
        assert extracted.is_symlink()
        extracted.unlink()
        return target

    monkeypatch.setattr("tools.backup_drill.restore", restore_without_link)
    assert drill(sources, archive_path, restore_to) == [
        "recorder-root: latest is missing from the restore"
    ]


def test_every_file_in_both_roots_is_in_the_archive(
    roots: tuple[list[Source], Path, Path]
) -> None:
    """The positive control: a drill that archived an empty tree would pass.

    ``compare`` returns no problems when both sides are empty, so without this
    the suite could not tell a working backup from one that captured nothing.
    """
    sources, archive_path, restore_to = roots
    live_counts = {s.label: len(digest_tree(s.path)) for s in sources}
    assert live_counts == {"recorder-root": 5, "state-dir": 3}

    archive(sources, archive_path)
    restore(archive_path, restore_to)
    for source in sources:
        restored = digest_tree(restore_to / source.arcname)
        assert len(restored) == live_counts[source.label]
        assert restored == digest_tree(source.path)


def test_a_missing_source_root_is_reported_and_nothing_is_claimed(
    roots: tuple[list[Source], Path, Path]
) -> None:
    sources, archive_path, restore_to = roots
    sources[1] = Source("state-dir", sources[1].path.parent / "never-created")
    problems = drill(sources, archive_path, restore_to)
    assert problems == ["state-dir: source root does not exist"]
    assert not archive_path.exists(), "an archive was written for a root that is absent"


# --------------------------------------------------------------------------- #
# the four ways a restore can disagree
# --------------------------------------------------------------------------- #


def test_a_file_dropped_from_the_restore_is_caught(
    roots: tuple[list[Source], Path, Path]
) -> None:
    sources, archive_path, restore_to = roots
    assert drill(sources, archive_path, restore_to) == []
    (restore_to / "recorder-root/manifest.json").unlink()
    problems = compare(sources, restore_to)
    assert problems == ["recorder-root: manifest.json is missing from the restore"]


def test_a_byte_changed_in_the_restore_is_caught(
    roots: tuple[list[Source], Path, Path]
) -> None:
    """The one a file-count or a byte-total check would miss."""
    sources, archive_path, restore_to = roots
    assert drill(sources, archive_path, restore_to) == []
    victim = restore_to / "state-dir/risk.json"
    content = victim.read_text(encoding="utf-8")
    victim.write_text(content.replace("1000000", "9000000"), encoding="utf-8")
    assert len(victim.read_text(encoding="utf-8")) == len(
        content
    ), "the control changed the length too"

    problems = compare(sources, restore_to)
    assert len(problems) == 1
    assert "risk.json restored with a different digest" in problems[0]


def test_a_truncated_file_in_the_restore_is_caught(
    roots: tuple[list[Source], Path, Path]
) -> None:
    sources, archive_path, restore_to = roots
    assert drill(sources, archive_path, restore_to) == []
    victim = restore_to / "recorder-root/normalized/kline_1m.parquet"
    victim.write_bytes(victim.read_bytes()[:-1])
    problems = compare(sources, restore_to)
    assert any("kline_1m.parquet restored with a different digest" in p for p in problems)


def test_a_file_the_live_tree_does_not_have_is_caught(
    roots: tuple[list[Source], Path, Path]
) -> None:
    """A restore with extras is also a restore that is not this tree."""
    sources, archive_path, restore_to = roots
    assert drill(sources, archive_path, restore_to) == []
    (restore_to / "state-dir/stowaway.json").write_text("{}", encoding="utf-8")
    problems = compare(sources, restore_to)
    assert problems == ["state-dir: stowaway.json is in the restore but not live"]


def test_a_restore_that_produced_no_directory_is_caught(
    roots: tuple[list[Source], Path, Path]
) -> None:
    sources, archive_path, restore_to = roots
    restore_to.mkdir(parents=True)
    problems = compare(sources, restore_to)
    assert len(problems) == 2
    assert all("the restore produced no" in p for p in problems)


# --------------------------------------------------------------------------- #
# the unsafe-target guard
# --------------------------------------------------------------------------- #


def test_restoring_onto_a_live_root_is_refused(roots: tuple[list[Source], Path, Path]) -> None:
    sources, _archive, _restore = roots
    reason = unsafe_target(sources, sources[0].path)
    assert reason is not None
    assert "itself" in reason


def test_restoring_inside_a_live_root_is_refused(
    roots: tuple[list[Source], Path, Path]
) -> None:
    sources, _archive, _restore = roots
    reason = unsafe_target(sources, sources[0].path / "health/drill")
    assert reason is not None
    assert "inside" in reason


def test_restoring_into_a_parent_of_a_live_root_is_refused(
    roots: tuple[list[Source], Path, Path]
) -> None:
    """The dangerous direction: extracting there writes over the live tree."""
    sources, _archive, _restore = roots
    reason = unsafe_target(sources, sources[0].path.parent)
    assert reason is not None
    assert "would write over the live tree" in reason


def test_a_scratch_directory_beside_the_roots_is_allowed(
    roots: tuple[list[Source], Path, Path]
) -> None:
    """The other side, and the sibling-prefix case.

    ``/live/data-restore`` shares a prefix with ``/live/data`` without being
    inside it. A guard that compared strings would refuse the correct target and
    would then be loosened to pass, which is how a safety check stops checking.
    """
    sources, _archive, restore_to = roots
    assert unsafe_target(sources, restore_to) is None
    sibling = sources[0].path.parent / "data-restore"
    assert unsafe_target(sources, sibling) is None


# --------------------------------------------------------------------------- #
# the CLI
# --------------------------------------------------------------------------- #


def test_the_cli_refuses_an_unsafe_target(
    roots: tuple[list[Source], Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources, archive_path, _restore = roots
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--recorder-root",
                str(sources[0].path),
                "--archive",
                str(archive_path),
                "--restore-to",
                str(sources[0].path),
            ]
        )
    assert exit_info.value.code == 2
    assert "refusing to restore" in capsys.readouterr().err


def test_the_cli_refuses_to_drill_nothing(
    roots: tuple[list[Source], Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _sources, archive_path, restore_to = roots
    with pytest.raises(SystemExit) as exit_info:
        main(["--archive", str(archive_path), "--restore-to", str(restore_to)])
    assert exit_info.value.code == 2
    assert "at least one of" in capsys.readouterr().err


def backup_args(sources: list[Source], archive_path: Path, restore_to: Path) -> list[str]:
    return [
        "--recorder-root",
        str(sources[0].path),
        "--state-dir",
        str(sources[1].path),
        "--archive",
        str(archive_path),
        "--restore-to",
        str(restore_to),
    ]


def test_the_cli_verifies_a_stable_source(roots: tuple[list[Source], Path, Path]) -> None:
    sources, archive_path, restore_to = roots

    assert main([*backup_args(sources, archive_path, restore_to), "--verify-source"]) == 0
    assert (restore_to / "state-dir/risk.json").read_bytes() == b'{"equity": "1000000"}'


@pytest.mark.parametrize("capture_update", [False, True])
def test_the_cli_detects_a_source_change_during_verified_capture(
    roots: tuple[list[Source], Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    capture_update: bool,
) -> None:
    sources, archive_path, restore_to = roots
    source = sources[1].path / "risk.json"
    original = source.read_bytes()
    updated = b'{"equity": "2000000"}'

    def archive_during_update(sources: Iterable[Source], destination: Path) -> Path:
        if capture_update:
            # The source inventories agree, but the archive took the intermediate bytes.
            source.write_bytes(updated)
            try:
                return archive(sources, destination)
            finally:
                source.write_bytes(original)

        # The archive agrees with the first inventory, but the source then changed.
        result = archive(sources, destination)
        source.write_bytes(updated)
        return result

    monkeypatch.setattr("tools.backup_drill.archive", archive_during_update)

    assert main([*backup_args(sources, archive_path, restore_to), "--verify-source"]) == 1
    error = capsys.readouterr().err
    expected = "archive differs from" if capture_update else "source files changed"
    assert f"state-dir: {expected}" in error


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o000, 0o022])
def test_new_archive_and_scratch_stay_private_with_permissive_umask(
    roots: tuple[list[Source], Path, Path], umask: int
) -> None:
    sources, archive_path, restore_to = roots
    prior_umask = os.umask(umask)
    try:
        assert drill(sources, archive_path, restore_to) == []
    finally:
        os.umask(prior_umask)

    assert stat.S_IMODE(archive_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(restore_to.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_cli_refuses_existing_empty_scratch_with_group_access(
    roots: tuple[list[Source], Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources, archive_path, restore_to = roots
    restore_to.mkdir()
    restore_to.chmod(0o750)

    with pytest.raises(SystemExit) as exit_info:
        main(backup_args(sources, archive_path, restore_to))
    assert exit_info.value.code == 2
    assert "owner-only" in capsys.readouterr().err
    assert stat.S_IMODE(restore_to.stat().st_mode) == 0o750
    assert list(restore_to.iterdir()) == []
    assert not archive_path.exists()


def test_the_cli_refuses_a_nonempty_scratch_before_archiving(
    roots: tuple[list[Source], Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources, archive_path, restore_to = roots
    restore_to.mkdir()
    existing = restore_to / "notes.txt"
    existing.write_bytes(b"keep this")
    with pytest.raises(SystemExit) as exit_info:
        main(backup_args(sources, archive_path, restore_to))
    assert exit_info.value.code == 2
    assert "empty" in capsys.readouterr().err
    assert list(restore_to.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep this"
    assert not archive_path.exists()


def test_the_cli_preserves_an_existing_archive(
    roots: tuple[list[Source], Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources, archive_path, restore_to = roots
    archive(sources, archive_path)
    original = archive_path.read_bytes()
    with pytest.raises(SystemExit) as exit_info:
        main(backup_args(sources, archive_path, restore_to))
    assert exit_info.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert archive_path.read_bytes() == original
    assert not restore_to.exists()


@pytest.mark.parametrize("archive_parent", ["source", "restore"])
def test_the_cli_rejects_archive_paths_inside_drill_trees(
    roots: tuple[list[Source], Path, Path],
    archive_parent: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sources, _archive_path, restore_to = roots
    parent = sources[0].path if archive_parent == "source" else restore_to

    def unexpected_archive(*_args):
        pytest.fail("the CLI reached the archive writer with overlapping paths")

    monkeypatch.setattr("tools.backup_drill.archive", unexpected_archive)
    with pytest.raises(SystemExit) as exit_info:
        main(backup_args(sources, parent / "new.tar.gz", restore_to))
    assert exit_info.value.code == 2
    assert "refusing to archive" in capsys.readouterr().err
    assert not restore_to.exists()


def test_archive_does_not_leave_an_incomplete_output(
    roots: tuple[list[Source], Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    sources, archive_path, _restore_to = roots

    def missing_input(*_args, **_kwargs):
        raise OSError("input disappeared during archival")

    monkeypatch.setattr("tarfile.TarFile.add", missing_input)
    with pytest.raises(OSError, match="input disappeared"):
        archive(sources, archive_path)
    assert not archive_path.exists()


@pytest.mark.parametrize("remove_trailer_only", [False, True])
def test_the_cli_reports_an_incomplete_archive(
    roots: tuple[list[Source], Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    remove_trailer_only: bool,
) -> None:
    sources, archive_path, restore_to = roots

    def truncate_archive(original_sources: Iterable[Source], destination: Path) -> Path:
        archive(original_sources, destination)
        content = destination.read_bytes()
        end = -8 if remove_trailer_only else len(content) // 2
        destination.write_bytes(content[:end])
        return destination

    monkeypatch.setattr("tools.backup_drill.archive", truncate_archive)
    assert main(backup_args(sources, archive_path, restore_to)) == 1
    assert "BACKUP DRILL FAILED" in capsys.readouterr().err


def test_the_cli_exit_code_follows_the_comparison(
    roots: tuple[list[Source], Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sources, archive_path, restore_to = roots
    restore_to.mkdir(mode=0o700)  # Existing private scratch is allowed.
    assert main(backup_args(sources, archive_path, restore_to)) == 0
    assert "backup drill passed" in capsys.readouterr().out

    def damaged_restore(source_archive: Path, target: Path) -> Path:
        restore(source_archive, target)
        (target / "state-dir/risk.json").write_bytes(b'{"equity": "9000000"}')
        (target / "recorder-root/manifest.json").unlink()
        (target / "state-dir/extra.json").write_bytes(b"{}")
        (target / "extra.txt").write_bytes(b"extra")
        return target

    monkeypatch.setattr("tools.backup_drill.restore", damaged_restore)
    second_archive = archive_path.with_name("second.tar.gz")
    second_restore = restore_to.with_name("second-restore")
    assert main(backup_args(sources, second_archive, second_restore)) == 1
    captured = capsys.readouterr().err
    assert "BACKUP DRILL FAILED" in captured
    assert "risk.json restored with a different digest" in captured
    assert "manifest.json is missing from the restore" in captured
    assert "extra.json is in the restore" in captured
    assert "extra.txt is in the restore outside the archived source roots" in captured
    assert "Do not rely on it" in captured
