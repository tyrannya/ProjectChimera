"""R1-n's backup/restore drill: prove the backup restores, not that it exists.

    python -m tools.backup_drill \
        --recorder-root /var/lib/chimera/data/prospective/gen3 \
        --state-dir     /var/lib/chimera-demo \
        --archive       /backup/chimera-$(date -u +%Y%m%dT%H%M%SZ).tar.gz \
        --restore-to    /var/tmp/chimera-restore-drill

The tool archives the supplied roots, extracts them to a scratch directory and
compares the restored file bytes with the archive by SHA-256. For quiescent
roots or a consistent snapshot supplied by the operator, add --verify-source
to compare the archive with a pre-capture source inventory and check the
inventory again after archiving. This verifies copy and extraction integrity.

WHAT IT BACKS UP. Two roots, which after R1-n belong to two different Unix
accounts and are the only durable state the demo has:

* the recorder's storage root -- raw NDJSON.gz, normalized parquet, the day
  manifests and everything under ``health/``;
* the runner's state directory -- the carry ledger, the risk snapshot, the
  decision log, the runner state.

The recorder's own files are named here by directory rather than one by one, and
that is deliberate rather than vague. R1-h asserts that nothing outside
``chimera/recorder/`` so much as NAMES the recorder's lifecycle log -- the check
is a text search over ``chimera``, ``nn`` and ``tools`` against an exact
allow-list of two modules, and it does not care that the mention is in a
docstring. This tool archives whole directories and never opens that file by
name, so it has no need to say it, and earning a place on another item's
allow-list for the sake of a doc phrase is how such a list stops meaning
anything. CI caught this; the first draft of this docstring named the file.

WHAT IT DOES NOT DO, stated here rather than discovered during an incident:

* the default live-tree copy can contain complete files from different instants
  and an append-only log can end at a partial last line. Source verification
  relies on the operator to provide quiescent roots or a consistent snapshot;
* it does not stop, pause or signal either service, and it must not: a backup
  that halts a campaign is a backup nobody will run;
* it does not rotate, encrypt, or copy anything off the host. Where the archive
  goes afterwards is the operator's decision and belongs in the runbook, not
  in a tool that would then need a credential;
* it does not restore into production. A restore target that is, contains, or
  sits inside either source root is REFUSED -- the one mistake in this
  procedure that destroys the thing it was meant to protect.

EXIT CODES: ``0`` archived, restored and verified identical; ``1`` the restore
did not match, or the drill could not run; ``2`` usage error, including an unsafe
restore target or archive destination.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import sys
import tarfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable, Sequence

#: Read size for digesting. Large enough that a multi-GB recorder root does not
#: turn into a syscall benchmark, small enough to stay off the heap.
CHUNK = 1024 * 1024
SCRATCH_CLAIM = ".backup-drill"


class UnsafeDestinationError(ValueError):
    """An archive or restore destination the drill cannot safely use."""


@dataclass(frozen=True)
class Source:
    """One root to archive, under the name it takes inside the archive."""

    label: str
    path: Path

    @property
    def arcname(self) -> str:
        return self.label


def _digest_stream(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := handle.read(CHUNK):
        digest.update(chunk)
    return digest.hexdigest()


def digest_file(path: Path) -> str:
    """SHA-256 of one file's bytes."""
    with path.open("rb") as handle:
        return _digest_stream(handle)


def _raise_walk_error(error: OSError) -> None:
    raise error


def digest_tree(root: Path) -> dict[str, str]:
    """Every regular file under ``root``, as relative path -> SHA-256.

    Symlinks are recorded by their target text rather than followed: a tree that
    restored a link as a copy of its target would compare equal here while being
    a different tree, and the recorder's roots are not expected to contain links
    at all -- so the honest thing is to notice them.
    """
    digests: dict[str, str] = {}
    for current, dirs, files in os.walk(root, onerror=_raise_walk_error):
        directory_links = [name for name in dirs if (Path(current) / name).is_symlink()]
        for name in files + directory_links:
            path = Path(current) / name
            relative = str(path.relative_to(root)).replace(os.sep, "/")
            if path.is_symlink():
                digests[relative] = "symlink:" + os.readlink(path)
            else:
                digests[relative] = digest_file(path)
    return digests


def archive(sources: Iterable[Source], destination: Path) -> Path:
    """Write a new gzipped tar of every source root."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = open(
            destination, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)
        )
    except FileExistsError as exc:
        raise UnsafeDestinationError(
            f"refusing to archive: the destination already exists ({destination})"
        ) from exc
    try:
        with output, tarfile.open(fileobj=output, mode="w:gz") as tar:
            for source in sources:
                tar.add(source.path, arcname=source.arcname)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return destination


def restore(source_archive: Path, target: Path) -> Path:
    """Extract the archive under ``target``.

    ``filter="data"`` is not decoration: without it, tar extraction follows
    absolute paths and ``..`` components out of the target directory, and an
    archive is exactly the sort of file an operator copies back from somewhere
    else before trusting it.
    """
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(source_archive, "r:gz") as tar:
        tar.extractall(target, filter="data")
    return target


def _archive_digests(source_archive: Path) -> dict[str, dict[str, str]]:
    """Hash the archive's file bytes in chunks, indexed by root and relative path."""
    roots: dict[str, dict[str, str]] = {}
    with (
        gzip.open(source_archive, "rb") as contents,
        tarfile.open(fileobj=contents, mode="r:") as tar,
    ):
        for member in tar:
            label, _, relative = member.name.partition("/")
            files = roots.setdefault(label, {})
            if member.isdir():
                continue
            if member.issym():
                files[relative] = "symlink:" + member.linkname
                continue
            handle = tar.extractfile(member)
            if handle is None:
                raise tarfile.ReadError(f"cannot verify archive member {member.name}")
            with handle:
                files[relative] = _digest_stream(handle)
        # Tar iteration ends at the tar end marker. Read through the gzip
        # trailer as well so a missing trailer or checksum error fails the drill.
        while contents.read(CHUNK):
            pass
    return roots


def _compare_restored(
    label: str, expected: dict[str, str], target: Path, *, origin: str
) -> list[str]:
    restored_root = target / label
    if not restored_root.is_dir() or restored_root.is_symlink():
        return [f"{label}: the restore produced no {restored_root}"]
    restored = digest_tree(restored_root)
    problems = [
        f"{label}: {missing} is missing from the restore"
        for missing in sorted(expected.keys() - restored.keys())
    ]
    problems.extend(
        f"{label}: {extra} is in the restore but not {origin}"
        for extra in sorted(restored.keys() - expected.keys())
    )
    for shared in sorted(expected.keys() & restored.keys()):
        if expected[shared] != restored[shared]:
            problems.append(
                f"{label}: {shared} restored with a different digest "
                f"({expected[shared][:12]} {origin}, {restored[shared][:12]} restored)"
            )
    return problems


def compare(sources: Iterable[Source], target: Path) -> list[str]:
    """Every way the restored tree differs from the live one.

    Use this comparison for a stable source tree.
    """
    problems: list[str] = []
    for source in sources:
        problems.extend(
            _compare_restored(source.arcname, digest_tree(source.path), target, origin="live")
        )
    return problems


def unsafe_target(sources: Iterable[Source], target: Path) -> str | None:
    """Why this restore target must be refused, or ``None`` if it is fine.

    The check is in both directions. A target inside a source root would have
    the drill restore a copy of the data into the data, which at best doubles
    the disk use mid-campaign. A target that CONTAINS a source root is the
    serious one: the extraction would write straight over the live tree, and a
    drill that can destroy production is not a drill.
    """
    if target.is_symlink():
        return f"the restore target is a symlink ({target})"
    target = target.resolve()
    for source in sources:
        root = source.path.resolve()
        if target == root:
            return f"the restore target is {source.label} itself ({root})"
        if target.is_relative_to(root):
            return f"the restore target is inside {source.label} ({root})"
        if root.is_relative_to(target):
            return (
                f"the restore target contains {source.label} ({root}); extracting "
                "there would write over the live tree"
            )
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        return f"the restore target must be an empty scratch directory ({target})"
    return None


def unsafe_archive(sources: Iterable[Source], destination: Path, target: Path) -> str | None:
    """Why the drill cannot create an archive at this destination."""
    if destination.exists() or destination.is_symlink():
        return f"the destination already exists ({destination})"
    destination = destination.resolve()
    for source in sources:
        if destination.is_relative_to(source.path.resolve()):
            return f"the destination is inside {source.label} ({source.path})"
    target = target.resolve()
    if destination.is_relative_to(target) or target.is_relative_to(destination):
        return f"the destination overlaps the restore target ({target})"
    return None


def drill(
    sources: Sequence[Source],
    archive_path: Path,
    restore_to: Path,
    *,
    verify_source: bool = False,
) -> list[str]:
    """Archive, restore, compare. Returns the problems found, empty if clean."""
    if reason := unsafe_target(sources, restore_to):
        raise UnsafeDestinationError(f"refusing to restore: {reason}")
    if reason := unsafe_archive(sources, archive_path, restore_to):
        raise UnsafeDestinationError(f"refusing to archive: {reason}")

    missing = [s.label for s in sources if not s.path.is_dir()]
    if missing:
        return [f"{label}: source root does not exist" for label in missing]

    restore_to.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        scratch = restore_to.lstat()
        if scratch.st_uid != os.geteuid() or scratch.st_mode & 0o077:
            raise UnsafeDestinationError(
                f"refusing to restore: scratch must be owned by this user and have "
                f"owner-only permissions ({restore_to})"
            )
    # Reserve the scratch directory before archiving so a parallel drill cannot
    # pass the same emptiness check and extract into it at the same time.
    claim = restore_to / SCRATCH_CLAIM
    try:
        claim.mkdir()
    except FileExistsError as exc:
        raise UnsafeDestinationError(
            f"refusing to restore: scratch directory is already in use ({restore_to})"
        ) from exc
    try:
        if any(entry != claim for entry in restore_to.iterdir()):
            raise UnsafeDestinationError(
                f"refusing to restore: the restore target must be an empty scratch "
                f"directory ({restore_to})"
            )
        before = (
            {source.arcname: digest_tree(source.path) for source in sources}
            if verify_source
            else {}
        )
        archive(sources, archive_path)
        problems = []
        for source in sources:
            if verify_source and digest_tree(source.path) != before[source.arcname]:
                problems.append(f"{source.arcname}: source files changed during capture")
        captured = _archive_digests(archive_path)
        restore(archive_path, restore_to)
        for source in sources:
            label = source.arcname
            if label not in captured:
                problems.append(f"{label}: the archive is missing this source root")
                continue
            if verify_source and captured[label] != before[label]:
                problems.append(
                    f"{label}: archive differs from the pre-capture source inventory"
                )
            problems.extend(
                _compare_restored(label, captured[label], restore_to, origin="in the archive")
            )
        expected_roots = {source.arcname for source in sources}
        unexpected = (
            {entry.name for entry in restore_to.iterdir()} - expected_roots - {SCRATCH_CLAIM}
        )
        problems.extend(
            f"{name} is in the restore outside the archived source roots"
            for name in sorted(unexpected)
        )
        return problems
    finally:
        claim.rmdir()


def build_parser() -> argparse.ArgumentParser:
    """The CLI, as a factory, for the same reason as in `tools.deadman_check`:
    the runbook test checks every documented command against the real parser."""
    parser = argparse.ArgumentParser(
        description="Archive the recorder root and the runner state, restore them "
        "elsewhere, and verify the restore byte for byte.",
    )
    parser.add_argument(
        "--recorder-root",
        type=Path,
        help="the contract-resolved recorder storage directory (e.g. BASE/prospective/gen3)",
    )
    parser.add_argument("--state-dir", type=Path, help="the runner's state directory")
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="a new archive outside the source and restore trees",
    )
    parser.add_argument(
        "--restore-to",
        type=Path,
        required=True,
        help="an empty, private scratch directory separate from the source roots",
    )
    parser.add_argument(
        "--verify-source",
        action="store_true",
        help="verify source inventories before and after capture; use quiescent roots "
        "or a consistent snapshot",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    sources: list[Source] = []
    if args.recorder_root:
        sources.append(Source("recorder-root", args.recorder_root))
    if args.state_dir:
        sources.append(Source("state-dir", args.state_dir))
    if not sources:
        parser.error("give at least one of --recorder-root or --state-dir")

    try:
        problems = drill(
            sources, args.archive, args.restore_to, verify_source=args.verify_source
        )
    except UnsafeDestinationError as exc:
        parser.error(str(exc))
    except (OSError, EOFError, tarfile.TarError, zlib.error) as exc:
        print(f"BACKUP DRILL FAILED: {exc}", file=sys.stderr)
        return 1
    if problems:
        print("BACKUP DRILL FAILED", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            "The archive did not pass restore verification. Do not rely on it.",
            file=sys.stderr,
        )
        return 1

    total = sum(len(files) for _, _, files in os.walk(args.restore_to))
    source_check = " (source inventories verified)" if args.verify_source else ""
    print(
        f"backup drill passed: {len(sources)} root(s), {total} file(s) archived to "
        f"{args.archive} and restored identical under {args.restore_to}{source_check}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
