"""§37.1's governance classes, as names a program can check.

Section 37.1 of the master roadmap fixes the vocabulary the whole programme
reasons in: what a piece of evidence IS, and therefore what it may be reused
for. The table is prose there, which means nothing stops a document from citing
an engineering soak log as prospective evidence, or an adaptive re-read of a
burned block as a result. R1-o turns the load-bearing half of that table into
identifiers and three refusals.

THE KEY `evidence_class` ALREADY MEANS THREE DIFFERENT THINGS in this
repository, and that is the first thing to understand before changing anything:

* ``tools/freeze_evidence.py`` writes ``primary`` / ``derived``. That is a
  FREEZING distinction -- is this file covered by an immutable manifest, or is
  it pinned by regenerating it? It says nothing about scientific standing;
* ``chimera/recorder/health.py`` writes ``prospective`` / ``engineering``. That
  is a question about the FEED -- what would a minute recorded right now be?
* 91 of the 112 committed artifact JSONs carry the key with their own wording,
  from ``primary`` to whole sentences like "one native-timeframe specialist,
  fitted once; P6 primary evidence". 21 carry nothing.

So this module does not redefine the key. It defines the §37.1 VALUES, and
:func:`normalise` answers one question about a value found in the wild: is this
a governance class, and which? Everything else -- including both legacy
spellings above -- reads as *undeclared*, which is the safe answer, because
every refusal below only needs to know that something is NOT a deciding class.

WHY NOTHING IS RETRO-CLASSIFIED. The roadmap asks that every artifact directory
carry the field. 112 committed artifact files predate it, and R1's own PR rules
forbid a PR here from touching a scientific artifact. Guessing their classes in
code would be worse than leaving them undeclared: choosing between BURNED,
ADAPTIVE and EXPLORATORY for a committed run is a scientific judgement about
what that evidence may be reused for, and R1 creates no scientific evidence and
alters no scientific interpretation. They are therefore UNDECLARED, the checks
treat undeclared as "not a deciding class", and that is strictly stronger than a
guess: an undeclared artifact can never be cited as prospective or confirmatory
evidence, which is precisely what §37.1 asks the checks to prevent.

A DECIDING CLASS MUST BE SPELLED CANONICALLY. ``PROSPECTIVE`` and
``CONFIRMATORY`` are the two classes a promotion decision may rest on, so they
are recognised only in their exact uppercase form. The lowercase spellings the
recorder already uses are accepted for the rest, where the stakes are a label on
a soak log rather than eligibility for real money.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote, urlsplit

# --------------------------------------------------------------------------- #
# 37.1: the governance classes
# --------------------------------------------------------------------------- #

#: tests, invariants, soak logs, replay parity, coverage.
ENGINEERING = "ENGINEERING"
#: descriptive statistics on engineering-root or pre-activation data.
DIAGNOSTIC = "DIAGNOSTIC"
#: any model/feature/rule evaluation on pre-boundary or engineering-root data.
EXPLORATORY = "EXPLORATORY"
#: a hashed design committed and pushed before the data it governs is read.
PREREGISTERED = "PREREGISTERED"
#: evidence accrued at or after an activated ``prospective_from``.
PROSPECTIVE = "PROSPECTIVE"
#: a second, independent prospective period under the same frozen candidate.
CONFIRMATORY = "CONFIRMATORY"
#: any evaluation whose design was chosen after seeing outcomes from the data.
ADAPTIVE = "ADAPTIVE"
#: the four outer historical blocks; P4-HOLD; anything read twice to decide.
BURNED = "BURNED"
#: a hashed artifact that may not be read before a named event.
SEALED_DIAGNOSTIC = "SEALED-DIAGNOSTIC"

#: Every class §37.1 defines, in the table's order.
GOVERNANCE_CLASSES: tuple[str, ...] = (
    ENGINEERING,
    DIAGNOSTIC,
    EXPLORATORY,
    PREREGISTERED,
    PROSPECTIVE,
    CONFIRMATORY,
    ADAPTIVE,
    BURNED,
    SEALED_DIAGNOSTIC,
)

#: The two a promotion decision may rest on. Written out rather than derived,
#: because "which classes can decide" is the question the whole table exists to
#: answer and it should be one line to read, not a filter to evaluate.
DECIDING_CLASSES: tuple[str, ...] = (PROSPECTIVE, CONFIRMATORY)

# --------------------------------------------------------------------------- #
# 37.1: block and campaign status labels (R10/R11)
# --------------------------------------------------------------------------- #

#: A scored block is one or the other, decided mechanically and blind to
#: outcomes. An INVALID block stays in chronology and reporting for ever and is
#: never a negative result.
VALID = "VALID"
INVALID = "INVALID"
BLOCK_STATUSES: tuple[str, ...] = (VALID, INVALID)

PASS = "PASS"
NEGATIVE = "NEGATIVE"
NOT_EVALUABLE = "NOT_EVALUABLE"
ABORTED = "ABORTED"
DECLINED = "DECLINED"

#: How a campaign ends. ``NOT_EVALUABLE`` is reserved for exhausting the
#: extension before N valid blocks; ``ABORTED`` is an owner stop or a change to
#: a contract-hashed module during accrual. Neither is a negative result, and
#: §37.1 is explicit that they must not be recorded as one another.
CAMPAIGN_OUTCOMES: tuple[str, ...] = (PASS, NEGATIVE, NOT_EVALUABLE, ABORTED, DECLINED)

# --------------------------------------------------------------------------- #
# the spellings already in the tree
# --------------------------------------------------------------------------- #

#: ``tools/freeze_evidence.py``'s values. Not governance classes at all -- they
#: answer "immutable manifest or regenerated?" -- and listed here so that
#: :func:`normalise` refuses them deliberately rather than by falling through.
FREEZE_CLASSES: tuple[str, ...] = ("primary", "derived")

#: ``chimera/recorder/health.py``'s values, and what they mean in §37.1 terms.
#: ``prospective`` is deliberately absent: a deciding class is recognised only
#: in its canonical uppercase form, so a lowercase spelling cannot promote a
#: soak log into evidence a real-money decision may rest on.
RECORDER_CLASS_EQUIVALENTS: dict[str, str] = {"engineering": ENGINEERING}

#: The field, under the name §37.1 gives it.
EVIDENCE_CLASS_KEY = "evidence_class"
MANIFEST_NAME = "manifest.json"


def normalise(raw: object) -> str | None:
    """The §37.1 class a declared value names, or ``None``.

    ``None`` means *undeclared as a governance class* and covers four different
    situations on purpose, because every check here needs the same answer from
    all of them: nothing was declared; a freezing value (``primary``) was;
    free-form prose was; or a deciding class was spelled in a form that does not
    count. Undeclared is never a deciding class, which is the only property the
    refusals rest on.
    """
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if value in GOVERNANCE_CLASSES:
        return value
    return RECORDER_CLASS_EQUIVALENTS.get(value.lower())


def is_deciding(label: str | None) -> bool:
    """Whether evidence of this class may back a promotion decision."""
    return label in DECIDING_CLASSES


def _read_manifest(directory: Path) -> dict[str, object]:
    """Read governance metadata without opening the artifact's outputs."""
    try:
        payload = json.loads((Path(directory) / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def declared_class(directory: Path) -> str | None:
    """The §37.1 class declared by this artifact's manifest."""
    return normalise(_read_manifest(directory).get(EVIDENCE_CLASS_KEY))


def deciding_artifacts(root: Path) -> dict[str, str]:
    """Every artifact directory under ``root`` that declares a deciding class.

    Returns repo-relative directory path -> class. Today this is empty, and it
    is empty for a reason that can be stated rather than hoped: the only
    recorder contract that could carry a boundary has ``prospective_from: null``,
    so no minute in this repository was recorded at or after an activated
    boundary, so nothing can honestly be PROSPECTIVE. The function is not
    hard-coded to agree with that -- it reads the tree -- which is what makes it
    still correct on the day the first one appears.
    """
    root = Path(root)
    artifacts = root / "artifacts"
    found: dict[str, str] = {}
    if not artifacts.is_dir():
        return found
    for directory in sorted(p for p in artifacts.rglob("*") if p.is_dir()):
        label = declared_class(directory)
        if is_deciding(label):
            assert label is not None  # narrowed by is_deciding
            found[directory.relative_to(root).as_posix()] = label
    return found


# --------------------------------------------------------------------------- #
# the three refusals §37.1 asks for
# --------------------------------------------------------------------------- #

#: The key a block's committed validity verdict is written under. §37.1 puts
#: that verdict in the block's own evidence directory, computed by the verifier
#: job and never by hand. No block exists yet, so nothing in the tree carries
#: this today and the check below is inert until R10 -- defined now, with
#: synthetic fixtures standing in for a campaign, because the alternative is
#: writing it during the first campaign it would govern.
BLOCK_STATUS_KEY = "block_status"

#: Front-door documents use both Markdown links and bare repository paths.
ARTIFACT_PATH = r"(?<![\w/])artifacts/[A-Za-z0-9_./-]+"
MARKDOWN_DESTINATION = r"<[^>\n]+>|[^\s)]+"
REFERENCE_DEFINITION = re.compile(
    rf"^ {{0,3}}\[([^\]]+)\]:\s*({MARKDOWN_DESTINATION})(?:\s+.*)?$"
)
CITATION_TOKEN = re.compile(
    rf"\[(?P<label>[^\[\]\n]+)\]"
    rf"(?:\(\s*(?P<destination>{MARKDOWN_DESTINATION})(?:\s+[^)]+)?\s*\)"
    rf"|\[(?P<reference>[^\]\n]*)\])?"
    rf"|(?P<bare>{ARTIFACT_PATH})"
)
CITATION_MARKER = re.compile(r"\x00(\d+)\x00")
MARKDOWN_ROW = re.compile(r"^\s*(?:\||#{1,6}\s)")
MARKDOWN_ITEM = re.compile(r"^\s*(?:[-+*]\s|\d+[.)]\s|>\s)")
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
EMPHASIS = re.compile(r"(?<!\w)[*_]{1,3}(?=\S)|(?<=\S)[*_]{1,3}(?!\w)")

#: How a document may *not* describe an artifact that is not PROSPECTIVE. Each
#: entry is an affirmative claim that the cited artifact IS prospective
#: evidence, which is the one thing a non-deciding class makes false.
#:
#: Kept short, literal and affirmative for the reason the lists in
#: ``nn.research_state`` are: these documents discuss the word constantly and
#: mostly to DENY it. ``README.md`` says "no prospective evidence exists",
#: ``current_development_plan.md`` says "never as pristine prospective
#: evidence", ``p4_preregistration.md`` says "cannot produce confirmatory
#: evidence" -- every one of them true, and a pattern that fired on the phrase
#: alone would forbid the truth along with the error. Hence :data:`NEGATORS`.
PROSPECTIVE_CITATION_PATTERNS: tuple[str, ...] = (
    r"is prospective evidence",
    r"are prospective evidence",
    r"as prospective evidence",
    r"counts as prospective",
    r"provides prospective evidence",
)

#: The mirror list for CONFIRMATORY.
CONFIRMATORY_CITATION_PATTERNS: tuple[str, ...] = (
    r"is confirmatory evidence",
    r"are confirmatory evidence",
    r"as confirmatory evidence",
    r"counts as confirmatory",
    r"provides confirmatory evidence",
)

#: How a document may *not* describe a block the verifier marked INVALID. An
#: INVALID block stays in chronology for ever and is never a result -- not a
#: negative one, not a positive one.
RESULT_CITATION_PATTERNS: tuple[str, ...] = (
    r"is the result",
    r"is a result",
    r"the result is",
    r"shows that",
    r"demonstrates",
    r"its result",
)

#: Words introducing a denial before the claim in the same clause.
NEGATORS: tuple[str, ...] = (
    r"\bno\b",
    r"\bnot\b",
    r"\bnever\b",
    r"\bcannot\b",
    r"\bnone\b",
    r"\bneither\b",
    r"\bwithout\b",
    r"\bnon-",
    r"\bmay not\b",
    r"\bforbid",
    r"\brefuses?\b",
)


def _negated(line: str) -> bool:
    """Whether the line denies rather than asserts."""
    return any(re.search(pattern, line, re.IGNORECASE) for pattern in NEGATORS)


def _reference_key(label: str) -> str:
    return " ".join(label.split()).casefold()


def _markdown_blocks(text: str) -> tuple[list[str], dict[str, str]]:
    """Keep wrapped prose together and table rows and list items separate."""
    blocks: list[str] = []
    paragraph: list[str] = []
    references: dict[str, str] = {}
    fence = ""
    for line in (*text.splitlines(), ""):
        fence_match = MARKDOWN_FENCE.match(line)
        if fence:
            if (
                fence_match
                and line.strip() == fence_match[1]
                and line.strip().startswith(fence)
            ):
                fence = ""
            continue
        definition = REFERENCE_DEFINITION.fullmatch(line)
        row = MARKDOWN_ROW.match(line)
        if not line.strip() or fence_match or definition or row or MARKDOWN_ITEM.match(line):
            if paragraph:
                blocks.append(" ".join(paragraph))
                paragraph.clear()
        if fence_match:
            fence = fence_match[1]
        elif definition:
            references.setdefault(_reference_key(definition[1]), definition[2])
        elif row:
            blocks.append(line)
        elif line.strip():
            paragraph.append(line.strip())
    return blocks, references


def _artifact_link(document: str, destination: str) -> str | None:
    """Resolve a local Markdown link relative to the document that uses it."""
    try:
        link = urlsplit(destination.strip("<>"))
    except ValueError:
        return None
    if link.scheme or link.netloc or not link.path:
        return None
    path = unquote(link.path)
    if "\\" in path or "\x00" in path:
        return None
    if path.startswith("/"):
        path = path.lstrip("/")
    else:
        path = posixpath.join(posixpath.dirname(document), path)
    path = posixpath.normpath(path)
    return path if path.startswith("artifacts/") else None


def _mark_citations(
    block: str, document: str, references: dict[str, str]
) -> tuple[str, list[str]]:
    """Mask paths before matching prose, so a URL cannot contain a negator."""
    paths: list[str] = []

    def replace(token: re.Match[str]) -> str:
        path = token["bare"]
        punctuation = ""
        if path is not None:
            bare_path = path.rstrip(".")
            punctuation = path[len(bare_path) :]
            path = posixpath.normpath(bare_path)
            if not path.startswith("artifacts/"):
                return token[0]
        else:
            label = token["label"]
            destination = token["destination"] or references.get(
                _reference_key(token["reference"] or label)
            )
            path = _artifact_link(document, destination) if destination else None
            if path is None:
                return label
        marker = f"\x00{len(paths)}\x00"
        paths.append(path)
        return marker + punctuation

    return EMPHASIS.sub("", CITATION_TOKEN.sub(replace, block)), paths


def _claim_markers(clause: str, claim: re.Match[str]) -> list[re.Match[str]]:
    """Find the nearest subject, including directly coordinated citations."""
    before = list(CITATION_MARKER.finditer(clause, 0, claim.start()))
    after = list(CITATION_MARKER.finditer(clause, claim.end()))
    if before and (not after or claim[0].lower() != "the result is"):
        adjacent = before[::-1]
    else:
        adjacent = after
    if not adjacent:
        return []
    selected = [adjacent[0]]
    for marker in adjacent[1:]:
        left, right = sorted((selected[-1], marker), key=lambda item: item.start())
        if not re.fullmatch(
            r"\s*(?:,\s*(?:and|or)?|and|or)\s*", clause[left.end() : right.start()]
        ):
            break
        selected.append(marker)
    return selected


def _citations(
    blocks: list[str], document: str, references: dict[str, str], patterns: tuple[str, ...]
) -> Iterator[tuple[str, str]]:
    """Find explicit claims using the front-door documents' ordinary Markdown."""
    claim_pattern = re.compile("|".join(patterns), re.IGNORECASE)
    for block in blocks:
        prose, paths = _mark_citations(block, document, references)
        if not paths:
            continue
        for clause in re.split(r"(?<=[.!?;])\s+", prose):
            for claim in claim_pattern.finditer(clause):
                if _negated(clause[: claim.start()]) or re.match(
                    r"\s*[:=]\s*(?:no|none)\b", clause[claim.end() :], re.IGNORECASE
                ):
                    continue
                for marker in _claim_markers(clause, claim):
                    yield paths[int(marker[1])], block


def declared_block_status(directory: Path) -> str | None:
    """The validity verdict declared by the block's manifest."""
    value = _read_manifest(directory).get(BLOCK_STATUS_KEY)
    if isinstance(value, str) and value.strip() in BLOCK_STATUSES:
        return value.strip()
    return None


def citation_problems(root: Path, documents: tuple[str, ...]) -> list[str]:
    """§37.1's three refusals, over the front-door documents.

    A document may not cite an artifact that is not PROSPECTIVE as prospective
    evidence, nor one that is not CONFIRMATORY as confirmatory evidence, nor a
    block the verifier marked INVALID as a result.

    The class comes from the nearest manifest governing the cited path.
    A block verdict also governs files below the block's directory.
    Explicit claims use the phrase lists above, with links resolved against
    the document and wrapped prose checked within its Markdown block.
    """
    root = Path(root)
    problems: list[str] = []
    for name in documents:
        path = root / name
        if not path.is_file():
            continue
        blocks, references = _markdown_blocks(path.read_text(encoding="utf-8"))

        for wanted, patterns in (
            (PROSPECTIVE, PROSPECTIVE_CITATION_PATTERNS),
            (CONFIRMATORY, CONFIRMATORY_CITATION_PATTERNS),
        ):
            for cited, line in _citations(blocks, name, references, patterns):
                directory = next(_manifest_directories(root, cited), None)
                actual = declared_class(directory) if directory is not None else None
                if actual == wanted:
                    continue
                problems.append(
                    f"{name}: cites {cited} as {wanted.lower()} evidence, but that "
                    f"artifact declares {actual or 'no governance class'}. "
                    f"Only a directory declaring {wanted} may be cited that way "
                    f"({EVIDENCE_CLASS_KEY} in its manifest). The line reads: {line!r}"
                )

        for cited, line in _citations(blocks, name, references, RESULT_CITATION_PATTERNS):
            statuses = (declared_block_status(d) for d in _manifest_directories(root, cited))
            if next((status for status in statuses if status is not None), None) != INVALID:
                continue
            problems.append(
                f"{name}: cites {cited} as a result, but the verifier marked that "
                "block INVALID. An INVALID block stays in chronology and reporting "
                "for ever and is never a result -- not negative, not positive. "
                f"The line reads: {line!r}"
            )
    return problems


def _manifest_directories(root: Path, cited: str) -> Iterator[Path]:
    """Manifest owners from the citation up to the artifacts directory."""
    artifacts = (root / "artifacts").resolve()
    target = (root / cited).resolve()
    if target == artifacts or not target.is_relative_to(artifacts):
        return
    directory = target if target.is_dir() else target.parent
    while directory != artifacts:
        if (directory / MANIFEST_NAME).is_file():
            yield directory
        directory = directory.parent


def undeclared_artifacts(root: Path, grandfathered: frozenset[str]) -> list[str]:
    """Artifact directories that declare no §37.1 class and are not excused.

    §37.1 asks that every artifact directory carry the field. 112 committed
    artifact files predate the requirement and R1 may not touch a scientific
    artifact, so the enforceable half is this: a directory may be undeclared
    only if it was already undeclared when the rule arrived. Anything created
    afterwards cannot be on a list written before it existed.

    Lives here rather than in the test that uses it for a reason a mutation
    campaign demonstrated: a guard whose predicate is inline in its own test
    cannot catch that predicate being made vacuous. As a function it can be
    handed a synthetic tree and an empty excuse list, which is what the positive
    control does.
    """
    root = Path(root)
    artifacts = root / "artifacts"
    if not artifacts.is_dir():
        return []
    return [
        relative
        for relative in sorted(
            p.relative_to(root).as_posix() for p in artifacts.rglob("*") if p.is_dir()
        )
        if declared_class(root / relative) is None and relative not in grandfathered
    ]
