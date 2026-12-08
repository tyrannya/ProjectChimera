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
from dataclasses import dataclass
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
# Bare destinations may contain balanced, unnested parentheses.
MARKDOWN_DESTINATION = r"<[^>\n]+>|(?:[^\s()]|\([^\s()]*\))+"
REFERENCE_START = re.compile(r" {0,3}\[([^\]]+)\]:\s*")
OPTIONAL_TITLE = r"""(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*"""
REFERENCE_DEFINITION = re.compile(
    rf"{REFERENCE_START.pattern}({MARKDOWN_DESTINATION}){OPTIONAL_TITLE}"
)
CITATION_TOKEN = re.compile(
    rf"\[(?P<label>[^\[\]\n]+)\]"
    rf"(?:\(\s*(?P<destination>{MARKDOWN_DESTINATION}){OPTIONAL_TITLE}\)"
    rf"|\[(?P<reference>[^\]\n]*)\])?"
    rf"|(?P<bare>{ARTIFACT_PATH})"
)
MARKDOWN_ROW = re.compile(r"^\s*(?:\||#{1,6}\s)")
MARKDOWN_ITEM = re.compile(r"^\s*(?:[-+*]\s|\d+[.)]\s)")
MARKDOWN_QUOTE = re.compile(r"(?: {0,3}>[ \t]?)+")
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
EMPHASIS = re.compile(r"(?<!\w)[*_]{1,3}(?=\S)|(?<=\S)[*_]{1,3}(?!\w)")
SENTENCE = re.compile(r".+?(?:(?<=[.!?;])(?=\s)|$)")
COMMA_ASIDE = re.compile(r",\s*(?P<aside>[^,\s][^,]*),\s*$")
COORDINATOR = re.compile(r"\b(?:and|or|but|yet|so)\b", re.IGNORECASE)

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
#: alone would forbid the truth along with the error.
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

NEGATIVE_SUBJECT = re.compile(r"\s*(?:(?:and|but|or|so|yet)\s+)?(?:no|none|neither)\b", re.I)
NEGATIVE_VERB = re.compile(
    r"\b(?:not(?!\s+only\b)|never|cannot|forbids?|refuses?"
    r"|by\s+no\s+means|in\s+no\s+sense|under\s+no\s+circumstances)\b",
    re.IGNORECASE,
)
NEGATIVE_USE = re.compile(r"\bwithout\s+(?:treating|citing|using)\s*$", re.IGNORECASE)
CLAUSE_JOIN = re.compile(r"\b(?:and|but|yet|so)\s*$", re.IGNORECASE)
DIRECT_PREDICATE = re.compile(
    r"(?:is|are|counts|provides|shows|demonstrates)\b", re.IGNORECASE
)
RESULT_SUBJECT = re.compile(r"(?:the result is|its result)\b", re.IGNORECASE)
RESULT_ABSENCE = re.compile(
    r"\s+(?:(?:does|did)\s+not\s+exist"
    r"|(?:is\s+)?(?:none|absent|unavailable|undefined|unreported"
    r"|not\s+(?:available|known|published|recorded|reported)))\b",
    re.IGNORECASE,
)


def _reference_key(label: str) -> str:
    return " ".join(label.split()).casefold()


def _quote_line(line: str) -> tuple[int, str]:
    prefix = MARKDOWN_QUOTE.match(line)
    return (prefix[0].count(">"), line[prefix.end() :]) if prefix else (0, line)


def _markdown_blocks(text: str) -> tuple[list[str], dict[str, str]]:
    """Keep wrapped prose together within paragraphs, lists and explicit quotes."""
    blocks: list[str] = []
    paragraph: list[str] = []
    references: dict[str, str] = {}
    fence = ""
    quote_depth = 0
    lines = [_quote_line(line) for line in (*text.splitlines(), "")]
    consumed = -1
    for index, (depth, line) in enumerate(lines):
        if index == consumed:
            continue
        if fence and depth > quote_depth:
            continue
        if fence and depth < quote_depth:
            fence = ""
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
        if not definition and REFERENCE_START.fullmatch(line):
            next_depth, continuation = lines[index + 1]
            if depth == next_depth:
                definition = REFERENCE_DEFINITION.fullmatch(f"{line} {continuation.strip()}")
                if definition:
                    consumed = index + 1
        row = MARKDOWN_ROW.match(line)
        if (
            depth > quote_depth
            or not line.strip()
            or fence_match
            or definition
            or row
            or MARKDOWN_ITEM.match(line)
        ):
            if paragraph:
                blocks.append(" ".join(paragraph))
                paragraph.clear()
        # A plain continuation line can omit the quote prefix.
        if not paragraph:
            quote_depth = depth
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


@dataclass(frozen=True)
class _Citation:
    path: str
    start: int
    end: int


def _citation_prose(
    block: str, document: str, references: dict[str, str]
) -> tuple[str, list[_Citation]]:
    """Remove destinations and mask bare paths while retaining visible link labels."""
    parts: list[str] = []
    citations: list[_Citation] = []
    cursor = offset = 0
    for token in CITATION_TOKEN.finditer(block):
        prefix = EMPHASIS.sub("", block[cursor : token.start()])
        visible = EMPHASIS.sub("", token["label"] or token[0])
        path = token["bare"]
        punctuation = ""
        if path is not None:
            bare_path = path.rstrip(".")
            resolved = posixpath.normpath(bare_path)
            path = resolved if resolved.startswith("artifacts/") else None
            if path is not None:
                punctuation = token["bare"][len(bare_path) :]
                visible = "\x00"
        else:
            label = token["label"]
            destination = token["destination"] or references.get(
                _reference_key(token["reference"] or label)
            )
            path = _artifact_link(document, destination) if destination else None
            if re.fullmatch(ARTIFACT_PATH, visible.strip("`")):
                visible = "\x00"
        offset += len(prefix)
        if path is not None:
            citations.append(_Citation(path, offset, offset + len(visible)))
        parts.extend((prefix, visible, punctuation))
        offset += len(visible) + len(punctuation)
        cursor = token.end()
    parts.append(EMPHASIS.sub("", block[cursor:]))
    return "".join(parts), citations


def _predicate_start(
    prose: str, sentence: re.Match[str], claim: re.Match[str], citations: list[_Citation]
) -> int:
    """Skip a paired comma aside immediately between a cited subject and its claim."""
    aside = COMMA_ASIDE.search(prose, sentence.start(), claim.start())
    if (
        aside
        and not COORDINATOR.match(aside["aside"])
        and not any(citation.start == aside.start("aside") for citation in citations)
        and any(
            citation.end <= aside.start() and not prose[citation.end : aside.start()].strip()
            for citation in citations
        )
    ):
        return aside.start()
    return claim.start()


def _claim_citations(
    prose: str, claim: re.Match[str], predicate: int, citations: list[_Citation]
) -> list[_Citation]:
    """Find the citation containing the claim or the nearest coordinated subjects."""
    inside = [c for c in citations if c.start < claim.end() and claim.start() < c.end]
    if inside:
        return inside
    before = [c for c in citations if c.end <= predicate]
    after = [c for c in citations if c.start >= claim.end()]
    if before and (not after or claim[0].lower() != "the result is"):
        adjacent = before[::-1]
    else:
        adjacent = after
    if not adjacent:
        return []
    selected = [adjacent[0]]
    for citation in adjacent[1:]:
        left, right = sorted((selected[-1], citation), key=lambda item: item.start)
        if not re.fullmatch(
            r"\s*(?:,\s*(?:and|or)?|and|or)\s*", prose[left.end : right.start], re.I
        ):
            break
        selected.append(citation)
    return selected


def _denies_claim(
    before_subject: str, subject: str, after_subject: str, claim: str, after_claim: str
) -> bool:
    # A negative subject can include a citation inside a paired comma aside.
    earlier, _, prefix = before_subject.rpartition(",")
    if (
        NEGATIVE_SUBJECT.match(earlier)
        and prefix.strip().casefold() == "including"
        and subject.rstrip().endswith(",")
    ):
        return True

    denial = prefix + subject
    result_subject = RESULT_SUBJECT.match(claim)
    # Scope local negation to the last joined assertion after the cited subject.
    # Keep a negative subject shared by both predicates. An "as evidence"
    # phrase may share one verb with its other objects.
    if (DIRECT_PREDICATE.match(claim) or result_subject) and not NEGATIVE_SUBJECT.match(
        denial
    ):
        clauses = COORDINATOR.split(after_subject)
        if len(clauses) > 1:
            denial = clauses[-1]
        elif CLAUSE_JOIN.search(prefix):
            denial = subject
    return bool(
        NEGATIVE_SUBJECT.match(denial)
        or NEGATIVE_VERB.search(denial)
        or (claim.casefold().startswith("as ") and NEGATIVE_USE.search(prefix))
        or (result_subject and RESULT_ABSENCE.match(after_claim))
        or re.match(r"\s*[:=]\s*(?:no|none)\b", after_claim, re.IGNORECASE)
    )


def _citations(
    blocks: list[str], document: str, references: dict[str, str], patterns: tuple[str, ...]
) -> Iterator[tuple[str, str]]:
    """Find explicit claims using the front-door documents' ordinary Markdown."""
    claim_pattern = re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)
    for block in blocks:
        prose, citations = _citation_prose(block, document, references)
        if not citations:
            continue
        for sentence in SENTENCE.finditer(prose):
            local = [
                c for c in citations if c.start < sentence.end() and sentence.start() < c.end
            ]
            for claim in claim_pattern.finditer(prose, sentence.start(), sentence.end()):
                predicate = _predicate_start(prose, sentence, claim, local)
                subjects = _claim_citations(prose, claim, predicate, local)
                if not subjects:
                    continue
                subject_start = min(claim.start(), min(c.start for c in subjects))
                subject_end = max(c.end for c in subjects)
                if _denies_claim(
                    prose[sentence.start() : subject_start],
                    prose[subject_start:predicate],
                    prose[subject_end:predicate],
                    claim[0],
                    prose[claim.end() : sentence.end()],
                ):
                    continue
                for subject in subjects:
                    yield subject.path, block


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
    An INVALID block verdict governs every file below the block's directory.
    The check recognizes the listed phrases, direct coordination, explicit
    denials and simple comma-delimited asides. Links are resolved against the
    document, and wrapped prose is checked within its Markdown block.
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
            if INVALID not in statuses:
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
