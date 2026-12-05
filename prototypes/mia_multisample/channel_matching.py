"""Channel alignment across samples of one technique (plan section 4.2).

Each sample has its own channel list. ``align_channels`` builds one list of *project channels*
and records, for every sample, which of its channels fills each project channel (or that the
channel is missing). Matching runs in stages, and each stage only considers channels that are
still unassigned:

1. exact name,
2. normalised name (case, spacing, punctuation, isotope and X-ray line notation),
3. position within a tolerance (absolute, or relative in ppm), for channels whose names carry
   no identity, such as m/z values used as names.

A channel with more than one candidate, or several channels competing for the same project
channel, is reported as a conflict and left unassigned for the user to resolve. Channels that
match nothing become new project channels, missing in the other samples.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()
_ELEMENT_BY_LOWER = {symbol.lower(): symbol for symbol in ELEMENTS}

# Resolution modes of sector-field ICP-MS are part of a channel's identity; other bracketed
# suffixes such as units ("(cps)") are not.
_IDENTITY_QUALIFIERS = {"lr", "mr", "hr"}

_QUALIFIER = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")
_MASS_FIRST = re.compile(r"^\[?\s*(\d{1,3})\s*[-_ ]?\s*([A-Za-z]{1,2})\s*\]?\s*(\+*|-*)$")
_ELEMENT_FIRST = re.compile(r"^\[?\s*([A-Za-z]{1,2})\s*[-_ ]?\s*(\d{1,3})\s*\]?\s*(\+*|-*)$")
_XRF_LINE = re.compile(
    r"^([A-Za-z]{1,2}?)\s*[-_ ]?\s*([KLM])\s*[-_ ]?\s*(alpha|beta|gamma|a|b|g|α|β|γ)?\s*([1-3])?$",
    re.IGNORECASE,
)
_LINE_SUFFIX = {"alpha": "a", "α": "a", "a": "a", "beta": "b", "β": "b", "b": "b", "gamma": "g", "γ": "g", "g": "g"}
_PUNCTUATION = re.compile(r"[\s\-_.,:;()\[\]{}+/\\]")

# Rules recorded per cell
REFERENCE = "reference"   # channel of the reference sample that defined the project channel
EXACT = "exact"
NORMALIZED = "normalized"
POSITION = "position"
NEW = "new"               # channel matched nothing and became a new project channel
MANUAL = "manual"


@dataclass(frozen=True)
class ParsedName:
    key: str | None    # normalised identity; None if the name carries no identity
    kind: str          # "isotope", "xray-line", "generic", "numeric" or "empty"
    value: float | None = None  # numeric value of a purely numeric name


def _parse_number(text: str) -> float | None:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def _element(text: str) -> str | None:
    return _ELEMENT_BY_LOWER.get(text.lower())


def parse_name(name: str) -> ParsedName:
    """Normalises a channel name so that notations of the same species compare equal.

    ``56Fe``, ``Fe56``, ``Fe-56`` and ``[56Fe]+`` all become ``56Fe``; ``Fe Ka``, ``Fe-Ka``,
    ``FeKa`` and ``Fe K-alpha`` all become ``Fe Ka``. Purely numeric names (for example an m/z
    value) carry no identity and are matched by position instead.
    """
    text = name.strip()
    if not text:
        return ParsedName(None, "empty")

    value = _parse_number(text)
    if value is not None:
        return ParsedName(None, "numeric", value)

    qualifier = ""
    if match := _QUALIFIER.match(text):
        text = match.group(1).strip()
        if match.group(2).strip().lower() in _IDENTITY_QUALIFIERS:
            qualifier = f"({match.group(2).strip().upper()})"

    for pattern, mass_group, element_group in ((_MASS_FIRST, 1, 2), (_ELEMENT_FIRST, 2, 1)):
        if match := pattern.match(text):
            element = _element(match.group(element_group))
            if element is not None:
                charge = match.group(3)
                charge = "" if charge in ("", "+") else charge
                return ParsedName(f"{int(match.group(mass_group))}{element}{charge}{qualifier}", "isotope")

    if match := _XRF_LINE.match(text):
        element = _element(match.group(1))
        if element is not None:
            suffix = _LINE_SUFFIX.get((match.group(3) or "").lower(), "")
            return ParsedName(f"{element} {match.group(2).upper()}{suffix}{match.group(4) or ''}{qualifier}", "xray-line")

    key = _PUNCTUATION.sub("", name.lower())
    return ParsedName(key or None, "generic")


@dataclass(frozen=True)
class Channel:
    name: str
    position: float | None = None

    @property
    def effective_position(self) -> float | None:
        """Position, or the numeric value of the name if no position was given."""
        if self.position is not None:
            return float(self.position)
        return parse_name(self.name).value


@dataclass(frozen=True)
class MatchOptions:
    absolute_tolerance: float | None = 0.01
    relative_tolerance_ppm: float | None = None
    # Also match channels with meaningful but different names by position. Off by default,
    # because overlapping lines (As Ka 10.54 keV, Pb La 10.55 keV) would be merged.
    match_named_by_position: bool = False

    def within(self, a: float, b: float) -> bool:
        difference = abs(a - b)
        if self.absolute_tolerance is not None and difference <= self.absolute_tolerance * (1 + 1e-9):
            return True
        if self.relative_tolerance_ppm is not None and difference <= self.relative_tolerance_ppm * 1e-6 * max(abs(a), abs(b)) * (1 + 1e-9):
            return True
        return False


@dataclass
class Cell:
    channel: int | None = None   # index into the sample's channel list; None means missing
    rule: str | None = None


@dataclass
class ProjectChannel:
    name: str
    position: float | None
    cells: list[Cell]
    aliases: set[str] = field(default_factory=set)  # every name this channel has been matched under

    def keys(self) -> set[str]:
        return {key for key in (parse_name(alias).key for alias in self.aliases | {self.name}) if key is not None}

    def has_named_identity(self) -> bool:
        return bool(self.keys())


@dataclass
class Issue:
    kind: str                    # "conflict" (blocks) or "warning" (informational)
    sample: int
    channel: int                 # index into the sample's channel list
    candidates: list[int]        # project channel indices involved
    message: str


@dataclass
class ChannelAlignment:
    samples: list[list[Channel]]
    options: MatchOptions
    project_channels: list[ProjectChannel] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    # --- queries ---------------------------------------------------------------------------
    @property
    def conflicts(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.kind == "conflict"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.kind == "warning"]

    @property
    def is_resolved(self) -> bool:
        return not self.conflicts

    def index_map(self, sample: int) -> list[int]:
        """Sample channel index for every project channel, -1 where missing."""
        return [-1 if pc.cells[sample].channel is None else pc.cells[sample].channel for pc in self.project_channels]

    def missing(self, sample: int) -> list[str]:
        return [pc.name for pc in self.project_channels if pc.cells[sample].channel is None]

    def unassigned(self, sample: int) -> list[int]:
        """Channels of a sample that are not part of any project channel (unresolved conflicts)."""
        used = {pc.cells[sample].channel for pc in self.project_channels}
        return [index for index in range(len(self.samples[sample])) if index not in used]

    def table(self) -> list[dict]:
        """One row per project channel, for a review table."""
        rows = []
        for pc in self.project_channels:
            row = {"name": pc.name, "position": pc.position}
            for sample, cell in enumerate(pc.cells):
                row[f"sample {sample}"] = None if cell.channel is None else self.samples[sample][cell.channel].name
                row[f"rule {sample}"] = cell.rule
            rows.append(row)
        return rows

    # --- manual corrections ----------------------------------------------------------------
    def assign(self, project_index: int, sample: int, channel: int | None) -> None:
        """Sets (or clears, with ``channel=None``) one cell by hand. A channel assigned elsewhere moves."""
        target = self.project_channels[project_index]
        if channel is not None:
            for pc in self.project_channels:
                if pc.cells[sample].channel == channel:
                    pc.cells[sample] = Cell()
            target.aliases.add(self.samples[sample][channel].name)
            if target.position is None:
                target.position = self.samples[sample][channel].effective_position
        target.cells[sample] = Cell(channel, MANUAL)
        if channel is not None:
            self.issues = [i for i in self.issues if not (i.sample == sample and i.channel == channel)]
        self._prune_empty()

    def add_as_new(self, sample: int, channel: int) -> int:
        """Makes an unassigned channel its own project channel; returns its index."""
        source = self.samples[sample][channel]
        pc = ProjectChannel(source.name, source.effective_position, [Cell() for _ in self.samples], {source.name})
        self.project_channels.append(pc)
        self.assign(len(self.project_channels) - 1, sample, channel)
        return self.project_channels.index(pc)

    # --- templates -------------------------------------------------------------------------
    def to_template(self) -> dict:
        return {
            "format": "mia-channel-template",
            "version": 1,
            "options": {
                "absolute_tolerance": self.options.absolute_tolerance,
                "relative_tolerance_ppm": self.options.relative_tolerance_ppm,
                "match_named_by_position": self.options.match_named_by_position,
            },
            "channels": [
                {"name": pc.name, "position": pc.position, "aliases": sorted(pc.aliases | {pc.name})}
                for pc in self.project_channels
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_template(), indent=2)

    # --- internals -------------------------------------------------------------------------
    def _remap(self, order: list[int]) -> None:
        """Reorders project channels; ``order[new] = old``. Keeps issue references valid."""
        new_index = {old: new for new, old in enumerate(order)}
        self.project_channels = [self.project_channels[old] for old in order]
        for issue in self.issues:
            issue.candidates = [new_index[c] for c in issue.candidates if c in new_index]

    def _prune_empty(self) -> None:
        keep = [i for i, pc in enumerate(self.project_channels) if any(cell.channel is not None for cell in pc.cells)]
        if len(keep) != len(self.project_channels):
            self._remap(keep)

    def sort_by_position(self) -> None:
        """Orders project channels by position, as MIA's importers do, if every channel has one."""
        if all(pc.position is not None for pc in self.project_channels):
            order = sorted(range(len(self.project_channels)), key=lambda i: self.project_channels[i].position)
            self._remap(order)


def options_from_template(template: dict) -> MatchOptions:
    options = template.get("options", {})
    return MatchOptions(
        absolute_tolerance=options.get("absolute_tolerance", 0.01),
        relative_tolerance_ppm=options.get("relative_tolerance_ppm"),
        match_named_by_position=options.get("match_named_by_position", False),
    )


def align_channels(samples, options: MatchOptions | None = None, template: dict | None = None) -> ChannelAlignment:
    """Aligns the channel lists of several samples of one technique.

    ``samples`` is a list (one entry per sample) of channel lists; a channel is a ``Channel`` or a
    ``(name, position)`` tuple. Without a template, the first sample is the reference that defines
    the initial project channels. With a template (from ``ChannelAlignment.to_template``), its
    channels are the reference and every sample is matched against them.
    """
    samples = [[c if isinstance(c, Channel) else Channel(*c) for c in channels] for channels in samples]
    if options is None:
        options = options_from_template(template) if template is not None else MatchOptions()
    alignment = ChannelAlignment(samples=samples, options=options)
    if not samples:
        return alignment

    def empty_cells() -> list[Cell]:
        return [Cell() for _ in samples]

    if template is not None:
        for entry in template["channels"]:
            alignment.project_channels.append(
                ProjectChannel(entry["name"], entry.get("position"), empty_cells(), set(entry.get("aliases", [])) | {entry["name"]})
            )
        first = 0
    else:
        for index, channel in enumerate(samples[0]):
            pc = ProjectChannel(channel.name, channel.effective_position, empty_cells(), {channel.name})
            pc.cells[0] = Cell(index, REFERENCE)
            alignment.project_channels.append(pc)
        first = 1

    for sample in range(first, len(samples)):
        _match_sample(alignment, sample)

    alignment._prune_empty()
    alignment.sort_by_position()
    return alignment


def _match_sample(alignment: ChannelAlignment, sample: int) -> None:
    channels = alignment.samples[sample]
    project = alignment.project_channels
    options = alignment.options
    parsed = [parse_name(channel.name) for channel in channels]

    assigned: dict[int, int] = {}  # sample channel -> project channel
    taken: set[int] = set()        # project channels already filled for this sample
    conflicted: set[int] = set()

    def describe(indices) -> str:
        return ", ".join(f"'{project[p].name}'" for p in indices)

    def run_stage(rule: str, candidates_of) -> None:
        proposals: dict[int, list[int]] = {}
        for c in range(len(channels)):
            if c in assigned or c in conflicted:
                continue
            every = candidates_of(c)
            free = [p for p in every if p not in taken]
            if free:
                proposals[c] = free
            elif every:
                owners = [channels[o].name for o, p in assigned.items() if p in every]
                alignment.issues.append(Issue(
                    "warning", sample, c, list(every),
                    f"'{channels[c].name}' matches {describe(every)} by {rule}, which is already matched to "
                    f"{', '.join(repr(o) for o in owners)} in this sample",
                ))

        claims: dict[int, list[int]] = defaultdict(list)
        for c, candidates in proposals.items():
            if len(candidates) == 1:
                claims[candidates[0]].append(c)

        for c, candidates in proposals.items():
            if len(candidates) > 1:
                conflicted.add(c)
                alignment.issues.append(Issue(
                    "conflict", sample, c, candidates,
                    f"'{channels[c].name}' matches several project channels by {rule}: {describe(candidates)}",
                ))
            elif len(claims[candidates[0]]) > 1:
                conflicted.add(c)
                rivals = [channels[o].name for o in claims[candidates[0]] if o != c]
                alignment.issues.append(Issue(
                    "conflict", sample, c, candidates,
                    f"'{channels[c].name}' and {', '.join(repr(r) for r in rivals)} all match "
                    f"{describe(candidates)} by {rule}",
                ))
            else:
                project_index = candidates[0]
                assigned[c] = project_index
                taken.add(project_index)
                project[project_index].cells[sample] = Cell(c, rule)

    # Stage 1: exact name (including names seen in earlier samples and template aliases)
    by_name: dict[str, list[int]] = defaultdict(list)
    by_key: dict[str, list[int]] = defaultdict(list)
    for p, pc in enumerate(project):
        for name in pc.aliases | {pc.name}:
            by_name[name].append(p)
        for key in pc.keys():
            by_key[key].append(p)

    run_stage(EXACT, lambda c: by_name.get(channels[c].name, []))

    # Stage 2: normalised name
    run_stage(NORMALIZED, lambda c: [] if parsed[c].key is None else by_key.get(parsed[c].key, []))

    # Stage 3: position, for channels without a named identity on at least one side
    def position_candidates(c: int) -> list[int]:
        position = channels[c].effective_position
        if position is None:
            return []
        result = []
        for p, pc in enumerate(project):
            if pc.position is None or not options.within(position, pc.position):
                continue
            if options.match_named_by_position or parsed[c].key is None or not pc.has_named_identity():
                result.append(p)
            elif p not in taken:
                alignment.issues.append(Issue(
                    "warning", sample, c, [p],
                    f"'{channels[c].name}' is close in position to '{pc.name}' "
                    f"({position:g} vs {pc.position:g}) but the names differ; not matched",
                ))
        return result

    run_stage(POSITION, position_candidates)

    # Name matches whose positions disagree are kept, but reported
    for c, p in assigned.items():
        position = channels[c].effective_position
        if project[p].cells[sample].rule in (EXACT, NORMALIZED) and position is not None and project[p].position is not None:
            if not options.within(position, project[p].position):
                alignment.issues.append(Issue(
                    "warning", sample, c, [p],
                    f"'{channels[c].name}' matched '{project[p].name}' by name, but positions differ "
                    f"({position:g} vs {project[p].position:g})",
                ))

    # Remember the names under which project channels were matched, for later samples
    for c, p in assigned.items():
        project[p].aliases.add(channels[c].name)
        if project[p].position is None:
            project[p].position = channels[c].effective_position

    # Everything else becomes a new project channel, unless it is in conflict
    for c, channel in enumerate(channels):
        if c in assigned or c in conflicted:
            continue
        pc = ProjectChannel(channel.name, channel.effective_position, [Cell() for _ in alignment.samples], {channel.name})
        pc.cells[sample] = Cell(c, NEW)
        project.append(pc)
