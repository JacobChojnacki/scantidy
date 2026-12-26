"""Choose scans by any DICOM field, or by what a table says about the patients: one of the values, or a range such as an echo time of 80 to 120 ms.

Opening a folder reads only a short list of fields, which keeps it fast. Any other field is read when somebody
asks for it, and then remembered until the folder is closed.
"""

from __future__ import annotations

import difflib
import re
import warnings

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import pydicom

from pydicom.datadict import DicomDictionary, dictionary_description, dictionary_VR, keyword_dict, keyword_for_tag
from pydicom.multival import MultiValue
from pydicom.tag import BaseTag, Tag

from scantidy.config import PER_SLICE, SCAN_KEYWORDS
from scantidy.geometry import floats
from scantidy.model import Library, Series, nice_date
from scantidy.read.header import tidy

Progress = Callable[[int, int], None]

NUMBERS = {"DS", "IS", "FL", "FD", "US", "SS", "UL", "SL", "SV", "UV"}
NOT_ONE_VALUE = {"SQ", "OB", "OW", "OF", "OD", "OL", "OV", "UN", "UT", "OB or OW", "US or SS or OW", "US or OW"}
OF_OTHERS = ("Referenced", "Source", "RequestAttributes", "Original", "Related", "Predecessor")  # sequences about other images
SAMPLE = 60  # series looked at to list which fields there are
MOST_GROUPS = 12  # with more, a split cannot spread them evenly
UNKNOWN = "not stored"
ANY = "*"  # as a wanted value: anything, as long as something is stored
UNIT = {"Y": 1, "M": 12, "W": 52.18, "D": 365.25}


@dataclass
class Field:
    """One DICOM field, what each series says in it, and what is wanted."""

    tag: BaseTag | str
    title: str
    vr: str
    found: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)  # first file of a series -> its values
    values: set[str] = field(default_factory=set)  # in small letters; "" stands for: not stored
    low: float | None = None
    high: float | None = None

    @property
    def ranged(self) -> bool:
        return self.vr in NUMBERS or self.vr in ("AS", "DA")

    def of(self, series: Series) -> tuple[str, ...] | None:
        """What a series says. None if it is no DICOM file, because then nobody can know."""
        return self.found.get((series.scan or series).first.path)

    def number(self, value: str) -> float | None:
        if self.vr == "DA" and not re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            return None  # some headers write 00000000 or *** for a date
        return as_number(value)

    def fresh(self) -> Field:
        """The same field, with nothing chosen yet."""
        return replace(self, values=set(), low=None, high=None)

    def inside(self, value: str) -> bool:
        if self.low is None and self.high is None:
            return True
        number = self.number(value)
        return number is not None and (self.low is None or number >= self.low) and (self.high is None or number <= self.high)

    def fits(self, series: Series) -> bool:
        said = self.of(series)
        return said is not None and self.takes(said)

    def takes(self, said: Iterable[str]) -> bool:
        """Is one of these values wanted? Nothing said counts as “not stored”."""
        return any(
            self.inside(v) and (not self.values or v.casefold() in self.values or (v != "" and ANY in self.values))
            for v in tuple(said) or ("",)
        )

    def groups(self) -> list[str]:
        return sorted({v for said in self.found.values() for v in said}, key=lambda v: (self.number(v) or 0 if self.ranged else 0, v))

    def asked(self) -> tuple[str, ...]:
        """What is wanted, as a person would type it: ("siemens", "ge") or ("80..120",)."""
        if self.values:
            return tuple(sorted({"": "not stored", ANY: "any"}.get(v, v) for v in self.values))
        low, high = ("" if v is None else self.show(v) for v in (self.low, self.high))
        return (f"{low}..{high}",) if low or high else ()

    def show(self, limit: float) -> str:
        return show_number(limit, self.vr).removesuffix(" years")

    def limit(self, low: str, high: str) -> None:
        self.low, self.high = as_limit(low, self.vr, "0"), as_limit(high, self.vr, "9")

    def wanted(self) -> str:
        """In words, for the button: "80 to 120"."""
        low, high = (show_number(v, self.vr) for v in (self.low, self.high))
        limits = f"{low} to {high}" if low and high else f"{low} or more" if low else f"{high} or less" if high else ""
        names = {v.casefold(): v for said in self.found.values() for v in said}
        chosen = [names.get(v, "any value" if v == ANY else "not stored") for v in sorted(self.values)]
        more = f" +{len(chosen) - 1}" if len(chosen) > 1 else ""
        return ", ".join(filter(None, (limits, f"{chosen[0]}{more}" if chosen else "")))


@dataclass
class Fact(Field):
    """What a table in the folder says about the patients. It holds for every image of a patient."""

    source: str = ""  # the table
    group: str = ""  # as the table itself sorts its facts: Markers, Mutations
    who: Callable[[Any], str] = field(default=lambda item: item.patient, repr=False)

    def of(self, series: Series) -> tuple[str, ...]:
        return self.about(self.who(series))

    def about(self, person: str) -> tuple[str, ...]:
        return self.found.get(person.casefold(), ())

    def number(self, value: str) -> float | None:
        """ "51 months, died" -> 51"""
        found = re.match(r"-?\d+(\.\d+)?", value)
        return float(found[0]) if found else None

    @property
    def spreads(self) -> bool:
        return 1 <= len(self.groups()) <= MOST_GROUPS

    @property
    def shareable(self) -> bool:
        """No dates, no IDs of patients, and no words that differ from person to person, such as names."""
        values = self.groups()
        if any(re.search(r"\b(19|20)\d\d-?[01]\d-?[0-3]\d\b|\d\d[./]\d\d[./]\d{2,4}", v) for v in values):
            return False
        if any(v.casefold() in self.found for v in values) or re.search(
            r"\b(name|id|mrn|birth|address|phone|mail)\b", self.title, re.IGNORECASE
        ):
            return False
        return self.ranged or len(values) <= max(MOST_GROUPS, 0.5 * len(self.found))


def find_fact(name: str, library: Library) -> Fact | None:
    plain = " ".join(name.replace("_", " ").split()).casefold()
    return next((f.fresh() for f in library.facts if f.title.casefold() == plain), None)


# ---- names


@cache
def by_title() -> dict[str, str]:
    """The names people read, such as “Patient's Age” or “Window Center & Width Explanation”."""
    return {re.sub(r"[\W_]+", "", name).casefold(): keyword for _, _, name, _, keyword in DicomDictionary.values() if keyword}


def find_field(name: str) -> Field:
    """By keyword (EchoTime), by name (echo time) or by number (0018,0081). Private fields only by number."""
    plain = re.sub(r"[\s_()]+", "", name)
    if number := re.fullmatch(r"([0-9a-fA-F]{4}),?([0-9a-fA-F]{4})", plain):
        tag = Tag(int(number[1], 16), int(number[2], 16))
    else:
        keywords = {k.casefold(): k for k in keyword_dict if k}
        keyword = keywords.get(plain.casefold()) or by_title().get(re.sub(r"[\W_]+", "", name).casefold())
        if not keyword:
            close = [keywords[k] for k in difflib.get_close_matches(plain.casefold(), keywords, n=3, cutoff=0.7)]
            raise ValueError(
                f"Neither DICOM nor a table in the folder has “{name.strip()}”." + (f" Did you mean {' or '.join(close)}?" if close else "")
            )
        tag = Tag(keyword)
    try:
        title, vr = dictionary_description(tag), dictionary_VR(tag)
    except KeyError:
        title, vr = f"({tag.group:04X},{tag.element:04X})", ""
    if vr in NOT_ONE_VALUE:
        raise ValueError(f"“{title}” does not hold a single value, so nothing can be chosen by it.")
    return Field(tag, title, vr)


# ---- values


def show_value(raw: str, vr: str) -> str:
    """ "93.0" -> "93", "045Y" -> "45 years", "20240517" -> "2024-05-17"."""
    if vr in NUMBERS and (numbers := floats(raw)):
        return " x ".join(f"{v:.6g}" for v in numbers)
    if vr == "AS" and (age := re.fullmatch(r"(\d{1,3})([YMWD])", raw.strip())):
        words = {"Y": "years", "M": "months", "W": "weeks", "D": "days"}
        return f"{int(age[1])} {words[age[2]]}"
    if vr == "DA":
        return nice_date(raw.replace(".", "")) or raw
    return " ".join(raw.replace("\\", ", ").replace("^", " ").split())


def show_number(value: float | None, vr: str) -> str:
    if value is None:
        return ""
    if vr == "DA":
        parts = [f"{int(value):08d}"[a:b] for a, b in ((0, 4), (4, 6), (6, 8))]
        return "-".join(p for p in parts if p not in ("00", "99"))
    return f"{value:.6g}" + (" years" if vr == "AS" else "")


def as_number(shown: str) -> float | None:
    if re.fullmatch(r"\d{4}-\d\d-\d\d", shown):
        return float(shown.replace("-", ""))
    number = re.match(r"-?\d*\.?\d+(?:e[-+]?\d+)?", shown)
    if not number:
        return None
    unit = re.search(r" (y|m|w|d)[a-z]+$", shown)
    return float(number[0]) / (UNIT[unit[1].upper()] if unit else 1)


def as_limit(typed: str, vr: str, fill: str) -> float | None:
    """What a person writes: "80", "1,5", and for dates also "2024" or "2024-05"."""
    typed = typed.strip().replace(",", ".")
    if not typed:
        return None
    if vr == "DA":
        digits = re.sub(r"\D", "", typed)
        if len(digits) not in (4, 6, 8):
            raise ValueError(f"“{typed}” is not a date. Write 2024, 2024-05 or 2024-05-17.")
        return float(digits.ljust(8, fill))
    try:
        return float(typed)
    except ValueError:
        raise ValueError(f"“{typed}” is not a number.") from None


# ---- reading


def sequences(dataset: pydicom.Dataset) -> Iterator[pydicom.Dataset]:
    """What describes this image in more depth: the first entry of each sequence that is not about other images."""
    for tag in list(dataset.keys()):
        if tag.is_private or not is_sequence(dataset.get_item(tag)):
            continue
        try:
            element = dataset[tag]
        except Exception:
            continue  # one broken field must not hide the others
        if element.value and not element.keyword.startswith(OF_OTHERS):
            yield element.value[0]


def is_sequence(element) -> bool:
    """Known without decoding anything. Some files do not write the type of a field; then the dictionary knows it."""
    return element.VR == "SQ" or (element.VR in (None, "UN") and element.tag in DicomDictionary and dictionary_VR(element.tag) == "SQ")


def in_header(dataset: pydicom.Dataset, tag: BaseTag) -> pydicom.DataElement | None:
    """The field itself, or where newer files keep it: inside the settings shared by all frames, or of the first frame."""
    if tag in dataset:
        return dataset[tag]
    return next((found for inner in sequences(dataset) if (found := in_header(inner, tag)) is not None), None)


def open_header(path: str) -> pydicom.Dataset:
    return pydicom.dcmread(path, stop_before_pixels=True, force=True, defer_size=4096)


def read_values(job: tuple[str, list[str], int]) -> tuple[str, tuple[str, ...], str]:
    """Runs in a worker process: (series, its different values, the type of the field).

    The first, middle and last file tell whether a field changes inside the series, as the tube current does. Only then
    all files are read.
    """
    name, paths, tag = job
    some = list(dict.fromkeys(paths[k] for k in (0, len(paths) // 2, -1)))
    read = {p: read_value(p, tag) for p in some}
    if len({value for value, _ in read.values()}) > 1:
        read |= {p: read_value(p, tag) for p in paths if p not in read}
    values = dict.fromkeys(value for value, _ in read.values() if value)
    return name, tuple(values), next((vr for _, vr in read.values() if vr), "")


def read_value(path: str, tag: int) -> tuple[str, str]:
    """(value, type). A broken file says nothing, and must not stop the others."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            element = in_header(open_header(path), Tag(tag))
            if element is None or element.VR in NOT_ONE_VALUE:
                return "", ""
            return show_value(text_of(element), element.VR)[:200], element.VR
    except Exception:
        return "", ""


def is_asked(series: Series) -> bool:
    return not series.is_mask and not series.is_volume and series.modality != "Slide"


def read_field(
    library: Library, wanted: Field, progress: Progress = lambda done, total: None, stop: Callable[[], bool] = lambda: False
) -> Field:
    """Fill in what every series says. The second time it is known already."""
    from scantidy.save.workers import in_workers

    if isinstance(wanted.tag, str):
        return wanted  # a fact from a table
    if known := library.fields.get(int(wanted.tag)):
        wanted.found, wanted.vr = known
        return wanted
    keyword = keyword_for_tag(wanted.tag)
    found: dict[str, tuple[str, ...]] = {}
    jobs = []
    for s in filter(is_asked, library.series):
        if (
            keyword in SCAN_KEYWORDS
            and keyword not in PER_SLICE
            and (s.get("NumberOfFrames") in ("", "1") or all(i.get(keyword) for i in s.images))
        ):
            shown = dict.fromkeys(show_value(i.get(keyword), wanted.vr) for i in s.images)  # read when the folder was opened
            found[s.first.path] = tuple(filter(None, shown))
        else:
            jobs.append((s.first.path, s.paths, int(wanted.tag)))
    for done, (name, values, vr) in enumerate(in_workers(read_values, jobs, stop, fewest=1000), 1):
        found[name] = values
        wanted.vr = wanted.vr or vr
        progress(done, len(jobs))
    if not stop():
        library.fields[int(wanted.tag)] = found, wanted.vr
    wanted.found = found
    return wanted


def values_here(wanted: Field, series: Iterable[Any], library: Library) -> list[tuple[str, int]]:
    """(value, number of patients). Numbers in order, words by how common they are; "" for not stored comes last."""
    people: dict[str, set[str]] = defaultdict(set)
    names: dict[str, str] = {}
    for s in series:
        said = wanted.of(s)
        for value in () if said is None else said or ("",):
            names.setdefault(value.casefold(), value)
            people[value.casefold()].add(library.person(s) or str(id(s)))
    if wanted.ranged:
        numbers = {v: wanted.number(v) for v in names}
        order = sorted(names, key=lambda v: (v == "", float("inf") if (n := numbers[v]) is None else n, v))
    else:
        order = sorted(names, key=lambda v: (v == "", -len(people[v]), v))
    return [(names[v], len(people[v])) for v in order]


def fields_here(
    library: Library, progress: Progress = lambda done, total: None, stop: Callable[[], bool] = lambda: False
) -> list[tuple[Field, list[str]]]:
    """Which fields the files have, with examples. Fields that differ come first: only they choose anything."""
    kinds: dict[tuple[str, str], list[Series]] = defaultdict(list)
    for s in library.series:
        if is_asked(s) and s.get("Rows"):  # plans and reports have hundreds of fields of their own
            kinds[s.modality, s.get("Manufacturer").casefold()].append(s)
    chosen: list[Series] = []
    for turn in range(SAMPLE):  # some of every scanner, not sixty of the first
        chosen += [members[turn] for members in kinds.values() if turn < len(members)]
    values: dict[int, Counter[str]] = defaultdict(Counter)
    fields: dict[int, Field] = {}
    chosen = chosen[:SAMPLE]
    for done, s in enumerate(chosen, 1):
        if stop():
            break
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for element in flat(open_header(s.first.path)):
                    shown = show_value(text_of(element), element.VR)
                    if shown and len(shown) <= 80:
                        fields.setdefault(int(element.tag), Field(element.tag, element.name, element.VR))
                        values[int(element.tag)][shown] += 1
        except Exception:
            continue
        progress(done, len(chosen))
    order = sorted(fields, key=lambda t: (len(values[t]) == 1 and values[t].total() >= len(chosen), fields[t].title.casefold()))
    return [(fields[t], in_order(values[t], fields[t])) for t in order]


def everything_here(
    library: Library, progress: Progress = lambda done, total: None, stop: Callable[[], bool] = lambda: False
) -> list[tuple[Field, list[str]]]:
    """What the tables say comes first, then the fields of the DICOM files."""
    return [*((f.fresh(), f.groups()) for f in library.facts), *fields_here(library, progress, stop)]


def examples(values: list[str], most: int) -> str:
    mark = "; " if any("," in v for v in values) else ", "
    return mark.join(values[:most]) + (f"{mark}and {len(values) - most:,} more" if len(values) > most else "")


def in_order(values: Counter[str], of: Field) -> list[str]:
    return sorted(values, key=lambda v: as_number(v) or 0) if of.ranged else [v for v, _ in values.most_common()]


def flat(dataset: pydicom.Dataset) -> Iterator[pydicom.DataElement]:
    """Every public field with a single value, also from inside the sequences that describe this image."""
    for tag in list(dataset.keys()):
        if tag.is_private or tag not in DicomDictionary or dictionary_VR(tag) in (*NOT_ONE_VALUE, "UI"):
            continue
        try:
            element = dataset[tag]
        except Exception:
            continue
        if element.keyword not in PER_SLICE:
            yield element
    for inner in sequences(dataset):
        yield from flat(inner)


def text_of(element: pydicom.DataElement) -> str:
    value = element.value
    if value is None:
        return ""
    return tidy("\\".join(map(str, value)) if isinstance(value, (list, MultiValue)) else str(value))


def read_wish(name: str, value: str, library: Library, progress: Progress = lambda done, total: None) -> Field:
    """EchoTime=80..120, PatientSex=F, ContrastBolusAgent=none"""
    return wish(find_fact(name, library) or read_field(library, find_field(name), progress), value, library)


def wish(wanted: Field, value: str, library: Library) -> Field:
    there = [v for v, _ in values_here(wanted, library.items if isinstance(wanted, Fact) else library.series, library)]
    if ".." in value:
        if not wanted.ranged:
            raise ValueError(f"“{wanted.title}” holds words, not numbers. A range cannot be chosen.")
        wanted.limit(*value.split("..", 1))
        if any(wanted.inside(v) for v in there if v):
            return wanted
    elif value.casefold() in ("none", "not stored"):
        wanted.values = {""}
        if "" in there:
            return wanted
    elif value.casefold() == "any":
        wanted.values = {ANY}
        if any(there):
            return wanted
    else:
        asked = value.casefold()
        same = [
            v for v in there if v and (v.casefold() == asked or (wanted.ranged and wanted.number(v) == wanted.number(asked) is not None))
        ]
        wanted.values = {v.casefold() for v in same or ([] if wanted.ranged else [v for v in there if asked in v.casefold()])}
        if wanted.values:
            return wanted
    known = [v or "not stored" for v in there]
    raise ValueError(f"No scan here has {wanted.title} {value}. There is: {examples(known, 12) or 'nothing'}.")
