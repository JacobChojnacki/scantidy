"""How a scan was made: manufacturer, voltage, kernel and so on, written the same way for every scanner.

Headers say "SIEMENS", "Siemens Healthineers" or "Siemens AG", and "3", "3.0" or "2.89". To find all scans
made with one setting, these have to become one value.
"""

from __future__ import annotations

import re

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from scantidy.fields import Field, read_wish
from scantidy.geometry import floats
from scantidy.model import Library, Photo, Series
from scantidy.people import who_has

MAKERS = {
    "siemens": "Siemens", "ge": "GE", "gems": "GE", "g.e.": "GE", "general electric": "GE", "philips": "Philips", "toshiba": "Canon (Toshiba)",
    "canon": "Canon (Toshiba)", "varian": "Varian", "hitachi": "Hitachi", "fujifilm": "Fujifilm", "uih": "United Imaging",
    "united imaging": "United Imaging", "agfa": "Agfa", "carestream": "Carestream", "hologic": "Hologic", "elekta": "Elekta",
    "aperio": "Aperio", "leica": "Leica", "hamamatsu": "Hamamatsu",
}  # fmt: skip


def maker(text: str) -> str:
    plain = re.sub(r"[_\s]+", " ", text).strip()
    for start, name in MAKERS.items():
        if re.match(re.escape(start) + r"(?![a-z])", plain, re.IGNORECASE):
            return name
    return plain


def plain(text: str) -> str:
    return " ".join(text.replace("\\", " ").replace("_", " ").split())


def number(unit: str, digits: int = 2) -> Callable[[str], str]:
    def shown(text: str) -> str:
        values = floats(text)
        return f"{round(values[0], digits):g} {unit}" if values and values[0] > 0 else ""

    return shown


def field_strength(text: str) -> str:
    """Magnets are sold as 1.5 or 3 T; headers store what was measured, sometimes in gauss."""
    values = floats(text)
    if not values or values[0] <= 0:
        return ""
    tesla = values[0] / 10000 if values[0] > 100 else values[0]
    nearest = min((0.2, 0.35, 0.55, 1.0, 1.5, 3.0, 7.0), key=lambda t: abs(t - tesla))
    return f"{nearest if abs(nearest - tesla) <= 0.05 * nearest else round(tesla, 2):g} T"


@dataclass(frozen=True)
class Setting:
    word: str  # for the command line
    title: str
    keyword: str  # of DICOM
    shown: Callable[[str], str]
    unit: str = ""

    def of(self, series: Series) -> str:
        """The value in one series. A segmentation has the settings of the scan it was drawn on."""
        return self.shown((series.scan or series).get(self.keyword))


SETTINGS = (
    Setting("manufacturer", "Manufacturer", "Manufacturer", maker),
    Setting("scanner", "Scanner", "ManufacturerModelName", plain),
    Setting("voltage", "Tube voltage", "KVP", number("kV", 0), "kV"),
    Setting("kernel", "Kernel", "ConvolutionKernel", plain),
    Setting("field", "Field strength", "MagneticFieldStrength", field_strength, "T"),
    Setting("thickness", "Slice thickness", "SliceThickness", number("mm"), "mm"),
)


@dataclass
class Choice:
    """What is wanted: one of the values of each setting named here, and the same for any other DICOM field."""

    wanted: dict[Setting, set[str]] = field(default_factory=dict)
    fields: list[Field] = field(default_factory=list)
    needs: set[str] = field(default_factory=set)  # only people who have all of these: flair, Slide, IDH
    whole: bool = False  # everything of the patients who have such a scan, not only the scan itself

    def __bool__(self) -> bool:
        return any(self.wanted.values()) or bool(self.fields) or bool(self.needs)

    def fits(self, series: Series, but: Setting | Field | None = None) -> bool:
        settings = all(not values or s is but or s.of(series).casefold() in values for s, values in self.wanted.items())
        return settings and all(f is but or f.fits(series) for f in self.fields)

    def pick(self, series: list[Series], library: Library, but: Setting | Field | None = None) -> list[Series]:
        if self.needs:
            complete = who_has(library, self.needs)
            series = [s for s in series if library.person(s).casefold() in complete]
        found = [s for s in series if self.fits(s, but)]
        if not self.whole or not self:
            return found
        people = {library.person(s) for s in found} - {""}
        made = {id(s) for s in found}
        return [s for s in series if id(s) in made or library.person(s) in people]


def values_in(series: Iterable[Series], setting: Setting, library: Library) -> list[tuple[str, int]]:
    """Every value of one setting, and how many patients have it. Numbers in order, words by how common they are."""
    names: dict[str, str] = {}
    people: dict[str, set[str]] = {}
    for s in series:
        if value := setting.of(s):
            names.setdefault(value.casefold(), value)
            people.setdefault(value.casefold(), set()).add(library.person(s) or s.uid)
    if setting.unit:
        order = sorted(names, key=lambda v: floats(v.split()[0])[0])
    else:
        order = sorted(names, key=lambda v: (-len(people[v]), v))
    return [(names[v], len(people[v])) for v in order]


def read_choice(texts: Iterable[str], series: list[Series], library: Library, whole: bool = False) -> Choice:
    """["voltage=120", "kernel=B30", "EchoTime=80..120"]. Words need to be only a part of the value, numbers have to be the same."""
    choice = Choice(whole=whole)
    for text in texts:
        word, _, value = (part.strip() for part in text.partition("="))
        if not word or not value:
            raise ValueError(f"“{text}” is not clear. Write for example voltage=120, or EchoTime=80..120 for any field of DICOM.")
        setting = next((s for s in SETTINGS if s.word == word.casefold()), None)
        if setting is None:
            choice.fields.append(read_wish(word, value, library))
            continue
        there = [name for name, _ in values_in(series, setting, library)]
        wanted = value.casefold()
        if setting.unit:
            low, _, high = (floats(v.strip().removesuffix(setting.unit.casefold())) for v in wanted.partition(".."))
            numbers = {v: floats(v.split()[0])[0] for v in there}
            if ".." in wanted:
                fitting = [v for v, n in numbers.items() if (low or high) and (not low or n >= low[0]) and (not high or n <= high[0])]
            else:
                fitting = [v for v, n in numbers.items() if low and n == low[0]]
        else:
            fitting = [v for v in there if wanted == v.casefold()] or [v for v in there if wanted in v.casefold()]
        if not fitting:
            raise ValueError(f"No scan here has {word} {value}. There is: {', '.join(there) or 'nothing stored'}.")
        choice.wanted.setdefault(setting, set()).update(v.casefold() for v in fitting)
    return choice


def how_many(items: Iterable[Series | Photo], library: Library) -> int:
    return len({library.person(i) for i in items} - {""})
