"""How a selection and a split were made, as a small file. With it, the same can be done again a year later."""

from __future__ import annotations

import json
import os

from datetime import date
from pathlib import Path
from typing import Any

from scantidy import __version__
from scantidy.decisions import Decision, kept
from scantidy.fields import ANY, Field, find_fact, find_field, read_field, values_here
from scantidy.model import Library, plural
from scantidy.people import who_has
from scantidy.settings import SETTINGS, Choice, how_many, values_in


def write_recipe(library: Library, choice: Choice, words: str = "", split: dict[str, Any] | None = None) -> dict[str, Any]:
    fields = [{"field": s.word, "values": sorted(v)} for s, v in choice.wanted.items() if v]
    for f in choice.fields:
        name = f.tag if isinstance(f.tag, str) else f"{f.tag.group:04X},{f.tag.element:04X}"
        one: dict[str, Any] = {"field": name, "title": f.title}
        one |= {"values": ["any" if v == ANY else v for v in sorted(f.values)]} if f.values else {}
        one |= {k: v for k, v in (("from", f.low), ("to", f.high)) if v is not None}
        fields.append(one)
    picked = kept(library, choice.pick(library.series, library))
    made: dict[str, Any] = {"made with": f"scantidy {__version__}", "date": str(date.today()), "words": words, "choice": fields}
    made |= {"has all of": sorted(choice.needs), "whole patients": choice.whole}
    made["skipped"] = [{"what": d.what, "id": d.id, "because": d.because} for d in library.decisions.skipped]
    made["found"] = {"patients": how_many(picked, library), "series": len(picked)}
    return made | ({"split": split} if split else {})


def save_recipe(recipe: dict[str, Any], path: str | os.PathLike) -> None:
    Path(path).write_text(json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_recipe(path: str | os.PathLike, library: Library) -> tuple[Choice, dict[str, Any], list[str]]:
    """(what is wanted, the whole recipe, what differs from the time it was written)"""
    try:
        recipe = json.loads(Path(path).read_text(encoding="utf-8"))
        asked = [(str(one["field"]), one) for one in recipe["choice"]]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"This is not a recipe of scantidy: {path}") from error
    choice = Choice(whole=bool(recipe.get("whole patients")), needs=set(recipe.get("has all of", [])))
    notes = []
    try:
        skipped = [Decision(d["what"], d["id"], True, d.get("because", "")) for d in recipe.get("skipped", [])]
    except (KeyError, TypeError) as error:
        raise ValueError(f"This is not a recipe of scantidy: {path}") from error
    if new := library.decisions.add(skipped):
        notes.append(f"The recipe skips {plural(len(skipped), 'patient or scan', 'patients or scans')}, {new:,} of them new here.")
    for word, one in asked:
        values = {str(v).casefold() for v in one.get("values", [])}
        if setting := next((s for s in SETTINGS if s.word == word), None):
            choice.wanted[setting] = values
            there = {v.casefold() for v, _ in values_in(library.series, setting, library)}
            title = setting.title
        else:
            wanted: Field = find_fact(word, library) or read_field(library, find_field(word))
            wanted.values = {ANY if v == "any" else v for v in values}
            wanted.low, wanted.high = one.get("from"), one.get("to")
            choice.fields.append(wanted)
            there = {v.casefold() for v, _ in values_here(wanted, library.series, library)} | {"any"}
            title = wanted.title
        if gone := sorted(values - there):
            notes.append(f"{title}: {', '.join(gone)} does not occur in this folder.")
    who_has(library, choice.needs)  # says what is missing
    before, now = recipe.get("found", {}).get("patients"), how_many(kept(library, choice.pick(library.series, library)), library)
    if before is not None and before != now:
        notes.append(f"The recipe was written for {plural(before, 'patient')}. In this folder it finds {now:,}.")
    return choice, recipe, notes
