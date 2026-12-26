"""Collect the licences of everything that goes into the app. Whoever passes on a library passes on its licence as well."""

import re

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

HEAD = """The code of scantidy is under the Apache License 2.0 (LICENSE and NOTICE in this folder).

This app also contains the work of others, under their own licences. Among them are Qt and PySide6 (LGPL-3.0), libheif and
libde265 (LGPL-3.0) and x265 (GPL-2.0 or later). Because of x265, the app as a whole may be passed on only under the terms of the
GPL. That does not touch the code of scantidy by itself.

Source code: scantidy https://github.com/JacobChojnacki/scantidy
             Qt and PySide6 https://code.qt.io/cgit/pyside/pyside-setup.git and https://code.qt.io/cgit/qt/qt5.git
             libheif, libde265 and x265: see pillow_heif/LICENSES_bundled.txt

"""


def needed(name: str, seen: dict | None = None) -> dict:
    """The package and all it needs to run here: name -> distribution."""
    seen = {} if seen is None else seen
    key = re.sub(r"[-_.]+", "-", name).lower()
    if key in seen:
        return seen
    try:
        seen[key] = distribution(name)
    except PackageNotFoundError:
        return seen  # only for another system or an extra
    for line in seen[key].requires or []:
        if "extra ==" not in line:
            needed(re.match(r"[\w.-]+", line)[0], seen)
    return seen


def collect(root: Path, target: Path) -> Path:
    """Write the folder `licenses`, which the app then contains."""
    target.mkdir(parents=True, exist_ok=True)
    lines = []
    for key, package in sorted(needed("scantidy").items()):
        about = package.metadata
        said = about.get("License-Expression") or (about.get("License") or "").strip().split("\n")[0][:80]
        said = said or ", ".join(c.rsplit(" :: ", 1)[-1] for c in about.get_all("Classifier") or [] if c.startswith("License"))
        links = [about.get("Home-page") or "", *(u.split(",", 1)[-1].strip() for u in about.get_all("Project-URL") or [])]
        lines.append(f"{about['Name']} {package.version}: {said or 'see its page'}. {next((u for u in links if u), '')}".rstrip())
        for file in package.files or []:
            if key != "scantidy" and re.match(r"(?i)(licen[cs]e|copying|notice|authors)", file.name) and file.suffix not in (".py", ".pyc"):
                source = Path(str(package.locate_file(file)))
                if source.is_file():
                    place = target / re.sub(r"\W+", "_", about["Name"]) / file.name
                    place.parent.mkdir(exist_ok=True)
                    place.write_bytes(source.read_bytes())
    for name in ("LICENSE", "NOTICE"):
        (target / name).write_bytes((root / name).read_bytes())
    (target / "README.txt").write_text(HEAD + "\n".join(lines) + "\n", encoding="utf-8")
    return target
