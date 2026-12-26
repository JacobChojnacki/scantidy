# Builds an app that needs no Python: uv run --group app pyinstaller packaging/scantidy.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = SPECPATH + "/.."
VERSION = Path(ROOT, "src/scantidy/__init__.py").read_text(encoding="utf-8").split('__version__ = "')[1].split('"')[0]
hidden = collect_submodules("scantidy") + collect_submodules("dicomanonymizer")
hidden += ["gdcm", "openjpeg", "jpeg_ls", "libjpeg"] + [m for m in collect_submodules("imagecodecs") if "test" not in m]
data = collect_data_files("scantidy") + collect_data_files("dicomanonymizer") + collect_data_files("pydicom", excludes=["**/data/test_files/**"])
for name in ("pylibjpeg", "pylibjpeg-openjpeg", "pyjpegls", "pydicom"):
    try:
        data += copy_metadata(name)  # pydicom finds its decoders by their package data
    except Exception:
        pass

sys.path.insert(0, SPECPATH)
from licences import collect

data.append((str(collect(Path(ROOT), Path(workpath) / "licenses")), "licenses"))

work = Analysis(
    [SPECPATH + "/start.py"], pathex=[ROOT + "/src"], hiddenimports=hidden, datas=data,
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtNetwork"],
)  # fmt: skip
program = EXE(PYZ(work.pure), work.scripts, exclude_binaries=True, name="scantidy", console=False, icon=SPECPATH + "/scantidy.ico" if sys.platform == "win32" else None)
folder = COLLECT(program, work.binaries, work.datas, name="scantidy")
if sys.platform == "darwin":
    app = BUNDLE(
        folder, name="scantidy.app", icon=SPECPATH + "/scantidy.icns", version=VERSION, bundle_identifier="io.github.jacobchojnacki.scantidy",
        info_plist={"NSHighResolutionCapable": True, "LSMinimumSystemVersion": "14.0"},
    )  # fmt: skip
