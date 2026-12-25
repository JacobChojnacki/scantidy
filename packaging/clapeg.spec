# Builds an app that needs no Python: uv run --group app pyinstaller packaging/clapeg.spec
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = SPECPATH + "/.."
hidden = collect_submodules("clapeg") + collect_submodules("dicomanonymizer")
hidden += ["gdcm", "openjpeg", "jpeg_ls", "libjpeg"] + [m for m in collect_submodules("imagecodecs") if "test" not in m]
data = collect_data_files("clapeg") + collect_data_files("dicomanonymizer") + collect_data_files("pydicom", excludes=["**/data/test_files/**"])
for name in ("pylibjpeg", "pylibjpeg-openjpeg", "pyjpegls", "pydicom"):
    try:
        data += copy_metadata(name)  # pydicom finds its decoders by their package data
    except Exception:
        pass

work = Analysis(
    [SPECPATH + "/start.py"], pathex=[ROOT + "/src"], hiddenimports=hidden, datas=data,
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtNetwork"],
)  # fmt: skip
program = EXE(PYZ(work.pure), work.scripts, exclude_binaries=True, name="clapeg", console=False)
folder = COLLECT(program, work.binaries, work.datas, name="clapeg")
if sys.platform == "darwin":
    app = BUNDLE(
        folder, name="clapeg.app", bundle_identifier="io.github.jacobchojnacki.clapeg",
        info_plist={"NSHighResolutionCapable": True, "LSMinimumSystemVersion": "12.0"},
    )  # fmt: skip
