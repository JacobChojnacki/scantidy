"""Find plugged-in drives, on macOS, Windows and Linux."""

from __future__ import annotations

import os
import string
import sys


def removable_drives() -> list[tuple[str, str]]:
    """(name, path) of every USB stick, memory card, CD or external disk that is ready to read."""
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        roots = (f"{letter}:\\" for letter in string.ascii_uppercase)
        return [(root[:2], root) for root in roots if kernel.GetDriveTypeW(root) in (2, 5) and os.path.isdir(root)]
    if sys.platform == "darwin":
        parents = ["/Volumes"]
    else:
        user = os.environ.get("USER", "")
        parents = [f"/run/media/{user}", f"/media/{user}"] if user else []
    found = []
    for parent in parents:
        try:
            names = sorted(os.listdir(parent))
        except OSError:
            continue
        for name in names:
            path = os.path.join(parent, name)
            # On macOS the system disk is listed too, as a link to "/".
            if not name.startswith(".") and os.path.isdir(path) and not os.path.samefile(path, "/"):
                found.append((name, path))
    return found
