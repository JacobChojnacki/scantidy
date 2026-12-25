"""Turn files into pictures, outside the window's thread so that scrolling never waits."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QImageReader

from scantidy.read.pixels import Slice


def picture(piece: Slice, centre: float, width: float) -> QImage:
    rows, columns = piece.values.shape[:2]
    if piece.colour:
        data = np.ascontiguousarray(piece.values)
        return QImage(data.data, columns, rows, columns * 3, QImage.Format.Format_RGB888).copy()
    grey = np.clip((piece.values - (centre - width / 2)) * (255.0 / max(width, 1e-6)), 0, 255).astype(np.uint8)
    grey = np.ascontiguousarray(255 - grey if piece.inverted else grey)
    return QImage(grey.data, columns, rows, columns, QImage.Format.Format_Grayscale8).copy()


def load_photo(path: str, limit: QSize) -> QImage:
    """The photo, upright and no larger than needed: a 50-megapixel JPEG is shrunk while it is read."""
    reader = QImageReader(path)
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and (size.width() > limit.width() or size.height() > limit.height()):
        side = max(limit.width(), limit.height())
        reader.setScaledSize(size.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio))
    image = reader.read()
    if not image.isNull():
        return image
    from PIL import Image as Pillow  # HEIC, TIFF and other formats Qt does not know
    from PIL import ImageOps

    import scantidy.read.photo  # noqa: F401  (registers HEIC)

    with Pillow.open(path) as file:
        file.draft("RGB", (limit.width(), limit.height()))
        photo = ImageOps.exif_transpose(file).convert("RGB")
        photo.thumbnail((limit.width(), limit.height()))
        return QImage(photo.tobytes(), photo.width, photo.height, photo.width * 3, QImage.Format.Format_RGB888).copy()


class Loader(QObject):
    """Loads in the background and keeps the most recent results."""

    ready = Signal(object, object)  # key, result (or an Exception)

    def __init__(self, keep: int, threads: int = 2) -> None:
        super().__init__()
        self.keep = keep
        self.results: OrderedDict = OrderedDict()
        self.waiting: dict = {}
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(threads)
        self.ready.connect(self._store)

    def get(self, key, function, *arguments, priority: int = 0):
        """The result if it is known; otherwise None, and `ready` follows."""
        if key in self.results:
            self.results.move_to_end(key)
            return self.results[key]
        if key not in self.waiting:
            job = Job(self, key, function, arguments)
            self.waiting[key] = job
            self.pool.start(job, priority)
        return None

    def drop_waiting(self) -> None:
        """Forget jobs that have not started: after fast scrolling only the latest matters."""
        for key, job in list(self.waiting.items()):
            if self.pool.tryTake(job):
                del self.waiting[key]

    def _store(self, key, result) -> None:
        self.waiting.pop(key, None)
        self.results[key] = result
        while len(self.results) > self.keep:
            self.results.popitem(last=False)

    def close(self) -> None:
        self.drop_waiting()
        self.pool.waitForDone(3000)


class Job(QRunnable):
    def __init__(self, loader: Loader, key, function, arguments) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.loader, self.key, self.function, self.arguments = loader, key, function, arguments

    def run(self) -> None:
        try:
            result = self.function(*self.arguments)
        except Exception as error:
            result = error
        try:
            self.loader.ready.emit(self.key, result)
        except RuntimeError:
            pass  # the window is already closed
