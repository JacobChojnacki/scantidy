"""Find writing in an image, with a small model that runs on this computer."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

MODELS = Path(__file__).parents[1] / "models"

Box = tuple[int, int, int, int]  # left, top, right, bottom


def eight_bit(values: np.ndarray) -> np.ndarray:
    if values.dtype == np.uint8:
        return values
    values = values.astype(np.float32)
    low, high = float(values.min()), float(values.max())
    return ((values - low) * (255 / max(high - low, 1e-6))).astype(np.uint8)


@cache
def _text_model():
    import cv2

    return cv2.dnn.readNetFromONNX(str(MODELS / "text.onnx"))


def find_text(values: np.ndarray, sure: float = 0.5) -> list[Box]:
    """Boxes around everything that looks like writing, also grey letters on a grey background."""
    import cv2

    image = eight_bit(values)
    image = np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image[..., :3]
    rows, columns = image.shape[:2]
    scale = min(4, 960 / max(rows, columns))
    height, width = (max(32, round(n * scale / 32) * 32) for n in (rows, columns))
    ready = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    grey = ready.mean(axis=2)
    detail = grey - cv2.GaussianBlur(grey, (0, 0), 12)  # evens out light and dark areas, so that faint letters stand out
    strong = np.clip(128 + detail * 40 / max(4.0, float(detail.std())), 0, 255)
    found = [*_boxes(ready, sure), *_boxes(np.repeat(strong[..., None], 3, axis=2), max(sure, 0.65))]
    boxes: list[Box] = []
    for left, top, right, bottom in found:
        box = (
            max(0, int(left * columns / width)), max(0, int(top * rows / height)),
            min(columns, int(right * columns / width) + 1), min(rows, int(bottom * rows / height) + 1),
        )  # fmt: skip
        if not any(b[0] <= box[0] and b[1] <= box[1] and b[2] >= box[2] and b[3] >= box[3] for b in boxes):
            boxes.append(box)
    return boxes


def _boxes(ready: np.ndarray, sure: float) -> list[tuple[float, float, float, float]]:
    """Run the model on a prepared picture (0 to 255, sides divisible by 32)."""
    import cv2

    net = _text_model()
    net.setInput(np.ascontiguousarray((ready / 127.5 - 1).astype(np.float32).transpose(2, 0, 1)[None]))
    likely = net.forward()[0, 0]
    mask = (likely > 0.3).astype(np.uint8)
    boxes = []
    for outline in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        inside = mask[y : y + h, x : x + w] > 0
        if min(w, h) < 3 or likely[y : y + h, x : x + w][inside].mean() < sure:
            continue
        if min(w, h) > 0.1 * max(ready.shape[:2]):
            continue  # a lung or a tumour; nobody writes a name in letters that large
        edge = max(5, 0.7 * min(w, h))  # the model marks the core of a line; letters reach further
        boxes.append((x - edge, y - edge, x + w + edge, y + h + edge))
    return boxes


def lines_of(values: np.ndarray) -> list[Box]:
    """Only what is surely a line of writing: single letters (R, L) and anatomy do not count."""
    return [
        (left, top, right, low)
        for left, top, right, low in find_text(values, sure=0.7)
        if (right - left) >= 2 * (low - top) and (low - top) < 0.12 * values.shape[0]
    ]


def written_on_all(images: list[np.ndarray]) -> bool:
    """Writing at the same place in every given image. One image alone can fool the model: a tumour is not a word."""
    if not images:
        return False
    first, *rest = (lines_of(i) for i in images)
    if not rest:
        return len(first) >= 2
    return any(all(any(overlap(box, other) > 0.5 for other in boxes) for boxes in rest) for box in first)


def overlap(a: Box, b: Box) -> float:
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
