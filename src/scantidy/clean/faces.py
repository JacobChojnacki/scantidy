"""Find and cover faces in photos."""

from __future__ import annotations

from functools import cache

import numpy as np

from scantidy.clean.writing import MODELS, Box, overlap


@cache
def _face_model():
    import cv2

    return cv2.dnn.readNetFromTFLite(str(MODELS / "faces.tflite"))


def find_faces(photo: np.ndarray, sure: float = 0.5) -> list[Box]:
    """Faces in an RGB photo. The photo is also searched in overlapping parts, for small faces."""
    rows, columns = photo.shape[:2]
    found: list[tuple[float, Box]] = []
    for parts in (1, 2, 4):
        side = int(max(rows, columns) / parts * (1 if parts == 1 else 1.3))
        if side < 96:
            break
        for top in _starts(rows, side):
            for left in _starts(columns, side):
                tile = photo[top : top + side, left : left + side]
                for score, box in _faces_in(tile, side, sure):
                    found.append((score, (box[0] + left, box[1] + top, box[2] + left, box[3] + top)))
    boxes: list[Box] = []
    for _, box in sorted(found, reverse=True):
        if all(overlap(box, other) < 0.3 for other in boxes):
            boxes.append(box)
    return boxes


def _starts(length: int, side: int) -> list[int]:
    if length <= side:
        return [0]
    count = int(np.ceil((length - side) / (0.7 * side))) + 1
    return [round(i * (length - side) / (count - 1)) for i in range(count)]


def _faces_in(tile: np.ndarray, side: int, sure: float) -> list[tuple[float, Box]]:
    import cv2

    square = np.zeros((side, side, 3), np.uint8)
    square[: tile.shape[0], : tile.shape[1]] = tile
    ready = cv2.resize(square, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    net = _face_model()
    net.setInput(np.ascontiguousarray(ready.transpose(2, 0, 1)[None]))
    outputs = {out.size: out.reshape(48 * 48, -1) for out in net.forward(net.getUnconnectedOutLayersNames())}
    places, scores = outputs[max(outputs)], outputs[min(outputs)][:, 0]
    scores = 1 / (1 + np.exp(-np.clip(scores, -50, 50)))
    found = []
    for i in np.nonzero(scores >= sure)[0]:
        x, y = places[i, 0] / 192 + (i % 48 + 0.5) / 48, places[i, 1] / 192 + (i // 48 + 0.5) / 48
        w, h = places[i, 2] / 192 * 1.35, places[i, 3] / 192 * 1.7  # the model marks eyes to mouth; cover hair and chin
        y -= 0.08 * h
        box = (int((x - w / 2) * side), int((y - h / 2) * side), int((x + w / 2) * side), int((y + h / 2) * side))
        found.append((float(scores[i]), (max(0, box[0]), max(0, box[1]), min(tile.shape[1], box[2]), min(tile.shape[0], box[3]))))
    return found


def cover_faces(photo: np.ndarray) -> tuple[np.ndarray, int]:
    photo = photo.copy()
    faces = find_faces(photo)
    for left, top, right, bottom in faces:
        photo[top:bottom, left:right] = 0
    return photo, len(faces)
