"""Find labels that do not fit the image."""

from __future__ import annotations

import numpy as np

from scantidy.learn.recognise import Look


def doubtful_labels(looks: list[Look | None], labels: list[str], groups: list[int], doubt: float = 0.4) -> list[tuple[int, str, float]]:
    """(index, label it looks like, how doubtful) for images whose label does not fit, worst first.

    A small model learns the labels from other groups and then judges each image it has not seen (kernel ridge
    regression, five parts, three times). In a test with 5 % wrong labels on 3,264 brain MRI slices it found 73 %
    of them, and 63 % of what it reported was wrong. If the labels cannot be learned at all, it stays silent.
    """
    use = [i for i, v in enumerate(looks) if v is not None and labels[i]]
    names = sorted({labels[i] for i in use})
    own_groups = {name: len({groups[i] for i in use if labels[i] == name}) for name in names}
    if not 2 <= len(names) <= 20 or len(use) < 100 or min(own_groups.values()) < 10:
        return []
    features = np.stack([v.shape for i in use if (v := looks[i]) is not None]).astype(np.float64)
    features -= features.mean(axis=0)
    given = np.array([names.index(labels[i]) for i in use])
    where = np.array([groups[i] for i in use])
    wanted = np.eye(len(names))[given]
    share = wanted.mean(axis=0)
    score = np.zeros_like(wanted)
    for turn in range(3):
        rng = np.random.default_rng(turn)
        part_of = dict(zip(rng.permutation(np.unique(where)).tolist(), np.arange(len(np.unique(where))) % 5))
        part = np.array([part_of[g] for g in where])
        for p in range(5):
            train, judged = np.nonzero(part != p)[0], np.nonzero(part == p)[0]
            base = train if len(train) <= 3000 else rng.choice(train, 3000, replace=False)
            scale = 2 / np.median(squared(features[base[:500]], features[base[:500]]))
            inner = np.exp(-scale * squared(features[base], features[base])) + 0.3 * np.eye(len(base))
            weights = np.linalg.solve(inner, wanted[base] - share)
            score[judged] += (share + np.exp(-scale * squared(features[judged], features[base])) @ weights) / 3
    best = score.argmax(axis=1)
    if (best == given).mean() < share.max() + 0.5 * (1 - share.max()):
        return []  # these labels do not show in the image, or not to a small model: any suspicion would be a guess
    lead = score.max(axis=1) - score[np.arange(len(given)), given]
    found = [(use[i], names[best[i]], float(lead[i])) for i in np.argsort(-lead) if lead[i] > doubt]
    return found


def squared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(0, (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None] - 2 * a @ b.T)
