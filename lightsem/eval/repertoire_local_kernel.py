"""Conditional kernel scores of real movement windows on a fixed song split.

The caller supplies movement-kernel rows and TRAIN-standardized acoustic
descriptors. All six predictions for a held-out recording use the same style
posterior, TRAIN compositions, test movements and common physical clock.
"""

import numpy as np


def _nearest(target, candidates, limit):
    def key(row):
        offset = np.asarray(row["match"]) - np.asarray(target["match"])
        return float(offset @ offset), row["group"]

    return sorted(candidates, key=key)[:limit]


def _validate_records(train, test, gram):
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("Expected a square movement Gram matrix")
    if len(test) < 2:
        raise ValueError("Donor controls require at least two held-out compositions")
    groups = set()
    used = set()
    dims = {}
    for row in (*train, *test):
        group = row["group"]
        if group in groups:
            raise ValueError(f"Repeated canonical composition or split leakage: {group}")
        groups.add(group)
        if row["style"] not in (0, 1, 2, 3):
            raise ValueError(f"Expected one of four style indices: {group}")
        idx = np.asarray(row["idx"])
        if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu"
                or idx.min() < 0 or idx.max() >= len(gram)):
            raise ValueError(f"Invalid Gram indices: {group}")
        indices = set(idx.tolist())
        if len(indices) != len(idx) or not used.isdisjoint(indices):
            raise ValueError(f"Window reused by more than one example: {group}")
        used.update(indices)
        match = np.asarray(row["match"])
        if match.shape != (2,) or not np.isfinite(match).all():
            raise ValueError(f"Expected tempo and energy metadata: {group}")
        for field in ("local", "nuisance"):
            audio = np.asarray(row[field])
            if (audio.ndim != 2 or audio.shape[0] != len(idx) or audio.shape[1] < 1
                    or not np.isfinite(audio).all()):
                raise ValueError(f"Invalid {field} feature clock: {group}")
            if dims.setdefault(field, audio.shape[1]) != audio.shape[1]:
                raise ValueError(f"Inconsistent {field} feature dimension")


def _window_weights(bank, weights, key, query, n):
    """Clip probabilities; each source song keeps its prespecified mass."""
    blocks = []
    for row, song_mass in zip(bank, weights):
        count = len(row["idx"])
        if key is None:  # The static predictor averages all available TRAIN windows.
            blocks.append(np.full((n, count), song_mass / count, dtype=np.float64))
            continue
        candidates = np.asarray(row[key], dtype=np.float64)
        q = np.asarray(query, dtype=np.float64)
        # The common query norm cancels from squared Euclidean distances.
        distances = np.sum(candidates ** 2, axis=1) - 2 * (q @ candidates.T)
        k = min(3, count)
        selected = np.argsort(distances, axis=1, kind="stable")[:, :k]
        block = np.zeros((n, count), dtype=np.float64)
        np.put_along_axis(block, selected, song_mass / k, axis=1)
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


def local_scores(train, test, gram, posteriors):
    """Score one held-out fold; a lower score indicates better prediction.

    `idx` maps each recording's chronological windows to rows of `gram`.
    `style` is an integer in [0,3], `match` contains standardized log BPM
    and loudness. `local` and `nuisance` have one acoustic row per window.

    In the self term for a style with m distinct TRAIN compositions, each
    *ordered pair of different compositions* receives p_style²/[m(m−1)].
    Cross-style terms keep the product of their two original source masses.
    The estimator can lie outside the population score range on a finite
    sample. The estimates returned here retain that sampling variation.
    """
    train, test = list(train), list(test)
    gram = np.asarray(gram)
    _validate_records(train, test, gram)
    classes = [[row for row in train if row["style"] == c] for c in range(4)]
    if any(len(bank) < 2 for bank in classes):
        raise ValueError("A distinct-composition within-style term requires at least two TRAIN songs per style")

    result = {}
    for target in test:
        group = target["group"]
        posterior = np.asarray(posteriors[group], dtype=np.float64)
        if (posterior.shape != (4,) or not np.isfinite(posterior).all()
                or np.any(posterior < 0) or not np.isclose(posterior.sum(), 1., atol=1e-6, rtol=0)):
            raise ValueError(f"Invalid target class probabilities: {group}")
        posterior = posterior / posterior.sum()
        donor = _nearest(target, (r for r in test if r["group"] != group), 1)[0]
        n = min(len(target["idx"]), len(donor["idx"]))
        selection = [_nearest(target, members, 3) for members in classes]
        bank = [r for subset in selection for r in subset]
        per_style = np.array([len(subset) for subset in selection])
        masses = np.repeat(posterior / per_style, per_style)
        indices = np.concatenate([r["idx"] for r in bank])
        sizes = [len(r["idx"]) for r in bank]
        source_number = np.repeat(np.arange(len(bank)), sizes)
        style = np.repeat([r["style"] for r in bank], sizes)

        # Remove all same-composition window pairs. Restore each class's own
        # pair mass separately, even when the target posterior is concentrated.
        kself = np.asarray(gram[np.ix_(indices, indices)], dtype=np.float64)
        same_style = style[:, None] == style[None, :]
        multiplier = per_style[style] / (per_style[style] - 1)
        kself *= np.where(same_style, multiplier[:, None], 1.)
        kself[source_number[:, None] == source_number[None, :]] = 0.
        kcross = np.asarray(gram[np.ix_(target["idx"][:n], indices)], dtype=np.float64)
        if not np.isfinite(kself).all() or not np.isfinite(kcross).all():
            raise ValueError(f"Nonfinite movement kernel on support of {group}")

        own_query = np.asarray(target["local"])[:n]
        factual = _window_weights(bank, masses, "local", own_query, n)
        # A time shift simply permutes the same source-window probabilities.
        shifts = {"quarter": n // 4, "half": n // 2}
        forecasts = {
            "own": factual,
            **{name: np.roll(factual, shift, axis=0) for name, shift in shifts.items()},
            "donor": _window_weights(bank, masses, "local", np.asarray(donor["local"])[:n], n),
            "nuisance": _window_weights(bank, masses, "nuisance", np.asarray(target["nuisance"])[:n], n),
            "static": _window_weights(bank, masses, None, None, n),
        }
        scores, cross, dispersion = {}, {}, {}
        for name, prob in forecasts.items():
            xx = float(np.einsum("ij,ij->", prob @ kself, prob) / n)
            xy = float(np.einsum("ij,ij->", prob, kcross) / n)
            scores[name] = 1. + xx - 2. * xy
            cross[name] = xy
            dispersion[name] = 1. - xx
        result[group] = {
            "scores": scores, "cross": cross, "dispersion": dispersion,
            "windows": n, "own_windows": len(target["idx"]), "donor_windows": len(donor["idx"]),
            "donor": donor["group"], "shifts": shifts,
            "distinct_shift_controls": len({0, *shifts.values()}) == 3,
            "style_probabilities": posterior.tolist(),
            "support_by_style": [[r["group"] for r in subset] for subset in selection],
            "distinct_ordered_pairs_within_style": (per_style * (per_style - 1)).tolist(),
        }
    return result
