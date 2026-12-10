"""Pool BasicPBC color votes and repair abstentions with a second reference."""

import numpy as np


def aggregate_color_votes(match_scores, color_dict):
    """Sum the match probability of all reference regions sharing a color."""
    if not color_dict:
        raise ValueError("The reference must have an annotated color palette.")
    unmatched = [0] * len(next(iter(color_dict.values())))
    lookup = np.array([color_dict.get(str(i + 1), unmatched) for i in range(match_scores.shape[1])])
    colors, inverse = np.unique(lookup, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    groups = [inverse == index for index in range(len(colors))]
    votes = np.array([[np.sum(scores[group]) for group in groups] for scores in match_scores])
    return colors, votes


def winning_colors(colors, votes):
    return colors[np.argmax(votes, axis=1)]


def fill_unmatched_regions(primary, backup_colors, backup_votes, labels, min_score, min_margin):
    """Fill only interior alpha-zero regions with an unambiguous opaque vote."""
    if primary.shape[1] != 4 or backup_colors.shape[1] != 4:
        raise ValueError("Region fallback requires RGBA reference colors.")
    label_ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(primary) != len(backup_votes) or not np.array_equal(label_ids, np.arange(1, len(primary) + 1)):
        raise ValueError("Prediction rows do not align with target segmentation IDs.")

    repaired = primary.copy()
    fills = []
    opaque = np.flatnonzero(backup_colors[:, 3] == 255)
    if not len(opaque):
        return repaired, fills

    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    for i, row in enumerate(backup_votes):
        label_id = i + 1
        if primary[i, 3] != 0 or label_id in border:
            continue
        winner = opaque[np.argmax(row[opaque])]
        score = float(row[winner])
        other_opaque = opaque[opaque != winner]
        runner_up = max(float(row[other_opaque].max(initial=0)), float(row[backup_colors[:, 3] != 255].sum()))
        margin = score - runner_up
        if score >= min_score and margin >= min_margin:
            repaired[i] = backup_colors[winner]
            fills.append(dict(region=label_id, pixels=int(counts[i]), color=repaired[i].tolist(),
                              score=score, margin=margin))
    return repaired, fills
