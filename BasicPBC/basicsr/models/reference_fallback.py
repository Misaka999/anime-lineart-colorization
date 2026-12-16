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


def fill_unmatched_regions(primary, backup_colors, backup_votes, labels, min_score, min_margin, *,
                           flow_error_fraction=None, min_bad_fraction=0.50):
    """Repair interior abstentions and, optionally, opaque regions with inconsistent flow."""
    if primary.shape[1] != 4 or backup_colors.shape[1] != 4:
        raise ValueError("Region fallback requires RGBA reference colors.")
    label_ids, counts = np.unique(labels[labels > 0], return_counts=True)
    if len(primary) != len(backup_votes) or not np.array_equal(label_ids, np.arange(1, len(primary) + 1)):
        raise ValueError("Prediction rows do not align with target segmentation IDs.")
    if flow_error_fraction is not None and flow_error_fraction.shape != (len(primary),):
        raise ValueError("Flow error fractions do not align with target segmentation IDs.")

    repaired = primary.copy()
    fills = []
    opaque = np.flatnonzero(backup_colors[:, 3] == 255)
    if not len(opaque):
        return repaired, fills

    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    for i, row in enumerate(backup_votes):
        label_id = i + 1
        if label_id in border:
            continue
        alpha = primary[i, 3]
        flow_repair = (alpha == 255 and flow_error_fraction is not None
                       and flow_error_fraction[i] >= min_bad_fraction)
        if alpha != 0 and not flow_repair:
            continue
        winner = opaque[np.argmax(row[opaque])]
        if np.array_equal(primary[i], backup_colors[winner]):
            continue
        score = float(row[winner])
        other_opaque = opaque[opaque != winner]
        runner_up = max(float(row[other_opaque].max(initial=0)), float(row[backup_colors[:, 3] != 255].sum()))
        margin = score - runner_up
        if score >= min_score and margin >= min_margin:
            repaired[i] = backup_colors[winner]
            fills.append(dict(region=label_id, pixels=int(counts[i]), color=repaired[i].tolist(),
                              score=score, margin=margin))
            if flow_error_fraction is not None:
                fills[-1].update(reason="flow" if flow_repair else "transparent",
                                 flow_error_fraction=float(flow_error_fraction[i]))
    return repaired, fills
