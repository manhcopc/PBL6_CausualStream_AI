"""Conservative geometry screening; no pose, hand ownership or semantic proof."""

import math


def _box(value):
    return (
        isinstance(value, (tuple, list))
        and len(value) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in value)
        and 0 <= value[0] < value[2] <= 1
        and 0 <= value[1] < value[3] <= 1
    )


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def inspect_window(boxes, crop, peers, *, view="crop"):
    """Version1 dev heuristic:80% target/lower-band retention,12% target height.

    The lower band is a body-box proxy, never a claim about where hands are.
    Nested different-size person proposals remain people but need ownership
    evidence; neither is deleted as a duplicate. No reference labels enter.
    """
    if (
        len(boxes) != 4
        or len(peers) != 4
        or not _box(crop)
        or any(not _box(b) for b in boxes)
        or any(
            not isinstance(p, (list, tuple)) or any(not _box(b) for b in p)
            for p in peers
        )
        or view not in {"crop", "target_context"}
    ):
        raise ValueError(
            "Four normalized target/peer records and explicit view required"
        )
    roi = (0.0, 0.0, 1.0, 1.0) if view == "target_context" else crop
    retained, lower, nested = [], [], 0
    for box, others in zip(boxes, peers, strict=True):
        retained.append(_intersection(box, roi) / _area(box))
        band = (box[0], box[1] + 0.4 * (box[3] - box[1]), box[2], box[3])
        lower.append(_intersection(band, roi) / _area(band))
        for peer in others:
            a, b = _area(box), _area(peer)
            if (
                max(a, b) / min(a, b) >= 1.3
                and _intersection(box, peer) / min(a, b) >= 0.85
            ):
                nested += 1
    reason = None
    if nested:
        reason = "nested_person_ownership_unresolved"
    elif min(b[3] - b[1] for b in boxes) < 0.12:
        reason = "target_too_small"
    elif min(retained) < 0.8 or min(lower) < 0.8:
        reason = "target_clipped"
    return {
        "policy": "geometry-v1-dev",
        "allowed": reason is None,
        "reason": reason,
        "min_target_retained": min(retained),
        "min_lower_band_retained": min(lower),
        "nested_peer_observations": nested,
        "view": view,
        "semantic_status": "UNVERIFIED",
    }
