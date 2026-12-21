"""Rule-based post-processing of predicted plant boxes, applied at inference.

Removes (1) merged boxes enclosing other boxes, (2) partial duplicates and
(3) small isolated boxes at the image border. The same settings are used for all configurations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import itertools
import numpy as np


def area_xyxy(box4: np.ndarray) -> float:
    return float(max(0.0, box4[2] - box4[0]) * max(0.0, box4[3] - box4[1]))


def width_xyxy(box4: np.ndarray) -> float:
    return float(max(0.0, box4[2] - box4[0]))


def height_xyxy(box4: np.ndarray) -> float:
    return float(max(0.0, box4[3] - box4[1]))


def center_xyxy(box4: np.ndarray) -> Tuple[float, float]:
    return (
        float((box4[0] + box4[2]) / 2.0),
        float((box4[1] + box4[3]) / 2.0),
    )


def intersection_area(a4: np.ndarray, b4: np.ndarray) -> float:
    x1 = max(float(a4[0]), float(b4[0]))
    y1 = max(float(a4[1]), float(b4[1]))
    x2 = min(float(a4[2]), float(b4[2]))
    y2 = min(float(a4[3]), float(b4[3]))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return float(w * h)


def iou_xyxy(a4: np.ndarray, b4: np.ndarray) -> float:
    inter = intersection_area(a4, b4)
    if inter <= 0:
        return 0.0
    ua = area_xyxy(a4) + area_xyxy(b4) - inter
    if ua <= 0:
        return 0.0
    return float(inter / ua)


def cover_ratio(parent4: np.ndarray, child4: np.ndarray) -> float:
    """
    How much of child is covered by parent.
    intersection(parent, child) / area(child)
    """
    ac = area_xyxy(child4)
    if ac <= 0:
        return 0.0
    return intersection_area(parent4, child4) / ac


def child_overlap_ratio(a4: np.ndarray, b4: np.ndarray) -> float:
    """
    Overlap between children:
    intersection / min(area(a), area(b))
    """
    aa = area_xyxy(a4)
    ab = area_xyxy(b4)
    denom = min(aa, ab)
    if denom <= 0:
        return 0.0
    return intersection_area(a4, b4) / denom


def point_in_box(x: float, y: float, box4: np.ndarray) -> bool:
    return (
        float(box4[0]) <= x <= float(box4[2])
        and float(box4[1]) <= y <= float(box4[3])
    )


@dataclass
class ParentChildPostprocessConfig:
    # --------------------------------
    # original rules
    # --------------------------------
    parent_cover_thr: float = 0.50
    child_overlap_thr: float = 0.50
    min_children: int = 2
    max_iter: int = 10
    verbose: bool = False

    # --------------------------------
    # merged-parent removal
    # --------------------------------
    remove_parent_if_children_span_wide: bool = True
    merged_min_children: int = 2
    merged_parent_width_ratio_thr: float = 1.8
    merged_parent_area_vs_children_sum_thr: float = 1.10
    merged_children_xspan_ratio_thr: float = 0.45
    merged_parent_score_margin: float = 0.05
    aggressive_wide_parent_width_ratio_thr: float = 2.3

    # --------------------------------
    # single-child merged-like parent
    # --------------------------------
    enable_single_child_parent_removal: bool = True
    single_child_parent_cover_thr: float = 0.90
    single_child_parent_width_ratio_thr: float = 1.65
    single_child_parent_area_ratio_thr: float = 1.35
    single_child_parent_score_margin: float = 0.03
    single_child_center_dx_ratio_thr: float = 0.18
    single_child_height_ratio_min: float = 0.80

    # --------------------------------
    # partial-duplicate removal
    # --------------------------------
    enable_partial_duplicate_removal: bool = True
    partial_dup_cover_by_other_thr: float = 0.78
    partial_dup_center_in_other: bool = True
    partial_dup_area_ratio_thr: float = 0.82
    partial_dup_height_ratio_min: float = 0.72
    partial_dup_height_ratio_max: float = 1.28
    partial_dup_score_margin: float = 0.02
    partial_dup_iou_thr: float = 0.10

    # --------------------------------
    # edge hallucination removal
    # --------------------------------
    enable_edge_box_removal: bool = True
    image_width: int = 4000
    image_height: int = 3000
    edge_margin_px: float = 8.0
    edge_small_width_ratio_thr: float = 0.72
    edge_small_area_ratio_thr: float = 0.72
    edge_score_upper_thr: float = 0.995
    edge_require_isolated: bool = True
    edge_isolation_iou_thr: float = 0.05

    # --------------------------------
    # mild sanity constraints
    # --------------------------------
    use_adaptive_stats: bool = True


def _safe_ratio(a: float, b: float) -> float:
    if abs(b) <= 1e-12:
        return 0.0
    return float(a / b)


def _find_children(
    boxes5: np.ndarray,
    parent_idx: int,
    cfg: ParentChildPostprocessConfig
) -> List[int]:
    parent4 = boxes5[parent_idx, :4]
    parent_area = area_xyxy(parent4)

    child_indices: List[int] = []
    for j in range(boxes5.shape[0]):
        if j == parent_idx:
            continue

        child4 = boxes5[j, :4]
        child_area = area_xyxy(child4)

        if child_area <= 0:
            continue
        if child_area >= parent_area:
            continue

        cr = cover_ratio(parent4, child4)
        if cr >= cfg.parent_cover_thr:
            child_indices.append(j)

    return child_indices


def _max_child_overlap(boxes5: np.ndarray, child_indices: List[int]) -> float:
    if len(child_indices) < 2:
        return 0.0

    max_ov = 0.0
    for i, j in itertools.combinations(child_indices, 2):
        ov = child_overlap_ratio(boxes5[i, :4], boxes5[j, :4])
        if ov > max_ov:
            max_ov = ov
    return max_ov


def _child_stats(
    boxes5: np.ndarray,
    child_indices: List[int]
) -> dict:
    if not child_indices:
        return {
            "median_child_w": 0.0,
            "median_child_h": 0.0,
            "sum_child_area": 0.0,
            "x_span": 0.0,
            "y_span": 0.0,
            "median_child_score": 0.0,
            "max_child_score": 0.0,
        }

    widths = []
    heights = []
    areas = []
    xcs = []
    ycs = []
    scores = []

    for idx in child_indices:
        box4 = boxes5[idx, :4]
        widths.append(width_xyxy(box4))
        heights.append(height_xyxy(box4))
        areas.append(area_xyxy(box4))
        xc, yc = center_xyxy(box4)
        xcs.append(xc)
        ycs.append(yc)
        scores.append(float(boxes5[idx, 4]))

    return {
        "median_child_w": float(np.median(widths)),
        "median_child_h": float(np.median(heights)),
        "sum_child_area": float(np.sum(areas)),
        "x_span": float(max(xcs) - min(xcs)) if len(xcs) >= 2 else 0.0,
        "y_span": float(max(ycs) - min(ycs)) if len(ycs) >= 2 else 0.0,
        "median_child_score": float(np.median(scores)),
        "max_child_score": float(np.max(scores)),
    }


def _global_stats(boxes5: np.ndarray) -> dict:
    if boxes5.size == 0:
        return {
            "median_w": 0.0,
            "median_h": 0.0,
            "median_area": 0.0,
        }

    ws = np.asarray([width_xyxy(b[:4]) for b in boxes5], dtype=np.float32)
    hs = np.asarray([height_xyxy(b[:4]) for b in boxes5], dtype=np.float32)
    ars = np.asarray([area_xyxy(b[:4]) for b in boxes5], dtype=np.float32)

    return {
        "median_w": float(np.median(ws)) if ws.size else 0.0,
        "median_h": float(np.median(hs)) if hs.size else 0.0,
        "median_area": float(np.median(ars)) if ars.size else 0.0,
    }


def _should_remove_parent_as_merged(
    boxes5: np.ndarray,
    parent_idx: int,
    child_indices: List[int],
    cfg: ParentChildPostprocessConfig,
) -> tuple[bool, str]:
    """
    Detect likely merged parent over multiple true objects.
    """
    if len(child_indices) < cfg.merged_min_children:
        return False, ""

    parent4 = boxes5[parent_idx, :4]
    parent_score = float(boxes5[parent_idx, 4])
    pw = width_xyxy(parent4)
    pa = area_xyxy(parent4)

    stats = _child_stats(boxes5, child_indices)
    mcw = stats["median_child_w"]
    sum_ca = stats["sum_child_area"]
    x_span = stats["x_span"]
    median_child_score = stats["median_child_score"]
    max_child_score = stats["max_child_score"]

    if mcw <= 1e-6 or pa <= 1e-6:
        return False, ""

    parent_width_ratio = pw / mcw
    area_vs_children_sum = pa / max(sum_ca, 1e-6)
    xspan_ratio = x_span / max(pw, 1e-6)

    score_weaker_than_children = (
        parent_score + cfg.merged_parent_score_margin < median_child_score
        or parent_score + cfg.merged_parent_score_margin < max_child_score
    )

    # Rule A: very wide parent over multiple children
    if (
        cfg.remove_parent_if_children_span_wide
        and len(child_indices) >= cfg.merged_min_children
        and parent_width_ratio >= cfg.aggressive_wide_parent_width_ratio_thr
        and xspan_ratio >= cfg.merged_children_xspan_ratio_thr
    ):
        return True, (
            f"wide_parent ratio={parent_width_ratio:.2f}, "
            f"xspan_ratio={xspan_ratio:.2f}, children={len(child_indices)}"
        )

    # Rule B: parent is moderately wider, area larger than children sum,
    # and score is weaker than children -> likely merged box
    if (
        parent_width_ratio >= cfg.merged_parent_width_ratio_thr
        and area_vs_children_sum >= cfg.merged_parent_area_vs_children_sum_thr
        and xspan_ratio >= cfg.merged_children_xspan_ratio_thr
        and score_weaker_than_children
    ):
        return True, (
            f"merged_parent ratio={parent_width_ratio:.2f}, "
            f"area_vs_children_sum={area_vs_children_sum:.2f}, "
            f"xspan_ratio={xspan_ratio:.2f}, "
            f"parent_score={parent_score:.3f}, "
            f"child_med_score={median_child_score:.3f}"
        )

    return False, ""


def _should_remove_parent_single_child_case(
    boxes5: np.ndarray,
    parent_idx: int,
    cfg: ParentChildPostprocessConfig,
) -> tuple[bool, str]:
    """
    Remove a large parent even if it has only one strong child,
    when parent looks like a loose merged/duplicate box.
    """
    if not cfg.enable_single_child_parent_removal:
        return False, ""

    parent4 = boxes5[parent_idx, :4]
    parent_score = float(boxes5[parent_idx, 4])
    pw = width_xyxy(parent4)
    ph = height_xyxy(parent4)
    pa = area_xyxy(parent4)
    pxc, pyc = center_xyxy(parent4)

    candidates = []
    for j in range(boxes5.shape[0]):
        if j == parent_idx:
            continue
        child4 = boxes5[j, :4]
        child_score = float(boxes5[j, 4])

        if area_xyxy(child4) <= 0 or area_xyxy(child4) >= pa:
            continue

        cov = cover_ratio(parent4, child4)
        if cov < cfg.single_child_parent_cover_thr:
            continue

        cw = width_xyxy(child4)
        ch = height_xyxy(child4)
        ca = area_xyxy(child4)
        cxc, cyc = center_xyxy(child4)

        width_ratio = _safe_ratio(pw, cw)
        area_ratio = _safe_ratio(pa, ca)
        height_ratio = _safe_ratio(ch, ph)
        center_dx_ratio = abs(cxc - pxc) / max(pw, 1e-6)

        stronger_child = child_score >= (parent_score - cfg.single_child_parent_score_margin)

        if (
            width_ratio >= cfg.single_child_parent_width_ratio_thr
            and area_ratio >= cfg.single_child_parent_area_ratio_thr
            and height_ratio >= cfg.single_child_height_ratio_min
            and center_dx_ratio <= cfg.single_child_center_dx_ratio_thr
            and stronger_child
        ):
            candidates.append((
                j,
                width_ratio,
                area_ratio,
                height_ratio,
                center_dx_ratio,
                child_score,
            ))

    if not candidates:
        return False, ""

    # choose strongest candidate
    candidates.sort(key=lambda x: x[-1], reverse=True)
    j, width_ratio, area_ratio, height_ratio, center_dx_ratio, child_score = candidates[0]
    return True, (
        f"single_child_parent child={j}, "
        f"width_ratio={width_ratio:.2f}, "
        f"area_ratio={area_ratio:.2f}, "
        f"height_ratio={height_ratio:.2f}, "
        f"center_dx_ratio={center_dx_ratio:.2f}, "
        f"parent_score={parent_score:.3f}, "
        f"child_score={child_score:.3f}"
    )


def _find_partial_duplicate_indices(
    boxes5: np.ndarray,
    cfg: ParentChildPostprocessConfig,
    stats: dict,
) -> set[int]:
    """
    Remove small/partial duplicates that lie inside stronger neighboring boxes.
    """
    remove: set[int] = set()
    if not cfg.enable_partial_duplicate_removal or boxes5.shape[0] <= 1:
        return remove

    median_area = stats["median_area"]
    if median_area <= 1e-6:
        return remove

    n = boxes5.shape[0]
    for i in range(n):
        if i in remove:
            continue

        bi = boxes5[i, :4]
        si = float(boxes5[i, 4])
        ai = area_xyxy(bi)
        wi = width_xyxy(bi)
        hi = height_xyxy(bi)
        xci, yci = center_xyxy(bi)

        for j in range(n):
            if i == j or j in remove:
                continue

            bj = boxes5[j, :4]
            sj = float(boxes5[j, 4])
            aj = area_xyxy(bj)

            if aj <= ai:
                continue

            cov = cover_ratio(bj, bi)           # how much of small box i is covered by big box j
            iou = iou_xyxy(bi, bj)
            xcj, ycj = center_xyxy(bj)
            wj = width_xyxy(bj)
            hj = height_xyxy(bj)

            center_inside = point_in_box(xci, yci, bj) if cfg.partial_dup_center_in_other else True
            area_ratio = _safe_ratio(ai, aj)
            height_ratio = _safe_ratio(hi, hj)
            stronger_or_equal = sj >= (si - cfg.partial_dup_score_margin)

            if (
                cov >= cfg.partial_dup_cover_by_other_thr
                and iou >= cfg.partial_dup_iou_thr
                and center_inside
                and area_ratio <= cfg.partial_dup_area_ratio_thr
                and cfg.partial_dup_height_ratio_min <= height_ratio <= cfg.partial_dup_height_ratio_max
                and stronger_or_equal
            ):
                remove.add(i)
                break

    return remove


def _find_edge_hallucination_indices(
    boxes5: np.ndarray,
    cfg: ParentChildPostprocessConfig,
    stats: dict,
) -> set[int]:
    """
    Remove edge-touching, weakly-supported small boxes.
    """
    remove: set[int] = set()
    if not cfg.enable_edge_box_removal or boxes5.shape[0] == 0:
        return remove

    median_w = stats["median_w"]
    median_area = stats["median_area"]

    if median_w <= 1e-6 or median_area <= 1e-6:
        return remove

    n = boxes5.shape[0]
    for i in range(n):
        b = boxes5[i, :4]
        s = float(boxes5[i, 4])

        x1, y1, x2, y2 = [float(v) for v in b]
        w = width_xyxy(b)
        a = area_xyxy(b)

        touch_left = x1 <= cfg.edge_margin_px
        touch_right = x2 >= (cfg.image_width - 1.0 - cfg.edge_margin_px)
        touch_top = y1 <= cfg.edge_margin_px
        touch_bottom = y2 >= (cfg.image_height - 1.0 - cfg.edge_margin_px)

        if not (touch_left or touch_right or touch_top or touch_bottom):
            continue

        width_small = _safe_ratio(w, median_w) <= cfg.edge_small_width_ratio_thr
        area_small = _safe_ratio(a, median_area) <= cfg.edge_small_area_ratio_thr

        if not (width_small or area_small):
            continue

        isolated = True
        if cfg.edge_require_isolated:
            for j in range(n):
                if i == j:
                    continue
                ov = iou_xyxy(boxes5[i, :4], boxes5[j, :4])
                if ov >= cfg.edge_isolation_iou_thr:
                    isolated = False
                    break

        # do not kill a very strong large border box too aggressively
        # edge-only artifacts in your samples tended to be relatively smaller / less supported.
        if isolated and s <= cfg.edge_score_upper_thr:
            remove.add(i)

    return remove


def filter_boxes_parent_child(
    boxes5: np.ndarray,
    cfg: ParentChildPostprocessConfig | None = None,
) -> np.ndarray:
    """
    Combined postprocess:

    1) original parent-child logic
    2) merged-parent removal over multiple children
    3) single-child oversized parent removal
    4) partial-duplicate small box removal
    5) edge hallucination removal
    """
    if cfg is None:
        cfg = ParentChildPostprocessConfig()

    boxes5 = np.asarray(boxes5, dtype=np.float32).reshape(-1, 5)
    if boxes5.size == 0 or boxes5.shape[0] <= 1:
        return boxes5

    cur = boxes5.copy()

    for _ in range(cfg.max_iter):
        n = cur.shape[0]
        if n <= 1:
            break

        remove = np.zeros((n,), dtype=bool)
        changed = False

        areas = np.asarray([area_xyxy(cur[i, :4]) for i in range(n)], dtype=np.float32)
        order = np.argsort(-areas)  # check big boxes first

        # --------------------------------
        # A. parent-child / merged / single-child-parent
        # --------------------------------
        for parent_idx in order:
            if remove[parent_idx]:
                continue

            children = _find_children(cur, parent_idx, cfg)
            children = [c for c in children if not remove[c]]

            # single-child oversized parent removal
            if len(children) == 1:
                remove_parent, reason = _should_remove_parent_single_child_case(
                    cur, parent_idx, cfg
                )
                if remove_parent:
                    remove[parent_idx] = True
                    changed = True
                    if cfg.verbose:
                        print(f"[parent remove: single-child] parent={parent_idx}, {reason}")
                    continue

            if len(children) < cfg.min_children:
                continue

            max_child_ov = _max_child_overlap(cur, children)

            # merged-parent over multiple children
            remove_parent, reason = _should_remove_parent_as_merged(
                cur, parent_idx, children, cfg
            )
            if remove_parent:
                remove[parent_idx] = True
                changed = True
                if cfg.verbose:
                    print(f"[parent remove: merged] parent={parent_idx}, children={children}, {reason}")
                continue

            # duplicated split case
            if max_child_ov >= cfg.child_overlap_thr:
                for c in children:
                    remove[c] = True
                changed = True
                if cfg.verbose:
                    print(
                        f"[parent keep: split-dup] parent={parent_idx}, "
                        f"children={children}, max_child_ov={max_child_ov:.3f}"
                    )
            else:
                remove[parent_idx] = True
                changed = True
                if cfg.verbose:
                    print(
                        f"[parent remove: default] parent={parent_idx}, "
                        f"children={children}, max_child_ov={max_child_ov:.3f}"
                    )

        if np.any(remove):
            cur = cur[~remove]
            if cur.shape[0] <= 1:
                break

        # --------------------------------
        # B. partial duplicate removal
        # --------------------------------
        stats = _global_stats(cur)
        partial_dup_remove = _find_partial_duplicate_indices(cur, cfg, stats)
        if partial_dup_remove:
            keep_mask = np.ones((cur.shape[0],), dtype=bool)
            for idx in partial_dup_remove:
                keep_mask[idx] = False
            cur = cur[keep_mask]
            changed = True
            if cfg.verbose:
                print(f"[partial-dup remove] {sorted(partial_dup_remove)}")

        if cur.shape[0] <= 1:
            break

        # --------------------------------
        # C. edge hallucination removal
        # --------------------------------
        stats = _global_stats(cur)
        edge_remove = _find_edge_hallucination_indices(cur, cfg, stats)
        if edge_remove:
            keep_mask = np.ones((cur.shape[0],), dtype=bool)
            for idx in edge_remove:
                keep_mask[idx] = False
            cur = cur[keep_mask]
            changed = True
            if cfg.verbose:
                print(f"[edge remove] {sorted(edge_remove)}")

        if not changed:
            break

    if cur.shape[0] > 0:
        order = np.argsort(-cur[:, 4])
        cur = cur[order]

    return cur


def postprocess_boxes(boxes: np.ndarray, scores: np.ndarray, width: int, height: int):
    """Apply the rules to the predicted boxes of one image (original pixel coordinates).

    boxes: (N, 4) x1, y1, x2, y2; scores: (N,). Returns the kept (boxes, scores).
    """
    boxes5 = np.concatenate(
        [np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
         np.asarray(scores, dtype=np.float32).reshape(-1, 1)], axis=1)
    cfg = ParentChildPostprocessConfig(image_width=width, image_height=height)
    out = filter_boxes_parent_child(boxes5, cfg)
    return out[:, :4], out[:, 4]
