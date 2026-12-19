"""Evaluate ranked hand detections with class-wise, one-to-one box matching."""

import numpy as np


IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)
RECALL_LEVELS = np.linspace(0.0, 1.0, 101)


def box_ious(detections, targets):
    left_top = np.maximum(detections[:, None, :2], targets[None, :, :2])
    right_bottom = np.minimum(detections[:, None, 2:], targets[None, :, 2:])
    intersection = np.maximum(right_bottom - left_top, 0).prod(axis=-1)
    detection_area = np.maximum(detections[:, 2:] - detections[:, :2], 0).prod(axis=-1)
    target_area = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=-1)
    union = detection_area[:, None] + target_area[None, :] - intersection
    return intersection / np.maximum(union, np.finfo(np.float32).eps)


def match_predictions(detections, targets):
    """Match score-sorted predictions for one class and image, at each IoU."""
    matches = np.zeros((len(detections), len(IOU_THRESHOLDS)), dtype=bool)
    if not len(targets):
        return matches

    overlaps = box_ious(detections, targets)
    available = np.ones((len(IOU_THRESHOLDS), len(targets)), dtype=bool)
    threshold_indices = np.arange(len(IOU_THRESHOLDS))
    for index, overlap in enumerate(overlaps):
        eligible = np.where(available, overlap, -1)
        best_target = eligible.argmax(axis=1)
        matched = eligible[threshold_indices, best_target] >= IOU_THRESHOLDS
        matches[index] = matched
        available[threshold_indices[matched], best_target[matched]] = False
    return matches


def average_precision(matches, target_count):
    if not len(matches) or not target_count:
        return np.zeros(len(IOU_THRESHOLDS))

    true_positives = matches.cumsum(axis=0)
    recall = true_positives / target_count
    precision = true_positives / np.arange(1, len(matches) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    envelope = np.vstack((envelope, np.zeros(len(IOU_THRESHOLDS))))
    return np.array([
        envelope[np.searchsorted(recall[:, column], RECALL_LEVELS), column].mean()
        for column in range(len(IOU_THRESHOLDS))
    ])


def evaluate_detections(predictions, boxes, labels, class_names, confidence=0.35):
    """Return 101-point mAP and micro P/R at the given score and IoU 0.50.

    Inputs contain one CPU tensor per image. Prediction rows are XYXY, score,
    and class index. Targets contain XYXY boxes and separate class indices.
    Classes with no targets are excluded from mAP, and their false positives
    still count toward overall precision.
    """
    images = [
        (det.detach().float().numpy(), target.detach().float().numpy(), label.detach().numpy())
        for det, target, label in zip(predictions, boxes, labels, strict=True)
    ]
    per_class = {}
    supported_ap = []
    all_predictions = all_true_positives = all_targets = 0

    for class_id, name in enumerate(class_names):
        scores, matches = [], []
        target_count = 0
        for detections, target_boxes, target_labels in images:
            targets = target_boxes[target_labels == class_id]
            target_count += len(targets)
            candidates = detections[detections[:, 5] == class_id]
            if len(candidates):
                candidates = candidates[np.argsort(-candidates[:, 4], kind="stable")]
                scores.append(candidates[:, 4])
                matches.append(match_predictions(candidates[:, :4], targets))

        if scores:
            ordered_scores = np.concatenate(scores)
            order = np.argsort(-ordered_scores, kind="stable")
            ordered_matches = np.concatenate(matches)[order]
            accepted = ordered_scores[order] >= confidence
            positive_count = int(accepted.sum())
            true_positives = int(ordered_matches[accepted, 0].sum())
        else:
            ordered_matches = np.empty((0, len(IOU_THRESHOLDS)), dtype=bool)
            positive_count = true_positives = 0

        ap = average_precision(ordered_matches, target_count)
        if target_count:
            supported_ap.append(ap)
        per_class[name] = {
            "map50": float(ap[0]),
            "map50_95": float(ap.mean()),
            "precision": true_positives / max(positive_count, 1),
            "recall": true_positives / max(target_count, 1),
        }
        all_predictions += positive_count
        all_true_positives += true_positives
        all_targets += target_count

    mean_ap = np.mean(supported_ap, axis=0) if supported_ap else np.zeros(len(IOU_THRESHOLDS))
    return {
        "map50": float(mean_ap[0]),
        "map50_95": float(mean_ap.mean()),
        "precision": all_true_positives / max(all_predictions, 1),
        "recall": all_true_positives / max(all_targets, 1),
        "per_class": per_class,
    }
