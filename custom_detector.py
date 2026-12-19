"""A lightweight, independently implemented one-stage hand detector in PyTorch."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, nms


CLASSES = ("palm", "fist", "like", "dislike")
STRIDES = (8, 16, 32)
REGRESSION_RANGES = ((0, 48), (48, 96), (96, math.inf))
CENTER_RADIUS = 1.5
PRE_NMS_LIMIT = 600


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel=3, stride=1, groups=1):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class PartialStage(nn.Module):
    """Send only half of the channels through a spatial residual block."""

    def __init__(self, in_channels, width):
        super().__init__()
        self.down = ConvBlock(in_channels, width, stride=2)
        half = width // 2
        self.spatial = ConvBlock(half, half, groups=half)
        self.mix = ConvBlock(half, half, kernel=1)
        self.fuse = ConvBlock(width, width, kernel=1)

    def forward(self, features):
        skip, spatial = self.down(features).chunk(2, dim=1)
        spatial = spatial + self.mix(self.spatial(spatial))
        return self.fuse(torch.cat((skip, spatial), dim=1))


class PooledContext(nn.Module):
    """Fuse three progressively larger pooling neighborhoods at a fixed resolution."""

    def __init__(self, width):
        super().__init__()
        self.reduce = ConvBlock(width, width // 2, kernel=1)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.fuse = ConvBlock(width * 2, width, kernel=1)

    def forward(self, features):
        small = self.reduce(features)
        medium = self.pool(small)
        large = self.pool(medium)
        largest = self.pool(large)
        return self.fuse(torch.cat((small, medium, large, largest), dim=1))


class HandDetector(nn.Module):
    """Predict gesture logits, four edge distances, and centerness at each level."""

    def __init__(self, use_detail=True):
        super().__init__()
        self.use_detail = use_detail
        self.stem = ConvBlock(3, 16, stride=2)
        self.stage2 = PartialStage(16, 24)
        self.stage3 = PartialStage(24, 40)
        self.stage4 = PartialStage(40, 64)
        self.stage5 = PartialStage(64, 96)
        self.context = PooledContext(96)

        width = 48
        self.lateral3 = ConvBlock(40, width, kernel=1)
        self.lateral4 = ConvBlock(64, width, kernel=1)
        self.lateral5 = ConvBlock(96, width, kernel=1)
        self.refine3 = ConvBlock(width, width)
        self.refine4 = ConvBlock(width, width)
        self.down_to4 = ConvBlock(width, width, stride=2)
        self.down_to5 = ConvBlock(width, width, stride=2)

        self.class_features = ConvBlock(width, width)
        self.box_features = ConvBlock(width, width)
        self.classification = nn.Conv2d(width, len(CLASSES), kernel_size=1)
        self.distances = nn.Conv2d(width, 4, kernel_size=1)
        self.centerness = nn.Conv2d(width, 1, kernel_size=1)
        nn.init.constant_(self.classification.bias, math.log(0.01 / 0.99))
        nn.init.constant_(self.distances.bias, 2.0)

        if use_detail:
            self.detail = ConvBlock(24 * 4, width, kernel=1)
            self.detail_gate = nn.Parameter(torch.full((1, width, 1, 1), -2.0))

    def forward(self, images):
        shallow = self.stage2(self.stem(images))
        backbone3 = self.stage3(shallow)
        backbone4 = self.stage4(backbone3)
        backbone5 = self.context(self.stage5(backbone4))

        p5 = self.lateral5(backbone5)
        p4 = self.refine4(self.lateral4(backbone4) + F.interpolate(p5, scale_factor=2))
        p3 = self.lateral3(backbone3) + F.interpolate(p4, scale_factor=2)
        if self.use_detail:
            detail = self.detail(F.pixel_unshuffle(shallow, downscale_factor=2))
            p3 = p3 + self.detail_gate.sigmoid().to(detail.dtype) * detail
        p3 = self.refine3(p3)
        p4 = p4 + self.down_to4(p3)
        p5 = p5 + self.down_to5(p4)

        outputs = []
        for level in (p3, p4, p5):
            local = self.box_features(level)
            outputs.append(
                (self.classification(self.class_features(level)), self.distances(local), self.centerness(local))
            )
        return tuple(outputs)


def _flatten(outputs):
    locations = []
    sizes = []
    class_logits = []
    edge_distances = []
    center_logits = []
    for (classification, edges, center), stride in zip(outputs, STRIDES, strict=True):
        height, width = classification.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=classification.device, dtype=torch.float32),
            torch.arange(width, device=classification.device, dtype=torch.float32),
            indexing="ij",
        )
        locations.append((torch.stack((xx, yy), dim=-1).reshape(-1, 2) + 0.5) * stride)
        sizes.append(torch.full_like(xx.reshape(-1), stride))
        class_logits.append(classification.flatten(2).transpose(1, 2).float())
        edge_distances.append(F.softplus(edges.flatten(2).transpose(1, 2).float()) * stride)
        center_logits.append(center.flatten(1).float())

    return (
        torch.cat(locations),
        torch.cat(sizes),
        torch.cat(class_logits, dim=1),
        torch.cat(edge_distances, dim=1),
        torch.cat(center_logits, dim=1),
    )


def _match(locations, strides, boxes, labels):
    """Match a point to the smallest eligible hand box on its feature level."""
    # One extra sentinel preserves valid tensor shapes even for all-background batches.
    boxes = nn.utils.rnn.pad_sequence(boxes, batch_first=True)
    labels = nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-1)
    boxes = F.pad(boxes, (0, 0, 0, 1)).to(device=locations.device, dtype=torch.float32, non_blocking=True)
    labels = F.pad(labels, (0, 1), value=-1).to(device=locations.device, non_blocking=True)
    x, y = locations.unbind(dim=-1)
    left, top, right, bottom = boxes[:, None, :, :].unbind(dim=-1)
    distances = torch.stack((x[None, :, None] - left, y[None, :, None] - top,
                             right - x[None, :, None], bottom - y[None, :, None]), dim=-1)
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    radius = strides[:, None] * CENTER_RADIUS
    centered = (
        ((x[:, None] - center_x).abs() <= radius)
        & ((y[:, None] - center_y).abs() <= radius)
    )
    maximum = distances.amax(dim=-1)
    level_ids = torch.searchsorted(strides.new_tensor(STRIDES), strides)
    low, high = strides.new_tensor(REGRESSION_RANGES)[level_ids].unbind(dim=1)
    eligible = (
        (labels[:, None, :] >= 0) & centered & (distances.amin(dim=-1) > 0)
        & (maximum >= low[:, None]) & (maximum < high[:, None])
    )
    area = (right - left) * (bottom - top)
    matched_area, index = area.masked_fill(~eligible, math.inf).min(dim=-1)
    matched_labels = labels.gather(dim=1, index=index)
    matched_labels = matched_labels.masked_fill(~matched_area.isfinite(), -1)
    matched_edges = distances.gather(dim=2, index=index[:, :, None, None].expand(-1, -1, 1, 4)).squeeze(2)
    return matched_labels, matched_edges.clamp_min(0)


def _giou_loss(predicted, target):
    """Compute GIoU on boxes represented by edges relative to a common point."""
    smaller = torch.minimum(predicted, target)
    larger = torch.maximum(predicted, target)

    def area(edges):
        left, top, right, bottom = edges.unbind(dim=-1)
        return (left + right) * (top + bottom)

    intersection = area(smaller)
    union = area(predicted) + area(target) - intersection
    enclosing = area(larger)
    return 1.0 - intersection / union.clamp_min(1e-6) + (enclosing - union) / enclosing.clamp_min(1e-6)


def detection_loss(outputs, boxes, labels):
    """Combine focal classification, centerness BCE, and weighted GIoU."""
    points, strides, logits, predicted_edges, center_logits = _flatten(outputs)
    matched, target_edges = _match(points, strides, boxes, labels)
    positive = matched >= 0
    normalizer = positive.sum().clamp_min(1)
    class_ids = torch.arange(len(CLASSES), device=matched.device)
    class_target = (matched[:, :, None] == class_ids).to(logits.dtype)
    probability = logits.sigmoid()
    wrong_probability = torch.where(class_target.bool(), 1.0 - probability, probability)
    balance = torch.where(class_target.bool(), 0.25, 0.75)
    focal = balance * wrong_probability.square() * F.binary_cross_entropy_with_logits(
        logits, class_target, reduction="none"
    )
    classification = focal.sum() / normalizer

    left, top, right, bottom = target_edges.unbind(dim=-1)
    horizontal = torch.minimum(left, right) / torch.maximum(left, right).clamp_min(1e-6)
    vertical = torch.minimum(top, bottom) / torch.maximum(top, bottom).clamp_min(1e-6)
    centerness_target = (horizontal * vertical).sqrt()
    centerness = (F.binary_cross_entropy_with_logits(
        center_logits, centerness_target, reduction="none"
    ) * positive).sum() / normalizer

    weights = centerness_target * positive
    regression = (_giou_loss(predicted_edges, target_edges) * weights).sum() / weights.sum().clamp_min(1)
    return classification + centerness + 2.0 * regression


@torch.inference_mode()
def decode_detections(outputs, image_size, confidence, iou=0.45, max_det=100, agnostic=False):
    """Return tensors of [x1, y1, x2, y2, score, class] in input pixel coordinates."""
    points, _, logits, edges, centers = _flatten(outputs)
    scores = (logits.sigmoid() * centers.sigmoid().unsqueeze(-1)).sqrt()
    coords = torch.cat((points - edges[..., :2], points + edges[..., 2:]), dim=-1)
    coords = coords.clamp(0, image_size)
    detections = []
    for image_scores, image_boxes in zip(scores, coords, strict=True):
        values, indices = image_scores.flatten().topk(min(PRE_NMS_LIMIT, image_scores.numel()))
        selected = values >= confidence
        values, indices = values[selected], indices[selected]
        boxes = image_boxes[indices // len(CLASSES)]
        classes = indices % len(CLASSES)
        keep = nms(boxes, values, iou) if agnostic else batched_nms(boxes, values, classes, iou)
        keep = keep[:max_det]
        detections.append(torch.cat((boxes[keep], values[keep, None], classes[keep, None]), dim=1))
    return detections
