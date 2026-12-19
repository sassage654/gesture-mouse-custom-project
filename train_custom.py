#!/usr/bin/env python3
"""Train and evaluate the standalone PyTorch hand detector."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from custom_detector import CLASSES, HandDetector, decode_detections, detection_loss
from custom_metrics import evaluate_detections


ROOT = Path(__file__).resolve().parent


class GestureDataset(Dataset):
    def __init__(self, root, split, image_size, augment=False):
        self.image_size = image_size
        self.augment = augment
        self.samples = []
        for image in sorted((root / "images" / split).glob("*.jpg")):
            label_path = root / "labels" / split / f"{image.stem}.txt"
            boxes = []
            classes = []
            for line in label_path.read_text().splitlines():
                if not line.strip():
                    continue
                class_id, cx, cy, width, height = map(float, line.split())
                if class_id not in range(len(CLASSES)) or not all(map(math.isfinite, (cx, cy, width, height))):
                    raise ValueError(f"Invalid box annotation in {label_path}")
                x1 = max(0.0, cx - width / 2)
                y1 = max(0.0, cy - height / 2)
                x2 = min(1.0, cx + width / 2)
                y2 = min(1.0, cy + height / 2)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Empty box annotation in {label_path}")
                boxes.append((x1, y1, x2, y2))
                classes.append(int(class_id))
            self.samples.append((image, torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                 torch.tensor(classes, dtype=torch.long)))
        if not self.samples:
            raise ValueError(f"No JPEG images in split {split!r} under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, boxes, labels = self.samples[index]
        frame = cv2.imread(str(path))
        if frame is None:
            raise OSError(f"Unable to read {path}")
        image = cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if self.augment and random.random() < 0.5:
            image = cv2.flip(image, 1)
            boxes = boxes.clone()
            boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1), boxes * self.image_size, labels


def collate(samples):
    images, boxes, classes = zip(*samples)
    return torch.stack(images), boxes, classes


def loader_for(dataset, args, shuffle, seed):
    return DataLoader(dataset, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
                      collate_fn=collate, pin_memory=args.device.startswith("cuda"),
                      generator=torch.Generator().manual_seed(seed))


def prepare_images(images, device):
    return images.to(device, dtype=torch.float32, non_blocking=True,
                     memory_format=torch.channels_last).div_(255)


@torch.inference_mode()
def evaluate(model, loader, device, image_size, confidence, include_small_subset=False):
    model.eval()
    detections = []
    boxes = []
    classes = []
    for batch, batch_boxes, batch_classes in loader:
        outputs = model(prepare_images(batch, device))
        filtered = decode_detections(outputs, image_size, confidence=0.01, iou=0.50, max_det=50)
        detections.extend(detection.cpu() for detection in filtered)
        boxes.extend(batch_boxes)
        classes.extend(batch_classes)
    results = evaluate_detections(detections, boxes, classes, CLASSES, confidence=confidence)
    results.update({"images": len(loader.dataset), "confidence": confidence, "image_size": image_size})
    if include_small_subset:
        # Use whole positive images whose annotated boxes all fit the area cutoff.
        max_area = (image_size / 8) ** 2
        indices = [index for index, targets in enumerate(boxes)
                   if len(targets) and ((targets[:, 2:] - targets[:, :2]).prod(dim=1) <= max_area).all()]
        if indices:
            subset = evaluate_detections([detections[index] for index in indices],
                                         [boxes[index] for index in indices],
                                         [classes[index] for index in indices], CLASSES, confidence=confidence)
            results["small_box_subset"] = {"images": len(indices), "max_area_px2": max_area, **subset}
    return results


def train_epoch(model, loader, optimizer, device):
    model.train()
    running_loss = 0.0
    for batch, boxes, labels in loader:
        images = prepare_images(batch, device)
        # Batch-level brightness variation leaves the bounding boxes intact.
        images.mul_(random.uniform(0.8, 1.2)).clamp_(0, 1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(images)
        loss = detection_loss(outputs, boxes, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        running_loss += loss.detach().item() * len(batch)
    return running_loss / len(loader.dataset)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def make_model(use_detail, device, seed):
    torch.manual_seed(seed)
    return HandDetector(use_detail=use_detail).to(device=device, memory_format=torch.channels_last)


def train(args, device):
    run = args.run_dir
    use_detail = not args.no_detail
    config = {"image_size": args.image_size, "use_detail": use_detail, "seed": args.seed,
              "batch": args.batch, "epochs": args.epochs, "lr": args.lr,
              "data": str(args.data.resolve()), "device": str(device),
              "confidence": args.confidence}
    start = 0
    history = []
    best_ap = -1.0
    model = make_model(use_detail, device, args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 20)
    if args.resume:
        previous = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if previous["config"] != config:
            raise ValueError("Resume requires the previous training configuration")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        start, history, best_ap = previous["epoch"], previous["history"], previous["best_ap"]
    else:
        run.mkdir(parents=True, exist_ok=False)

    training = GestureDataset(args.data, "train", args.image_size, augment=True)
    validation = GestureDataset(args.data, "val", args.image_size)
    validation_loader = loader_for(validation, args, False, args.seed)
    params = sum(parameter.numel() for parameter in model.parameters())
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{hardware}, {params:,} parameters, {len(training)} train / {len(validation)} validation images, "
          f"detail fusion {'enabled' if use_detail else 'disabled'}", flush=True)
    end = min(args.epochs, start + args.stop_after) if args.stop_after else args.epochs
    for index in range(start, end):
        tick = time.monotonic()
        random.seed(args.seed + index)
        loss = train_epoch(model, loader_for(training, args, True, args.seed + index), optimizer, device)
        scheduler.step()
        results = evaluate(model, validation_loader, device, args.image_size, args.confidence)
        epoch = index + 1
        record = {"epoch": epoch, "loss": loss, "seconds": round(time.monotonic() - tick, 2), **results}
        history.append(record)
        checkpoint = {"model": model.state_dict(), "classes": list(CLASSES), "image_size": args.image_size,
                      "use_detail": use_detail, "epoch": epoch, "validation": results, "parameters": params}
        if results["map50_95"] > best_ap:
            best_ap = results["map50_95"]
            save_checkpoint(run / "best.pt", checkpoint)
        save_checkpoint(run / "last.pt", {**checkpoint, "config": config, "history": history,
                                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                           "best_ap": best_ap})
        save_json(run / "training.json", {"config": config, "hardware": hardware, "parameters": params,
                                           "torch": str(torch.__version__), "history": history})
        print(f"epoch {epoch}/{args.epochs} loss={loss:.4f} val mAP50={results['map50']:.4f} "
              f"mAP50-95={results['map50_95']:.4f} ({record['seconds']:.1f}s)", flush=True)


def evaluate_checkpoint(args, device):
    checkpoint = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("Checkpoint class order differs from the dataset class order")
    model = make_model(checkpoint["use_detail"], device, args.seed)
    model.load_state_dict(checkpoint["model"])
    size = checkpoint["image_size"]
    dataset = GestureDataset(args.data, args.evaluate, size)
    results = evaluate(model, loader_for(dataset, args, False, args.seed), device, size, args.confidence,
                       include_small_subset=args.evaluate == "test")
    results.update({"split": args.evaluate, "checkpoint_epoch": checkpoint["epoch"],
                    "use_detail": checkpoint["use_detail"], "parameters": checkpoint["parameters"]})
    output = args.run_dir / f"{args.evaluate}_metrics.json"
    save_json(output, results)
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/directional/gesture")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/custom_detector")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, help="data workers, default 4 for training or 0 for evaluation")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--no-detail", action="store_true", help="disable the P2 detail branch for ablation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", choices=("val", "test"))
    parser.add_argument("--stop-after", type=int, help="maximum number of new epochs to run in this invocation")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 0 if args.evaluate else 4
    if args.image_size < 64 or args.image_size % 32 or min(args.batch, args.epochs) < 1 or args.workers < 0:
        parser.error("image size must be a multiple of 32 (at least 64), epochs and batch positive, workers nonnegative")
    if (args.stop_after is not None and args.stop_after < 1) or not (0.01 <= args.confidence <= 1):
        parser.error("stop-after must be positive and confidence must be in [0.01, 1]")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if args.evaluate:
        evaluate_checkpoint(args, device)
    else:
        train(args, device)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
