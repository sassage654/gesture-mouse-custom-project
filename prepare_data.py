#!/usr/bin/env python3
"""Convert a HaGRID 30k ZIP to subject-disjoint YOLO datasets."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path, PurePosixPath
import random
import shutil
import tempfile
from zipfile import ZipFile


CLASSES = ("palm", "fist", "two_up")
NEGATIVE_SOURCES = ("like", "peace", "stop")
DIRECTIONAL_CLASSES = ("palm", "fist", "like", "dislike")
DIRECTIONAL_NEGATIVES = ("two_up", "peace", "stop")
SPLITS = ("train", "val", "test")
PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Sample:
    member: str
    image_id: str
    source_class: str
    user_id: str
    boxes: tuple[tuple[int, float, float, float, float], ...]

    @property
    def name(self):
        return f"{self.source_class}_{self.image_id}"


def convert_box(class_id, box):
    x, y, width, height = map(float, box)
    if not all(map(math.isfinite, (x, y, width, height))):
        raise ValueError(f"Non-finite bounding box {box}")
    left = max(0.0, x)
    top = max(0.0, y)
    right = min(1.0, x + width)
    bottom = min(1.0, y + height)
    if left >= right or top >= bottom:
        raise ValueError(f"Bounding box has no positive area in the image: {box}")
    return class_id, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def read_samples(archive, classes=CLASSES, negative_sources=NEGATIVE_SOURCES):
    annotation_files = {}
    image_files = defaultdict(dict)
    class_ids = {name: index for index, name in enumerate(classes)}
    source_classes = classes + negative_sources
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.parent.name == "ann_train_val" and path.suffix == ".json":
            annotation_files[path.stem] = member
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            source = path.parent.name.removeprefix("train_val_")
            if source in source_classes and path.parent.parent.name == "hagrid_30k":
                image_files[source][path.stem] = member

    samples = []
    image_ids = set()
    for source in source_classes:
        if source not in annotation_files or not image_files[source]:
            if source in classes:
                raise ValueError(f"Archive has no annotation file or images for {source}")
            continue
        with archive.open(annotation_files[source]) as stream:
            annotations = json.load(stream)
        for image_id, member in sorted(image_files[source].items()):
            try:
                annotation = annotations[image_id]
                user_id = annotation["user_id"]
                if not isinstance(user_id, str) or not user_id.strip():
                    raise ValueError("Missing subject ID")
                pairs = list(zip(annotation["labels"], annotation["bboxes"], strict=True))
                boxes = tuple(
                    convert_box(class_ids[label], box)
                    for label, box in pairs
                    if label in class_ids
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot convert annotation for {member}: {exc}") from exc

            if not boxes and source in classes:
                continue
            if image_id in image_ids:
                raise ValueError(f"Image appears in multiple source folders: {image_id}")
            image_ids.add(image_id)
            samples.append(Sample(member, image_id, source, user_id, boxes))
    return samples


def read_subject_splits(manifest):
    subject_splits = {}
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            subject, split = row.get("subject_id"), row.get("split")
            if not subject or split not in SPLITS:
                raise ValueError(f"Invalid subject split in {manifest}")
            if subject_splits.setdefault(subject, split) != split:
                raise ValueError(f"Subject {subject} has conflicting splits in {manifest}")
    if not subject_splits:
        raise ValueError(f"No subject splits found in {manifest}")
    return subject_splits


def split_samples(samples, seed, reference_splits=None):
    randomizer = random.Random(seed)
    split_for_user = dict(reference_splits or {})
    users = sorted({sample.user_id for sample in samples} - split_for_user.keys())
    randomizer.shuffle(users)
    train_end = round(0.8 * len(users))
    validation_end = round(0.9 * len(users))
    groups = (users[:train_end], users[train_end:validation_end], users[validation_end:])
    split_for_user.update({user: split for split, group in zip(SPLITS, groups) for user in group})
    positives = {split: [] for split in SPLITS}
    negatives = {split: [] for split in SPLITS}
    for sample in samples:
        buckets = positives if sample.boxes else negatives
        buckets[split_for_user[sample.user_id]].append(sample)

    datasets = {}
    for split in SPLITS:
        background = negatives[split]
        randomizer.shuffle(background)
        count = min(len(background), round(0.15 * len(positives[split])))
        datasets[split] = sorted(positives[split] + background[:count], key=lambda sample: sample.name)
    return datasets


def smoke_subset(datasets, seed):
    randomizer = random.Random(seed)
    smoke = {}
    for split, limit in (("train", 200), ("val", 60)):
        groups = defaultdict(list)
        for sample in datasets[split]:
            category = sample.boxes[0][0] if sample.boxes else "background"
            groups[category].append(sample)

        selected = []
        remaining = []
        quota = limit // len(groups)
        for group in groups.values():
            randomizer.shuffle(group)
            selected.extend(group[:quota])
            remaining.extend(group[quota:])
        selected.extend(randomizer.sample(remaining, min(len(remaining), limit - len(selected))))
        smoke[split] = sorted(selected, key=lambda sample: sample.name)
    return smoke


def summarize(datasets, classes=CLASSES):
    summary = {}
    subject_sets = {}
    for split, samples in datasets.items():
        subjects = {sample.user_id for sample in samples}
        counts = Counter(box[0] for sample in samples for box in sample.boxes)
        if any(counts[index] == 0 for index in range(len(classes))):
            raise ValueError(f"{split} lacks one or more target gesture classes")
        subject_sets[split] = subjects
        summary[split] = {
            "images": len(samples),
            "subjects": len(subjects),
            "background_images": sum(not sample.boxes for sample in samples),
            "boxes": {name: counts[index] for index, name in enumerate(classes)},
        }
    if sum(map(len, subject_sets.values())) != len(set.union(*subject_sets.values())):
        raise ValueError("Subjects overlap across splits")
    return summary


def write_dataset(staging_root, datasets, archive, source_root=None):
    for split, samples in datasets.items():
        images = staging_root / "images" / split
        labels = staging_root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for sample in samples:
            image_path = images / f"{sample.name}.jpg"
            label_path = labels / f"{sample.name}.txt"
            if source_root is None:
                with archive.open(sample.member) as source, image_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                label_path.write_text(
                    "".join(
                        f"{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n"
                        for class_id, x, y, w, h in sample.boxes
                    ),
                    encoding="utf-8",
                )
            else:
                image_path.hardlink_to(source_root / image_path.relative_to(staging_root))
                label_path.hardlink_to(source_root / label_path.relative_to(staging_root))
    with (staging_root / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "image", "subject_id", "archive_member", "class_ids"))
        for split, samples in datasets.items():
            for sample in samples:
                writer.writerow(
                    (
                        split,
                        f"{sample.name}.jpg",
                        sample.user_id,
                        sample.member,
                        " ".join(str(box[0]) for box in sample.boxes),
                    )
                )


def write_yaml(path, dataset_root, splits, classes=CLASSES):
    lines = [f"path: {json.dumps(str(dataset_root), ensure_ascii=False)}"]
    lines.extend(f"{split}: images/{split}" for split in splits)
    lines.append(f"names: {json.dumps(classes)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare(archive_path, data_dir, seed, classes=CLASSES, negative_sources=NEGATIVE_SOURCES, reference_manifest=None):
    output_names = ("gesture", "smoke", "gesture.yaml", "smoke.yaml")
    reference_splits = read_subject_splits(reference_manifest) if reference_manifest else None
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = [data_dir / name for name in output_names if (data_dir / name).exists()]
        if existing:
            raise FileExistsError(f"Output already exists: {', '.join(map(str, existing))}")

        with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(
            prefix=".prepare-", dir=data_dir
        ) as temp:
            staging = Path(temp)
            samples = read_samples(archive, classes, negative_sources)
            datasets = split_samples(samples, seed, reference_splits)
            summary = summarize(datasets, classes)
            smoke = smoke_subset(datasets, seed)
            smoke_summary = summarize(smoke, classes)
            gesture_root = staging / "gesture"
            smoke_root = staging / "smoke"
            write_dataset(gesture_root, datasets, archive)
            write_dataset(smoke_root, smoke, archive, source_root=gesture_root)
            for name, root, splits, counts in (
                ("gesture", gesture_root, datasets, summary),
                ("smoke", smoke_root, smoke, smoke_summary),
            ):
                (root / "summary.json").write_text(
                    json.dumps({"seed": seed, "split_counts": counts}, indent=2) + "\n",
                    encoding="utf-8",
                )
                write_yaml(staging / f"{name}.yaml", data_dir / name, splits, classes)

            published = []
            try:
                for name in output_names:
                    (staging / name).rename(data_dir / name)
                    published.append(name)
            except OSError:
                for name in reversed(published):
                    (data_dir / name).rename(staging / name)
                raise
    print(json.dumps({"gesture": summary, "smoke": smoke_summary}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=PROJECT_DIR / "data/raw/hagrid-sample-30k-384p.zip"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--profile", choices=("baseline", "directional"), default="baseline",
        help="directional adds the like and dislike gestures and retains baseline subject splits",
    )
    args = parser.parse_args()
    try:
        data_root = PROJECT_DIR / "data"
        if args.profile == "directional":
            prepare(
                args.archive, (args.data_dir or data_root / "directional").resolve(), args.seed,
                DIRECTIONAL_CLASSES, DIRECTIONAL_NEGATIVES, data_root / "gesture/manifest.csv",
            )
        else:
            prepare(args.archive, (args.data_dir or data_root).resolve(), args.seed)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
