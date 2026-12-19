#!/usr/bin/env python3
"""Control a desktop mouse with the trained four-gesture detector."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
import time

from gesture_control import (
    DEFAULT_SCROLL_RATE,
    DEFAULT_SCROLL_STEPS,
    GESTURES,
    MAX_SCROLL_RATE,
    MAX_SCROLL_STEPS,
    MIN_SCROLL_RATE,
    Detection,
    GestureController,
)


ROOT = Path(__file__).resolve().parent
WINDOW = "Gesture Mouse"
WINDOWS_WHEEL_DELTA = 120


@dataclass(frozen=True)
class HandBox:
    gesture: str
    confidence: float
    xyxy: tuple[int, int, int, int]

    def center(self, width, height):
        left, top, right, bottom = self.xyxy
        return Detection(self.gesture, (left + right) / (2 * width), (top + bottom) / (2 * height))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("yolo", "custom"), default="yolo", help="detector backend, default yolo")
    parser.add_argument("--weights", type=Path, help="trained four-class .pt model")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=0, help="local camera index, default 0")
    inputs.add_argument("--video", type=Path, help="local video file for simulated controls")
    parser.add_argument("--preview", action="store_true", help="simulate controls without touching the mouse")
    parser.add_argument("--headless", action="store_true", help="process --video and print action counts without a window")
    parser.add_argument("--device", default="cpu", help="inference device, default cpu")
    parser.add_argument("--imgsz", type=int, help="inference side length, defaults to 416 for YOLO or the custom checkpoint size")
    parser.add_argument("--confidence", type=float, help="minimum confidence, defaults to 0.65 for YOLO or 0.35 for custom")
    parser.add_argument("--hold-ms", type=float, default=150, help="minimum gesture hold time, default 150 ms")
    parser.add_argument(
        "--scroll-rate",
        type=float,
        default=DEFAULT_SCROLL_RATE,
        help=f"maximum wheel events per second while the gesture is held, default {DEFAULT_SCROLL_RATE:g}",
    )
    parser.add_argument(
        "--scroll-steps",
        type=int,
        default=DEFAULT_SCROLL_STEPS,
        help=f"wheel steps per scroll event, default {DEFAULT_SCROLL_STEPS}",
    )
    args = parser.parse_args()
    if args.detector == "yolo":
        if args.weights is None:
            packaged = ROOT / "best.pt"
            args.weights = packaged if packaged.is_file() else ROOT / "runs/directional_416/weights/best.pt"
        if args.imgsz is None:
            args.imgsz = 416
    elif args.weights is None:
        args.weights = ROOT / "runs/custom_detector/best.pt"
    if args.confidence is None:
        args.confidence = 0.65 if args.detector == "yolo" else 0.35
    if args.headless and args.video is None:
        parser.error("--headless requires --video")
    if args.camera < 0 or (args.imgsz is not None and (args.imgsz < 32 or args.imgsz % 32)):
        parser.error("use a nonnegative camera index and an image size divisible by 32")
    if not 0 < args.confidence <= 1 or not math.isfinite(args.hold_ms) or args.hold_ms <= 0:
        parser.error("confidence must be in (0, 1] and hold-ms must be finite and positive")
    if not MIN_SCROLL_RATE <= args.scroll_rate <= MAX_SCROLL_RATE:
        parser.error(f"--scroll-rate must be between {MIN_SCROLL_RATE:g} and {MAX_SCROLL_RATE:g}")
    if not 1 <= args.scroll_steps <= MAX_SCROLL_STEPS:
        parser.error(f"--scroll-steps must be between 1 and {MAX_SCROLL_STEPS}")
    return args


def open_mouse():
    if sys.platform.startswith("linux") and (
        not os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    ):
        raise RuntimeError("Mouse control needs a local X11 desktop on Linux. Use --preview to view detections.")
    try:
        import pyautogui
    except (ImportError, KeyError) as exc:
        raise RuntimeError("Cannot open the desktop mouse. Install the demo dependencies in a local desktop session.") from exc
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.01
    return pyautogui


def send_action(mouse, screen, action):
    if action.kind == "move":
        width, height = screen
        # Keep app-generated positions away from the physical mouse fail-safe corners.
        margin = 8
        mouse.moveTo(
            round(margin + action.x * (width - 1 - 2 * margin)),
            round(margin + action.y * (height - 1 - 2 * margin)),
        )
    elif action.kind == "click":
        mouse.click(button="left")
    elif action.kind == "scroll":
        # PyAutoGUI 0.9.54 forwards raw Win32 wheel units on Windows.
        unit = WINDOWS_WHEEL_DELTA if sys.platform == "win32" else 1
        mouse.scroll(action.steps * unit)


def detect(model, frame, args):
    result = model.predict(
        frame,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.confidence,
        iou=0.45,
        agnostic_nms=True,
        max_det=3,
        verbose=False,
    )[0]
    return [
        HandBox(model.names[int(class_id)], score, tuple(map(round, (left, top, right, bottom))))
        for left, top, right, bottom, score, class_id in result.boxes.data.cpu().tolist()
    ]


def load_custom_detector(args, cv2, torch):
    from custom_detector import CLASSES, HandDetector, decode_detections

    checkpoint = torch.load(args.weights.expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or tuple(checkpoint.get("classes", ())) != CLASSES:
        raise RuntimeError("Expected a custom detector checkpoint with palm, fist, like and dislike.")
    size = args.imgsz if args.imgsz is not None else checkpoint.get("image_size")
    if not isinstance(size, int) or size < 32 or size % 32:
        raise RuntimeError("The custom checkpoint must specify an image size divisible by 32.")

    device = torch.device(f"cuda:{args.device}" if args.device.isdecimal() else args.device)
    model = HandDetector(use_detail=checkpoint.get("use_detail", True))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    @torch.inference_mode()
    def predict(frame):
        height, width = frame.shape[:2]
        resized = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pixels = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        image = pixels.to(device=device, dtype=torch.float32).div_(255)
        detections = decode_detections(model(image), size, args.confidence, max_det=3, agnostic=True)[0]
        return [
            HandBox(
                CLASSES[int(class_id)],
                score,
                (round(left * width / size), round(top * height / size),
                 round(right * width / size), round(bottom * height / size)),
            )
            for left, top, right, bottom, score, class_id in detections.cpu().tolist()
        ]

    return predict


def draw(cv2, frame, boxes, status, state, fps, last_action, scroll_rate, scroll_steps):
    height, width = frame.shape[:2]
    if width < 640:
        frame = cv2.resize(frame, (640, round(height * 640 / width)))
    scale = frame.shape[1] / width
    header_height = 79
    frame = cv2.copyMakeBorder(frame, header_height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28, 32, 38))
    color = (35, 195, 255) if len(boxes) > 1 else (60, 225, 110)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for box in boxes:
        left, top, right, bottom = (round(point * scale) for point in box.xyxy)
        top += header_height
        bottom += header_height
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{box.gesture} {box.confidence:.0%}", (left, max(header_height + 18, top - 6)), font, 0.52, color, 2)

    hand_status = "multiple detections" if len(boxes) > 1 else (boxes[0].gesture if boxes else "no gesture")
    cv2.putText(frame, f"{status} | {hand_status} | {state} | {fps:.1f} FPS", (12, 23), font, 0.58, (240, 244, 250), 1)
    action_status = f"Last action: {last_action}  |  Scroll: {scroll_rate:g}/s x {scroll_steps}"
    cv2.putText(frame, action_status, (12, 46), font, 0.52, (235, 239, 247), 1)
    keys = "ESC/Q: Exit" if status == "SIMULATED" else "A: Enable mouse   SPACE: Pause   ESC/Q: Exit"
    cv2.putText(frame, keys, (12, 68), font, 0.49, (200, 209, 224), 1)
    cv2.imshow(WINDOW, frame)


def run(args):
    if not args.weights.expanduser().is_file():
        raise RuntimeError(f"Weights file not found: {args.weights}")
    video = args.video.expanduser() if args.video is not None else None
    if video is not None and not video.is_file():
        raise RuntimeError(f"Video file not found: {video}")
    if not args.headless and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise RuntimeError("A local X11 display is required for the camera window.")

    import cv2
    import torch

    cv2.setNumThreads(1)
    if args.device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.detector == "custom":
        predict = load_custom_detector(args, cv2, torch)
    else:
        from ultralytics import YOLO

        model = YOLO(str(args.weights.expanduser().resolve()))
        if model.task != "detect" or set(model.names.values()) != GESTURES:
            raise RuntimeError("Expected the updated four-class best.pt with palm, fist, like and dislike.")
        predict = partial(detect, model, args=args)

    simulate = args.preview or video is not None
    mouse = None if simulate else open_mouse()
    screen = mouse.size() if mouse is not None else None
    armed = False
    controller = GestureController(
        hold_seconds=args.hold_ms / 1000,
        scroll_rate=args.scroll_rate,
        scroll_steps=args.scroll_steps,
    )
    capture = cv2.VideoCapture(str(video) if video is not None else args.camera)
    frames = 0
    counts = Counter()
    last_action = "-"
    previous = None
    fps = 0.0
    window_created = False
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {video if video is not None else f'camera {args.camera}'}.")
        if video is None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        video_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(video_fps) or video_fps <= 0:
            video_fps = 30.0
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 720, 540)
            window_created = True

        while True:
            ok, frame = capture.read()
            if not ok:
                if video is None:
                    raise RuntimeError("Camera frames stopped. Mouse control has ended.")
                break
            captured_at = time.monotonic()
            frame = cv2.flip(frame, 1)
            boxes = predict(frame)
            height, width = frame.shape[:2]
            if armed:
                mouse_x, mouse_y = mouse.position()
                if 0 <= mouse_x <= 3 and 0 <= mouse_y <= 3:
                    print("Emergency stop: pointer reached the top-left corner.", flush=True)
                    break

            # Video uses the source time so the same gesture receives the same hold time on any CPU.
            now = frames / video_fps if video is not None else captured_at
            frames += 1
            target = boxes[0].center(width, height) if len(boxes) == 1 else None
            action = controller.update(target, now) if armed or simulate else None
            if action is not None:
                if armed:
                    try:
                        send_action(mouse, screen, action)
                    except mouse.FailSafeException:
                        print("Emergency stop: PyAutoGUI corner fail-safe.", flush=True)
                        break
                name = f"scroll_{'up' if action.steps > 0 else 'down'}" if action.kind == "scroll" else action.kind
                counts[name] += 1
                last_action = f"{name.replace('_', ' ')} ({counts[name]})"

            if args.headless:
                continue
            finished_at = time.monotonic()
            if previous is not None:
                fps = 0.85 * fps + 0.15 / max(0.001, finished_at - previous)
            previous = finished_at
            status = "SIMULATED" if simulate else ("MOUSE ENABLED" if armed else "PAUSED")
            draw(cv2, frame, boxes, status, controller.state, fps, last_action, args.scroll_rate, args.scroll_steps)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("a"), ord("A")) and mouse is not None and not armed:
                controller.reset()
                last_action = "-"
                armed = True
            elif key == ord(" ") and armed:
                controller.reset()
                armed = False
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        capture.release()
        if window_created:
            cv2.destroyAllWindows()

    if frames == 0:
        raise RuntimeError("No frames could be decoded from the video.")
    if args.headless:
        print(json.dumps({"frames": frames, "simulated_actions": counts}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        run(parse_args())
    except (ImportError, OSError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error
    except KeyboardInterrupt:
        print("\nDemo stopped.")
