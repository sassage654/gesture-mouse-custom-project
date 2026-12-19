"""Translate a single tracked hand into debounced, normalized mouse actions."""

from dataclasses import dataclass
from math import isfinite


SCROLL_STEPS = {"like": 1, "dislike": -1}
GESTURES = frozenset(("palm", "fist", *SCROLL_STEPS))
MAX_FRAME_GAP = 0.4
DEFAULT_SCROLL_RATE = 4.0
MIN_SCROLL_RATE = 1.0
MAX_SCROLL_RATE = 30.0
DEFAULT_SCROLL_STEPS = 1
MAX_SCROLL_STEPS = 10
MOTION_DEADZONE = 0.004
CAMERA_MARGIN = 0.15


@dataclass(frozen=True)
class Detection:
    gesture: str
    x: float
    y: float


@dataclass(frozen=True)
class Action:
    kind: str
    x: float = 0.0
    y: float = 0.0
    steps: int = 0


class GestureController:
    """Maintain gesture dwell, click release, cursor filtering, and scroll timing."""

    def __init__(
        self,
        hold_seconds=0.15,
        move_alpha=0.25,
        scroll_rate=DEFAULT_SCROLL_RATE,
        scroll_steps=DEFAULT_SCROLL_STEPS,
    ):
        if not isfinite(hold_seconds) or hold_seconds <= 0:
            raise ValueError("Gesture hold time must be positive.")
        if not 0 < move_alpha <= 1:
            raise ValueError("Cursor smoothing alpha must be between 0 and 1.")
        if not MIN_SCROLL_RATE <= scroll_rate <= MAX_SCROLL_RATE:
            raise ValueError(f"Scroll rate must be between {MIN_SCROLL_RATE:g} and {MAX_SCROLL_RATE:g} events per second.")
        if not isinstance(scroll_steps, int) or not 1 <= scroll_steps <= MAX_SCROLL_STEPS:
            raise ValueError(f"Scroll steps must be an integer between 1 and {MAX_SCROLL_STEPS}.")
        self.hold_seconds = hold_seconds
        self.move_alpha = move_alpha
        self.scroll_rate = scroll_rate
        self.scroll_steps = scroll_steps
        self.reset()

    def reset(self):
        self._clear_candidate()
        self._last_update = None
        self._last_scroll_at = None
        self._click_ready = False
        self._smoothed_position = None
        self._sent_position = None

    def _clear_candidate(self):
        self.state = "neutral"
        self._candidate = None
        self._activation_at = None

    def update(self, detection: Detection | None, now: float) -> Action | None:
        """Process one frame using a monotonic acquisition timestamp in seconds."""
        if not isfinite(now):
            self._clear_candidate()
            self._last_update = None
            self._last_scroll_at = None
            return None

        elapsed = 0.0 if self._last_update is None else now - self._last_update
        self._last_update = now
        if elapsed < 0 or elapsed > MAX_FRAME_GAP:
            self._clear_candidate()
        if elapsed < 0:
            self._last_scroll_at = None

        if (
            detection is None
            or detection.gesture not in GESTURES
            or not (0 <= detection.x <= 1 and 0 <= detection.y <= 1)
        ):
            # Losing the track releases motion, but never re-arms a click.
            self._clear_candidate()
            return None

        gesture = detection.gesture
        if gesture in SCROLL_STEPS:
            # Tucking in the thumb can resemble a fist, even before scrolling starts.
            self._click_ready = False
        if gesture != self._candidate:
            self._candidate = gesture
            self._activation_at = now + self.hold_seconds
            self.state = "pending"

        if now < self._activation_at:
            return None

        entering = self.state != gesture
        self.state = gesture
        if gesture == "fist":
            if entering and self._click_ready:
                self._click_ready = False
                return Action("click")
            return None

        if gesture == "palm":
            self._click_ready = True
            return self._move(detection, elapsed)

        return self._scroll(SCROLL_STEPS[gesture], now)

    def _move(self, detection, elapsed):
        span = 1.0 - 2.0 * CAMERA_MARGIN
        target = tuple(
            min(1.0, max(0.0, (position - CAMERA_MARGIN) / span))
            for position in (detection.x, detection.y)
        )
        if self._smoothed_position is None:
            self._smoothed_position = target
        else:
            alpha = 1.0 - (1.0 - self.move_alpha) ** (30.0 * elapsed)
            self._smoothed_position = tuple(
                before + alpha * (after - before)
                for before, after in zip(self._smoothed_position, target)
            )

        if self._sent_position is None or any(
            abs(after - before) >= MOTION_DEADZONE
            for before, after in zip(self._sent_position, self._smoothed_position)
        ):
            self._sent_position = self._smoothed_position
            return Action("move", *self._sent_position)
        return None

    def _scroll(self, steps, now):
        # Keep the cooldown through brief tracking losses and direction changes.
        if self._last_scroll_at is not None and now < self._last_scroll_at + 1.0 / self.scroll_rate:
            return None

        self._last_scroll_at = now
        return Action("scroll", steps=steps * self.scroll_steps)
