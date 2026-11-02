"""
Adaptive grasp control for the Inspire RH56 hand.

Implements the object-independent grip loop described in
``rh56_grasp_control_spec.md``: close slowly until each finger detects
contact, hold with a small initial force, and whenever the fingers start to
slip raise one common force level L (multiplicatively) up to an upper bound
F_max supplied by the caller (the vision side knows how fragile the object is).

Hardware facts this design leans on:

- ``FORCE_SET`` is a per-finger force threshold: the firmware stops a finger
  as soon as its measured force reaches it.  Setting ``FORCE_SET = L`` and
  commanding a closing angle target therefore gives "close until force L"
  without a software force loop, and the firmware acts as a hard cap even
  when this (10-20 Hz) loop is late.  Raising L and re-sending the angle
  target makes the fingers close further until the new level is reached.
- ``FORCE_ACT`` is a motor-current estimate.  Absolute values are unreliable,
  so every decision uses changes relative to a baseline captured in the same
  state, optionally after subtracting an angle-dependent no-load offset
  (``ForceOffsetLUT``, recorded by ``calibrate_force_offsets``).
- All sensing comes from ``HandForceMonitor`` samples, so slip is detected
  from force drop and finger position drift, not from vibration.

The controller runs in its own thread; the caller starts it once the arm has
brought the hand to the object, waits for ``wait_for_grip()`` and then lifts.
Monitoring continues (LIFT_MONITOR -> HOLD) until ``stop()`` is called or the
fingers are opened by someone else, which the controller detects and treats
as a release.
"""

import csv
import json
import logging
import math
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field, asdict, fields
from datetime import datetime
from enum import Enum
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .exceptions import InspireHandError
from .monitor import FINGER_NAMES, NUM_FINGERS, HandForceMonitor, HandSample

logger = logging.getLogger(__name__)


class GraspError(Exception):
    """The grasp could not proceed (hand not answering, no samples, ...)."""


class _GraspAbort(Exception):
    """Internal: stop() was requested."""


class GraspState(str, Enum):
    IDLE = "idle"
    PRESHAPE = "preshape"          # open / pre-shape, estimate the noise floor
    CLOSE = "close"                # approach + contact detection
    INITIAL_GRIP = "initial_grip"  # fingers settle at F_init, baselines taken
    LIFT_MONITOR = "lift_monitor"  # slip watch while lifting
    RETIGHTEN = "retighten"        # force level raised, waiting for fingers to settle
    HOLD = "hold"                  # stable grip, slip watch continues
    RELEASED = "released"
    FAILED = "failed"


# ----------------------------------------------------------------------------- parameters

@dataclass
class GraspParams:
    """Tuning parameters (see the table in rh56_grasp_control_spec.md).

    Angle vectors have 6 entries in FINGER_NAMES order (0 = closed,
    1000 = open).  Forces are in the hand's 0-1000 units.
    """
    hand: str = "right"
    active_fingers: Tuple[str, ...] = ("little", "ring", "middle", "index", "thumb_bend")
    preshape_angles: Tuple[int, ...] = (1000, 1000, 1000, 1000, 1000, 0)
    close_limit: Tuple[int, ...] = (300, 300, 300, 300, 300, 0)   # never close past this
    preshape_speed: int = 1000
    close_speed: int = 200                 # tune on the robot
    noise_window_sec: float = 0.5
    contact_sigma_k: float = 2.5
    contact_min_force: int = 30            # absolute floor for the contact threshold
    contact_confirm_samples: int = 2
    close_timeout_sec: float = 3.0
    min_contacts: int = 2                  # fewer contacted fingers -> grasp failed
    f_init: int = 150                      # tune on the robot
    f_max_default: int = 500               # used when the caller gives no F_max
    settle_time_sec: float = 0.4
    settle_angle_eps: int = 8
    smooth_samples: int = 4
    slip_drop_ratio: float = 0.85
    slip_drift_thresh: int = 40            # tune on the robot
    slip_confirm_samples: int = 3
    gain_up: float = 1.3
    stable_time_sec: float = 1.5
    release_open_thresh: int = 100         # fingers opened this much -> released by someone else
    open_on_failure: bool = True
    preshape_delay_sec: float = 7.5        # orchestration: time for the arm to reach the object
    grip_wait_timeout_sec: float = 10.0
    sample_timeout_sec: float = 2.0        # no monitor sample for this long -> error

    def __post_init__(self):
        self.active_fingers = tuple(self.active_fingers)
        self.preshape_angles = tuple(int(v) for v in self.preshape_angles)
        self.close_limit = tuple(int(v) for v in self.close_limit)
        self.validate()

    def validate(self) -> None:
        if self.hand not in ("left", "right"):
            raise ValueError(f"hand must be 'left' or 'right', got {self.hand!r}")
        unknown = [f for f in self.active_fingers if f not in FINGER_NAMES]
        if unknown:
            raise ValueError(f"unknown finger names {unknown}; expected {list(FINGER_NAMES)}")
        if not self.active_fingers:
            raise ValueError("active_fingers must not be empty")
        for name in ("preshape_angles", "close_limit"):
            vec = getattr(self, name)
            if len(vec) != NUM_FINGERS or not all(0 <= v <= 1000 for v in vec):
                raise ValueError(f"{name} must have {NUM_FINGERS} values in 0..1000")
        for name in ("preshape_speed", "close_speed", "f_init", "f_max_default", "contact_min_force"):
            v = getattr(self, name)
            if not 0 <= v <= 1000:
                raise ValueError(f"{name} must be in 0..1000")
        if self.f_init > self.f_max_default:
            raise ValueError("f_init must not exceed f_max_default")
        if not 0 < self.slip_drop_ratio < 1:
            raise ValueError("slip_drop_ratio must be in (0, 1)")
        if self.gain_up <= 1.0:
            raise ValueError("gain_up must be > 1")
        if self.min_contacts < 1 or self.min_contacts > len(self.active_fingers):
            raise ValueError("min_contacts must be between 1 and the number of active fingers")
        for name in ("noise_window_sec", "close_timeout_sec", "settle_time_sec", "stable_time_sec",
                     "grip_wait_timeout_sec", "sample_timeout_sec"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.smooth_samples < 1 or self.contact_confirm_samples < 1 or self.slip_confirm_samples < 1:
            raise ValueError("sample counts must be >= 1")

    def active_indices(self) -> List[int]:
        return [FINGER_NAMES.index(f) for f in self.active_fingers]

    @classmethod
    def from_dict(cls, data: Dict) -> "GraspParams":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if not k.startswith("_")}
        unknown = set(clean) - known
        if unknown:
            raise ValueError(f"unknown grasp parameters: {sorted(unknown)}")
        return cls(**clean)

    @classmethod
    def load(cls, path: str, profile: str = "default") -> "GraspParams":
        """Load ``profile`` from a JSON file of the form {"default": {...}, "bottle": {...}}.

        The named profile is merged on top of the "default" profile.
        """
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        if profile not in doc:
            raise KeyError(f"profile {profile!r} not found in {path}")
        merged: Dict = {}
        merged.update(doc.get("default", {}))
        merged.update(doc[profile])
        return cls.from_dict(merged)

    def as_dict(self) -> Dict:
        d = asdict(self)
        d["active_fingers"] = list(self.active_fingers)
        d["preshape_angles"] = list(self.preshape_angles)
        d["close_limit"] = list(self.close_limit)
        return d


# ----------------------------------------------------------------------------- no-load offset LUT

class ForceOffsetLUT:
    """Per-finger no-load force reading as a function of finger angle.

    Built by ``calibrate_force_offsets`` from a slow sweep without an object;
    ``correct()`` subtracts the interpolated offset so that motion/friction
    current does not look like contact.
    """

    def __init__(self, tables: Optional[Dict[int, Sequence[Tuple[float, float]]]] = None,
                 meta: Optional[Dict] = None):
        self._tables: Dict[int, List[Tuple[float, float]]] = {}
        for finger, pts in (tables or {}).items():
            pts = sorted((float(a), float(f)) for a, f in pts)
            if pts:
                self._tables[int(finger)] = pts
        self.meta = dict(meta or {})

    def __contains__(self, finger: int) -> bool:
        return finger in self._tables

    def fingers(self) -> List[int]:
        return sorted(self._tables)

    def offset(self, finger: int, angle: float) -> float:
        pts = self._tables.get(finger)
        if not pts:
            return 0.0
        if angle <= pts[0][0]:
            return pts[0][1]
        if angle >= pts[-1][0]:
            return pts[-1][1]
        for (a0, f0), (a1, f1) in zip(pts, pts[1:]):
            if a0 <= angle <= a1:
                if a1 == a0:
                    return f1
                return f0 + (f1 - f0) * (angle - a0) / (a1 - a0)
        return pts[-1][1]

    def correct(self, finger: int, angle: float, force: float) -> float:
        return force - self.offset(finger, angle)

    @classmethod
    def from_samples(cls, samples: Dict[int, Iterable[Tuple[float, float]]], bin_size: int = 25,
                     meta: Optional[Dict] = None) -> "ForceOffsetLUT":
        """Average (angle, force) samples per angle bin; linear interpolation in between."""
        tables: Dict[int, List[Tuple[float, float]]] = {}
        for finger, pts in samples.items():
            bins: Dict[int, List[float]] = {}
            for angle, force in pts:
                bins.setdefault(int(angle) // bin_size, []).append(float(force))
            table = [((b + 0.5) * bin_size, statistics.fmean(v)) for b, v in sorted(bins.items())]
            if table:
                tables[int(finger)] = table
        m = {"bin_size": bin_size}
        m.update(meta or {})
        return cls(tables, m)

    def as_dict(self) -> Dict:
        return {
            "meta": self.meta,
            "fingers": {str(i): {"angles": [a for a, _ in pts], "forces": [f for _, f in pts]}
                        for i, pts in self._tables.items()},
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ForceOffsetLUT":
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        tables = {int(i): list(zip(t["angles"], t["forces"])) for i, t in doc.get("fingers", {}).items()}
        return cls(tables, doc.get("meta"))


# ----------------------------------------------------------------------------- result

@dataclass
class GraspResult:
    success: bool                 # a grip was established (>= LIFT_MONITOR)
    status: str                   # grasped | no_contact | force_limit | released | aborted | error
    state: str
    message: str = ""
    contacted_fingers: List[str] = field(default_factory=list)
    force_level: int = 0
    f_max: int = 0
    retighten_count: int = 0
    duration_sec: float = 0.0
    events: List[Dict] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return asdict(self)


# ----------------------------------------------------------------------------- controller

class AdaptiveGraspController:
    """Contact-detect / slip-adapt grasp of one hand, driven by HandForceMonitor samples.

    Args:
        hand: InspireHand-like object (set_finger_angles, set_all_finger_speeds,
            set_all_finger_forces).
        monitor: running HandForceMonitor of the same hand (sensing source).
        params: GraspParams.
        f_max: upper force level for this object (defaults to params.f_max_default).
        offset_lut: optional ForceOffsetLUT for angle-dependent no-load correction.
        log_dir: if given, a per-grasp CSV with state, level, raw/corrected forces
            and angles is written there.
    """

    MAX_EVENTS = 300

    def __init__(self, hand, monitor: HandForceMonitor, params: GraspParams,
                 f_max: Optional[int] = None, name: str = "grasp",
                 offset_lut: Optional[ForceOffsetLUT] = None, log_dir: Optional[str] = None):
        self._hand = hand
        self._monitor = monitor
        self.params = params
        self.name = name
        self._lut = offset_lut
        self.log_dir = log_dir

        f_max = params.f_max_default if f_max is None else int(f_max)
        if not 1 <= f_max <= 1000:
            raise ValueError("f_max must be in 1..1000")
        self._f_max = f_max
        self._level = min(params.f_init, f_max)

        self._active = params.active_indices()
        self._lock = threading.RLock()
        self._state = GraspState.IDLE
        self._status = "idle"
        self._message = ""
        self._grip_established = False
        self._limit_reached = False
        self._contacted: Set[int] = set()
        self._contact_threshold: Dict[int, float] = {}
        self._noise: Dict[int, Tuple[float, float]] = {}
        self._baseline_force: Dict[int, float] = {}
        self._baseline_angle: Dict[int, float] = {}
        self._command_angles: List[int] = list(params.preshape_angles)
        self._retighten_count = 0
        self._events: List[Dict] = []
        self._samples: Deque[Tuple[HandSample, Tuple[float, ...]]] = deque(maxlen=400)
        self._last_corrected: Optional[Tuple[float, ...]] = None
        self._t0 = time.monotonic()
        self._t_end: Optional[float] = None

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._grip_event = threading.Event()
        self._done_event = threading.Event()

        self._csv_path: Optional[str] = None
        self._csv_file = None
        self._csv_writer = None

    # ------------------------------------------------------------------ public API

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("controller already started")
        if not self._monitor.is_running:
            raise GraspError("force monitor is not running")
        self._t0 = time.monotonic()
        self._open_csv()
        self._thread = threading.Thread(target=self._run, name=f"AdaptiveGrasp-{self.name}", daemon=True)
        self._thread.start()

    def stop(self, reason: str = "released", timeout: float = 3.0) -> None:
        """Stop monitoring.  The hand is left as it is; the caller opens it."""
        with self._lock:
            if self._done_event.is_set():
                return
            self._stop_reason = reason
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        if thread is None:
            # never started: no grip was ever established, so this is an abort
            self._finish(GraspState.RELEASED, "aborted", f"stopped before start ({reason})")

    def wait_for_grip(self, timeout: Optional[float] = None) -> GraspResult:
        """Block until the initial grip is established or the grasp failed."""
        self._grip_event.wait(timeout)
        return self.result()

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        return self._done_event.wait(timeout)

    @property
    def state(self) -> GraspState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_done(self) -> bool:
        return self._done_event.is_set()

    @property
    def force_level(self) -> int:
        return self._level

    @property
    def f_max(self) -> int:
        return self._f_max

    @property
    def contacted_fingers(self) -> List[str]:
        return [FINGER_NAMES[i] for i in sorted(self._contacted)]

    def result(self) -> GraspResult:
        with self._lock:
            end = self._t_end if self._t_end is not None else time.monotonic()
            return GraspResult(
                success=self._grip_established,
                status=self._status,
                state=self._state.value,
                message=self._message,
                contacted_fingers=self.contacted_fingers,
                force_level=self._level,
                f_max=self._f_max,
                retighten_count=self._retighten_count,
                duration_sec=end - self._t0,
                events=list(self._events),
            )

    def status(self) -> Dict:
        with self._lock:
            latest = self._samples[-1] if self._samples else None
            return {
                "name": self.name,
                "state": self._state.value,
                "status": self._status,
                "message": self._message,
                "running": self.is_running,
                "done": self._done_event.is_set(),
                "grip_established": self._grip_established,
                "limit_reached": self._limit_reached,
                "force_level": self._level,
                "f_max": self._f_max,
                "retighten_count": self._retighten_count,
                "contacted_fingers": self.contacted_fingers,
                "contact_threshold": {FINGER_NAMES[i]: round(v, 1) for i, v in self._contact_threshold.items()},
                "baseline_force": {FINGER_NAMES[i]: round(v, 1) for i, v in self._baseline_force.items()},
                "baseline_angle": {FINGER_NAMES[i]: round(v, 1) for i, v in self._baseline_angle.items()},
                "command_angles": list(self._command_angles),
                "last_forces_corrected": None if latest is None else [round(v, 1) for v in latest[1]],
                "last_angles": None if latest is None or latest[0].angles is None else list(latest[0].angles),
                "elapsed_sec": round((self._t_end or time.monotonic()) - self._t0, 2),
                "csv_path": self._csv_path,
                "events": list(self._events[-20:]),
            }

    # ------------------------------------------------------------------ thread body

    def _run(self) -> None:
        try:
            self._phase_preshape()
            contacted = self._phase_close()
            self._phase_initial_grip(contacted)
            self._phase_monitor()
        except _GraspAbort:
            reason = getattr(self, "_stop_reason", "released")
            status = reason if self._grip_established else "aborted"
            self._finish(GraspState.RELEASED, status, f"stopped ({reason})")
        except GraspError as exc:
            self._fail("error", str(exc))
        except InspireHandError as exc:
            self._fail("error", f"hand command failed: {exc}")
        except Exception as exc:  # defensive: never leave the caller waiting
            logger.exception("AdaptiveGrasp[%s]: unexpected error", self.name)
            self._fail("error", f"{type(exc).__name__}: {exc}")
        finally:
            if not self._done_event.is_set():
                self._finish(GraspState.RELEASED, "released", "monitor loop ended")
            self._close_csv()

    # -- phases -----------------------------------------------------------------

    def _phase_preshape(self) -> None:
        p = self.params
        self._set_state(GraspState.PRESHAPE, f"pre-shape, F_init={self._level}, F_max={self._f_max}")
        self._write(self._hand.set_all_finger_speeds, p.preshape_speed)
        self._write(self._hand.set_all_finger_forces, self._level)
        self._command(list(p.preshape_angles))

        # Noise floor of the corrected force while the fingers are open and still.
        window: Dict[int, List[float]] = {i: [] for i in self._active}
        deadline = time.monotonic() + p.noise_window_sec
        while time.monotonic() < deadline:
            _, corrected = self._next_sample()
            for i in self._active:
                window[i].append(corrected[i])
        for i in self._active:
            values = window[i]
            if len(values) < 2:
                raise GraspError("too few samples for the noise floor; is the force monitor running?")
            mean = statistics.fmean(values)
            std = statistics.pstdev(values)
            self._noise[i] = (mean, std)
            self._contact_threshold[i] = max(mean + p.contact_sigma_k * std, float(p.contact_min_force))
        self._event("noise floor " + ", ".join(
            f"{FINGER_NAMES[i]}={self._noise[i][0]:.1f}±{self._noise[i][1]:.1f}->thr {self._contact_threshold[i]:.0f}"
            for i in self._active))

    def _phase_close(self) -> Set[int]:
        p = self.params
        self._set_state(GraspState.CLOSE, f"closing at speed {p.close_speed} towards {list(p.close_limit)}")
        self._write(self._hand.set_all_finger_speeds, p.close_speed)
        vec = list(p.preshape_angles)
        for i in self._active:
            vec[i] = p.close_limit[i]
        self._command(vec)

        contacted: Set[int] = set()
        above: Dict[int, int] = {i: 0 for i in self._active}
        contact_angle: Dict[int, int] = {}
        t_close = time.monotonic()
        deadline = t_close + p.close_timeout_sec
        while True:
            sample, corrected = self._next_sample()
            for i in self._active:
                if i in contacted:
                    continue
                if corrected[i] >= self._contact_threshold[i]:
                    above[i] += 1
                    if above[i] >= p.contact_confirm_samples:
                        contacted.add(i)
                        angle = sample.angles[i] if sample.angles is not None else -1
                        contact_angle[i] = angle
                        with self._lock:
                            self._contacted.add(i)
                        self._event(f"contact {FINGER_NAMES[i]} at angle {angle}, force {corrected[i]:.0f}")
                else:
                    above[i] = 0

            now = time.monotonic()
            if now - t_close >= p.settle_time_sec and all(self._settled(i) for i in self._active):
                self._event("all fingers settled")
                break
            if now >= deadline:
                self._event("close timeout")
                break
        return contacted

    def _phase_initial_grip(self, contacted: Set[int]) -> None:
        p = self.params
        self._set_state(GraspState.INITIAL_GRIP,
                        f"{len(contacted)} finger(s) in contact: {[FINGER_NAMES[i] for i in sorted(contacted)]}")
        if len(contacted) < p.min_contacts:
            self._fail("no_contact",
                       f"only {len(contacted)} finger(s) touched the object (min_contacts={p.min_contacts})")
            raise _GraspAbort()

        # Freeze the active fingers that did not touch anything where they are, so
        # they stop curling; contacted fingers keep pressing up to F_init.
        latest = self._samples[-1][0] if self._samples else None
        if latest is not None and latest.angles is not None:
            vec = list(self._command_angles)
            changed = False
            for i in self._active:
                if i not in contacted and vec[i] != latest.angles[i]:
                    vec[i] = int(min(1000, max(0, latest.angles[i])))
                    changed = True
            if changed:
                self._command(vec)

        self._wait_settle()

        # Re-validate the contacts now that the fingers are still: motion current
        # can look like contact while closing, but a finger that really presses on
        # the object keeps reading above its contact threshold once stopped.
        smoothed = self._smoothed_forces()
        lost = [i for i in sorted(self._contacted) if smoothed[i] < self._contact_threshold[i]]
        if lost:
            with self._lock:
                self._contacted.difference_update(lost)
            self._event("contact not sustained after settling: "
                        + ", ".join(f"{FINGER_NAMES[i]} ({smoothed[i]:.0f}<{self._contact_threshold[i]:.0f})"
                                    for i in lost))
            if len(self._contacted) < p.min_contacts:
                self._fail("no_contact",
                           f"only {len(self._contacted)} finger(s) kept pressing the object "
                           f"(min_contacts={p.min_contacts})")
                raise _GraspAbort()

        self._take_baselines()
        with self._lock:
            self._grip_established = True
            self._status = "grasped"
        self._event("initial grip established, baselines taken")
        self._set_state(GraspState.LIFT_MONITOR, "watching for slip")
        self._grip_event.set()

    def _phase_monitor(self) -> None:
        p = self.params
        drop_count: Dict[int, int] = {i: 0 for i in self._contacted}
        drift_count: Dict[int, int] = {i: 0 for i in self._contacted}
        stable_since = time.monotonic()
        while True:
            sample, corrected = self._next_sample()
            angles = sample.angles
            smoothed = self._smoothed_forces()

            # Someone opened the hand (release endpoint, operator): we are done.
            if angles is not None and any(
                    angles[i] > self._baseline_angle[i] + p.release_open_thresh for i in self._contacted):
                self._finish(GraspState.RELEASED, "released", "fingers were opened")
                return

            slipping: List[str] = []
            for i in self._contacted:
                base_f = self._baseline_force[i]
                if base_f >= p.contact_min_force and smoothed[i] < p.slip_drop_ratio * base_f:
                    drop_count[i] += 1
                else:
                    drop_count[i] = 0
                if angles is not None and angles[i] < self._baseline_angle[i] - p.slip_drift_thresh:
                    drift_count[i] += 1
                else:
                    drift_count[i] = 0
                if drop_count[i] >= p.slip_confirm_samples:
                    slipping.append(f"{FINGER_NAMES[i]} force {smoothed[i]:.0f}<{p.slip_drop_ratio * base_f:.0f}")
                elif drift_count[i] >= p.slip_confirm_samples:
                    slipping.append(f"{FINGER_NAMES[i]} drift {angles[i]}<{self._baseline_angle[i]:.0f}-{p.slip_drift_thresh}")

            if slipping:
                self._event("slip: " + "; ".join(slipping))
                if self._level >= self._f_max:
                    if not self._limit_reached:
                        with self._lock:
                            self._limit_reached = True
                            self._status = "force_limit"
                            self._message = f"slip at F_max={self._f_max}; cannot grip harder"
                        self._event(self._message)
                    # Nothing more we can do; take a fresh baseline so one slip is reported once.
                    self._take_baselines()
                else:
                    self._retighten()
                for i in self._contacted:
                    drop_count[i] = 0
                    drift_count[i] = 0
                stable_since = time.monotonic()
                if self._state != GraspState.LIFT_MONITOR:
                    self._set_state(GraspState.LIFT_MONITOR, "watching for slip")
                continue

            if self._state == GraspState.LIFT_MONITOR and time.monotonic() - stable_since >= p.stable_time_sec:
                self._set_state(GraspState.HOLD, f"stable for {p.stable_time_sec}s at level {self._level}")

    def _retighten(self) -> None:
        p = self.params
        new_level = min(int(math.ceil(self._level * p.gain_up)), self._f_max)
        self._set_state(GraspState.RETIGHTEN, f"force level {self._level} -> {new_level}")
        with self._lock:
            self._level = new_level
            self._retighten_count += 1
        # Speed may have been reset by another caller; re-apply before moving.
        self._write(self._hand.set_all_finger_speeds, p.close_speed)
        self._write(self._hand.set_all_finger_forces, new_level)
        self._command(list(self._command_angles))  # re-arm the fingers towards the limit
        self._wait_settle()
        self._take_baselines()

    # -- helpers ----------------------------------------------------------------

    def _write(self, fn, *args) -> None:
        self._check_stop()
        fn(*args)

    def _command(self, angles: List[int]) -> None:
        self._write(self._hand.set_finger_angles, list(angles))
        with self._lock:
            self._command_angles = list(angles)

    def _check_stop(self) -> None:
        if self._stop_event.is_set():
            raise _GraspAbort()

    def _next_sample(self) -> Tuple[HandSample, Tuple[float, ...]]:
        self._check_stop()
        sample = self._monitor.wait_for_sample(self.params.sample_timeout_sec)
        self._check_stop()
        if sample is None:
            raise GraspError(f"no force sample for {self.params.sample_timeout_sec}s")
        if sample.angles is None:
            raise GraspError("force monitor must read angles (HAND_FORCE_READ_ANGLES=1)")
        corrected = tuple(self._correct(i, sample.angles[i], sample.forces[i]) for i in range(NUM_FINGERS))
        with self._lock:
            self._samples.append((sample, corrected))
            self._last_corrected = corrected
        self._write_csv(sample, corrected)
        return sample, corrected

    def _correct(self, finger: int, angle: int, force: int) -> float:
        if self._lut is None:
            return float(force)
        return self._lut.correct(finger, angle, force)

    def _recent(self, seconds: float) -> List[Tuple[HandSample, Tuple[float, ...]]]:
        cutoff = time.monotonic() - seconds
        with self._lock:
            return [s for s in self._samples if s[0].monotonic >= cutoff]

    def _settled(self, finger: int) -> bool:
        """True when the finger angle changed by <= settle_angle_eps over settle_time_sec."""
        p = self.params
        recent = self._recent(p.settle_time_sec)
        if len(recent) < 2:
            return False
        span = recent[-1][0].monotonic - recent[0][0].monotonic
        if span < 0.8 * p.settle_time_sec:
            return False
        angles = [s[0].angles[finger] for s in recent]
        return max(angles) - min(angles) <= p.settle_angle_eps

    def _wait_settle(self) -> None:
        """Collect samples until the contacted fingers stop moving (bounded by close_timeout)."""
        p = self.params
        deadline = time.monotonic() + p.close_timeout_sec
        t_start = time.monotonic()
        while True:
            self._next_sample()
            now = time.monotonic()
            if now - t_start >= p.settle_time_sec and all(self._settled(i) for i in self._contacted):
                return
            if now >= deadline:
                self._event("settle timeout")
                return

    def _smoothed_forces(self) -> Dict[int, float]:
        with self._lock:
            tail = list(self._samples)[-self.params.smooth_samples:]
        return {i: statistics.fmean(s[1][i] for s in tail) for i in self._contacted}

    def _take_baselines(self) -> None:
        with self._lock:
            tail = list(self._samples)[-self.params.smooth_samples:]
            for i in self._contacted:
                self._baseline_force[i] = statistics.fmean(s[1][i] for s in tail)
                self._baseline_angle[i] = statistics.fmean(s[0].angles[i] for s in tail)
        self._event("baseline " + ", ".join(
            f"{FINGER_NAMES[i]}: f={self._baseline_force[i]:.0f} a={self._baseline_angle[i]:.0f}"
            for i in sorted(self._contacted)))

    def _set_state(self, state: GraspState, message: str = "") -> None:
        with self._lock:
            self._state = state
        self._event(message, state)

    def _event(self, message: str, state: Optional[GraspState] = None) -> None:
        state = state or self._state
        entry = {"t": round(time.monotonic() - self._t0, 3), "state": state.value, "msg": message}
        with self._lock:
            self._events.append(entry)
            if len(self._events) > self.MAX_EVENTS:
                del self._events[0]
        logger.info("AdaptiveGrasp[%s] %6.2fs %-13s %s", self.name, entry["t"], state.value, message)

    def _fail(self, status: str, message: str) -> None:
        opened = False
        if self.params.open_on_failure and not self._grip_established:
            try:
                self._hand.set_finger_angles(list(self.params.preshape_angles))
                opened = True
            except Exception as exc:  # the failure is already being reported
                logger.warning("AdaptiveGrasp[%s]: could not open the hand after failure: %s", self.name, exc)
        self._finish(GraspState.FAILED, status, message + (" (hand opened)" if opened else ""))

    def _finish(self, state: GraspState, status: str, message: str) -> None:
        with self._lock:
            if self._done_event.is_set():
                return
            self._state = state
            self._status = status
            self._message = message
            self._t_end = time.monotonic()
        self._event(message, state)
        self._grip_event.set()
        self._done_event.set()

    # -- CSV --------------------------------------------------------------------

    def _open_csv(self) -> None:
        if not self.log_dir:
            return
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.log_dir, f"{self.name}_grasp_{stamp}.csv")
            self._csv_file = open(path, "w", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            header = ["timestamp", "state", "level"]
            header += [f"force_{n}" for n in FINGER_NAMES]
            header += [f"corrected_{n}" for n in FINGER_NAMES]
            header += [f"angle_{n}" for n in FINGER_NAMES]
            self._csv_writer.writerow(header)
            self._csv_path = path
        except OSError as exc:
            logger.warning("AdaptiveGrasp[%s]: cannot open CSV in %s (%s)", self.name, self.log_dir, exc)
            self._csv_file = None
            self._csv_writer = None

    def _write_csv(self, sample: HandSample, corrected: Tuple[float, ...]) -> None:
        if self._csv_writer is None:
            return
        try:
            row = [f"{sample.timestamp:.3f}", self._state.value, self._level]
            row += list(sample.forces)
            row += [f"{v:.1f}" for v in corrected]
            row += list(sample.angles) if sample.angles is not None else [""] * NUM_FINGERS
            self._csv_writer.writerow(row)
        except (OSError, ValueError):
            self._close_csv()

    def _close_csv(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except OSError:
                pass
        self._csv_file = None
        self._csv_writer = None


# ----------------------------------------------------------------------------- calibration

def calibrate_force_offsets(hand, monitor: HandForceMonitor, params: GraspParams,
                            sweep_timeout_sec: float = 8.0, bin_size: int = 25) -> ForceOffsetLUT:
    """Record the no-load force reading of each active finger against its angle.

    The hand must not touch anything.  The active fingers are closed slowly at
    ``params.close_speed`` (the speed used during CLOSE, since motion current
    depends on it) from the pre-shape to fully closed while the monitor samples
    are collected, then opened again.  Returns the LUT (caller saves it).
    """
    if not monitor.is_running:
        raise GraspError("force monitor is not running")
    active = params.active_indices()
    hand.set_all_finger_speeds(params.preshape_speed)
    hand.set_all_finger_forces(1000)  # never stop on force during the sweep
    hand.set_finger_angles(list(params.preshape_angles))
    time.sleep(1.0)

    samples: Dict[int, List[Tuple[float, float]]] = {i: [] for i in active}
    hand.set_all_finger_speeds(params.close_speed)
    vec = list(params.preshape_angles)
    for i in active:
        vec[i] = 0
    hand.set_finger_angles(vec)

    t0 = time.monotonic()
    last_angles: Optional[Tuple[int, ...]] = None
    still_since = time.monotonic()
    while time.monotonic() - t0 < sweep_timeout_sec:
        s = monitor.wait_for_sample(params.sample_timeout_sec)
        if s is None:
            raise GraspError("no force samples during calibration sweep")
        if s.angles is None:
            raise GraspError("force monitor must read angles for calibration")
        for i in active:
            samples[i].append((s.angles[i], s.forces[i]))
        if last_angles is not None and all(abs(s.angles[i] - last_angles[i]) <= params.settle_angle_eps for i in active):
            if time.monotonic() - still_since > params.settle_time_sec and time.monotonic() - t0 > 1.0:
                break
        else:
            still_since = time.monotonic()
        last_angles = s.angles

    hand.set_all_finger_speeds(params.preshape_speed)
    hand.set_finger_angles(list(params.preshape_angles))
    lut = ForceOffsetLUT.from_samples(samples, bin_size=bin_size, meta={
        "created": datetime.now().isoformat(timespec="seconds"),
        "hand": params.hand,
        "close_speed": params.close_speed,
        "samples": sum(len(v) for v in samples.values()),
    })
    logger.info("Force offset calibration done: %d samples, fingers %s",
                lut.meta["samples"], [FINGER_NAMES[i] for i in lut.fingers()])
    return lut
