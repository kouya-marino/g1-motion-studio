"""
Background polling of the Inspire Hand force (and angle) registers.

The RH56 reports one force value per actuator (6 values, signed 16-bit,
derived from motor current).  ``HandForceMonitor`` runs a thread that reads
those values at a fixed rate so the rest of the program can look at the latest
sample, a short history, or subscribe to every sample, without issuing a Modbus
transaction of its own.

Every transaction goes through the per-port lock in ``inspire_hand.modbus``,
so polling can run while finger commands are being sent on the same bus.
"""

import csv
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .hand import FingerID

logger = logging.getLogger(__name__)

# Finger order of every 6-element list returned by the hand.
FINGER_NAMES: Tuple[str, ...] = tuple(
    f.name.lower() for f in FingerID if f != FingerID.ALL
)
NUM_FINGERS = len(FINGER_NAMES)


def to_signed16(value: int) -> int:
    """Interpret a raw 16-bit register value as a signed integer."""
    value &= 0xFFFF
    return value - 0x10000 if value >= 0x8000 else value


@dataclass(frozen=True)
class HandSample:
    """One reading of all fingers.

    ``forces``/``angles`` follow ``FINGER_NAMES`` order: little, ring, middle,
    index, thumb_bend, thumb_rotate.  ``angles`` is None when the monitor was
    created with ``read_angles=False``.
    """
    seq: int
    timestamp: float           # time.time(), for logs and the API
    monotonic: float           # time.monotonic(), for age computation
    forces: Tuple[int, ...]
    angles: Optional[Tuple[int, ...]] = None

    def age(self, now: Optional[float] = None) -> float:
        """Seconds elapsed since this sample was taken."""
        return (time.monotonic() if now is None else now) - self.monotonic

    def as_dict(self) -> Dict:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "forces": list(self.forces),
            "angles": None if self.angles is None else list(self.angles),
        }


SampleListener = Callable[[HandSample], None]


class HandForceMonitor:
    """Continuously read the finger forces of one hand in a daemon thread.

    Args:
        hand: object with ``get_finger_forces()`` (and ``get_finger_angles()``
            when ``read_angles`` is true), e.g. ``InspireHand``.  It can be
            replaced later with ``set_hand()`` (e.g. after the serial port was
            reopened) without stopping the monitor.
        name: label used in logs, CSV file names and ``stats()``.
        poll_hz: target sampling rate.  Each cycle costs one or two Modbus
            reads (a few milliseconds each) on the shared port.
        read_angles: also read the actual finger angles every cycle.
        history_size: number of samples kept in memory for ``history()``.
        log_dir: if given, every sample is appended to a CSV file created in
            this directory when the monitor starts.
        error_backoff: seconds to wait after a failed read before trying
            again, so a hand that stopped answering does not hog the bus.
    """

    def __init__(self, hand, name: str = "hand", poll_hz: float = 10.0,
                 read_angles: bool = True, history_size: int = 600,
                 log_dir: Optional[str] = None, error_backoff: float = 1.0,
                 csv_flush_every: int = 50):
        if poll_hz <= 0:
            raise ValueError("poll_hz must be positive")
        self._hand = hand
        self.name = name
        self.poll_hz = float(poll_hz)
        self.read_angles = read_angles
        self.log_dir = log_dir
        self.error_backoff = error_backoff
        self.csv_flush_every = max(1, csv_flush_every)

        self._lock = threading.Lock()
        self._latest: Optional[HandSample] = None
        self._history: Deque[HandSample] = deque(maxlen=max(1, history_size))
        self._listeners: List[SampleListener] = []
        self._seq = 0
        self._sample_count = 0
        self._error_count = 0
        self._consecutive_errors = 0
        self._last_error: Optional[str] = None
        self._last_error_time: Optional[float] = None
        self._rate_window: Deque[float] = deque(maxlen=50)

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._run_event = threading.Event()    # cleared while paused
        self._idle_event = threading.Event()   # cleared while a read is in flight
        self._idle_event.set()
        self._new_sample_event = threading.Event()

        self._csv_path: Optional[str] = None
        self._csv_file = None
        self._csv_writer = None
        self._csv_pending = 0

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Start polling.  Calling it on a running monitor does nothing."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._run_event.set()
        self._open_csv()
        self._thread = threading.Thread(
            target=self._run, name=f"HandForceMonitor-{self.name}", daemon=True
        )
        self._thread.start()
        logger.info("HandForceMonitor[%s]: started at %.1f Hz (angles=%s, csv=%s)",
                    self.name, self.poll_hz, self.read_angles, self._csv_path)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop polling and wait for the thread to finish."""
        thread = self._thread
        self._stop_event.set()
        self._run_event.set()  # wake a paused loop so it can exit
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        self._thread = None
        self._close_csv()
        logger.info("HandForceMonitor[%s]: stopped after %d samples, %d errors",
                    self.name, self._sample_count, self._error_count)

    def pause(self, wait: bool = True, timeout: float = 1.0) -> None:
        """Suspend polling (e.g. during force sensor calibration).

        With ``wait=True`` this returns once a read that was already in flight
        has completed, so the caller owns the bus afterwards.
        """
        self._run_event.clear()
        if wait:
            self._idle_event.wait(timeout)

    def resume(self) -> None:
        self._run_event.set()

    def __enter__(self) -> "HandForceMonitor":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self.is_running and not self._run_event.is_set()

    @property
    def hand(self):
        """The hand object currently being polled."""
        with self._lock:
            return self._hand

    def set_hand(self, hand) -> None:
        """Poll ``hand`` from the next cycle on, keeping history, listeners and state.

        Used when the hand's serial connection was closed and reopened: the
        monitor would otherwise keep reading the dead object forever.  A read
        already in flight on the old hand may fail once; the next cycle uses
        the new one.
        """
        with self._lock:
            if hand is self._hand:
                return
            self._hand = hand
        logger.info("HandForceMonitor[%s]: hand object replaced", self.name)

    # ------------------------------------------------------------------ access

    def latest(self) -> Optional[HandSample]:
        """Most recent sample, or None if nothing has been read yet."""
        with self._lock:
            return self._latest

    def history(self, n: Optional[int] = None) -> List[HandSample]:
        """The last ``n`` samples (all kept samples when ``n`` is None or <= 0), oldest first."""
        with self._lock:
            items = list(self._history)
        if n is not None and n > 0:
            items = items[-n:]
        return items

    def wait_for_sample(self, timeout: Optional[float] = None) -> Optional[HandSample]:
        """Block until the next sample arrives and return it (None on timeout)."""
        self._new_sample_event.clear()
        if not self._new_sample_event.wait(timeout):
            return None
        return self.latest()

    def add_listener(self, listener: SampleListener) -> None:
        """Call ``listener(sample)`` from the monitor thread for every sample.

        Listeners must be quick and must not raise; exceptions are logged and
        otherwise ignored.
        """
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: SampleListener) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def stats(self) -> Dict:
        with self._lock:
            latest = self._latest
            window = list(self._rate_window)
            actual_hz = None
            if len(window) >= 2 and window[-1] > window[0]:
                actual_hz = (len(window) - 1) / (window[-1] - window[0])
            return {
                "name": self.name,
                "running": self.is_running,
                "paused": self.is_paused,
                "poll_hz": self.poll_hz,
                "actual_hz": actual_hz,
                "read_angles": self.read_angles,
                "samples": self._sample_count,
                "errors": self._error_count,
                "consecutive_errors": self._consecutive_errors,
                "last_error": self._last_error,
                "last_error_time": self._last_error_time,
                "latest_age_sec": None if latest is None else latest.age(),
                "csv_path": self._csv_path,
            }

    # ------------------------------------------------------------------ internals

    def _run(self) -> None:
        period = 1.0 / self.poll_hz
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            if not self._run_event.is_set():
                self._run_event.wait(0.1)
                next_tick = time.monotonic()
                continue

            self._idle_event.clear()
            try:
                sample = self._read_sample()
            except Exception as exc:  # any Modbus / connection failure
                self._idle_event.set()
                self._on_error(exc)
                self._stop_event.wait(self.error_backoff)
                next_tick = time.monotonic()
                continue
            self._idle_event.set()
            self._publish(sample)

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                # Fell behind (slow bus); do not try to catch up in a burst.
                next_tick = time.monotonic()
        self._idle_event.set()

    def _read_sample(self) -> HandSample:
        hand = self.hand  # one object per cycle, even if set_hand() runs meanwhile
        raw_forces = hand.get_finger_forces()
        if not raw_forces or len(raw_forces) < NUM_FINGERS:
            raise ValueError(f"expected {NUM_FINGERS} force values, got {raw_forces!r}")
        forces = tuple(to_signed16(v) for v in raw_forces[:NUM_FINGERS])
        angles = None
        if self.read_angles:
            raw_angles = hand.get_finger_angles()
            if not raw_angles or len(raw_angles) < NUM_FINGERS:
                raise ValueError(f"expected {NUM_FINGERS} angle values, got {raw_angles!r}")
            angles = tuple(to_signed16(v) for v in raw_angles[:NUM_FINGERS])
        with self._lock:
            self._seq += 1
            seq = self._seq
        return HandSample(seq=seq, timestamp=time.time(), monotonic=time.monotonic(),
                          forces=forces, angles=angles)

    def _publish(self, sample: HandSample) -> None:
        with self._lock:
            recovered = self._consecutive_errors
            self._consecutive_errors = 0
            self._latest = sample
            self._history.append(sample)
            self._sample_count += 1
            self._rate_window.append(sample.monotonic)
            listeners = list(self._listeners)
        if recovered:
            logger.info("HandForceMonitor[%s]: hand is answering again after %d failed reads",
                        self.name, recovered)
        self._write_csv(sample)
        for listener in listeners:
            try:
                listener(sample)
            except Exception:
                logger.exception("HandForceMonitor[%s]: listener %r failed", self.name, listener)
        self._new_sample_event.set()

    def _on_error(self, exc: Exception) -> None:
        with self._lock:
            self._error_count += 1
            self._consecutive_errors += 1
            consecutive = self._consecutive_errors
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._last_error_time = time.time()
        if consecutive == 1:
            logger.warning("HandForceMonitor[%s]: read failed (%s); retrying every %.2fs",
                           self.name, self._last_error, self.error_backoff)
        elif consecutive % 30 == 0:
            logger.warning("HandForceMonitor[%s]: still failing after %d consecutive reads (%s)",
                           self.name, consecutive, self._last_error)

    def _open_csv(self) -> None:
        if not self.log_dir:
            return
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.log_dir, f"{self.name}_hand_forces_{stamp}.csv")
            self._csv_file = open(path, "w", newline="")
            self._csv_writer = csv.writer(self._csv_file)
            header = ["timestamp", "seq"]
            header += [f"force_{n}" for n in FINGER_NAMES]
            header += [f"angle_{n}" for n in FINGER_NAMES]
            self._csv_writer.writerow(header)
            self._csv_file.flush()
            self._csv_path = path
        except OSError as exc:
            # Monitoring must not fail because logging does.
            logger.warning("HandForceMonitor[%s]: cannot open CSV log in %s (%s); continuing without it",
                           self.name, self.log_dir, exc)
            self._csv_file = None
            self._csv_writer = None
            self._csv_path = None

    def _write_csv(self, sample: HandSample) -> None:
        if self._csv_writer is None:
            return
        try:
            row = [f"{sample.timestamp:.3f}", sample.seq]
            row += list(sample.forces)
            row += list(sample.angles) if sample.angles is not None else [""] * NUM_FINGERS
            self._csv_writer.writerow(row)
            self._csv_pending += 1
            if self._csv_pending >= self.csv_flush_every:
                self._csv_file.flush()
                self._csv_pending = 0
        except (OSError, ValueError) as exc:
            logger.warning("HandForceMonitor[%s]: CSV write failed (%s); disabling CSV log",
                           self.name, exc)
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
        self._csv_pending = 0
