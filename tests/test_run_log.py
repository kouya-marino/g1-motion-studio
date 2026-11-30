"""Run log (g1/run_log.py): off by default, never changes what the player sends, survives a broken folder,
records the release down to weight 0, and the agent's stop events go to the same folder."""
import json
import os

import numpy as np
import pytest

from core import config
from core import sequence as sq
from g1 import player
from g1 import run_log as rl
from tests.test_player import EXAMPLE, Clock, FakeIO, _measured


@pytest.fixture(scope="module")
def seq():
    return sq.validate_sequence(EXAMPLE)


def _run(seq, log=None, stop_at=None):
    clock = Clock()
    io = FakeIO(clock, _measured(seq))
    if log is not None:
        log.now = clock.now
    p = player.Player(io, now=clock.now, sleep=clock.sleep, log=lambda *_: None, run_log=log)
    if stop_at is not None:                        # STOP (SIGINT) arrives at this time
        real_tick = p._tick

        def tick(deadline, *a, **k):
            if clock.t >= stop_at:
                raise KeyboardInterrupt
            return real_tick(deadline, *a, **k)
        p._tick = tick
    try:
        p.run(seq, _measured(seq))
    except KeyboardInterrupt:
        if log is not None:
            log.event("sigint")
    finally:
        p.release()
    return p, io


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(rl.ENV_DIR, raising=False)
    assert rl.RunLog.from_args(None) is None
    assert rl.RunLog.from_args("") is None


def test_env_turns_it_on(monkeypatch, tmp_path):
    monkeypatch.setenv(rl.ENV_DIR, str(tmp_path))
    assert rl.RunLog.from_args(None).folder == str(tmp_path)


def test_logging_does_not_change_the_commands(seq, tmp_path):
    _, io_off = _run(seq)
    _, io_on = _run(seq, rl.RunLog(str(tmp_path)))
    assert len(io_off.writes) == len(io_on.writes)
    for a, b in zip(io_off.writes, io_on.writes):
        assert a[0] == b[0] and a[2] == b[2]
        assert all(np.array_equal(a[1][s], b[1][s]) for s in config.SIDES)


def test_full_run_is_recorded_and_released(seq, tmp_path):
    log = rl.RunLog(str(tmp_path))
    _, io = _run(seq, log)
    assert os.listdir(tmp_path) == []                   # nothing written during the run
    path = log.save(sequence_file="example_pick.json")
    d = rl.load(path)
    assert len(d["t"]) == len(io.writes)                # one row per tick sent, the release included
    assert d["cmd"].shape == (len(io.writes), 14)
    phases = {rl.PHASES[i] for i in np.unique(d["phase"])}
    assert {"ramp_in", "move_to_start", "step", "hold", "move_back", "release"} <= phases
    assert d["weight"][-1] == 0.0 and d["phase"][-1] == rl.PHASES.index("release")
    names = [e[1] for e in d["events"]]
    assert names.index("release_start") < names.index("release_end")
    assert d["meta"]["sequence_file"] == "example_pick.json" and d["meta"]["hz"] == config.CONTROL_HZ
    np.testing.assert_allclose(d["meas"][: len(io.writes) - 1], d["cmd"][: len(io.writes) - 1], atol=0.06)


def test_stop_timing_events(seq, tmp_path):
    log = rl.RunLog(str(tmp_path))
    _run(seq, log, stop_at=config.WEIGHT_RAMP_S + 2.0)
    d = rl.load(log.save())
    ev = {e[1]: e[0] for e in d["events"]}
    assert ev["sigint"] <= ev["release_start"] < ev["release_end"]
    assert abs((ev["release_end"] - ev["release_start"]) - config.RELEASE_RAMP_S) < 0.02
    assert d["weight"][-1] == 0.0


def test_broken_folder_never_stops_the_release(seq, tmp_path):
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("x")
    log = rl.RunLog(str(blocker / "runs"))
    p, io = _run(seq, log)
    assert io.writes[-1][2] == 0.0
    assert log.save() is None and "save" in log.error


def test_full_buffer_is_counted_not_raised(seq, tmp_path):
    log = rl.RunLog(str(tmp_path), max_s=1.0)
    _, io = _run(seq, log)
    assert log.n == log.cap and log.dropped == len(io.writes) - log.cap
    assert io.writes[-1][2] == 0.0


def test_tick_errors_are_kept_not_raised(tmp_path):
    log = rl.RunLog(str(tmp_path))
    log.tick("step", {"left": [0.0] * 3, "right": [0.0] * 7}, 1.0)    # wrong shape
    assert log.n == 0 and log.error.startswith("tick")


def test_agent_events(monkeypatch, tmp_path):
    from g1 import g1_agent
    monkeypatch.delenv(rl.ENV_DIR, raising=False)
    g1_agent.event_log("stop_request", job=1)
    assert not (tmp_path / "agent_events.jsonl").exists()
    monkeypatch.setenv(rl.ENV_DIR, str(tmp_path))
    g1_agent.event_log("heartbeat_lost", job=2, hb_age_s=1.03)
    g1_agent.event_log("sigint_sent", job=2, ok=True)
    rows = [json.loads(x) for x in (tmp_path / "agent_events.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["heartbeat_lost", "sigint_sent"]
    assert rows[0]["hb_age_s"] == 1.03 and rows[0]["wall"] <= rows[1]["wall"]
