"""EditorApp's robot flow without the GUI (H2): a dry run is refused while the player runs, writes a new
run file each time, binds its sha256 into the confirmation signature, and the player refuses any other
content (--expect-sha256)."""
import hashlib
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core import config
from studio import editor
from g1 import player
from core import sequence as sq

FAKE = os.path.join(os.path.dirname(__file__), "fake_player.py")
OPEN = {s: 1.0 for s in config.SIDES}
REACH = {"right": np.array([-0.6, -0.3, 0.0, 0.8, 0.0, 0.0, 0.0]),
         "left": np.array([-0.6, 0.3, 0.0, 0.8, 0.0, 0.0, 0.0])}


@pytest.fixture(scope="module")
def shared():
    st = editor.Studio()
    return st.arms, st.cc


@pytest.fixture
def app(shared, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SEQUENCE_DIR", str(tmp_path))
    studio = editor.Studio(*shared)
    studio.add_move("right", "joint", "reach", 1.5, OPEN, q_end=REACH)
    a = editor.EditorApp.__new__(editor.EditorApp)          # no viser: only what the robot flow uses
    a.studio, a.lock, a._sig_cache = studio, threading.RLock(), None
    a.said = []
    a._say = a.said.append
    a.robot_log, a.robot_md = [], SimpleNamespace(content="")
    a.run_btn = SimpleNamespace(disabled=True)
    a.iface, a.speed = SimpleNamespace(value="eth0"), SimpleNamespace(value=0.5)
    a.use_hands, a.hold_end, a.ret = SimpleNamespace(value=False), SimpleNamespace(value=False), \
        SimpleNamespace(value=True)
    a.live_view = SimpleNamespace(value=False)
    a.runner = editor.RobotRunner(a._robot_line, player=FAKE)
    yield a
    a.runner.stop()


def _wait(cond, timeout=5.0):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        time.sleep(0.02)
    assert cond()


def _run_files(d):
    return sorted(f for f in os.listdir(d) if f.startswith(editor.RUN_PREFIX))


def _dry(app):
    app._on_dry_run()
    _wait(lambda: not app.runner.busy and app.runner.dry_ok_for is not None)


def test_each_dry_run_writes_its_own_file_with_its_hash(app, tmp_path):
    _dry(app)
    (first,) = _run_files(tmp_path)
    path, sha = app._run
    assert path == str(tmp_path / first)
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    args = app._run_args()
    assert args[:3] == [path, "--expect-sha256", sha]
    assert sha in app.runner.dry_ok_for and app.runner.dry_ok_for == app._run_signature()
    assert not app.run_btn.disabled
    _dry(app)                                                  # a new one; the old one is gone
    (second,) = _run_files(tmp_path)
    assert second != first and app._run[0] == str(tmp_path / second)


def test_dry_run_refused_while_the_player_runs(app, tmp_path):
    _dry(app)
    path, sha = app._run
    app.runner.play(app._run_signature(), app._run_args(), lambda *a: None)
    _wait(lambda: app.runner.busy)
    app.studio.add_move("left", "joint", "reach", 1.5, OPEN, q_end=REACH)   # edit during the run
    app._on_dry_run()
    assert "player is running" in app.said[-1]
    assert _run_files(tmp_path) == [os.path.basename(path)]               # nothing written or replaced
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha
    assert app._run == (path, sha)
    app._on_play_robot(client=None)                                        # refused before any modal
    assert "player is running" in app.said[-1]


def test_edit_after_the_dry_run_invalidates_play(app):
    _dry(app)
    app.studio.add_move("left", "joint", "reach", 1.5, OPEN, q_end=REACH)
    assert app.runner.dry_ok_for != app._run_signature()


def test_player_runs_only_the_confirmed_file(app, monkeypatch):
    _dry(app)
    path, sha = app._run
    assert player.load_sequence(path, sha)["steps"]            # the editor's file passes
    with open(path, "a") as f:
        f.write(" ")                                            # any change: refused
    with pytest.raises(sq.SequenceError, match="not the confirmed sequence"):
        player.load_sequence(path, sha)
    with pytest.raises(sq.SequenceError, match="not the confirmed sequence"):
        player.load_sequence(path, "")
    built = []
    monkeypatch.setattr(player, "RobotIO", lambda *a, **k: built.append(1))
    monkeypatch.setattr(player, "arm_server_active", lambda: False)
    assert player.main([path, "--expect-sha256", sha, "--dry-run"]) == 2
    assert built == []                                          # refused before DDS was touched


def test_step_labels_can_be_hidden(app):
    """Show step labels off: the 3D step points and hand paths stay, their text labels are not drawn."""
    class Scene:
        def __init__(self):
            self.added = []

        def _add(self, kind, name):
            self.added.append((kind, name))
            return SimpleNamespace(remove=lambda: None, on_click=lambda f: None)

        def add_icosphere(self, name, **k):
            return self._add("point", name)

        def add_label(self, name, text, **k):
            return self._add("label", name)

        def add_spline_catmull_rom(self, name, *a, **k):
            return self._add("path", name)
    sc = Scene()
    app.server, app.sel, app._seq_nodes = SimpleNamespace(scene=sc), None, []
    app.show_labels = SimpleNamespace(value=True)
    app._redraw_blocks()
    assert {k for k, _ in sc.added} == {"point", "label", "path"}
    sc.added.clear()
    app.show_labels.value = False
    app._redraw_blocks()
    assert {k for k, _ in sc.added} == {"point", "path"}
