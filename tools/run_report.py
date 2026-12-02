"""Numbers and plots for the robot measurements, from the player's run logs (g1/run_log.py) and the agent's
stop events, plus the hand-filled pick and user-study sheets (docs/robot_session.md).

    python tools/run_report.py LOG_DIR [--picks picks.csv] [--study user_study.csv] [--out OUT_DIR]

LOG_DIR holds run_*.npz and agent_events.jsonl, copied from the robot's logs/runs/. Writes OUT_DIR/report.md,
OUT_DIR/report.json and OUT_DIR/tracking_<run>.png (default OUT_DIR: LOG_DIR/report).

Tracking (a): ticks of the played steps at full weight; error = measured - commanded per arm joint. Reported: the
lag (the shift of the measured joint velocity that best matches the commanded one, 0..MAX_LAG_S, so a constant
offset does not bias it), the steady offset while a pose is held (e.g. gravity sag), and the error while moving
with and without the lag. Joints that hardly move in a run are left out of the lag.
Stop timing (c), all on the robot's clock:
  STOP:    /stop arrives at the agent -> SIGINT in the player -> release starts -> weight 0
  Wi-Fi:   last heartbeat received -> watchdog fires (no heartbeat for AGENT_HEARTBEAT_TIMEOUT_S) -> SIGINT
           -> release starts -> weight 0
Picks (b): per trial the palm centre from the measured joints when the hand starts closing, against the target the
editor planned for (a Plan pick made with the object's measured position), plus the hand-measured offset and the
success from the sheet.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import config  # noqa: E402
from g1 import run_log as rl  # noqa: E402

MAX_LAG_S = 0.5
MIN_TRAVEL_RAD = 0.2           # a joint must travel this much within a run to count for the lag
GRASP_HOLD_SKIP_S = 0.3        # s skipped at the start of the grasp step (the arm settles from the approach)
MIN_LAG_SPEED = 0.087          # rad/s (~5 deg/s): slower commands give no measurable lag ("too slow to measure")
STEP = rl.PHASES.index("step")
RELEASE = rl.PHASES.index("release")
JOINTS = [f"{s[0].upper()} {j}" for s in config.SIDES for j in config.ARM_JOINT_SUFFIXES]


def wall(run, t):
    return t - run["meta"]["t0"] + run["meta"]["wall0"]


def _smooth(x, n):
    """Moving average over n ticks along axis 0 (same length)."""
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.stack([np.convolve(x[:, j], k, mode="same") for j in range(x.shape[1])], axis=1)


def tracking(run) -> dict:
    """Error = measured - commanded over the played steps at full weight, split into
    - lag: the shift of the measured VELOCITY that best matches the commanded velocity (moving joints only; a
      constant offset such as gravity sag does not affect it),
    - steady offset: |error| while the command is still (the arm holds a pose),
    - error while moving, without and with the lag removed."""
    sel = (run["phase"] == STEP) & (run["weight"] >= 0.999) & np.all(np.isfinite(run["meas"]), axis=1)
    if sel.sum() < 10:
        return {}
    cmd, meas = run["cmd"][sel].astype(float), run["meas"][sel].astype(float)
    hz = run["meta"]["hz"]
    err = meas - cmd
    vc = np.gradient(cmd, axis=0) * hz
    moving = ((cmd.max(0) - cmd.min(0)) >= MIN_TRAVEL_RAD) & (np.abs(vc).max(0) >= MIN_LAG_SPEED)
    vm = _smooth(np.gradient(meas, axis=0) * hz, max(1, int(0.02 * hz)))   # rt/lowstate steps: 20 ms smoothing
    lag_ticks = 0
    if moving.any():
        best = None
        for k in range(0, int(MAX_LAG_S * hz) + 1):
            e = vm[k:, moving] - vc[: len(vc) - k, moving]
            r = float(np.mean(e ** 2))
            if best is None or r < best:
                lag_ticks, best = k, r
    speed = np.abs(vc)
    still = speed.max(1) < np.radians(0.5)                 # every joint commanded slower than 0.5 deg/s
    in_motion = ~still
    e_lag = meas[lag_ticks:] - cmd[: len(cmd) - lag_ticks]
    mot_lag = in_motion[: len(cmd) - lag_ticks]
    deg = np.degrees
    rms = lambda e: round(float(deg(np.sqrt(np.mean(e ** 2)))), 3) if e.size else None
    return {
        "seconds": round(sel.sum() / hz, 2),
        "rms_deg": rms(err),
        "max_deg": round(float(deg(np.max(np.abs(err)))), 3),
        "lag_ms": round(1000.0 * lag_ticks / hz, 1) if moving.any() else None,
        "lag_note": None if moving.any() else "too slow to measure",
        "lag_at_limit": bool(moving.any() and lag_ticks == int(MAX_LAG_S * hz)),
        "steady_offset_deg": round(float(deg(np.mean(np.abs(err[still])))), 3) if still.any() else None,
        "steady_offset_max_deg": round(float(deg(np.max(np.abs(err[still])))), 3) if still.any() else None,
        "moving_rms_deg": rms(err[in_motion]),
        "moving_rms_after_lag_deg": rms(e_lag[mot_lag]),
        "rms_after_lag_deg": rms(e_lag),
        "per_joint_rms_deg": {JOINTS[j]: round(float(deg(np.sqrt(np.mean(err[:, j] ** 2)))), 3)
                              for j in range(err.shape[1])},
        "per_joint_steady_offset_deg": ({JOINTS[j]: round(float(deg(np.mean(err[still, j]))), 3)
                                         for j in range(err.shape[1])} if still.any() else {}),
        "moving_joints": [JOINTS[j] for j in np.flatnonzero(moving)],
    }


def stop_timing(run, agent_events) -> dict:
    ev = {}
    for t, name, _ in run["events"]:
        ev.setdefault(name, wall(run, t))
    if "release_start" not in ev:
        return {}
    out = {"kind": "end of sequence"}
    zero = np.flatnonzero((run["phase"] == RELEASE) & (run["weight"] <= 1e-6))
    w0 = wall(run, run["t"][zero[0]]) if len(zero) else ev.get("release_end")
    if "sigint" in ev:
        before = [a for a in agent_events if ev["sigint"] - 5.0 <= a["wall"] <= ev["sigint"]
                  and a["event"] in ("stop_request", "heartbeat_lost", "estop")]
        a = before[-1] if before else None
        out["kind"] = {"stop_request": "STOP", "heartbeat_lost": "Wi-Fi", "estop": "E-STOP"}.get(
            a["event"] if a else "", "SIGINT (no agent event)")
        sent = [x for x in agent_events if x["event"] == "sigint_sent" and a and x["wall"] >= a["wall"]]
        if a is not None:
            if a["event"] == "heartbeat_lost" and a.get("last_heartbeat_wall"):
                out["last_heartbeat_to_detect_ms"] = round(1000 * (a["wall"] - a["last_heartbeat_wall"]), 1)
            out["agent_to_player_sigint_ms"] = round(1000 * (ev["sigint"] - a["wall"]), 1)
            if sent:
                out["agent_sigint_sent_ms"] = round(1000 * (sent[0]["wall"] - a["wall"]), 1)
        out["sigint_to_release_start_ms"] = round(1000 * (ev["release_start"] - ev["sigint"]), 1)
        start = a["last_heartbeat_wall"] if a and a["event"] == "heartbeat_lost" else (a["wall"] if a else ev["sigint"])
        if w0 is not None:
            out["total_to_weight_0_s"] = round(w0 - start, 3)
            out["release_start_to_weight_0_s"] = round(w0 - ev["release_start"], 3)
    elif w0 is not None:
        out["release_start_to_weight_0_s"] = round(w0 - ev["release_start"], 3)
    return out


def grasp_moment(run, seq):
    """(time, arm) when the palm is at the grasp pose: the start of the first step that closes the fingers of its arm
    (hand values: 1 = open, 0 = closed; in a thumb-first step only the fingers count, not the thumb turning, e.g.
    during the pre-grasp), else the end of the last step named approach / grasp. None if neither."""
    from core.hands import fingers_open
    steps = seq.get("steps", [])

    def fingers(st, key, s):
        v = st.get(key, {}).get(s, 1.0)
        return fingers_open(-v if s in st.get("thumb_first", []) else v)
    starts = {}
    for t, name, text in run["events"]:
        if name == "step":
            starts[int(text.split()[0]) - 1] = t
    for k, st in enumerate(steps):
        arm = st.get("arm") if st.get("arm") in config.SIDES else None
        sides = [arm] if arm else list(config.SIDES)
        for s in sides:
            if fingers(st, "hand_end", s) < fingers(st, "hand_start", s) - 0.05 and k in starts:
                return starts[k], s
    named = [k for k, st in enumerate(steps) if re.search(r"(?<!pre-)\b(approach|grasp)\b", st["name"].lower())]
    if named and named[-1] in starts:
        k = named[-1]
        later = [t for t, n, _ in run["events"] if t > starts[k] and n in ("step", "hold", "move_back", "release_start")]
        arm = steps[k].get("arm") if steps[k].get("arm") in config.SIDES else "right"
        return (min(later) if later else run["t"][-1]), arm
    return None


def palm_at_grasp(run):
    """Pick accuracy: the palm centre (pelvis frame) from the measured joints against the planned palm (the commanded
    joints), averaged while the hand closes (the step that closes it, arm holding still; GRASP_HOLD_SKIP_S skipped at
    its start), with the x / y / z parts (z < 0: the palm is lower than planned, e.g. sag). Also the planned palm
    against the target's centre (scene.target; one radius for a surface grasp). None without a grasp moment."""
    try:
        seq = json.loads(run["meta"].get("sequence") or "{}")
    except Exception:
        return None
    g = grasp_moment(run, seq)
    if g is None:
        return None
    t, arm = g
    later = [e[0] for e in run["events"] if e[0] > t + 1e-6 and e[1] in ("step", "hold", "move_back", "release_start")]
    t_end = min(later) if later else run["t"][-1]
    sel = (run["t"] >= t + GRASP_HOLD_SKIP_S) & (run["t"] <= t_end) & np.all(np.isfinite(run["meas"]), axis=1)
    if sel.sum() < 2:
        i = int(np.searchsorted(run["t"], t)) - 1
        if i < 0 or not np.all(np.isfinite(run["meas"][i])):
            return None
        sel = np.zeros(len(run["t"]), bool)
        sel[i] = True
    from core import g1_core as gc
    kin = gc.ArmKinematics(arm)
    sl = slice(0, 7) if arm == "left" else slice(7, 14)
    idx = np.flatnonzero(sel)[:: max(1, int(sel.sum() // 50))]
    p = np.mean([kin.fk(run["meas"][i, sl]).translation for i in idx], axis=0)
    pc = np.mean([kin.fk(run["cmd"][i, sl]).translation for i in idx], axis=0)
    cm = lambda a, b: round(float(100 * np.linalg.norm(a - b)), 2)
    out = {"arm": arm, "t": round(float(t - run["meta"]["t0"]), 3),
           "palm_measured_m": [round(float(v), 4) for v in p], "palm_commanded_m": [round(float(v), 4) for v in pc],
           "palm_vs_plan_cm": cm(p, pc), "palm_vs_plan_xyz_cm": [round(float(v), 2) for v in 100 * (p - pc)]}
    try:
        target = np.array(seq["scene"]["target"]["position"], dtype=float)
        out.update(target_m=[round(float(v), 4) for v in target], plan_vs_target_cm=cm(pc, target),
                   measured_vs_target_cm=cm(p, target))
    except Exception:
        pass
    return out


def plot_tracking(run, name, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    sel = (run["phase"] == STEP) & (run["weight"] >= 0.999)
    if sel.sum() < 10:
        return None
    t = run["t"][sel] - run["t"][sel][0]
    travel = run["cmd"][sel].max(0) - run["cmd"][sel].min(0)
    joints = np.argsort(travel)[::-1][:3]
    fig, axes = plt.subplots(len(joints), 1, figsize=(7, 1.9 * len(joints)), sharex=True)
    for ax, j in zip(np.atleast_1d(axes), joints):
        ax.plot(t, np.degrees(run["cmd"][sel, j]), lw=1.4, label="commanded")
        ax.plot(t, np.degrees(run["meas"][sel, j]), lw=1.0, ls="--", label="measured")
        ax.set_ylabel(f"{JOINTS[j]}\n(deg)", fontsize=8)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="best")
    np.atleast_1d(axes)[-1].set_xlabel("time in the played steps (s)")
    fig.tight_layout()
    path = os.path.join(out_dir, f"tracking_{name}.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def read_csv(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summary(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3),
            "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_dir")
    ap.add_argument("--picks", help="pick sheet (docs/robot_session.md, picks.csv)")
    ap.add_argument("--study", help="user-study sheet (docs/robot_session.md, user_study.csv)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out_dir = a.out or os.path.join(a.log_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    agent_events = []
    ap_path = os.path.join(a.log_dir, "agent_events.jsonl")
    if os.path.exists(ap_path):
        with open(ap_path) as f:
            agent_events = sorted((json.loads(x) for x in f if x.strip()), key=lambda r: r["wall"])

    runs = {}
    for path in sorted(glob.glob(os.path.join(a.log_dir, "run_*.npz"))):
        name = os.path.basename(path)[:-4]
        run = rl.load(path)
        m = run["meta"]
        runs[name] = {"sequence": m.get("sequence_file"), "speed": m.get("speed"), "exit_code": m.get("exit_code"),
                      "ticks": int(len(run["t"])), "dropped": m.get("dropped"), "log_error": m.get("error"),
                      "tracking": tracking(run), "stop": stop_timing(run, agent_events),
                      "pick": palm_at_grasp(run), "plot": plot_tracking(run, name, out_dir)}

    rep = {"runs": runs}
    track = [r["tracking"] for r in runs.values() if r["tracking"]]
    by_speed = {}
    for r in runs.values():
        if r["tracking"]:
            by_speed.setdefault(str(r["speed"]), []).append(r["tracking"])
    rep["tracking_by_speed"] = {s: {"runs": len(v), "rms_deg": summary([x["rms_deg"] for x in v]),
                                    "max_deg": summary([x["max_deg"] for x in v]),
                                    "lag_ms": summary([x["lag_ms"] for x in v]),
                                    "steady_offset_deg": summary([x["steady_offset_deg"] for x in v]),
                                    "moving_rms_deg": summary([x["moving_rms_deg"] for x in v]),
                                    "moving_rms_after_lag_deg": summary([x["moving_rms_after_lag_deg"] for x in v]),
                                    "rms_after_lag_deg": summary([x["rms_after_lag_deg"] for x in v])}
                                for s, v in sorted(by_speed.items())}
    stops = {}
    for r in runs.values():
        if r["stop"].get("kind") in ("STOP", "Wi-Fi", "E-STOP"):
            stops.setdefault(r["stop"]["kind"], []).append(r["stop"])
    rep["stop_timing"] = {k: {key: summary([x.get(key) for x in v]) for key in
                              ("last_heartbeat_to_detect_ms", "agent_to_player_sigint_ms",
                               "sigint_to_release_start_ms", "release_start_to_weight_0_s", "total_to_weight_0_s")}
                          for k, v in stops.items()}

    picks = read_csv(a.picks)
    for p in picks:
        run = runs.get((p.get("run_file") or "").replace(".npz", ""))
        if run and run["pick"]:
            p["palm_vs_plan_cm"] = run["pick"]["palm_vs_plan_cm"]
    rep["picks"] = {"trials": len(picks),
                    "grasped": sum((p.get("grasped") or "").strip().lower() in ("y", "yes", "1", "true") for p in picks),
                    "hand_offset_cm": summary([num(p.get("palm_offset_cm")) for p in picks]),
                    "palm_vs_plan_cm": summary([p.get("palm_vs_plan_cm") for p in picks])
                    or summary([r["pick"]["palm_vs_plan_cm"] for r in runs.values() if r["pick"]]),
                    "palm_vs_plan_z_cm": summary([r["pick"]["palm_vs_plan_xyz_cm"][2] for r in runs.values() if r["pick"]])}
    study = read_csv(a.study)
    rep["user_study"] = {m: {"time_s": summary([num(r.get("time_s")) for r in study if r.get("method") == m]),
                             "done": sum((r.get("success") or "").strip().lower() in ("y", "yes", "1", "true")
                                         for r in study if r.get("method") == m)}
                         for m in sorted({r.get("method") for r in study if r.get("method")})}

    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    lines = [f"# Robot measurements ({len(runs)} runs from {a.log_dir})", ""]
    lines += ["## Tracking (played steps, full weight)", "",
              "| speed | runs | RMS (deg) | max (deg) | lag (ms) | steady offset (deg) | moving RMS (deg) | moving RMS after lag (deg) |",
              "|---|---|---|---|---|---|---|---|"]
    for s, v in rep["tracking_by_speed"].items():
        g = lambda k: f"{v[k]['median']}" if v[k] else "-"
        lines.append(f"| {s} | {v['runs']} | {g('rms_deg')} | {g('max_deg')} | {g('lag_ms')} | {g('steady_offset_deg')} | "
                     f"{g('moving_rms_deg')} | {g('moving_rms_after_lag_deg')} |")
    lines += ["", "(medians over runs)", "", "## Stop timing (robot clock; median [min-max] over trials)", ""]
    for k, v in rep["stop_timing"].items():
        lines.append(f"**{k}**")
        for key, sm in v.items():
            if sm:
                lines.append(f"- {key}: {sm['median']} [{sm['min']}-{sm['max']}] (n={sm['n']})")
        lines.append("")
    pk = rep["picks"]
    lines += ["## Picks", "", f"- trials: {pk['trials']}, grasped: {pk['grasped']}",
              f"- hand-measured palm offset (cm): {pk['hand_offset_cm']}",
              f"- real palm vs planned palm while the hand closes (cm): {pk['palm_vs_plan_cm']}",
              f"- of which height, real - planned (cm; < 0 = lower, sag): {pk['palm_vs_plan_z_cm']}", ""]
    if rep["user_study"]:
        lines += ["## User study", ""] + [f"- {m}: {v}" for m, v in rep["user_study"].items()] + [""]
    lines += ["## Runs", "", "| run | sequence | speed | code | stop | RMS (deg) | lag (ms) | log |", "|---|---|---|---|---|---|---|---|"]
    for n, r in runs.items():
        tr = r["tracking"]
        log_state = r["log_error"] or (f"{r['dropped']} ticks dropped" if r["dropped"] else "ok")
        lines.append(f"| {n} | {r['sequence']} | {r['speed']} | {r['exit_code']} | {r['stop'].get('kind', '-')} | "
                     f"{tr.get('rms_deg', '-')} | {tr.get('lag_ms') if tr.get('lag_ms') is not None else tr.get('lag_note') or '-'} | {log_state} |")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir}/report.md, report.json, tracking_*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
