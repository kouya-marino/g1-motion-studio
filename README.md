# G1 Upper-Body Motion Studio

Design, preview, save and replay upper-body motions (both 7-DOF arms + Inspire hands) on the G1.
You edit in a browser; the robot replays exactly what the preview showed.

<p align="center">
  <img src="media/slidegrasp.gif" width="900" alt="Slide grasp tab: a robot grasp record recalculated and replayed with its timing chart">
  <br><em>Slide grasp: a robot grasp record loaded, recalculated with the arm server's own code and replayed with its timing chart</em>
</p>

### A quick tour

| Build | Sequence |
|---|---|
| <img src="media/build.gif" width="440" alt="Build tab"> | <img src="media/sequence.gif" width="440" alt="Sequence tab"> |
| Place the target on the table, **Plan pick**: the arm path is planned around the table | Two arm lanes on a timeline; **Play preview** shows the motion before the robot ever moves |
| **Whole body** | **Robot** |
| <img src="media/wholebody.gif" width="440" alt="Whole body tab"> | <img src="media/robot.gif" width="440" alt="Robot tab"> |
| Legs, waist and arms in simulation: presets, keyframes, balance checked on every frame | **Dry run**, then **Play on robot**, live robot view, motor temperatures; **STOP** always on top |

Videos (MP4): [Build](media/build.mp4) · [Sequence](media/sequence.mp4) · [Whole body](media/wholebody.mp4) ·
[Slide grasp](media/slidegrasp.mp4) · [Robot](media/robot.mp4) · full-length recordings in
[`media/full_recordings/`](media/full_recordings). The panel switches between English and Japanese (**EN | JP**, top).

<details>
<summary><b>Screenshots</b></summary>

| | |
|---|---|
| <img src="media/build.png" width="440" alt="Build"> | <img src="media/sequence.png" width="440" alt="Sequence"> |
| <img src="media/wholebody.png" width="440" alt="Whole body"> | <img src="media/slidegrasp.png" width="440" alt="Slide grasp"> |
| <img src="media/robot.png" width="440" alt="Robot"> | <img src="media/charts/timing_chart_en.png" width="440" alt="Slide grasp timing chart"> |

</details>

| Program | What it does | Touches the robot? |
|---|---|---|
| `studio/editor.py` | 3D web editor on the PC, **http://localhost:8080** (`./run_ui.sh`) | never |
| `g1/player.py` | replays a saved sequence through `rt/arm_sdk` | yes (you run it) |
| `g1/hands_test.py` | opens/closes one Inspire hand to confirm port and direction | hands only |
| `g1/g1_agent.py` | on the G1: runs `g1/player.py` for an editor on a PC (remote mode, port 8090) | through the player |

Sequences are JSON files in `sequences/` (dense joint trajectories, radians, pelvis frame). Whole-body designs
(legs, waist, arms) are simulation only, in `wholebody/`, and can never be played.

## Repo layout
| Folder | What | Where it runs |
|---|---|---|
| `core/` | config, robot model (`g1_core`, `fingers`), scene, sequence format + checks, collision, hand mapping | PC **and** G1 |
| `g1/` | `player.py` (the only program that commands the arms), `g1_agent.py`, `robot_runner.py`, `hands_test.py` | G1 (the PC uses `robot_runner`) |
| `studio/` | the editor, timeline, whole body, legs, balance, grasp export, motor temps, `web/`, the Slide grasp tab and its simulator (`slide_grasp/`), EN \| JP (`i18n.py`, `ja_catalog.py`) | PC only, never deployed to the G1 |
| `model/` | Unitree's `g1_description`: the two URDFs + the 61 meshes they use (31 MB, `model/README.md`) | both |
| `third_party/` | `inspire_hand` (hand driver, copied from humanoid-g1; `third_party/README.md`) | G1 |
| `sequences/`, `tests/` | saved arm sequences; tests (no hardware needed) | both (tests: PC) |
| `deploy/` | `deploy_g1.sh`: the robot side to the G1 as a snapshot (*Deploying to the G1*) | PC |

`core/` never imports from `g1/` or `studio/`, and `g1/` never imports from `studio/`: the robot needs only
`core/` + `g1/` + `model/` + `third_party/` + `sequences/`.
On the G1, `g1_stack/env.sh` must be sourced (`G1_STACK`: E-STOP file, agent token, grasp folder). Run programs from the repo root, either as files
(`python g1/player.py ...`) or as modules (`python -m g1.player ...`).

## Branches and setup
| Branch | What | Who writes it |
|---|---|---|
| `main` | tested on the robot | merges from `develop_pc` |
| `develop_pc` | day-to-day work, everything (PC + robot side) | you (feature branches merge here) |
| `develop_g1` | only the robot side (`core/ g1/ model/ third_party/ sequences/` + `SOURCE_COMMIT`) | **CI only**, rebuilt after each green push to `develop_pc` |

CI (`.github/workflows/ci.yml`) runs the tests on Python 3.8 (the robot's) on every push and pull
request; `develop_g1` is built only where the repo's Actions variable `BUILD_G1` is `true`.

**The editor runs on your PC** and reaches the robot through `g1/g1_agent.py` on the G1 (`MOTION_STUDIO_ROBOT`
defaults to `remote`). `MOTION_STUDIO_ROBOT=local` runs the editor and the player on the same machine instead.

**Where what lives**
| | PC (laptop) | G1 |
|---|---|---|
| Code | this repo (you work here: editor, Whole body, all sequences / whole-body files) | a deployed snapshot of the robot side (*Deploying to the G1*) |
| Runs | `python studio/editor.py` → http://localhost:8080 (+ timeline :8083) | `python g1/g1_agent.py` in tmux (:8090) |
| Needs | Python ≥ 3.8 + `requirements-pc.txt`, the token file. **No ROS, no Unitree SDK** | *Setup on the robot* and the token file |

**First-time setup**
1. **PC**: this repo, then *Running on a PC* below (Python packages; the robot model is in `model/`).
2. **G1**: `deploy/deploy_g1.sh` from the PC (see *Deploying to the G1*).
3. **Token** (once): `secrets/motion_agent.token`, the same file on the G1 and on the PC; `secrets/` is
   git-ignored. How to make it: `secrets/README.md`.

**Every session**
1. G1: `cd ~/Workspace/prashant/g1_stack/apps/g1-motion-studio && ./run_robot.sh` (the agent in tmux;
   `./run_robot.sh status | attach | stop`).
2. PC: `./run_ui.sh`: the editor on http://localhost:8080 (Ctrl+C stops it; `--no-sim` skips the Slide grasp
   tab's humanoid-g1 lookup). The Robot tab shows the connection to the G1.

Details: *Running on a PC* and *Remote mode* below.

## Deploying to the G1
The G1 does not hold a repo: it gets a **snapshot** of the robot side (`core/ g1/ model/ third_party/ sequences/`)
of the committed HEAD, plus a `DEPLOYED` file naming the commit. Edit only in the repo, then deploy again.
```
deploy/deploy_g1.sh --dry-run    # what would change on the G1
deploy/deploy_g1.sh              # deploy (G1_HOST / G1_DIR override the target)
```
It refuses with uncommitted changes, from a checkout without `git config robotg1.deploy true`, or while `player.py` /
`g1_agent.py` run on the G1. Code folders are mirrored exactly; `sequences/` is only added to. The first deploy
moves an old git checkout aside (`g1-motion-studio.repo-backup-<date>`). After a deploy that changes hand or
arm handling, run `python g1/hands_test.py --side right` (and left) with someone watching before any Play.

## Setup on the robot
The G1 already has all of this in the g1_stack environment: `source ~/Workspace/prashant/g1_stack/env.sh`.
On another G1 (Jetson, Ubuntu 20.04, Python >= 3.8), set up the robot side once:
1. **CycloneDDS** (the DDS the G1 speaks), C library from the `releases/0.10.x` line of
   https://github.com/eclipse-cyclonedds/cyclonedds (G1: `0.10.5-7-g5041f356`), built and installed;
   set `CYCLONEDDS_HOME` to its install prefix.
2. **unitree_sdk2_python** (`unitree_sdk2py`: `rt/lowstate`, `rt/arm_sdk`, LowCmd CRC), from
   https://github.com/unitreerobotics/unitree_sdk2_python (G1: commit `a035ade`, version 1.0.1):
   `git clone https://github.com/unitreerobotics/unitree_sdk2_python && cd unitree_sdk2_python &&
   CYCLONEDDS_HOME=... pip install -e .` (installs the `cyclonedds` Python binding, 0.10.2 on the G1).
   Its README has the details and the G1 examples.
3. **Python packages**: `pip install -r requirements-pc.txt fastapi uvicorn pyserial` (pinocchio 3.7.0 and
   coal 3.0.1 with their libraries pinned, as on the G1). On Python 3.8, pin 3.7.0 uses a 3.9-only type hint:
   apply `patch -p1 -d "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" < setup/pinocchio-3.7.0-py38.patch` once after installing (the G1's g1_stack carries the same patch).
4. **Code**: `deploy/deploy_g1.sh` from the PC (*Deploying to the G1*). The robot model (`model/`) and the
   hand driver (`third_party/inspire_hand`) come with it; nothing else to download.
5. **Hands**: Inspire RH56DFQ on USB serial; the default ports are the G1's by-id names (`core/config.py`),
   `LEFT_HAND_PORT` / `RIGHT_HAND_PORT` override them. Check with `python g1/hands_test.py --side right`.

Run the tests on the PC: `python -m pytest` (no robot needed; `pytest` and `httpx` for the agent tests).

## Daily use
1. **Edit:** `python studio/editor.py`, open http://192.168.2.207:8080. The panel: **Status** and **STOP robot** on top;
   tabs **Build** (target → Plan pick, Table, move the hand, Add move, Advanced: joint sliders, manual pick, editor
   pose as home), **Sequence** (timeline, lane sliders, preview, Undo/Redo, selected-block card; Home; File),
   **Whole body** (legs + waist + arms, simulation only; see "Whole body") and **Robot** (speed, dry run, play, live view; Settings; Info). Details below.
   - *Pose:* pick the arm, drag the gizmo (the hand follows by IK), type an xyz and press *Move hand to
     xyz*, or use the joint sliders. A colliding hand turns red (its collision shape) and the status line says
     what touches, e.g. "right_inspire_hand (thumb) <-> torso_link".
   - *Hands:* 1 = open, 0 = closed; stored on the next move. The fingers of the 3D model follow the value.
   - *Add move:* name, arms (**right** / **left** / **both**), motion (**joint** = fast free move, **line** =
     straight precise hand path), duration. The move becomes a block at the end of its arm's lane; with *both*,
     one block per lane, both starting at the later lane end so they run together. A move that is too fast
     (> 3 rad/s) or collides is refused with the reason.
   - *Pick helper* (Advanced → Manual pick): object xyz, approach (front / above / side), distances: adds pre-grasp, approach,
     grasp (hand closes), lift as blocks back to back in that arm's lane; hand orientation = gizmo
     orientation. All or nothing.
   - *Sequence tab = a timeline with one lane per arm:* **Right** (red blocks) above **Left** (blue). Blocks
     that overlap in time run at the same time; where a block starts is the offset between the arms; a gap =
     that arm holds still. Change it four ways: **drag** a block (move in time) or its left/right edge (change
     start or end); **click** a block to select it; **slide** a handle of the lane sliders below it (one handle
     per block start and end); **type** Start and Duration in the *Selected block* card and press **Set**.
     Times snap to 0.1 s, a block lasts at least 0.2 s, blocks of one lane never overlap. Every edit is
     re-checked (speed, line followable, self-collision of both arms together); a refused edit snaps back and
     the status line says why (and when, for a collision). **Undo** / **Redo** keep the last 20 edits.
     The card also sets the hand at the end of the block, *Drag its point in 3D* (block end points: red =
     right lane, blue = left; clicking one also selects it), *Take robot's arm pose* (that block ends at
     the G1's measured arm pose) and **Delete**. **Play preview** shows a green playhead on the timeline.
     The timeline is a small page the editor serves on port **8083** (`config.TIMELINE_PORT`) and shows
     inside the panel; open the editor by the robot's IP and both ports must be reachable.
   - *File:* Save (asks before overwriting), Load selected, **Delete selected** (asks first: "Delete 'NAME'?
     This removes sequences/NAME.json."; what is open in the editor stays). Saved files hold the compiled steps
     the player runs plus the editable timeline; older files without a timeline still load (each old step
     becomes blocks back to back).
   - **Home:** the default home is the G1's own default arm position (elbows ~56°, measured 2026-10-22).
     If the arms rest elsewhere, press **Use robot pose as home** (Robot panel); the player refuses a start
     offset above 60°.
2. **Check:** `python g1/player.py sequences/NAME.json --iface eth0 --dry-run` — validates, reads the
   measured arm pose, prints measured vs first-sample angles and the start offset. Nothing is sent.
3. **Play** (see Safety first): stop the arm server (WebApp Menu → Modules → g1-armserver), then in tmux:
   `python g1/player.py sequences/NAME.json --iface eth0 --speed 0.25`, press Enter. Options:
   `--no-hands`, `--no-return`, `--hold-at-end 60` (Ctrl+C releases), `--speed 0.25..1.0`, `--force-start`, `--sim` (unitree_mujoco, not installed yet).

## Table
Build tab → **Table**: a table in front of the G1, drawn in 3D and checked like the G1's own body.
- Top 60 cm wide (across the G1, y) x 35 cm deep (x), 3 cm slab, four legs (drawn only).
- **Show table** (default on; off = not drawn, not checked), **Height** floor to the top surface (50–120 cm,
  default 76.5), **Near edge from waist** (pelvis origin to the near edge along x, 10–60 cm, default 25),
  **Shift** left (+) / right (−) (±30 cm, default 0). The panel shows where the top is in the pelvis frame.
- Heights are from the floor; the editor works in the pelvis frame, so it uses **Pelvis above floor**
  (Robot → Settings, default 70.8 cm = the G1's odometry standing in walk mode, 2026-10-28;
  `config.PELVIS_HEIGHT`). **Check it once with a tape** (floor to the pelvis origin). One value for
  everything: the floor grid, the centre-of-mass view (shadow and support outline) and the table, so the
  table legs stand on the grid. Changing the field moves all of them. The URDF at the G1's measured leg
  angles puts the soles 76.3 cm below the pelvis, so the drawn feet end ~5 cm under the grid until the
  tape settles it (Live joints shows "Pelvis … above the soles").
- Arm links and hands must stay **≥ 1 cm from the table top** (`SCENE_MARGIN`; legs are not checked).
  Every check that looks for self-collision also checks the table: Add move, pick helper, timeline edits,
  Save, dry run / robot run (player preflight) and Export for grasp, e.g. "collision at 2.7 s: right hand
  (little finger) 0.8 cm from the table top (min 1 cm)". Contact in the preview turns the table top (and a hand) red.
- Changing the table re-checks the current sequence; if it now hits the table, Save and robot runs are
  refused until the table or the moves change. The table is not part of Undo.
- Saved with the sequence under `"scene": {"table": {"enabled", "height", "edge_x", "shift_y",
  "pelvis_height"}}` (metres). Loading a file restores its table; files without `scene` (older ones) load
  with the table off, as they were made. The player and Export for grasp check the table the file has.
- Plan pick over the table starts with an **above table** move (joint, 1.5 s): the palm centre rises to
  top + 1 cm margin + 4.5 cm hand radius + 5 cm (`PICK_TABLE_CLEARANCE`), so the pre-grasp swing passes
  over the near edge instead of brushing it and the hips. Only with the table on, the object above its top
  and the hand below that height; table off: the pick is as before.
- More scene objects are added in `core/scene.py` (registry `KINDS`).

## Pick target
Build tab, top: **Target** = **Ball / Water bottle / Chips** (default: water bottle). Plan pick grasps the
bottle at the middle of its height and the ball at its centre (approaches front / above / side); the chips
bag **lies flat** and is taken **from the top**: from the front with the palm down and the fingers forward
first (hand rolled -90 deg right / +90 deg left, `PICK_FIRST_ROLL`; then front / above / side) at its top centre — with the
table on, no lower than the hand may reach over the table (capsule 4.5 cm + 1 cm margin; a 5 cm bag's
top is lower, so the hand stops just above it, which is where a recorded approach should end). These two
heights still use the 4.5 cm radius (`HAND_CAPSULE_RADIUS`) with the hand model; whether the pick passes is
decided by the hand's real shape (an open hand pointing down reaches 14 cm below the palm centre, a closed one 7 cm).
- Typical sizes, editable under **Target size**: water bottle (500 ml) cylinder 6.5 cm across x 21 cm,
  chips bag lying flat 15 cm deep x 22 cm across x 5 cm tall, ball 5 cm
  (`config.TARGET_SIZES`). **Target yaw** turns it about the vertical (0 = facing the G1, ±90°).
  Changing the type or size keeps its bottom where it was.
- **Plan pick can take a while** on the Jetson (valid picks 3–80 s: it tries every arm / approach / hand
  orientation). The status line shows progress ("trying right/side (14 of 42)") and **Cancel planning**
  stops it; a safety limit gives up after 3 min (`config.PICK_TIME_LIMIT_S`).
- Starts **standing on the table top**, 10 cm behind the near edge, y = −0.20 (right of the G1).
  **Target centre xyz** and the green gizmo move it freely (x, y, z); **Place on table** stands it on the
  table top again (x, y kept). The line under it says whether it stands on the table, floats above it or
  sits inside it. The table does not carry it along when the table moves.
- Drawn in 3D; **not** a collision obstacle (the hand closes on it).
- Saved with the sequence: `"scene": {"target": {"type": "bottle" | "chips" | "ball", "size": [depth x,
  width y, height z], "position": [x, y, z] (centre, pelvis frame), "yaw_deg"}}` (metres, degrees). Files
  without a target load and keep the editor's current one.

**After the grasp** (Build tab): **put it back** (default) lowers the object again, opens the hand and backs out
the way it came (back out, turn back, back above table), so the hand ends open where the pick started and the
return to the start is the pick's first move backwards (with the hand closed the return passes the hip or the
table's near edge and the dry run may refuse it); **hold** keeps holding after the lift. **Sag compensation (cm)**
makes Plan pick aim higher: the arms hang 5-6 cm below their command at a reach on the table (measured), so a
palm-down chips grasp is aimed 3 cm higher by default, so the palm presses lightly on the bag (`PICK_SAG_COMPENSATION_CM`; 0 for the other targets).
A pre-grasp joint move that would dip into the table (a joint move is straight in the joints, not for the hand)
gets a **turn hand** step: the hand turns to the grasp orientation `PICK_TURN_RAISE` above the "above table" spot.

**Thumb first** (bottle and ball, `PICK_THUMB_FIRST`): during Plan pick's **pre-grasp** the thumb turns to
`INSPIRE_THUMB_ROTATE_CLOSED` (opposed to the fingers, about 90 deg) with the fingers open, and stays there through
the approach; the **grasp** then only bends the fingers and thumb round the object. The **release** opens the fingers
again with the thumb still opposed, the hand backs out like that, and the thumb turns back on the way up (above the
table). As hand values: `INSPIRE_THUMB_FIRST` (0.5) is "thumb opposed, fingers open"; those steps carry
`"thumb_first": ["right"]` in the file. All other steps (and the chips grasp) close everything together as before.

In **Play preview** and the **live robot view** the object goes with the hand that grasps it: when a hand closes
with the palm within 12 cm of the object it is carried along, and it stays where the hand opens (`studio/carry.py`;
display only, the target's planned position does not change, and it is back in place when the preview or live view
ends). In the live view this needs the hand values of a run (Use hands on).

The water bottle and chips are drawn as textured models (`studio/objects/`, NVIDIA SimReady, CC BY 4.0) scaled
to the target's size; the collision check uses the simple shapes (cylinder, box).

## Inspire hands in the model
The 3D model, the centre of mass and the collision check use Unitree's G1 with **Inspire RH56DFQ hands**
(`g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf`, `config.URDF_PATH`). `MOTION_STUDIO_HANDS=0 python studio/editor.py`
(or the player/tests) switches back to the old hand-less model with its 4.5 cm hand capsule.
- **Arms unchanged:** the fingers are not arm joints. IK, timelines, sequence files, Export for grasp and the
  player stay 7 joints per arm; the palm centre (`TCP_OFFSET`, 12 cm in front of the wrist) is where it was,
  so picks, exports and recorded sequences keep their positions.
- **Fingers follow the hand value** (1 open, 0 closed) in the editor pose, Play preview, the timeline (the
  block end shows its hand) and the live view while a run drives the hands (the hands are not measured: with
  **Use hands** off, or in the read-only live view, they are drawn open). The six driven joints use the G1's
  driver convention (`core/hands.py`, humanoid-g1 `hand_actions`): register 1000 = open, 0 = closed for little,
  ring, middle, index, thumb bend and thumb rotation, and "closed" keeps the thumb rotation at 150 (across the
  palm). A register value maps linearly onto the URDF joint's limits (1000 = straight, 0 = fully bent); the
  six other finger joints follow the URDF's `<mimic>` tags (`core/fingers.py`).
- **Mass:** each hand counts with `HAND_MASS_KG` = 0.54 kg (RH56DFQ datasheet; the URDF says 0.19 kg, the
  hand-less model had a 0.17 kg rubber-hand stub). The hand links' masses and inertias are scaled to it. The
  CoM moves a little forward/out with the arms reaching. **Weigh one hand** and set the value.
- **Collision:** the hand is its palm and 12 finger links, each the convex hull of its mesh, at the finger
  pose of the moment: open, the fingers reach 14 cm past the palm centre and the thumb sticks out 12 cm
  sideways; closed, 7 cm and 4 cm (the capsule: 2 cm and 4.5 cm). Same 2 cm
  rules against the body and the table. Not checked: the links of one hand against each other, and a hand
  against its own forearm (elbow and wrist links). Messages name the part: "right hand (thumb)".
- **What is refused changes:** compared with the 14 cm capsule, an open hand pointing down over the table
  needs ~12 cm more height (closed: ~5 cm); a hand pointing forward over the table is about the same (palm edge ~4.4 cm below
  the palm centre); hands close together (both arms) can now touch where the capsules passed. Saved files
  are re-checked when loaded, never changed: `test_both_arm` now collides (the left thumb ends inside the
  right palm), the others are clear.

## Whole body (simulation only)
The **Whole body** tab designs and simulates whole-body sequences (all 29 joints: legs, waist, arms) with a
balance check on every frame. **There is no robot code in it**: nothing can be played on the G1. Files go to
`wholebody/<name>.json` (`"kind": "wholebody"`); `sequence.validate_sequence` refuses them, so `g1/player.py`, the
arm server's grasp export and the arm editor's file list never open one.

1. Tick **Show whole body in 3D** (any edit in the tab ticks it): the model shows the tab's pose with the soles
   on the floor grid; the arm editor's helpers (block points, its CoM, gizmo) are hidden until you untick it.
2. Make a pose (folder **Pose**):
   - **Preset**: Stand (`STANDING_LEGS`), Half squat (pelvis 9 cm down), Deep squat (17 cm), or **Body down**
     (0 .. 20 cm), which solves both legs: soles flat on their spots, pelvis tilt and spot above the feet kept.
   - **Left / Right leg** sliders (6 each). With **Keep feet flat** (default) one joint moves and the other five
     of that leg are re-solved so the pelvis keeps its tilt with that sole in place (it may turn and shift), then
     the other leg is re-solved onto its sole. Off: only that joint moves (a foot then lifts or tilts, and the
     pose fails the feet check).
   - **Waist** (yaw, roll, pitch); **Arms from**: Home (the arm sequence's start), the end of the arm
     sequence, or the arm editor's pose, then **Set arms**; a **hand** value per side.
3. **Add keyframe** (name + duration >= 0.5 s, the time to move into it; the first moves from standing with
   the default arms, hands open). Select one in **Selected** to load its pose; **Update selected**, Up, Down,
   Delete, Undo, Redo, Clear. Between keyframes: minimum-jerk in joint space at 50 Hz.
4. **Preview** plays the list in 3D; **Show worst frame** shows the frame with the smallest CoM margin.
5. **File**: Save / Load / Delete in `wholebody/`. Loading brings the file's table, like an arm sequence.

**Checks on every compiled frame** (one failing frame refuses the edit, with the time and the reason):

| Check | Rule |
|---|---|
| Feet | each sole tilted <= 2 deg and within 5 mm of its standing spot (`WB_MAX_SOLE_TILT_DEG`, `WB_FOOT_MOVE_TOL`) |
| Centre of mass | floor shadow inside the support area of both feet by >= 2 cm (`WB_MIN_COM_MARGIN`; pelvis tilted as the feet put it) |
| Joint limits | all 29 joints inside the URDF limits |
| Speed | legs <= 1.0, waist <= 1.0, arms <= 3.0 rad/s (a refusal names the shortest duration that passes) |
| Collisions | whole-body self-collision (2 cm), every part except the feet above the floor (1 cm), the table if shown (1 cm) |

The readout shows the pose (pelvis height, CoM margin, the first problem) and the sequence (min CoM margin,
worst frame, lowest pelvis, peak speeds); the support outline is green, red below the 2 cm margin.

How it is simulated (`studio/legs.py`, `studio/wholebody.py`):
- **Floor frame**: the G1 standing at `STANDING_LEGS` with both soles on z = 0, pelvis above x = y = 0. At these
  measured angles the URDF soles are ~2.5 deg pitched in the pelvis frame, so standing the pelvis leans ~2.5 deg
  forward (as a standing G1's IMU shows) and stands **0.761 m** above the soles. The feet never move: for any
  leg angles the pelvis is placed where both soles best match the stance, and how far they are off is the feet
  check. Quasi-static: "it would stand still in each frame", not "it will not fall when played fast".
- **The floor in this tab** is the soles' floor (URDF legs), drawn on the grid; the Build tab's floor is
  `PELVIS_HEIGHT` (0.708 m, odometry) below the pelvis. The table is checked from the soles' floor: its height
  above the floor and its distance from the standing pelvis, fixed while the pelvis moves.
- **Squat depth**: with the pelvis tilt kept, the ankle pitch reaches its limit (-0.87 rad) at ~18 cm down
  (pelvis ~0.58 m); the CoM margin there is still ~7 cm with the default arms. Deeper would need the pelvis to
  lean forward.
- **Leg collision shapes**: hips, thighs (hip yaw link), shins (knee link) and ankle pitch links are meshes;
  a **foot has no shape** in the URDF, only its four 5 mm sole spheres, so foot vs foot or foot vs the other
  shin is not seen. Pairs already touching while standing (e.g. thigh vs pelvis) are never checked.
- **Speed**: ~5 ms per frame on the G1's Jetson (CoM + collision + floor + feet); a 10 s sequence is ~3 s to
  check, and unchanged moves are not checked again.

## Slide grasp (simulation only, optional)
The **Slide grasp** tab simulates humanoid-g1's slide grasp on this PC with the arm server's own code; nothing
here moves the robot. The calculation runs in a separate process (`studio/slide_grasp/worker.py`), so its
stand-ins for pinocchio / pink / serial never touch the editor.
1. **Record**: *Fetch new records from the robot* (reads the arm server's grasp records), pick one, *Load record*:
   its bag, table and arguments fill the panel and it is calculated at once; the 3D view switches to the
   simulation (*Show slide grasp in 3D*; off = the arm editor again).
2. **Scene / Motion**: change values ([record] / [changed] / [assumed] after each), arm, raise_deg, start pose,
   code version, time scale; tests: drag the blue waypoints, finger angles and forces, non-stop motion, the motion
   after a missed grasp. *Calculate*.
3. **Playback**: time slider, play / stop, the timing chart (plan vs the robot's record, finger angles and
   forces, distance to the table), camera presets. **Result**: passes / refused (the robot's own reason), per stage
   times and table distance. **Export summary** writes `studio/slide_grasp/out/brief_*`.

**Optional:** this tab needs a humanoid-g1 checkout (the arm-server code, not included in this repo):
`G1SIM_HUMANOID_REPO`, else `../humanoid-g1`, else the G1's copy through `~/robot` (`run_ui.sh` mounts it), and
matplotlib. Without them the tab shows *Not available* and says what is missing; the editor, whole body, checks
and Robot tab work the same.

## Status notifications
Every status line is also shown as a coloured notification at the top left of the 3D view
(`studio/status_banner.py`): **red** for a refusal or error (collision, out of reach, too fast, dry run refused,
run aborted; it stays until the next message), **orange** for a warning (late, cancelled; 8 s), **green** for
success (planned, dry run OK, run finished, added, loaded, saved; 4 s). Progress lines (planning ..., playing on
the robot) show nothing. `MOTION_STUDIO_BANNER=0` turns them off. **Move hand to xyz** now also says when the new
pose collides ("moved, but collision: ...").

## Language (EN | JP)
The **EN | JP** switch at the top of the panel changes every label, hint, tab, option and fixed text at once
(`studio/i18n.py`, Japanese in `studio/ja_catalog.py`, keyed by the English text). The code keeps working with
the English values. `MOTION_STUDIO_LANG=ja` starts in Japanese. Text built at run time (some status lines, the
pose and robot lines) is still English in JP mode.

## Playing from the editor (Robot panel)
The editor can start `g1/player.py` for you; the player still does every check and ramp.
1. Stop **g1-armserver** (WebApp Menu → Modules). Remote in hand, 1 m clear.
2. **Use robot pose as home** — reads the real arm angles (read-only), so the sequence starts where the arms are.
3. Build or load the sequence; check it with **Play preview**.
4. Set **Speed** (0.25 first), **Use hands** (off until the hands are fitted), **Return to start**.
   **Hold at end (max 60 s)** keeps the arms at the last pose until **STOP robot** (or 60 s), instead of
   returning. Whatever the choice, the run ends by handing the arms back to the G1's controller over 3 s,
   which brings them to the default pose; STOP does the same.
5. **Dry run** — the log shows measured vs first-sample angles and the start offset. **Play on robot** is
   enabled only after a successful dry run of exactly this sequence and these options; any change needs a new
   dry run, and so does every real run. Each dry run writes its own `sequences/.robot_run_*.json` and Play
   runs exactly that file (the player checks its sha256); a dry run or Play is refused while the player runs.
6. **Play on robot** → type **PLAY** in the dialog → Start.
**Live robot view** (read-only, also while the arm server runs) shows the whole robot at 30 Hz: arms, waist,
   legs and the pelvis tilt from the IMU (feet kept on the floor; walking and turning are not shown).
   **Live joints** lists all 29 joint angles, the IMU and where the hands, feet, torso and head are.
   The fingers show the hand values the player sends (only with **Use hands**), else open.
   Centre of mass: grey = standing normally, red = simulated (planned pose during a run), blue = the robot.
7. **STOP** at any time releases the arms smoothly over 3 s (same as Ctrl+C). If the last browser
   disconnects (Wi-Fi drop, tab closed) or the editor exits, the run is stopped the same way.

## Running on a PC (Ubuntu / macOS / Windows via WSL)
The editor and the Whole body tab run on any PC with Python ≥ 3.8; nothing in them needs the Unitree SDK,
the hands driver or `systemctl` (only `g1/player.py` does, and it stays on the G1). Robot actions then go
through the G1 agent (*Remote mode*); without it the Robot tab just says "not connected".
1. Code: clone this repo.
2. Python: `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-pc.txt`
   (numpy, pinocchio 3.7.0 + coal 3.0.1 via the `pin` wheels, viser 1.1.1, yourdfpy 0.0.60, trimesh,
   websockets). Python 3.8 only: then `patch -p1 -d "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" < setup/pinocchio-3.7.0-py38.patch`.
   - **Ubuntu**: as above.
   - **macOS**: as above; if `pin` does not install, use conda-forge: `conda install -c conda-forge
     pinocchio coal`, then `pip install viser==1.1.1 yourdfpy==0.0.60 trimesh websockets`.
   - **Windows**: inside WSL 2 (Ubuntu) exactly as on Ubuntu; open the editor in the Windows browser at
     http://localhost:8080 (WSL forwards localhost).
3. Robot model: nothing to do, it is in the repo (`model/`). `MOTION_STUDIO_MODEL_DIR` can point at another
   g1_description folder (same file names + `meshes/`), e.g. to try a newer Unitree release.
4. `python studio/editor.py`, open http://localhost:8080 (the timeline uses port 8083 too). Sequences and
   whole-body files stay in this folder on the PC.
5. Tests: `python -m pytest` (the agent tests need `fastapi`, `uvicorn` and `httpx` too).

## Remote mode (editor on a PC, robot through g1_agent.py)
Two ways to run, chosen by `MOTION_STUDIO_ROBOT` when the editor starts (the Robot tab's first line shows
which, and in remote mode the connection, agent version, G1 busy / idle, web E-STOP, g1-armserver,
hand ports and when rt/lowstate was last seen):
- **remote** (default on this branch): editor on the PC, robot through `g1/g1_agent.py` on the G1.
- **local**: everything on the G1; the editor starts `g1/player.py` itself.
- **remote**: the editor on a PC; `g1/g1_agent.py` on the G1 starts `g1/player.py` there. Dry run, Play,
  STOP, Read pose / Take robot pose and Live robot view work as in local mode, with the same dialogs.

| Setting (environment) | Default | |
|---|---|---|
| `MOTION_STUDIO_ROBOT` | `remote` | `local` or `remote` |
| `G1_HOST` | `192.168.2.207` (`DEFAULT_G1_HOST` in `core/config.py`) | the G1's Wi-Fi address, used by the editor, `run_ui.sh` and `deploy/deploy_g1.sh`; when the G1 moves, change that one line |
| `MOTION_STUDIO_AGENT` | `http://<G1_HOST>:8090` | the agent on the G1 |
| `MOTION_STUDIO_AGENT_TOKEN_FILE` | `secrets/motion_agent.token` | the shared token (PC and G1) |
| `MOTION_STUDIO_MODEL_DIR` | `model/` | another g1_description folder (optional) |

**Token**: `secrets/motion_agent.token`, the same file on the G1 (in the deployed folder) and on the PC (in this
repo). `secrets/` is git-ignored, so it never reaches GitHub; deploys never touch it. Make it once on the G1 and
copy it to the PC (`secrets/README.md`):
```
cd ~/Workspace/prashant/g1_stack/apps/g1-motion-studio && mkdir -p secrets     # on the G1
python3 -c 'import secrets; print(secrets.token_hex(32))' > secrets/motion_agent.token && chmod 600 secrets/motion_agent.token
scp unitree@192.168.2.207:Workspace/prashant/g1_stack/apps/g1-motion-studio/secrets/motion_agent.token secrets/   # on the PC
chmod 600 secrets/motion_agent.token
```
The agent refuses to start without the file, with a token shorter than 32 characters, or with a file others
can read.

**Start the agent on the G1** (by hand, inside tmux, so a closed SSH session does not end it):
```
tmux new -s motion-agent
source ~/Workspace/prashant/g1_stack/env.sh
cd ~/Workspace/prashant/g1_stack/apps/g1-motion-studio
python g1/g1_agent.py            # --port 8090, --token-file FILE, --iface eth0
```
It logs every request, refusal and player line to the terminal. Then on the PC:
```
python studio/editor.py             # remote mode and secrets/motion_agent.token are the defaults
```

What the agent does and refuses (the player keeps every one of its own checks: validation, joint limits,
speed, collision, start offset, g1-armserver, the arm lock, the sha256 of the confirmed file):
- Every request needs the token (`Authorization: Bearer`); wrong or missing → 401, nothing done.
- **One editor at a time**: the first editor's stream holds the agent; a second is refused until the first
  disconnects (or is silent for 3 s, `AGENT_SESSION_TIMEOUT_S`).
- **Dry run** uploads the editor's run file (its sha256 checked on both sides); the agent saves it as
  `sequences/.robot_run_agent_*.json` on the G1, runs the player's dry run with the G1's real start pose and
  answers its output and a signature. **Play** names that upload, its sha256 and the signature; the
  agent builds the player's command line itself (speed, hands, return / hold only; never `--force-start`).
- Play is refused while the player runs, while the **web E-STOP is latched** (`config/estop.json`, read as
  the arm server does: unreadable = latched) and while **g1-armserver** is active (or cannot be checked).
- **Heartbeat**: the editor sends one every 0.2 s. None for **1 s during a run** (Wi-Fi lost, PC asleep,
  editor killed) → the agent sends the editor's STOP: the player releases the arms smoothly over 3 s. A web
  E-STOP latched during a run does the same. The player gets one SIGINT per run, however many STOPs come.
- **STOP robot** in the editor = `POST /stop` (works without the stream too, e.g.
  `curl -X POST -H "Authorization: Bearer $(cat TOKEN)" http://192.168.2.207:8090/stop`). If the agent
  cannot be reached, the editor closes the stream, so the heartbeat stop follows within 1 s.
- Plain HTTP on the robot Wi-Fi: the token keeps other clients out, it is not encrypted.

API (all with the token; the actions with the stream's `X-Session`): `GET /status`, `GET /log`,
`POST /dry-run` {content, sha256, options}, `POST /play` {run_id, sha256, signature}, `POST /stop`,
`POST /read-pose`, `POST /live` {on}; `WS /stream`: hello, log, state (newest only), result, status; the
editor sends `{"type": "hb"}`.

## Export for grasp (arm server sequence grasp)
The arm server grasps a bottle or a chips bag in stages, from files recorded here (Sequence tab → File →
**Export for grasp**). Two kinds: a **sequence** is played as recorded; a **pose** is only its last
frame: the arm server reaches it with a smooth joint move (any exported sequence works, a one-pose one too).

| Role | File | Kind | Rules |
|---|---|---|---|
| approach | `<object>_<side>_approach.json` | sequence | starts near idle, ends with the hand open in front of the object |
| carry | `<object>_<side>_carry.json` | pose | after the arm server's grasp and lift: where the arm holds the object |
| serve | `<object>_<side>_serve.json` | pose | where the arm hands the object over (the hand opens in a separate step) |
| home | `<side>_home.json` (`right_home`, `left_home`) | sequence | **no object**; ends at the arm server's idle pose (the arm server blends into its start from any stage) |

1. Build the path for ONE arm (only that arm may move) and press Save as usual.
2. Choose **Object** (bottle / chips; greyed out for home), **Side** (where the object is, seen from the G1:
   right = right arm + right hand) and **Role**; the panel shows the file name, e.g. `bottle_right_approach.json`
   or `right_home.json`.
3. **Export for grasp** writes the current sequence (what Save writes) to `$G1_STACK/assets/grasp_sequences/`
   (`GRASP_SEQUENCE_DIR` overrides; with neither set, e.g. on a PC, nothing is written). An existing file is replaced only with **Overwrite** ticked (it unticks
   after each export). The status line shows the path, where the hand ends (pelvis frame), the stage paths
   checked and those not checked yet, or every problem.

Nothing is written unless all checks pass (`studio/grasp_export.py`; the arm server repeats the first group at run time):
- the arm server's checks: version 1, rate > 0, N x 7 trajectories, joint limits, ≤ 3 rad/s, steps join
  (≤ 0.05 rad), the other arm still (≤ 0.02 rad), an approach ends with that hand open (≥ 0.9);
- Motion Studio's checks: valid sequence file, speed per step, self-collision of both arms, and the table
  when the sequence has one (≥ 1 cm from the top);
- per role: an approach starts within 0.35 rad of the arm server's idle pose (the arm server refuses
  farther; `config.ARM_SERVER_IDLE`, copied from humanoid-g1 `arm_positions.py` IdlePosition); a home ends
  at idle (that arm within 0.05 rad); an approach, carry and serve end in front of the G1 (palm centre
  x ≥ 0.10 m) and on its side (right: y ≤ +0.05 m, left: y ≥ −0.05 m), so an arm never reaches across;
- **stage paths**: the arm server has no collision model and moves between stages with a joint move, so
  the moves the exported file takes part in are checked here, as a straight line in joint space (both arms,
  sampled every 0.02 rad), against the body and the table of each of the two files:
  carry end → serve end (same object), serve end → home start, carry end → home start and approach end →
  home start (any object), all on the same side. The other end is read from the export folder; a move whose
  other file is not exported yet is listed as *not checked* (not an error). A hit is reported with the move
  and where, e.g. `bottle approach -> home: right hand 0.6 cm from the table top (min 1 cm) at 26%`.
  So export in any order, and re-export (Overwrite) a file whose partner changed to check again.

The file is the sequence plus `object` (null for home), `side`, `role`, `source` (the saved sequence it came
from; null if never saved) and `exported` (time). It is written to a temporary file and renamed.

## Safety (always)
- Run the player **inside tmux** (a Wi-Fi drop must not kill it mid-motion); keep the **Unitree remote in
  hand**; **1 m clear** around the arms.
- Order: preview in the editor → `--sim` (when available) → real robot at `--speed 0.25` → full speed.
- Only one writer on `rt/arm_sdk`: the player refuses while `g1-armserver` runs, and a second player refuses
  while one runs (flock on `/tmp/g1_arm_sdk.lock`, `config.ARM_SDK_LOCK`; dry runs take no lock). Do not
  start dances or arm actions from the WebApp while the player runs.
- Every step's joint angles must be inside the URDF limits (0.01 rad tolerance) or the player refuses.
- The player ramps arm control in over 5 s from the measured pose and **always** releases over 3 s
  (end, Ctrl+C, SIGTERM, error). It aborts if `rt/lowstate` stops for 0.2 s or an arm lags its command by
  0.35 rad for 0.3 s (contact). A loop tick more than 20 ms late pauses the trajectory (no catch-up burst);
  more than 0.3 s late aborts (`LOOP_LATE_SHIFT_S`, `LOOP_LATE_ABORT_S`). The legs stay under Unitree's balance controller; waist and legs are never
  commanded.

## Items to verify on the robot (in this order)
- [x] DDS interface: `eth0` holds 192.168.123.164 (dry run read `rt/lowstate` on it).
- [ ] `rt/lowstate` arm angles match the preview at rest (compare the dry-run printout with the sliders).
- [ ] Inspire hands fitted; `python g1/hands_test.py --side right` (and left): correct hand moves, opens
      fully, closes to a fist. Ports default to the G1's by-id names (`core/config.py`, same as
      `g1_stack/config/humanoid-g1.env`); `LEFT_HAND_PORT`/`RIGHT_HAND_PORT` override them. Report a reversed direction.
- [ ] `TCP_OFFSET` (0.12 m along the hand) measured from the wrist to the palm centre.
- [ ] Hand model matches the real hand: fingers open/close and the thumb rotates across the palm as in the
      preview (`g1/hands_test.py` next to the editor at the same value); hand weight (`HAND_MASS_KG` 0.54 kg,
      datasheet). Hand-less model only: the capsule (radius 4.5 cm, length 14 cm) covers the real hand.
- [ ] `Q_REST` (from the arm server's idle pose) looks relaxed in the preview.
- [ ] Example pick reaches within 2 cm of a measured object position.
- [ ] Pelvis height (`PELVIS_HEIGHT` 0.708 m, odometry): tape, floor to the pelvis origin, standing.
- [ ] Target sizes match the real bottle and chips bag.
- [ ] Ctrl+C during motion releases the arms smoothly.
- [ ] Remote mode (agent in tmux, editor on the PC): status, live view, read pose, dry run, a short play,
      STOP; then pull the PC's Wi-Fi during a slow play: the arms release within ~1 s.
- [ ] URDF revision: `model/g1_29dof_rev_1_0*.urdf`; confirm the G1 is rev 1.0.

## G1 differences from the original spec
- Python: the g1_stack venv (3.8), not a separate conda 3.10 environment.
- Hands: serial Modbus through `third_party/inspire_hand` (copied from humanoid-g1; by-id ports), not
  DDS `rt/inspire/cmd`. Writes run in a background thread so they never stall the control loop.
- IK: the posture pull uses the exact null-space projector, and a posture-free solve finishes when the
  pull would cost convergence; "reached" means within 1 mm / 0.5°.
- Collision: links up to two joints apart are not checked (they sit within 2 cm by design); nor the links of
  one hand against each other or a hand against its own forearm.

## Measurements on the robot
`./run_robot.sh log` starts the agent with run logs: every play writes each control tick (command, measured
joints, weight) and the stop events to `logs/runs/` on the G1 (`g1/run_log.py`; off otherwise, and it never changes
a run). `tools/run_report.py` turns them into tracking error and lag, STOP and Wi-Fi-loss timing and pick accuracy;
`tools/check_sequence.py FILE` runs the player's checks on any PC. The session checklist and sheets:
`docs/robot_session.md`.

## Third-party code and data
| What | From | License | Used for |
|---|---|---|---|
| G1 robot model: 2 URDFs + 61 meshes | [unitree_ros](https://github.com/unitreerobotics/unitree_ros/tree/master/robots) `robots/g1_description`, commit `5994d4f` | BSD-3-Clause, `model/LICENSE` | copied unchanged into `model/` (`model/README.md`) |
| `unitree_sdk2py` | [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) | BSD-3-Clause | installed on the robot: `g1/player.py` (DDS, LowCmd, CRC) |
| Arm gains `KP_ARM`, `KD_ARM`, `KP_WRIST` | unitree_sdk2_python `example/g1/high_level/g1_arm7_sdk_dds_example.py` | BSD-3-Clause | `core/config.py` |
| CycloneDDS + Python binding | [eclipse-cyclonedds](https://github.com/eclipse-cyclonedds) | EPL-2.0 or EDL-1.0 | under `unitree_sdk2py` |
| Inspire hand driver | humanoid-g1 `inspire_hand/`, commit `e3154c2` (same author) | MIT, this repo's `LICENSE` | copied unchanged into `third_party/inspire_hand` (`third_party/README.md`) |
| Arm-server idle pose and waist gains | humanoid-g1 `upper_body/arm_positions.py` (IdlePosition), `arm_control_3.py` (same author) | MIT, this repo's `LICENSE` | `Q_REST`, `ARM_SERVER_IDLE`, `WAIST_KP`/`WAIST_KD` in `core/config.py` |
| `setup/pinocchio-3.7.0-py38.patch` | a 3-line change to pinocchio 3.7.0's `shortcuts.py` type hints, as in the G1's g1_stack | BSD-2-Clause (pinocchio) | lets pin 3.7.0 import on Python 3.8 |
| Pinocchio, coal | [stack-of-tasks/pinocchio](https://github.com/stack-of-tasks/pinocchio), [coal-library/coal](https://github.com/coal-library/coal) | BSD-2-Clause, BSD | kinematics, IK, centre of mass, collision |
| viser, yourdfpy, trimesh | [nerfstudio-project/viser](https://github.com/nerfstudio-project/viser), [clemense/yourdfpy](https://github.com/clemense/yourdfpy), [mikedh/trimesh](https://github.com/mikedh/trimesh) | Apache-2.0, MIT, MIT | the editor's 3D view, URDF and mesh loading |
| FastAPI, uvicorn, websockets | fastapi, encode/uvicorn, python-websockets | MIT, BSD-3-Clause, BSD-3-Clause | the G1 agent and the editor's link to it |
| pyserial, NumPy | pyserial, numpy | BSD-3-Clause | hand serial port; arrays everywhere |
| Water bottle and chips models | [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) `food_beverage_bottledWater_b01`, `food_processed_chips_a01`, © NVIDIA Corporation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `studio/objects/*.glb`, converted to glTF by `tools/convert_simready.py` (`studio/objects/README.md`); 3D view only |

Files copied into this repo keep their upstream content and license; installed packages are not
redistributed here.

## License
MIT (`LICENSE`). The robot model in `model/` keeps its own license (BSD-3-Clause, `model/LICENSE`), the target
models in `studio/objects/` theirs (CC BY 4.0, NVIDIA; `studio/objects/README.md`); `third_party/inspire_hand` comes
from the author's humanoid-g1 and is MIT as well.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Editor page empty | `python studio/editor.py` running? Port 8080 free? Use the robot's Wi-Fi IP. |
| Timeline box says "waiting for editor..." | Port 8083 (`TIMELINE_PORT`) blocked or used by another program; restart the editor. |
| "too fast" when adding a move | make the block longer |
| "collision at T s: ... (blocks ...)" | shift one arm's block in time, or add an intermediate move that goes around |
| "line cannot be followed" | out of reach or an arm flip: use a joint move first |
| Player: "g1-armserver is running" | stop it from WebApp Menu → Modules |
| Player: "no rt/lowstate" | robot on? `--iface` is the interface with 192.168.123.164 (`ip addr`) |
| Player: start offset above 60° | move the arms closer to the first pose, rebuild with a home near rest, or `--force-start` |
| Robot tab: "remote ... not connected" | agent running in tmux on the G1? `MOTION_STUDIO_AGENT` URL / port 8090 reachable from the PC? |
| "token refused" / agent answers 401 | the PC and G1 token files differ; copy the G1's file again |
| "another client is connected" | another editor holds the agent; close it (freed 3 s after it goes silent) |
| Agent will not start: token file | create it as in *Remote mode*, `chmod 600` |
| "frequent overruns" after a run | set `CONTROL_HZ = 100` in `core/config.py` |

Measured on the G1 (2026-10-22): IK 8–9 ms per full solve from a nearby start (200/200 round trips per arm
within 1 mm / 0.5°); collision check 3.0 ms per pose (430 pairs); control loop at 250 Hz with no overruns
(fake I/O; re-check after the first real run). With the hand model (2026-10-28, same poses): 3.8 instead of
2.9 ms per random pose, 1.3 instead of 1.05 ms per collision-free pose near home (1364 pairs, the hand pairs
behind a bounding-sphere test; exact hulls, not simplified). Loading the checker takes 2.7 s instead of 1.2 s.
