"""Every tunable value of the G1 Upper-Body Motion Studio. Values marked VERIFY must be
confirmed on the real robot before they are trusted; see README "Items to verify"."""
import os

# Repo root (this file is core/config.py). Data folders (model/, sequences/, wholebody/) live there.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Robot model ───────────────────────────────────────────────────────────────────────────────
# The robot model WITH the G1's Inspire RH56DFQ hands (Unitree's g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf):
# the hands are drawn, their fingers follow each block's hand value, their mass counts in the centre of mass
# and their own shapes are the hand's collision geometry (fingers.py, collision.py). MOTION_STUDIO_HANDS=0
# switches back to the hand-less model (g1_29dof_rev_1_0.urdf, rubber-hand stub) with the hand capsule below.
HANDS_MODEL = os.environ.get("MOTION_STUDIO_HANDS", "1") != "0"
# Where the model comes from: model/ in this repo (Unitree's g1_description, the two URDFs + the meshes they
# use; source and version in model/README.md). MOTION_STUDIO_MODEL_DIR overrides it with another
# g1_description folder (same file names + meshes/), e.g. to try a newer Unitree release.
MODEL_DIR = os.path.abspath(os.path.expanduser(
    os.environ.get("MOTION_STUDIO_MODEL_DIR", "").strip() or os.path.join(ROOT, "model")))
URDF_HANDS = os.path.join(MODEL_DIR, "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf")
URDF_NO_HANDS = os.path.join(MODEL_DIR, "g1_29dof_rev_1_0.urdf")   # VERIFY: The G1's hardware revision is 1.0
MESH_DIR = MODEL_DIR                                       # package dir that contains meshes/
URDF_PATH = URDF_HANDS if HANDS_MODEL else URDF_NO_HANDS
ARM_JOINT_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                      "wrist_roll", "wrist_pitch", "wrist_yaw")  # order of the 7 values per arm
SIDES = ("left", "right")
MOTOR_INDEX = {"left": list(range(15, 22)), "right": list(range(22, 29))}  # LowCmd motor slots per arm
WEIGHT_SLOT = 29                                           # motor_cmd[29].q = arm_sdk weight (0 robot, 1 ours)
# rt/arm_sdk also takes over the WAIST (Unitree's arm example and the arm server command it). Leaving
# these slots at kp = 0 made the waist limp under weight 1 and the G1 almost fell (2026-10-22). The player
# holds the waist at its measured angles with the arm server's gains tuned on the G1 (arm_control_3.py:
# yaw 60x4, roll/pitch 40x6, kd 1x3). VERIFY.
WAIST_MOTOR_INDEX = [12, 13, 14]                           # waist yaw, roll, pitch
WAIST_KP = [240.0, 240.0, 240.0]
WAIST_KD = [3.0, 3.0, 3.0]

# The G1's dimensions (pelvis frame = origin (0,0,0); x forward, y left, z up).
# Pelvis origin above the floor while standing: ONE value for the floor grid, the centre-of-mass view and
# the scene objects (table heights are from the floor). 0.708 m = the G1's own odometry, standing in walk
# mode (2026-10-28). The URDF at the measured leg angles (STANDING_LEGS) puts the soles 0.763 m below the
# pelvis, so the drawn feet end ~5 cm under the floor grid. VERIFY once with a tape: floor to the pelvis origin.
PELVIS_HEIGHT = 0.708       # m, editable in the editor (Robot -> Settings), saved with a sequence's table
PELVIS_HEIGHT_RANGE = (0.50, 0.90)
ROBOT_HEIGHT = 1.32         # m, sole to top of head (URDF; G1 spec 1.32 m)
SHOULDER_HEIGHT = 0.29      # m, shoulder joints above the origin
SHOULDER_WIDTH = 0.20       # m, between the two shoulder joints (y = +-0.10)
ARM_REACH = 0.53            # m, shoulder joint to palm centre, arm stretched

# The G1's legs while standing (the balance controller bends the knees). Used by the collision check and
# the 3D model instead of straight legs: the thighs sit further forward. Never commanded. Measured
# 2026-10-22 (both legs averaged, mirrored). Order per leg: hip pitch, hip roll, hip yaw, knee,
# ankle pitch, ankle roll. VERIFY.
LEG_JOINT_SUFFIXES = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
STANDING_LEGS = {"left": [-0.352, -0.019, 0.018, 0.62, -0.312, 0.016],
                 "right": [-0.352, 0.019, -0.018, 0.62, -0.312, -0.016]}

TCP_OFFSET = [0.12, 0.0, 0.0]          # m, wrist_yaw_link -> Inspire palm center. VERIFY (same with or without
                                       # the hand model: picks, exports and recorded sequences keep their positions)
# The way each palm faces, in the TCP frame (x along the fingers): the fingers of the Inspire model curl toward
# +y (right hand) / -y (left hand), i.e. toward the body's midline with the arm forward. Plan pick puts the palm
# centre on the object's surface along this direction (one radius from a bottle's axis or a ball's centre).
PALM_NORMAL_TCP = {"right": [0.0, 1.0, 0.0], "left": [0.0, -1.0, 0.0]}
# Hand-less model only (MOTION_STUDIO_HANDS=0): the hand's collision capsule. With the hand model the hand's own
# link shapes are checked instead. HAND_CAPSULE_RADIUS is also Plan pick's hand clearance over the table
# (table_clear_z, the chips grasp height) in both models.
HAND_CAPSULE_RADIUS = 0.045            # m, collision capsule for the Inspire hand. VERIFY
HAND_CAPSULE_LENGTH = 0.14             # m, along the hand (+x of wrist_yaw_link). VERIFY
# Mass of ONE Inspire RH56DFQ hand for the centre of mass: the URDF's hand links weigh 0.19 kg each, so
# fingers.load_model() scales them (masses and inertias) to this. Datasheet value, VERIFY by weighing a hand.
HAND_MASS_KG = 0.54
COLLISION_MARGIN = 0.02                # m, minimum clearance to the body
ENV_BOXES = []                         # optional static boxes: [{"center": [x, y, z], "size": [sx, sy, sz]}]

# ── Scene objects (scene.py): the table, shown in the editor and checked like the body ──────────
# Heights of scene objects are given from the floor; the scene converts them into the pelvis frame with
# PELVIS_HEIGHT (above).
SCENE_MARGIN = 0.01                    # m, arms and hands stay at least this far from a scene obstacle
                                       # (the table top); 1 cm by the user's choice 2026-10-29 (was 2 cm)
TABLE_WIDTH = 0.60                     # m, across the G1 (y)
TABLE_DEPTH = 0.35                     # m, away from the G1 (x)
TABLE_TOP_THICKNESS = 0.03             # m, top slab (the only part checked for collision)
TABLE_LEG = 0.04                       # m, square legs (drawn only), inset TABLE_LEG_INSET from the corners
TABLE_LEG_INSET = 0.03
TABLE_HEIGHT = 0.765                   # m, floor to the TOP surface
TABLE_HEIGHT_RANGE = (0.50, 1.20)
TABLE_EDGE_X = 0.25                    # m, near edge in front of the pelvis origin (x)
TABLE_EDGE_X_RANGE = (0.10, 0.60)
TABLE_SHIFT_Y = 0.0                    # m, table centre left (+) / right (-) of the G1
TABLE_SHIFT_Y_RANGE = (-0.30, 0.30)
TABLE_SHOWN = True                     # the editor starts with the table on

# ── Pick target (scene.py Target): what Plan pick grasps at its centre; drawn, never an obstacle ────
# Size per type = (depth x toward the G1, width y, height z) in m before the yaw; editable in the editor.
TARGET_TYPES = ("ball", "bottle", "chips")
TARGET_LABELS = {"ball": "Ball", "bottle": "Water bottle", "chips": "Chips"}
TARGET_SIZES = {"ball": (0.05, 0.05, 0.05),             # the old picker ball, 5 cm
                "bottle": (0.065, 0.065, 0.21),         # 500 ml bottle: cylinder 6.5 cm across, 21 cm tall
                "chips": (0.15, 0.22, 0.05)}            # chips bag LYING flat: 15 deep x 22 across x 5 tall
TARGET_TYPE = "bottle"                 # the editor starts with a bottle standing on the table
TARGET_SIZE_RANGE = (0.02, 0.40)       # m, each size
TARGET_BEHIND_EDGE = 0.10              # m, default centre this far behind the table's near edge (x)
TARGET_Y = -0.20                       # m, default centre (right of the G1, as the old ball)
TARGET_X_RANGE = (-0.30, 0.90)         # m, centre (pelvis frame)
TARGET_Y_RANGE = (-0.70, 0.70)
TARGET_Z_RANGE = (-0.70, 0.70)
TARGET_YAW_RANGE_DEG = (-90.0, 90.0)   # turn about z; 0 = facing the G1
# Plan pick over the table: when the hand starts below the top, a first move raises the palm centre to
# top + SCENE_MARGIN + HAND_CAPSULE_RADIUS + this, so the pre-grasp swing passes over the near edge.
PICK_TABLE_CLEARANCE = 0.05
# Plan pick tries arm x approach x hand orientation candidates; one that cannot succeed (e.g. reaching
# across the body) used to search for minutes. It now gives up after this many seconds with the reasons.
# Measured on the G1's Jetson 2026-10-28: valid picks 3.5–80 s (a side pick with a rolled hand), refusals
# 16 s – 6 min. The editor shows progress and has a Cancel button; this is only the safety limit.
PICK_TIME_LIMIT_S = float(os.environ.get("MOTION_STUDIO_PICK_TIME_LIMIT_S", "180"))
# Approach order per target (Plan pick tries them in this order): a lying chips bag is taken from above.
# Plan pick for a chips bag lying flat: from the front with the palm down and the fingers forward (as the arm
# server's own chips approach), i.e. the hand rolled -90 deg (right) / +90 deg (left) about its pointing axis;
# above and side after that.
PICK_APPROACH_ORDER = {"chips": ("front", "above", "side")}
PICK_FIRST_ROLL = {"chips": {"right": -90.0, "left": 90.0}}
PICK_THUMB_FIRST = ("bottle", "ball")     # Plan pick: these grasps (and releases) turn the thumb first
PICK_TURN_RAISE = 0.10                 # m, a pick whose joint pre-grasp would dip into the table: the hand turns
                                       # this far above the "above table" spot first ("turn hand")
# Sag compensation (Plan pick aims this much higher), per target kind, in cm. The arms hang 5-6 cm below their
# command at a reach on the table (measured 2026-12-01); a palm-down chips grasp would press the hand on the table.
# 3 cm for chips (11 picks on 2026-12-02): the palm closes ~1.5 cm above the bag's centre, pressing lightly into its top.
PICK_SAG_COMPENSATION_CM = {"chips": 3.0}

# Relaxed rest posture for the IK null-space pull: the G1's arm-server idle pose
# (humanoid-g1 upper_body/arm_positions.py IdlePosition), mirrored between arms. VERIFY in preview.
Q_REST = {
    "left":  [0.25,  0.432, -0.01, 1.05,  0.08, 0.05,  0.01],
    "right": [0.25, -0.432,  0.01, 1.05, -0.08, 0.05, -0.01],
}
# The arm server's idle pose, copied from humanoid-g1 upper_body/arm_positions.py IdlePosition
# (shoulder roll = kPi_8 * 1.1, wrist roll = WRIST_ROLL_BASE (0) +- 0.08). Export for grasp checks against
# it: an approach starts near it, a home ends at it. Keep in sync with that file (not imported).
ARM_SERVER_IDLE = {
    "left":  [0.25,  0.43197, -0.01, 1.05,  0.08, 0.05,  0.01],
    "right": [0.25, -0.43197,  0.01, 1.05, -0.08, 0.05, -0.01],
}
# Default home = the G1's own default arm position (measured 2026-10-22 via player.py --read-pose,
# both arms averaged and mirrored): elbows ~56 deg, upper arms slightly forward/out. VERIFY.
HOME = {"left": [0.29, 0.22, -0.03, 0.98, 0.11, 0.02, -0.02],
        "right": [0.29, -0.22, 0.03, 0.98, -0.11, 0.02, 0.02]}

# ── IK ────────────────────────────────────────────────────────────────────────────────────────
IK_DAMPING = 1e-3                      # lambda of the damped pseudo-inverse
POSTURE_GAIN = 0.1                     # null-space pull strength toward Q_REST
IK_MAX_ITER = 200                      # solve() iterations
IK_LIVE_ITER = 50                      # iterations per gizmo drag event in the editor
IK_TOL = 1e-4                          # stop when |6D error| is below this
IK_ACCEPT_POS = 1e-3                   # m, a solution counts as reached within this ...
IK_ACCEPT_ROT_DEG = 0.5                # ... and this (spec acceptance: 1 mm, 0.5 deg)
IK_MAX_STEP = 0.2                      # rad, step norm clamp per iteration
MAX_SAMPLE_JUMP = 0.15                 # rad, max joint change between line samples (IK branch flip)

# ── Trajectories and playback ─────────────────────────────────────────────────────────────────
TRAJ_RATE = 50                         # samples per second, stored in the file
CONTROL_HZ = 250                       # player loop; drop to 100 if loop overruns
HAND_HZ = 50                           # hand command rate
KP_ARM = 60.0                          # shoulders + elbow (Unitree G1 arm example)
KD_ARM = 1.5
KP_WRIST = 40.0                        # wrists
KD_WRIST = 1.5
MAX_JOINT_SPEED = 3.0                  # rad/s, any step above is rejected (editor and player)
WEIGHT_RAMP_S = 5.0                    # s, arm_sdk weight 0 -> 1
RELEASE_RAMP_S = 3.0                   # s, weight -> 0 at the end / on abort
MOVE_TO_START_S = 3.0                  # s, measured pose -> first sample (and back)
HOLD_AT_END_MAX_S = 60.0               # s, longest "hold at end" before the arms are released anyway
MAX_START_OFFSET_DEG = 60              # abort unless --force-start
MAX_TRACKING_ERR = 0.35                # rad, measured vs command
TRACKING_ERR_TIME = 0.3                # s the error may last before abort
LOWSTATE_TIMEOUT = 0.2                 # s without rt/lowstate during playback -> abort
LOWSTATE_FIRST_TIMEOUT = 5.0           # s to wait for the first rt/lowstate
SPEED_MIN, SPEED_MAX = 0.25, 1.0       # allowed --speed range
JOINT_LIMIT_TOL = 0.01                 # rad, a sample may lie this far outside the URDF joint limits (rounding)
# Control loop timing (player.py). A tick later than LOOP_LATE_SHIFT_S does not catch up with a burst of
# commands: the trajectory pauses (its schedule shifts by the lateness) and continues from the last command.
# Later than LOOP_LATE_ABORT_S (the arm was left without a fresh command that long): abort and release.
LOOP_LATE_SHIFT_S = 0.02
LOOP_LATE_ABORT_S = 0.3
# Single writer on rt/arm_sdk: every commanding player run (also --sim) holds an exclusive flock on this file
# for its whole lifetime; a second one refuses. Dry runs, --read-pose and --monitor send nothing: no lock.
ARM_SDK_LOCK = os.environ.get("G1_ARM_SDK_LOCK", "/tmp/g1_arm_sdk.lock")

# ── Motor temperatures (display only: the Robot tab and the 3D model; never affects playback) ──────
# rt/lowstate reports two temperatures per motor (°C); the higher one decides the colour. The G1 at rest
# (2026-10-29): legs 34-47 °C, shoulders 53-60 °C, wrists/waist ~50 °C.
MOTOR_COUNT = 29                       # body motors in rt/lowstate (legs 0-11, waist 12-14, arms 15-28)
TEMP_WARN_C = 60                       # orange from here
TEMP_HOT_C = 75                        # red from here

# ── Inspire hands (G1: serial Modbus via third_party/inspire_hand, not DDS) ─────────────────
# Stable by-id names of the G1's 4-port FTDI adapter, as in g1_stack/config/humanoid-g1.env (verified on the G1
# 2026-10-26, each port moved one hand): if01 = RIGHT, if02 = LEFT. ttyUSB numbers can swap after a replug.
_HAND_BY_ID = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTANPV60-if0{}-port0"
LEFT_HAND_PORT = os.environ.get("LEFT_HAND_PORT", _HAND_BY_ID.format(2))
RIGHT_HAND_PORT = os.environ.get("RIGHT_HAND_PORT", _HAND_BY_ID.format(1))
INSPIRE_OPEN_VALUE = 1000              # register value for fully open (0 = closed). VERIFY
INSPIRE_THUMB_ROTATE_CLOSED = 150      # thumb rotation kept across the palm when "closed". VERIFY
# "Thumb first" closing (steps marked thumb_first, e.g. Plan pick's bottle grasp and release): from open down to
# INSPIRE_THUMB_FIRST only the thumb rotation moves (to INSPIRE_THUMB_ROTATE_CLOSED, opposed to the fingers), the
# fingers stay open; below it the fingers and the thumb bend. Opening backwards. Other steps close everything together.
INSPIRE_THUMB_FIRST = 0.5
# Set to a reason string to refuse every real (non-dry-run) playback; "" allows it.
REAL_ROBOT_LOCKOUT = ""   # unlocked 2026-10-22 for the supervised re-test after the waist fix
ARM_SERVER_UNIT = "g1-armserver"       # must be stopped while the player runs (single rt/arm_sdk writer)

# ── Robot backend: where the editor's robot actions run ─────────────────────────────────────────
# local  = player.py as a process next to the editor (the editor runs on the G1; the default, as before).
# remote = the editor runs on a PC and talks over Wi-Fi to g1_agent.py on the G1, which runs player.py
#          there (all of the player's checks stay on the G1). See README "Remote mode".
ROBOT_BACKEND = os.environ.get("MOTION_STUDIO_ROBOT", "remote").strip().lower()   # default: editor on the PC + G1 agent
# The G1's address on the Wi-Fi: the one place to change when it moves (run_ui.sh and deploy/deploy_g1.sh read
# this line too). G1_HOST overrides it for one run: G1_HOST=192.168.2.50 ./run_ui.sh
DEFAULT_G1_HOST = "192.168.2.207"
G1_HOST = (os.environ.get("G1_HOST", "").strip() or DEFAULT_G1_HOST).split("@")[-1]
AGENT_URL = os.environ.get("MOTION_STUDIO_AGENT", "").strip() or f"http://{G1_HOST}:8090"
# g1_stack root, set by g1_stack/env.sh (G1). Never guessed from where this repo sits: "" when unset
# (a PC), and whatever needs it says so (agent token, E-STOP file, grasp export folder).
G1_STACK_DIR = os.environ.get("G1_STACK", "").strip()


def stack_path(*parts: str) -> str:
    """Path inside g1_stack, or "" when G1_STACK is not set."""
    return os.path.join(G1_STACK_DIR, *parts) if G1_STACK_DIR else ""


# Shared secret of the editor (PC) and the agent (G1): one line, never in git, chmod 600 (README).
# It lives in this repo's secrets/ folder (git-ignored) on both machines; MOTION_STUDIO_AGENT_TOKEN_FILE overrides.
SECRETS_DIR = os.path.join(ROOT, "secrets")
AGENT_TOKEN_FILE = (os.environ.get("MOTION_STUDIO_AGENT_TOKEN_FILE", "").strip()
                    or os.path.join(SECRETS_DIR, "motion_agent.token"))
AGENT_HOST = "0.0.0.0"
AGENT_PORT = 8090
AGENT_HEARTBEAT_S = 0.2                # s, the editor's heartbeat period on the agent's stream
AGENT_HEARTBEAT_TIMEOUT_S = 1.0        # s without a heartbeat during a robot run -> STOP (smooth release)
AGENT_SESSION_TIMEOUT_S = 3.0          # s without a heartbeat -> the agent drops that client (another may connect)
AGENT_MAX_UPLOAD = 20 * 1024 * 1024    # bytes, largest sequence a dry run accepts
# The latched web E-STOP (written by the WebApp backend, read by the arm server): while active the agent
# refuses Play and stops a running one. Unreadable / corrupt = active, missing = not latched (as the arm server).
# No path at all (G1_STACK and ESTOP_STATE_FILE unset) = active, and the agent refuses to start.
ESTOP_STATE_FILE = os.environ.get("ESTOP_STATE_FILE", "").strip() or stack_path("config", "estop.json")

# ── Editor ────────────────────────────────────────────────────────────────────────────────────
EDITOR_HOST = "0.0.0.0"
EDITOR_PORT = 8080
SEQUENCE_DIR = os.path.join(ROOT, "sequences")

# ── Timeline (two lanes, one per arm) ─────────────────────────────────────────────────────────
TIMELINE_GRID = 0.1                    # s, new edits snap to this (5 samples at TRAJ_RATE 50)
TIMELINE_MIN_DURATION = 0.2            # s, shortest block
UNDO_DEPTH = 20                        # timeline edits kept for undo
TIMELINE_PORT = 8083                   # timeline web view (iframe in the editor panel)

# ── Whole body tab (wholebody.py, legs.py): design + simulate only, nothing is ever played ─────────
# Files of the Whole body tab; never read by player.py, the arm server or the arm editor's file list.
WHOLEBODY_DIR = os.path.join(ROOT, "wholebody")
WB_MIN_DURATION = 0.5                  # s, shortest keyframe (time to move into it)
WB_MAX_DURATION = 60.0
# Quasi-static: slow enough that "it would stand still in every frame" means something.
WB_MAX_LEG_SPEED = 1.0                 # rad/s, each leg joint
WB_MAX_WAIST_SPEED = 1.0               # rad/s, each waist joint
WB_MAX_ARM_SPEED = MAX_JOINT_SPEED     # rad/s, each arm joint (as the arm editor)
WB_MIN_COM_MARGIN = 0.02               # m, CoM floor shadow at least this far inside the support area
WB_MAX_SOLE_TILT_DEG = 2.0             # deg, each sole against the floor
WB_FOOT_MOVE_TOL = 0.005               # m, a sole may be this far from its standing spot (joint blends)
WB_SOLE_OFFSET = (0.035, 0.0, -0.035)  # m, ankle roll link -> middle of the sole (corner spheres' underside)
WB_IK_ACCEPT_POS = 1e-3                # m, leg IK reached within this ...
WB_IK_ACCEPT_ROT_DEG = 0.5             # ... and this
WB_FLOOR_MARGIN = SCENE_MARGIN         # m, every part but the feet stays this far above the floor
# Presets: pelvis lowered this far (m) from standing, pelvis tilt and spot above the feet kept.
WB_PRESETS = {"Stand": 0.0, "Half squat": 0.09, "Deep squat": 0.17}
WB_DROP_MAX = 0.20                     # m, end of the Body height slider (deeper than ~0.18 m the ankle pitch
                                       # hits its limit with the pelvis tilt kept; the slider refuses it)
