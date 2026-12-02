# Robot measurement session

One session on the G1 gives every number of the paper's robot evaluation: (a) joint tracking, (b) pick accuracy,
(c) stop timing, (d) a small user study. Nothing is filmed; the numbers come from the player's run logs
(`g1/run_log.py`) and two sheets filled in by hand. About 1.5 h plus the user study.

## Before
- Deploy the current code: `deploy/deploy_g1.sh` (stop the agent first: `./run_robot.sh stop`).
- On the G1: `./run_robot.sh log`. It says "run logs ON"; every play then writes `logs/runs/run_*.npz` and the agent
  writes `logs/runs/agent_events.jsonl`. Check with `./run_robot.sh status`.
- Unitree remote in hand, 1 m clear around the arms, arm server stopped (Menu -> Modules), as for any play.
- Laptop: Wi-Fi power saving off (`sudo iw dev wlo1 set power_save off`): its pauses can miss the 1 s heartbeat.
- Editor, Robot tab -> Settings: **Use hands** on (off by default: the hands do not move without it).
- Move the old logs aside on the G1 first (`mv logs/runs logs/runs_<date>`) so the report reads only this session.
- Copy `docs/picks.csv` and `docs/user_study.csv` to fill in during the session.

## (a) Joint tracking, ~15 min, no objects
Play `example_pick.json` three times at speed 0.25 and three times at 1.0 (Robot tab: Dry run, then Play): 6 runs.
Let them finish; do not press STOP. (`retest_2_small.json` moves too slowly for a lag; `test_both_arm.json` fails
the checks. Check a file first with `python tools/check_sequence.py FILE`.)

## (b) Pick accuracy, ~45 min
Per trial (10 trials, e.g. 3 bottle right, 3 bottle left, 2 chips right, 2 chips left), speed 0.5 (0.25 for the
first trial of a new kind, STOP ready). Build tab: **After the grasp = put it back** (the object ends on the table;
no handling between trials), Sag compensation: chips 3 cm, bottle 0 (the defaults).
1. Put the object on the table. Measure with a tape: its centre **forward from the table's near edge** and
   **left (+) / right (-) of the robot's centre line**, and the table height. Write them in `picks.csv`.
2. Editor, Build tab: Table on, the same height and *Near edge from waist*; Target = the object, at
   x = near edge + forward distance, y = the lateral offset. **Plan pick**, then Dry run and Play at speed 0.5.
3. `grasped` = y / n: the object came up with the hand during the lift. (Optional: `palm_offset_cm`, the palm
   centre to the object's surface while the hand closes; the run log gives the palm against the plan anyway.)
4. `run_file`: the newest `logs/runs/run_*.npz` (`ls -t logs/runs | head -1` on the G1).

## (c) Stop timing, ~15 min
Use a long sequence (e.g. `example_pick.json` at speed 0.25), no objects.
- **STOP**, 5 times: press the editor's STOP while the arms move. The arms release over 3 s.
- **Wi-Fi**, 5 times: while the arms move, switch the laptop's Wi-Fi off. The G1 releases the arms by itself
  about 1 s later. Switch Wi-Fi on again and reconnect the editor before the next trial.
The run logs and the agent events have every time on the robot's clock; nothing to write down.

## (d) User study, ~20 min per person (2-5 people, not you)
Task: a two-arm motion: both arms forward to shoulder height, the right hand closes and opens twice, both arms
back to the start; it must pass the checks.
- **editor**: with Motion Studio (a 2-minute introduction first).
- **arrays**: by typing joint angles into a sequence JSON (start from a copy of `sequences/retest_2_small.json`;
  joint order in `core/config.py` ARM_JOINT_SUFFIXES), checked with `python tools/check_sequence.py FILE`.
Half the people start with the editor, half with the arrays. Time each method with a stopwatch until the motion
passes the checks (editor: no red warning; arrays: `OK`); stop at 15 min with `success` = n. One row per
person and method in `user_study.csv`. Nothing runs on the robot for this part; it can be done on any PC.

## After
On the PC:

    scp -r unitree@<G1_HOST>:~/Workspace/prashant/g1_stack/apps/g1-motion-studio/logs/runs robot_logs
    python tools/run_report.py robot_logs --picks picks.csv --study user_study.csv

It writes `robot_logs/report/report.md` (the tables for the paper), `report.json` and `tracking_*.png` (commanded
vs measured joints, usable as the paper's real-robot figure). Back on the G1, `./run_robot.sh stop` and
`./run_robot.sh` starts the agent without logs again.
