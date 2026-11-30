#!/usr/bin/env bash
# PC: start the Motion Studio editor (http://localhost:8080). Ctrl+C stops it. The robot side runs on the G1:
# ./run_robot.sh there.
#
#   ./run_ui.sh              # editor, with the Slide grasp tab (the slide-grasp simulator)
#   ./run_ui.sh --no-sim     # editor only: no humanoid-g1 lookup, no ~/robot mount
#
# The Slide grasp tab needs a humanoid-g1 checkout: G1SIM_HUMANOID_REPO, else ../humanoid-g1 next to this repo,
# else the G1's copy through the sshfs mount ~/robot (mounted here if needed). The G1's address: DEFAULT_G1_HOST in
# core/config.py, or G1_HOST=<ip> ./run_ui.sh. Without a humanoid-g1 checkout the editor still starts
# and the tab says what is missing.
set -euo pipefail
cd "$(dirname "$0")"

sim=1
case "${1:-}" in
  --no-sim) sim=0 ;; "") ;;
  -h|--help) sed -n '2,11p' "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;;
esac
G1_HOST="${G1_HOST:-$(sed -n 's/^DEFAULT_G1_HOST = "\(.*\)".*/\1/p' core/config.py)}"   # the G1's address: core/config.py
G1_SSH="${G1_SSH:-unitree@${G1_HOST#*@}}"
say() { printf '\033[1m%s\033[0m\n' "$*"; }
note() { printf 'note: %s\n' "$*"; }

[ -f .venv/bin/activate ] || { echo "no .venv: python3 -m venv .venv && .venv/bin/pip install -r requirements-pc.txt" >&2; exit 1; }
set +u; source .venv/bin/activate; set -u          # the editor's environment for everything started below
say "environment: $(python --version 2>&1) in $VIRTUAL_ENV"
[ -f secrets/motion_agent.token ] || note "no secrets/motion_agent.token: robot actions will not connect (secrets/README.md)"

if [ $sim -eq 1 ]; then
  python -c "import matplotlib" 2>/dev/null || note "the Slide grasp tab's chart needs matplotlib: pip install matplotlib (in .venv)"
  if [ -z "${G1SIM_HUMANOID_REPO:-}" ]; then
    if [ -d ../humanoid-g1/upper_body ]; then
      G1SIM_HUMANOID_REPO="$(cd ../humanoid-g1 && pwd)"
    else
      if ! mountpoint -q "$HOME/robot"; then
        say "mounting the G1's files at ~/robot (sshfs) for humanoid-g1"
        mkdir -p "$HOME/robot" && sshfs -o reconnect,ServerAliveInterval=15 "$G1_SSH:/home/unitree" "$HOME/robot" ||
          note "cannot mount ~/robot: the Slide grasp tab will say it is not available"
      fi
      G1SIM_HUMANOID_REPO="$HOME/robot/Workspace/prashant/g1_stack/apps/humanoid-g1"
    fi
  fi
  if [ -d "$G1SIM_HUMANOID_REPO/upper_body" ]; then
    export G1SIM_HUMANOID_REPO
    say "slide grasp: humanoid-g1 at $G1SIM_HUMANOID_REPO"
  else
    note "no humanoid-g1 at $G1SIM_HUMANOID_REPO: the Slide grasp tab will say it is not available"
    unset G1SIM_HUMANOID_REPO
  fi
fi

say "editor -> http://localhost:8080   (Ctrl+C stops it)"
exec python studio/editor.py
