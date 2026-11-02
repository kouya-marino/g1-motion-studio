#!/usr/bin/env bash
# PC: start the Motion Studio editor (http://localhost:8080) and the slide-grasp simulator (http://localhost:8088).
# Ctrl+C stops both. The robot side runs on G1: ./run_robot.sh there.
#
#   ./run_ui.sh            # editor + simulator
#   ./run_ui.sh --editor   # editor only
#   ./run_ui.sh --sim      # simulator only
#
# The simulator needs a humanoid-g1 checkout: G1SIM_HUMANOID_REPO, else ../humanoid-g1 next to this repo, else
# G1's copy through the sshfs mount ~/robot (mounted here if needed).
set -euo pipefail
cd "$(dirname "$0")"

editor=1; sim=1
case "${1:-}" in
  --editor) sim=0 ;; --sim) editor=0 ;; "") ;;
  -h|--help) sed -n '2,10p' "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;;
esac
G1="${G1:-unitree@192.168.100.99}"
say() { printf '\033[1m%s\033[0m\n' "$*"; }

[ -f .venv/bin/activate ] || { echo "no .venv: python3 -m venv .venv && .venv/bin/pip install -r requirements-pc.txt" >&2; exit 1; }
set +u; source .venv/bin/activate; set -u          # the editor's environment for everything started below
say "environment: $(python --version 2>&1) in $VIRTUAL_ENV"
[ -f secrets/motion_agent.token ] || echo "note: no secrets/motion_agent.token: robot actions will not connect (secrets/README.md)"

if [ $sim -eq 1 ]; then
  python -c "import matplotlib" 2>/dev/null || { echo "the simulator needs matplotlib: pip install matplotlib (in .venv)" >&2; exit 1; }
  if [ -z "${G1SIM_HUMANOID_REPO:-}" ]; then
    if [ -d ../humanoid-g1/upper_body ]; then
      G1SIM_HUMANOID_REPO="$(cd ../humanoid-g1 && pwd)"
    else
      if ! mountpoint -q "$HOME/robot"; then
        say "mounting G1's files at ~/robot (sshfs) for humanoid-g1"
        mkdir -p "$HOME/robot" && sshfs -o reconnect,ServerAliveInterval=15 "$G1:/home/unitree" "$HOME/robot" ||
          { echo "cannot mount ~/robot: set G1SIM_HUMANOID_REPO to a humanoid-g1 checkout, or use --editor" >&2; exit 1; }
      fi
      G1SIM_HUMANOID_REPO="$HOME/robot/Workspace/prashant/g1_stack/apps/humanoid-g1"
    fi
  fi
  [ -d "$G1SIM_HUMANOID_REPO/upper_body" ] || { echo "no humanoid-g1 at $G1SIM_HUMANOID_REPO" >&2; exit 1; }
  export G1SIM_HUMANOID_REPO
fi

pids=()
stop() { trap - INT TERM EXIT; [ ${#pids[@]} -eq 0 ] || kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop INT TERM EXIT

if [ $editor -eq 1 ]; then
  say "editor     -> http://localhost:8080"
  python studio/editor.py > >(sed -u 's/^/[editor] /') 2>&1 &
  pids+=($!)
fi
if [ $sim -eq 1 ]; then
  say "simulator  -> http://localhost:8088   (humanoid-g1: $G1SIM_HUMANOID_REPO)"
  python studio/slide_grasp/app.py > >(sed -u 's/^/[sim] /') 2>&1 &
  pids+=($!)
fi
say "Ctrl+C stops everything."
wait -n "${pids[@]}" || true
