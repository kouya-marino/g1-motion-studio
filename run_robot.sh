#!/usr/bin/env bash
# G1: run the robot side of Motion Studio, the agent the PC editor talks to (port 8090), inside tmux so it keeps
# running after the SSH session ends. The agent itself never moves the robot: it starts g1/player.py on request.
#
#   ./run_robot.sh            # start (or say it is already running)
#   ./run_robot.sh status     # agent, arm server, E-STOP, token, deployed commit
#   ./run_robot.sh attach     # watch its log (detach: Ctrl+b then d)
#   ./run_robot.sh stop       # stop it (needed before deploy/deploy_g1.sh)
set -euo pipefail
cd "$(dirname "$0")"

SESSION=motion-agent
ENV_SH="${G1_STACK:-$HOME/Workspace/prashant/g1_stack}/env.sh"
[ -f "$ENV_SH" ] || { echo "no $ENV_SH (g1_stack environment)" >&2; exit 1; }
set +u; source "$ENV_SH" >/dev/null; set -u        # the robot environment (ROS, .venv, CycloneDDS, G1_STACK)
running() { tmux has-session -t "$SESSION" 2>/dev/null; }
agent_pids() { pgrep -f "python g1/g1_agent.py" || true; }   # also one started by hand, outside run_robot.sh

status() {
  local p; p=$(agent_pids | tr '\n' ' ')
  if running; then echo "agent:      running (tmux $SESSION)"
  elif [ -n "$p" ]; then echo "agent:      running OUTSIDE run_robot.sh (pid $p): stop it there (Ctrl+c in its terminal)"
  else echo "agent:      stopped"; fi
  echo "arm server: $(systemctl is-active g1-armserver 2>/dev/null || true)  (must be stopped for Play and hands_test)"
  echo "environment: $(python --version 2>&1), ROS ${ROS_DISTRO:-?}, G1_STACK=$G1_STACK"
  echo "E-STOP:     $(cat "$G1_STACK/config/estop.json" 2>/dev/null || echo 'no file')"
  echo "token:      $([ -f secrets/motion_agent.token ] && echo present || echo 'MISSING (secrets/README.md)')"
  echo "deployed:   $(sed -n 's/^commit: *//p' DEPLOYED 2>/dev/null | cut -c1-7) $(sed -n 's/^subject: *//p' DEPLOYED 2>/dev/null)"
}

case "${1:-start}" in
  start)
    command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }
    [ -f secrets/motion_agent.token ] || { echo "no secrets/motion_agent.token: see secrets/README.md" >&2; exit 1; }
    if running; then echo "agent already running: ./run_robot.sh attach to watch, ./run_robot.sh stop to stop"; exit 0; fi
    [ -z "$(agent_pids)" ] || { echo "an agent is already running outside run_robot.sh (pid $(agent_pids | tr '\n' ' ')): stop it first" >&2; exit 1; }
    # tmux starts the session with the tmux server's environment, not this shell's: source env.sh in it too
    tmux new-session -d -s "$SESSION" "source '$ENV_SH' && cd '$PWD' && python g1/g1_agent.py; echo; echo 'agent ended (Enter closes)'; read"
    sleep 3
    if running && tmux capture-pane -p -t "$SESSION" | grep -q "G1 agent"; then
      echo "agent started: $(tmux capture-pane -p -t "$SESSION" | grep -m1 'G1 agent')"
    else
      echo "agent did not start cleanly; its output:"; tmux capture-pane -p -t "$SESSION" 2>/dev/null | tail -15; exit 1
    fi
    status ;;
  stop)   running && tmux kill-session -t "$SESSION" && echo "agent stopped" || echo "agent was not running" ;;
  status) status ;;
  attach) running && exec tmux attach -t "$SESSION" || { echo "agent is not running"; exit 1; } ;;
  -h|--help) sed -n '2,8p' "$0" ;;
  *) echo "unknown command $1 (start|stop|status|attach)" >&2; exit 2 ;;
esac
