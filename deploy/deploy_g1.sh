#!/usr/bin/env bash
# Deploy the robot side of Motion Studio to the G1: core/ g1/ model/ third_party/ sequences/ of the COMMITTED
# HEAD, as a plain snapshot (no .git) plus a DEPLOYED file naming the commit. The repo stays the only real copy;
# The G1's folder can be deleted any time and deployed again.
#
#   deploy/deploy_g1.sh --dry-run     # what would change on the G1
#   deploy/deploy_g1.sh               # deploy
#
# Env: G1_HOST (default DEFAULT_G1_HOST in core/config.py), G1_DIR (default the app folder in the G1's g1_stack).
# Refuses: uncommitted tracked changes here, a checkout not marked for deploying (`git config robotg1.deploy
# true`, set once in the one checkout that deploys), or the player / agent running on the G1.
# First deploy over the old git checkout moves it aside (<dir>.repo-backup-<date>).
# Code folders are mirrored exactly (files removed here are removed there); sequences/ is only added to.
set -euo pipefail

DIR="${G1_DIR:-/home/unitree/Workspace/prashant/g1_stack/apps/g1-motion-studio}"
ENV_SH="/home/unitree/Workspace/prashant/g1_stack/env.sh"
CODE=(core g1 model third_party)
dry=0
case "${1:-}" in --dry-run) dry=1 ;; "") ;; -h|--help) sed -n '2,13p' "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;; esac
die() { echo "deploy: $*" >&2; exit 1; }

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"; cd "$ROOT"
G1_HOST="${G1_HOST:-$(sed -n 's/^DEFAULT_G1_HOST = "\(.*\)".*/\1/p' core/config.py)}"
[ -n "$G1_HOST" ] || die "no G1 address: DEFAULT_G1_HOST in core/config.py, or G1_HOST=<ip>"
HOST="unitree@${G1_HOST#*@}"
[ "$(git config --bool robotg1.deploy || true)" = true ] ||
  die "this checkout is not marked for deploying (git config robotg1.deploy true, only in the deploying checkout)"
git diff --quiet && git diff --cached --quiet || die "uncommitted changes: commit first (only HEAD is deployed)"
commit=$(git rev-parse HEAD); branch=$(git branch --show-current)
ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" true || die "cannot reach $HOST (see /ssh_G1)"
running=$(ssh "$HOST" "pgrep -af 'player\.py|g1/[a-z0-9_]*agent\.py' | grep -v pgrep || true")
[ -z "$running" ] || die "robot programs running on the G1, stop them first:"$'\n'"$running"

stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
git archive HEAD "${CODE[@]}" sequences run_robot.sh | tar -x -C "$stage"
cat > "$stage/DEPLOYED" <<EOF
Motion Studio, robot side. A deployed snapshot: do not edit here, change the repo and deploy again.
commit:   $commit
branch:   $branch
subject:  $(git log -1 --format=%s)
deployed: $(date -Iseconds) by $(git config user.email)
run:      cd $DIR && ./run_robot.sh        (status | attach | stop)
EOF

old=$(ssh "$HOST" "if [ -d '$DIR/.git' ]; then echo repo; elif [ -f '$DIR/DEPLOYED' ]; then sed -n 's/^commit: *//p' '$DIR/DEPLOYED'; elif [ -e '$DIR' ]; then echo other; fi")
echo "== deploy $branch @ ${commit:0:7} -> $HOST:$DIR (now: ${old:-nothing})"
if [ $dry -eq 1 ]; then
  for d in "${CODE[@]}"; do rsync -rcn --delete --out-format="   $d/%n" "$stage/$d/" "$HOST:$DIR/$d/" 2>/dev/null || echo "   $d/ (new)"; done
  rsync -rcn --out-format='   sequences/%n' "$stage/sequences/" "$HOST:$DIR/sequences/" 2>/dev/null || echo "   sequences/ (new)"
  echo "(dry run: nothing changed)"; exit 0
fi
case "$old" in
  repo)  bak="$DIR.repo-backup-$(date +%Y%m%d-%H%M%S)"; ssh "$HOST" "mv '$DIR' '$bak'"; echo "   old git checkout moved to $bak" ;;
  other) die "$DIR exists but is neither a deploy nor a git checkout: look at it first" ;;
esac
ssh "$HOST" "mkdir -p '$DIR'"
for d in "${CODE[@]}"; do rsync -a --delete "$stage/$d/" "$HOST:$DIR/$d/"; done
rsync -a "$stage/sequences/" "$HOST:$DIR/sequences/"
rsync -a "$stage/DEPLOYED" "$stage/run_robot.sh" "$HOST:$DIR/"

ssh "$HOST" "source '$ENV_SH' >/dev/null 2>&1 && cd '$DIR' && python -c 'from g1 import player, g1_agent, robot_runner, hands_test; from core import collision; import third_party.inspire_hand.hand' && python g1/player.py --help >/dev/null" \
  || die "deployed, but the robot code does not import on the G1: check before using it"
echo "== done: the G1 runs ${commit:0:7} ($branch); imports OK"
