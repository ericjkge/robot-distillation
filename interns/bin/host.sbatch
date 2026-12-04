#!/usr/bin/env bash
# host.sbatch: the host job. Submit it with interns/bin/host, which sets its
# name, partition, time and resources from the config.
#
# On the project's tmux server it keeps the lead agent in session `lead`, in the
# main checkout if this is the project's LEAD_CLUSTER (read from origin/$BASE
# each cycle), and relaunches any agent that has exited to its shell.
# Every 30 seconds it fast-forwards the main checkout to origin/$BASE, then for
# each brief interns/directions/<direction>.md with `status: active` meant for
# this cluster, makes sure session <direction> runs the agent in .wt/<direction>
# (opening the direction first if needed), and retypes $PROMPT if the agent's
# screen has not changed for NUDGE_MIN minutes. Any other agent is stopped:
# its brief was paused, deleted, renamed or moved to another cluster.
# When interns/bin/ or the config changes (an update pulled from origin), it
# reloads itself in place: the agents keep running.
# On start it queues its own successor, which runs once this job ends for any
# reason (time limit, node failure, cancellation); agents resume with
# $AGENT_RESUME. `scancel -n $NAME-host` stops both.
set -uo pipefail
unset TMUX
. interns/bin/lib.sh
CYCLE=30   # seconds

if [[ -z ${RI_RELOADED:-} ]]; then   # job start; a reload keeps the job as it is
  others=$(squeue -h -u "$USER" -n "$NAME-host" -t RUNNING -o %i | grep -vx "$SLURM_JOB_ID" || true)
  [[ -z $others ]] || die "another $NAME-host is already running: $others"
  mkdir -p "$(dirname "$HOSTFILE")" && hostname > "$HOSTFILE"
  [[ -n $(squeue -h -u "$USER" -n "$NAME-host" -t PENDING -o %i) ]] || host_job "$SLURM_JOB_ID" >/dev/null
fi

log() { echo "$(date -u +%FT%TZ) $*"; }
declare -A told
tell() { [[ -n ${told[$*]:-} ]] || { told[$*]=1; log "$*"; }; }   # log once per run

# launch <direction> <dir> <prompt> <START|RESUME>: run its agent in tmux session
# <direction>. A new agent starts fresh until it is seen running a cycle later;
# from then on it resumes its conversation and, if it cannot, stays down (logged
# each cycle) rather than lose it.
launch() {
  local env p cmd="AGENT_$4"
  env="export RI_DIRECTION=$1 RI_MAIN=$(printf %q "$MAIN") RI_SCRATCH=$(printf %q "${SCRATCH:+$SCRATCH/$1}")"
  p=$(printf %q "$3")
  tmux new-session -d -s "$1" -c "$2" || return
  tmux send-keys -t "=$1:" "$env; ${!cmd} $p" C-m
  log "started $1 (${4,,})"
}

alive() {  # alive <direction>: its agent runs; a session left at a bare shell is removed
  local cmd; cmd=$(tmux list-panes -t "=$1:" -F '#{pane_current_command}' 2>/dev/null) || return 1
  [[ $cmd != "$(basename "$(tmux show -gv default-shell)")" ]] && return
  tmux kill-session -t "=$1"; log "$1 had exited"; return 1
}

NEW=$(git rev-parse --path-format=absolute --git-path ri-new)   # directions whose agent was never seen running
start() {
  local s=$1 wt="$WT/$1" how=RESUME out
  if alive "$s"; then rm -f "$NEW/$s"; return; fi
  if [[ ! -d $wt ]]; then
    out=$("$RI_BIN/open" "$s" 2>&1) || { tell "cannot open $s: $out"; return 1; }
    mkdir -p "$NEW" && touch "$NEW/$s"
  fi
  [[ -f $NEW/$s ]] && how=START
  git -C "$wt" merge -q --no-edit "origin/$BASE" || git -C "$wt" merge --abort
  launch "$s" "$wt" "$PROMPT" "$how"
}

# The code and config this loop runs; a change makes it reload (exec) itself,
# unless the new version has a syntax error, which would end the job and its agents.
version() { cat "$RI_BIN"/* "$MAIN"/interns/ri*.conf | cksum; }
parses() { local f; for f in "$RI_BIN"/host.sbatch "$RI_BIN"/lib.sh "$MAIN"/interns/ri*.conf; do bash -n "$f" || return; done; }
VERSION=$(version)

STARTED=$(git rev-parse --path-format=absolute --git-path ri-lead-started)
declare -A screen idle   # per agent: last screen checksum, seconds unchanged
nudge() {
  local s=$1 now
  (( NUDGE_MIN > 0 )) || return
  now=$(tmux capture-pane -p -t "=$s:" | cksum)
  if [[ $now == "${screen[$s]:-}" ]]; then idle[$s]=$(( ${idle[$s]:-0} + CYCLE )); else idle[$s]=0; fi
  screen[$s]=$now
  if (( idle[$s] >= NUDGE_MIN * 60 )); then tmux send-keys -t "=$s:" -l "$PROMPT"; tmux send-keys -t "=$s:" Enter; idle[$s]=0; log "nudged $s"; fi
}

while true; do
  timeout 60 git fetch -q origin   # a hung fetch must not stall the loop
  git merge -q --ff-only "origin/$BASE" 2>/dev/null
  if [[ $(version) != "$VERSION" ]]; then
    VERSION=$(version)
    parses && { log "reloading: interns/ changed"; RI_RELOADED=1 exec bash "$RI_BIN/host.sbatch"; }
    log "not reloading: a syntax error in interns/bin or the config"
  fi
  active=" "
  lead=$(git show "origin/$BASE:interns/ri.conf" | sed -n 's/^LEAD_CLUSTER=//p' | tr -d '\r')
  if [[ $lead == "$CLUSTER" ]]; then   # one lead per project
    active+="lead "
    if alive lead; then touch "$STARTED"   # until then it starts fresh, then resumes its own conversation
    else
      how=RESUME; [[ -f $STARTED ]] || how=START
      launch lead "$MAIN" "You are the lead agent. Read interns/AGENTS.md and follow it." "$how"
    fi
  fi
  while read -r f; do
    s=$(basename "$f" .md)
    [[ $f == *.md && $s != _* ]] || continue
    [[ $s =~ ^[a-z0-9][a-z0-9-]*$ ]] || { tell "ignoring $f: use lowercase letters, digits and hyphens"; continue; }
    st=$(field "$s" status) c=$(field "$s" cluster)
    [[ $st == active || $st == paused ]] || tell "ignoring $f: status is '$st', not active or paused"
    [[ (-z $c || $c == "$CLUSTER") && $st == active ]] || continue
    active+="$s "
    start "$s" && nudge "$s"
  done < <(git ls-tree --name-only "origin/$BASE" interns/directions/)
  for s in $(tmux ls -F '#S' 2>/dev/null); do
    [[ $active == *" $s "* ]] || { tmux kill-session -t "=$s"; log "stopped $s"; }
  done
  sleep "$CYCLE" & wait $!
done
