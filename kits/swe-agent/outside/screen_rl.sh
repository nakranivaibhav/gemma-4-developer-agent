#!/usr/bin/env bash
# RL screen (2026-11-01): while an RL run trains elsewhere, try the outside tasks pass 1 missed with the run's LATEST
# policy on this machine's GPU, and promote every task solved at least once (in the Kaggle clock) to the run's
# outside deck (sampling.outside_promoted). The run then gives a promoted task its own fresh group, on-policy.
#
# Per batch of B tasks from the ranked deck (screen_rank.py, a cursor in $W/cursor):
#   1. policy: the newest step agent of the run (step_N/agent with agent.done) when it is EVERY steps newer than the
#      one in use; copied from the run's box (PROD_SSH) or a local run dir
#   2. images pulled on the sandbox host (REMOTE, e.g. revideo; the next batch's pulls overlap this batch's tries)
#   3. graphs built if missing (pass 1 built most), then hist.sh: TRIES tries per task, TOTAL at once
#   4. promote: tasks with >= 1 try resolved_kaggle -> $PROMOTED (+ pushed to the run's box)
#   5. the batch's images removed again
# usage: [REMOTE=revideo] PROD_RUN=runs/rl/<name> [PROD_SSH="ssh -p P root@host"] PROD_ROOT=/root/gm \
#          bash kits/swe-agent/outside/screen_rl.sh        stop: touch /tmp/screen_rl.stop
# env: B (48), TRIES (4), TOTAL (32), EVERY (5 steps), PROMOTED (data/outside/screen_rl_promoted.ids), W (runs/screen_rl),
#      LEDGER (results/outside_task_runs.jsonl), MAX_BATCHES (no limit)
set -u
cd "$(dirname "$0")/../../.."
W=${W:-runs/screen_rl}; mkdir -p "$W"; LEDGER=${LEDGER:-results/outside_task_runs.jsonl}
DECK=data/outside/screen_rl_deck.ids; PROMOTED=${PROMOTED:-data/outside/screen_rl_promoted.ids}
B=${B:-48}; TRIES=${TRIES:-4}; TOTAL=${TOTAL:-32}; EVERY=${EVERY:-5}
E2B=data/external/models/gemma-4-e2b-it-qat-w4a16-ct; PY=envs/judge/bin/python
say() { echo "SCREEN $* $(date -u +%H:%MZ)"; }
if [ -n "${REMOTE:-}" ]; then
  SOCK=/home/vaibhav/data/${REMOTE}-docker.sock
  if ! DOCKER_HOST=unix://$SOCK docker info > /dev/null 2>&1; then
    rm -f "$SOCK"
    setsid nohup ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=4 \
      -o StreamLocalBindUnlink=yes -L "$SOCK":/var/run/docker.sock "$REMOTE" > /dev/null 2>&1 < /dev/null &
    sleep 5
  fi
  export DOCKER_HOST=unix://$SOCK OUTSIDE_REMOTE=$REMOTE
fi
export OUTSIDE_THREAD_CAP=1
touch "$PROMOTED"

newest_step() {   # newest step number of the run with a finished agent folder
  local base=$PROD_RUN; [ -n "${PROD_ROOT:-}" ] && base=$PROD_ROOT/$PROD_RUN
  local cmd="ls -d $base/step_*/agent.done 2>/dev/null | sed -E 's/.*step_0*([0-9]+).*/\1/' | sort -n | tail -1"
  if [ -n "${PROD_SSH:-}" ]; then $PROD_SSH "$cmd" 2>/dev/null; else bash -c "$cmd"; fi
}
fetch_agent() {   # step -> $W/agent_live: step_N/agent's configs + the policy adapter of step N, which is
                  # step_{N-1}/adapter_out (the loop removes step_N/agent/adapters once step N is done); step 0: the agent's own
  local sd="$PROD_RUN/step_$(printf %04d $1)" prev="$PROD_RUN/step_$(printf %04d $(( $1 - 1 )))"
  local ad="$sd/agent/adapters/main_lora/"
  [ "$1" -gt 0 ] && ad="$prev/adapter_out/"
  rm -rf "$W/agent_new"; mkdir -p "$W/agent_new/adapters/main_lora"
  if [ -n "${PROD_SSH:-}" ]; then
    local e="${PROD_SSH% *}" h="${PROD_SSH##* }"
    rsync -a --exclude adapters -e "$e" "$h:${PROD_ROOT}/$sd/agent/" "$W/agent_new/" || return 1
    rsync -a -e "$e" --include adapter_model.safetensors --include adapter_config.json --exclude '*' \
      "$h:${PROD_ROOT}/$ad" "$W/agent_new/adapters/main_lora/" || return 1
  else
    rsync -a --exclude adapters "$sd/agent/" "$W/agent_new/" || return 1
    rsync -a --include adapter_model.safetensors --include adapter_config.json --exclude '*' \
      "$ad" "$W/agent_new/adapters/main_lora/" || return 1
  fi
  [ -s "$W/agent_new/adapters/main_lora/adapter_model.safetensors" ] || return 1
  rm -rf "$W/agent_live"; mv "$W/agent_new" "$W/agent_live"; echo "$1" > "$W/agent_step"
}
batch_ids() {     # k -> the k-th batch's ids file (from the deck at the cursor)
  local n=$(printf 'screenrl%04d' $1) c=$(( ($1 - 1) * B ))
  # tasks from any outside test set's repos (data/outside/test_v*/*.ids) never enter training: left out here
  sed -n "$((c + 1)),$((c + B))p" "$DECK" | $PY -I -c "
import glob, sys
key = lambda t: t.rsplit('-', 1)[0].lower() if '__' in t else None
test = {t for f in glob.glob('data/outside/test_v*/*.ids') for t in open(f).read().split()}
if not test: sys.exit('no data/outside/test_v*/*.ids: cannot keep test repos out')
repos = {key(t) for t in test} - {None}
for t in sys.stdin.read().split():
    if t in test or key(t) in repos: print('SCREEN skip test-repo task', t, file=sys.stderr)
    else: print(t)" > "data/outside/$n.ids" || exit 1
  $PY -I -c "import json,sys; ids=set(open(sys.argv[1]).read().split()); [print(l, end='') for l in open('data/outside/pass1.jsonl') if json.loads(l)['instance_id'] in ids]" \
    "data/outside/$n.ids" > "data/outside/$n.jsonl"
  echo "$n"
}
pull_batch() {    # name -> images pulled (background-safe)
  $PY -I -c "import json,sys; [print(json.loads(l)['docker_image']) for l in open(sys.argv[1])]" "data/outside/$1.jsonl" \
    | sort -u > "$W/$1.images"
  xargs -P "${PULL_PAR:-6}" -I{} bash -c 'docker pull -q {} >/dev/null 2>&1 || { sleep 60; docker pull -q {} >/dev/null 2>&1; } || echo "PULL FAILED {}"' \
    < "$W/$1.images" > "$W/$1.pulls" 2>&1
}

k=$(cat "$W/cursor" 2>/dev/null || echo 1)
N=$(batch_ids $k); pull_batch "$N"
while [ ! -f /tmp/screen_rl.stop ] && [ -s "data/outside/$N.ids" ]; do
  st=$(newest_step); cur=$(cat "$W/agent_step" 2>/dev/null || echo -1)
  if [ -n "$st" ] && { [ ! -d "$W/agent_live" ] || [ $((st - cur)) -ge "$EVERY" ]; }; then
    fetch_agent "$st" && say "policy now step $st"
  fi
  [ -d "$W/agent_live" ] || { say "no step agent of $PROD_RUN yet; waiting"; sleep 300; continue; }
  NEXT=$(batch_ids $((k + 1))); pull_batch "$NEXT" & PULL_PID=$!       # overlap the next batch's pulls
  envs/harness/bin/python -I kits/swe-agent/outside/build_graphs.py "data/outside/$N.jsonl" > "$W/$N.graphs.log" 2>&1
  pol=$(cat "$W/agent_step")
  say "batch $N ($(wc -l < data/outside/$N.ids) tasks, $TRIES tries, policy step $pol)"
  ( while sleep 600; do say "batch $N running: $(grep -c '^RESULT' "$W/$N.log" 2>/dev/null) tries done"; done ) & HB=$!
  TASKS_JSONL="data/outside/$N.jsonl" LEDGER=$LEDGER MODEL_DIR=$E2B SPEC="" \
    RUN_LABEL="screen_rl policy=$PROD_RUN/step_$pol" \
    bash kits/swe-agent/experiments/hist.sh "$W/agent_live" "${N}_e2b" "data/outside/$N.ids" "$TRIES" "$TOTAL" \
    > "$W/$N.log" 2>&1
  kill $HB 2>/dev/null
  new=$($PY -I - "$N" "$PROMOTED" "$LEDGER" <<'EOF'
import json, sys
n, out, ledger = sys.argv[1], sys.argv[2], sys.argv[3]
ids = set(open(f"data/outside/{n}.ids").read().split())
have = set(open(out).read().split())
won, tried = set(), set()
for line in open(ledger):
    r = json.loads(line)
    if r["run_id"].startswith(f"{n}_e2b_") and r["id"] in ids:
        tried.add(r["id"])
        if r.get("resolved_kaggle") is True:
            won.add(r["id"])
add = sorted(won - have)
with open(out, "a") as fh:
    fh.writelines(t + "\n" for t in add)
print(f"{len(add)} {len(tried)}")
EOF
)
  say "batch $N done: promoted ${new% *} of ${new#* } tried; total $(wc -l < "$PROMOTED")"
  if [ -n "${PROD_SSH:-}" ]; then        # graphs + rows first: the sampler must never see a task without them
    envs/harness/bin/python -I kits/swe-agent/remote/push_outside.py "${PROD_SSH% *}" "${PROD_SSH##* }" "$PROD_ROOT" \
      "$PROMOTED" && rsync -a -e "${PROD_SSH% *}" "$PROMOTED" "${PROD_SSH##* }:${PROD_ROOT}/$PROMOTED" \
      || say "push of $PROMOTED failed (retried after the next batch)"
  fi
  xargs -r docker rmi -f < "$W/$N.images" > /dev/null 2>&1
  wait $PULL_PID
  k=$((k + 1)); echo "$k" > "$W/cursor"; N=$NEXT
  [ -n "${MAX_BATCHES:-}" ] && [ $((k - 1)) -ge "$MAX_BATCHES" ] && break
done
say "stopped at batch $k"
