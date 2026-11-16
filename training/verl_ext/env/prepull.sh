#!/usr/bin/env bash
# The task images on a new Docker host BEFORE the GPU box is rented: the deck's first images in deal order, pulled on
# the host itself with many pulls at once and the failed ones retried (pull_list.sh). The host is alone then, so the
# GPU box's hours are not spent waiting for images. fs6, 2026-11-16: 96 pulls at once brought 23.6 images a minute on
# a c6id.24xlarge with nothing else running, 6 to 7 a minute beside a run; the run uses about 7 a minute.
#
# usage: bash training/verl_ext/env/prepull.sh start <user@host> [first N images=all] [par=96]
#        bash training/verl_ext/env/prepull.sh status <user@host>      the rounds so far, counts, the last failures
#        bash training/verl_ext/env/prepull.sh wait <user@host>        until it ends; exit 0 when no image is missing
#   env TASKS: the run's tasks group (default relevant_judged, the judged set): the pool files, their order and the
#   task file are read from training/verl_ext/config/tasks/$TASKS.yaml, so the list is the run's own deal.
#   SSH_KEY as ec2_dock.sh. The host needs Docker and a `docker login`
#   (kits/swe-agent/remote/dock_setup.sh <host> 22 <gpu> <port> role).
set -euo pipefail
cd "$(dirname "$0")/../../.."
CMD=${1:?start, status or wait}; HOST=${2:?user@host of the Docker host}
SSH="ssh -i ${SSH_KEY:-$HOME/.ssh/vast_rlbox} -o BatchMode=yes -o ConnectTimeout=15"
case $CMD in
  start)
    N=${3:-all}; PAR=${4:-96}
    LIST=$(mktemp); trap 'rm -f "$LIST"' EXIT
    CUDA_VISIBLE_DEVICES="" envs/verl/bin/python -m training.verl_ext.images \
      "training/verl_ext/config/tasks/${TASKS:-relevant_judged}.yaml" > "$LIST"
    [ "$N" = all ] || { head -n "$N" "$LIST" > "$LIST.n" && mv "$LIST.n" "$LIST"; }
    echo "$(wc -l < "$LIST") images (of the deck's first, in deal order) to $HOST, $PAR pulls at once"
    rsync -a -e "$SSH" "$LIST" "$HOST:/root/prepull_list.txt"
    rsync -a -e "$SSH" training/verl_ext/env/pull_list.sh "$HOST:/root/pull_list.sh"
    $SSH "$HOST" "setsid -f bash /root/pull_list.sh /root/prepull_list.txt $PAR > /root/pull_list.log 2>&1 < /dev/null"
    echo "started; watch with: bash $0 status $HOST" ;;
  status)
    $SSH "$HOST" 'cat /root/prepull/state 2>/dev/null; echo "pulled $(wc -l < /root/prepull/done.log 2>/dev/null || echo 0), failed pulls $(wc -l < /root/prepull/fail.log 2>/dev/null || echo 0), images on the host $(docker images -q | wc -l), disk $(df -h --output=avail /var/lib/docker | tail -1) free"; tail -3 /root/prepull/fail.log 2>/dev/null | cut -c1-200; test -f /root/prepull/DONE && echo ended || echo running' ;;
  wait)
    $SSH "$HOST" 'until [ -f /root/prepull/DONE ]; do sleep 20; done; cat /root/prepull/DONE; grep -q " 0 missing" /root/prepull/DONE' ;;
  *) sed -n 2,14p "$0"; exit 2 ;;
esac
