#!/usr/bin/env bash
# Pull a list of images on this Docker host, many at once, and pull the ones that failed again, in rounds.
# Runs ON the Docker host (env/prepull.sh copies and starts it). A new host holds none of the task images, and a run
# whose tries wait for their image starves: fs5, 2026-11-16, queue to start 507 s at the median. One pass of pulls
# is not enough: fs6 lost 301 of 900 to name lookups the host's own resolver refused under 96 pulls at once.
#
# usage: bash pull_list.sh <list file> [par=96] [rounds=5] [out dir=/root/prepull]      env WAIT: seconds between rounds (30)
#   list file: one image a line, in the order wanted (the deck's). Images the host already has are skipped.
#   Each round pulls what is still missing; from round 2 on with half the pulls at once (8 at least).
# Files in the out dir: done.log (time, image), fail.log (time, round, image, docker's last line), state (one line a
#   round), DONE (the last line, written when the script ends). Exit 0 only when every image is on the host.
set -uo pipefail
LIST=${1:?list file}; PAR=${2:-96}; ROUNDS=${3:-5}; OUT=${4:-/root/prepull}
mkdir -p "$OUT"; rm -f "$OUT/DONE"
key() { sed 's#^docker\.io/##; s#:latest$##'; }            # the name as `docker images` prints it
awk 'NF && !seen[$0]++' "$LIST" > "$OUT/want.txt"
total=$(wc -l < "$OUT/want.txt")
missing() {                                                # the wanted images the host lacks, in list order
  docker images --format '{{.Repository}}:{{.Tag}}' | key | sort -u > "$OUT/have.txt" || return 1
  # FILENAME, not NR==FNR: a new host's listing is empty, and NR==FNR would then take the wanted list as the host's
  paste -d' ' <(key < "$OUT/want.txt") "$OUT/want.txt" | awk 'FILENAME==ARGV[1] {have[$1]; next} !($1 in have) {print $2}' \
    "$OUT/have.txt" - > "$OUT/todo.txt"
}
one() {                                                    # $1 round, $2 image
  if err=$(docker pull -q "$2" 2>&1 >/dev/null); then echo "$(date -u +%T) $2" >> "$OUT/done.log"
  else echo "$(date -u +%T) round $1 $2: $(echo "$err" | tail -1 | cut -c1-200)" >> "$OUT/fail.log"; fi
}
export -f one; export OUT
left=$total
for round in $(seq "$ROUNDS"); do
  missing || { echo "$(date -u +%T) round $round: cannot list the host's images" | tee -a "$OUT/state"; sleep "${WAIT:-30}"; continue; }
  left=$(wc -l < "$OUT/todo.txt")
  echo "$(date -u +%T) round $round: $left of $total missing, $PAR pulls at once" | tee -a "$OUT/state"
  [ "$left" = 0 ] && break
  xargs -a "$OUT/todo.txt" -P "$PAR" -I{} bash -c 'one "$0" "$1"' "$round" {}
  missing && left=$(wc -l < "$OUT/todo.txt")
  [ "$left" = 0 ] && break
  [ "$round" = "$ROUNDS" ] || sleep "${WAIT:-30}"
  half=$(( PAR / 2 > 8 ? PAR / 2 : 8 )); [ "$half" -lt "$PAR" ] && PAR=$half
done
echo "$(date -u +%T) PULL_LIST done: $((total - left)) of $total on the host, $left missing" | tee -a "$OUT/state" > "$OUT/DONE"
cat "$OUT/DONE"
[ "$left" = 0 ]
