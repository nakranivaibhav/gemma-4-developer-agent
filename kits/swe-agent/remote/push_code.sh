#!/usr/bin/env bash
# Runs on YOUR machine: copy the code (git's file list: tracked + untracked-not-ignored, so data/, runs/, envs/ and
# secrets stay home) and the organizer's sandbox setup.py to a rented box at /root/gm, plus a .env.box holding only the
# keys that box needs (R2 for both roles, Docker Hub for the docker role). Never copies .env.
# usage: bash kits/swe-agent/remote/push_code.sh <user@host> <ssh port> gpu|trainer|docker|all
#   env SSH_KEY (default ~/.ssh/vast_rlbox): the throwaway key registered on the Vast account
set -euo pipefail
HOST=$1; PORT=$2; ROLE=$3
cd "$(dirname "$0")/../../.."
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
SSH="ssh -i $KEY -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
DEST=/root/gm
list=$(mktemp); trap 'rm -f "$list"' EXIT
{ git ls-files -co --exclude-standard; echo data/sandbox/setup.py; } | sort -u > "$list"
$SSH "$HOST" "mkdir -p $DEST && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null))"
rsync -az --files-from="$list" -e "$SSH" ./ "$HOST:$DEST/"
keys="R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY"
case "$ROLE" in gpu|trainer) ;; *) keys="$keys DOCKERHUB_USERNAME DOCKERHUB_TOKEN";; esac
pat="^($(echo $keys | tr ' ' '|'))="
grep -E "$pat" .env | $SSH "$HOST" "umask 077; cat > $DEST/.env.box"
n=$($SSH "$HOST" "grep -c = $DEST/.env.box")
echo "PUSHED $(wc -l < "$list") files to $HOST:$DEST ($ROLE), .env.box with $n keys"
