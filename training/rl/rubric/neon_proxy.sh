#!/usr/bin/env bash
# Start, stop or test the local LiteLLM proxy for Gemini 4 Neon (config: litellm_neon.yaml, 127.0.0.1:14403).
# usage: bash training/rl/rubric/neon_proxy.sh start | stop | test
#   start  runs the proxy as the user unit gm-neon-proxy (survives this shell); log runs/logs/neon_proxy.log
#   test   one tiny streamed request through the proxy; prints the HTTP code and the reply or the error
# The proxy key is local to this machine: runs/rl/rubric/.litellm_key (made on first start, never printed).
# Clients read it into GEMINI_PROXY_KEY:  export GEMINI_PROXY_KEY=$(cat runs/rl/rubric/.litellm_key)
set -euo pipefail
cd "$(dirname "$0")/../../.."
KEY=runs/rl/rubric/.litellm_key
PORT=14403
case "${1:-}" in
  start)
    mkdir -p runs/rl/rubric runs/logs
    [ -s "$KEY" ] || (umask 077; echo "sk-local-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')" > "$KEY")
    systemd-run --user --unit gm-neon-proxy --collect --working-directory="$PWD" \
      --setenv=PATH="$PATH" --setenv=HOME="$HOME" --setenv=GEMINI_PROXY_KEY="$(cat "$KEY")" \
      ${GOOGLE_APPLICATION_CREDENTIALS:+--setenv=GOOGLE_APPLICATION_CREDENTIALS="$GOOGLE_APPLICATION_CREDENTIALS"} \
      bash -c "exec uvx --from 'litellm[proxy]' --with google-auth litellm --config training/rl/rubric/litellm_neon.yaml \
               --host 127.0.0.1 --port $PORT > runs/logs/neon_proxy.log 2>&1"
    ;;
  stop)
    systemctl --user stop gm-neon-proxy
    ;;
  test)
    curl -s -m 120 -o /tmp/neon_proxy_test.out -w 'http %{http_code}\n' "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H "Authorization: Bearer $(cat "$KEY")" -H 'Content-Type: application/json' \
      -d '{"model":"gemini-4-neon","stream":true,"messages":[{"role":"user","content":"Say ok"}]}'
    head -c 600 /tmp/neon_proxy_test.out; echo; rm -f /tmp/neon_proxy_test.out
    ;;
  *)
    echo "usage: $0 start | stop | test" >&2; exit 2
    ;;
esac
