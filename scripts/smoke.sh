#!/bin/sh
# make smoke (host only): /ready, then two /v1/chat turns against the real LLM.
# POSIX sh and curl only: nothing to install on the host (no jq, no python).
set -eu

BASE=http://127.0.0.1:8080

curl --fail --silent --show-error --max-time 5 --write-out '\n' "$BASE/ready"

# Chat needs a guest token: take it out of {"access_token":"...",...}.
token=$(curl --fail --silent --show-error --max-time 5 --request POST "$BASE/v1/auth/token")
token=${token#'{"access_token":"'}
token=${token%%'"'*}

# POST $1 to /v1/chat; on success, $reply holds the reply as a JSON string literal.
# FastAPI answers compact JSON, {"reply":"..."}: stripping the wrapper leaves the
# string literal, already escaped, so turn 2 can embed it without parsing it.
post_chat() {
    # 100 s: one LLM call per turn (no tools), 30 s timeout × 3 attempts.
    # The token goes through stdin (printf is a shell builtin): never in the process list.
    out=$(printf 'Authorization: Bearer %s\n' "$token" | curl --silent --show-error --max-time 100 --write-out ' %{http_code}' \
        --header @- --header 'Content-Type: application/json' --data "$1" "$BASE/v1/chat")
    code=${out##* }
    body=${out% *}
    reply=${body#'{"reply":'}
    reply=${reply%'}'}
    if [ "$code" != 200 ] || [ "$reply" = "$body" ] || [ "$reply" = '""' ]; then
        echo "POST /v1/chat failed: HTTP $code (401: token; 503: LLM key or provider; 422: a cap): $body" >&2
        exit 1
    fi
}

turn1='{"role":"user","content":"How do I improvise over All of Me?"}'
post_chat "{\"messages\":[$turn1]}"
echo "turn 1: $reply"

post_chat "{\"messages\":[$turn1,{\"role\":\"assistant\",\"content\":$reply},{\"role\":\"user\",\"content\":\"And over the bridge?\"}]}"
echo "turn 2: $reply"
