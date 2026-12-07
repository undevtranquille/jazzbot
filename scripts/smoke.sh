#!/bin/sh
# make smoke (host only): /ready, the jazz_sheet table, then two /v1/chat turns
# against the real LLM.
# POSIX sh, curl and docker compose only: nothing to install on the host (no jq, no python).
set -eu

BASE=http://127.0.0.1:8080

curl --fail --silent --show-error --max-time 5 --write-out '\n' "$BASE/ready"

# The schema: psql inside the db container, over its local socket (no password).
table=$(docker compose exec -T db psql -U jazzbot -d jazzbot -tAc "SELECT to_regclass('public.jazz_sheet')")
if [ "$table" != jazz_sheet ]; then
    echo "jazz_sheet missing: run make up" >&2
    exit 1
fi
revision=$(docker compose exec -T db psql -U jazzbot -d jazzbot -tAc "SELECT version_num FROM alembic_version")
echo "schema: jazz_sheet present (revision $revision)"

# Chat needs a guest token: take it out of {"access_token":"...",...}.
token=$(curl --fail --silent --show-error --max-time 5 --request POST "$BASE/v1/auth/token")
token=${token#'{"access_token":"'}
token=${token%%'"'*}

# POST $1 to /v1/chat; on success, $id and $reply hold the conversation's id and the
# reply as a JSON string literal. FastAPI answers compact JSON, the id first:
# {"conversation_id":"...","reply":"..."}, so stripping the wrapper is enough.
post_chat() {
    # 100 s: one LLM call per turn (no tools), 30 s timeout × 3 attempts.
    # The token goes through stdin (printf is a shell builtin): never in the process list.
    out=$(printf 'Authorization: Bearer %s\n' "$token" | curl --silent --show-error --max-time 100 --write-out ' %{http_code}' \
        --header @- --header 'Content-Type: application/json' --data "$1" "$BASE/v1/chat")
    code=${out##* }
    body=${out% *}
    id=${body#'{"conversation_id":"'}
    id=${id%%'"'*}
    reply=${body#*'"reply":'}
    reply=${reply%'}'}
    if [ "$code" != 200 ] || [ "$reply" = "$body" ] || [ "$reply" = '""' ]; then
        echo "POST /v1/chat failed: HTTP $code (401: token; 503: LLM key or provider; 404: conversation; 422: a cap): $body" >&2
        exit 1
    fi
}

post_chat '{"message":"How do I improvise over All of Me?"}'
echo "turn 1: $reply"

# Only the new message: the server holds turn 1, and an unknown id would be a 404.
post_chat "{\"message\":\"And over the bridge?\",\"conversation_id\":\"$id\"}"
echo "turn 2: $reply"
