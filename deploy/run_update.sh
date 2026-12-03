#!/usr/bin/env bash
# Data update, run by systemd: "daily" (curius-update.timer) or "refresh" (curius-refresh.timer, weekly).
#
#   1. db.py daily | refresh   new saves from Curius into data/curius.db
#   2. update_index.py         embed links that have no vector yet and append them to the index
#   3. wait until the running API reports the new vector count (it reloads on its own)
#   4. write data/last_update.json (shown by /health, checked by the uptime workflow) and ping
#      HC_PING_URL if one is set in .ops.env
#
# Settings (environment or ~/curius/.ops.env, all optional):
#   UPDATE_LIMIT     most articles embedded in one run (3000); the rest wait for the next night
#   UPDATE_THREADS   torch threads for embedding (1, leaves a core for the API)
#   REFRESH_DAYS     refresh users active in the last N days (7)
#   HC_PING_URL      healthchecks.io ping URL; gets /start, success and /fail
# Test hooks: PY, HEALTH_URL, DB_CMD, INDEX_CMD, WAIT_TRIES, WAIT_SLEEP
set -euo pipefail

MODE="${1:-daily}"
APP="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$APP/.venv/bin/python}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"
UPDATE_LIMIT="${UPDATE_LIMIT:-3000}"
UPDATE_THREADS="${UPDATE_THREADS:-1}"
WAIT_TRIES="${WAIT_TRIES:-60}"
WAIT_SLEEP="${WAIT_SLEEP:-5}"

cd "$APP"
mkdir -p data
if command -v flock >/dev/null; then
    exec 9>data/.update.lock
    flock -w 10800 9 || { echo "update: another update held the lock for 3 hours, giving up"; exit 1; }
fi

ping_hc() {
    if [ -n "${HC_PING_URL:-}" ]; then curl -fsS -m 10 --retry 3 -o /dev/null "${HC_PING_URL}$1" || true; fi
}

# record <ok|failed> <message>
record() {
    "$PY" - "$MODE" "$1" "$2" <<'EOF'
import datetime as dt, json, os, sys
from pathlib import Path

mode, state, message = sys.argv[1:4]
path = Path("data/last_update.json")
try:
    d = json.loads(path.read_text())
except Exception:
    d = {}
now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
d.update(mode=mode, status=state, finished_at=now, message=message)
if state == "ok":
    d["last_success_at"] = now
try:
    d["articles"] = json.loads(Path("data/vectors/manifest.json").read_text())["count"]
except Exception:
    pass
tmp = path.with_name(path.name + ".tmp")
tmp.write_text(json.dumps(d, indent=2))
os.replace(tmp, path)
EOF
}

fail() {
    trap - ERR
    set +e
    echo "update: FAILED: $1"
    record failed "$1"
    ping_hc /fail
    exit 1
}
trap 'fail "a step failed (line $LINENO)"' ERR

ping_hc /start
echo "update: $MODE run started"

if [ -n "${DB_CMD:-}" ]; then
    eval "$DB_CMD"
else
    case "$MODE" in
        daily) "$PY" db.py daily ;;
        refresh) "$PY" db.py refresh --days "${REFRESH_DAYS:-7}" ${REFRESH_ARGS:-} ;;
        *) fail "unknown mode '$MODE' (use daily or refresh)" ;;
    esac
fi

if [ -n "${INDEX_CMD:-}" ]; then
    eval "$INDEX_CMD"
else
    "$PY" update_index.py --threads "$UPDATE_THREADS" --limit "$UPDATE_LIMIT"
fi

want=$("$PY" -c 'import json; print(json.load(open("data/vectors/manifest.json"))["count"])')
echo "update: index has $want vectors; waiting for the API to reload it"
have=-1
for _ in $(seq 1 "$WAIT_TRIES"); do
    have=$(curl -fsS -m 5 "$HEALTH_URL" 2>/dev/null |
        "$PY" -c 'import json, sys; print(json.load(sys.stdin).get("articles", -1))' 2>/dev/null || echo -1)
    if [ "$have" = "$want" ]; then break; fi
    sleep "$WAIT_SLEEP"
done
if [ "$have" != "$want" ]; then
    fail "the API reports $have vectors but the index has $want (is curius-api running?)"
fi

record ok "API serving $want vectors"
ping_hc ""
echo "update: done, API serving $want vectors"
