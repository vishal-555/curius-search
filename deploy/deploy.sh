#!/usr/bin/env bash
# Pull-based deploy, run every 5 minutes by curius-deploy.timer.
#
# If origin/main has a new commit and its CI job passed on GitHub: check it out, install changed
# requirements and systemd units, restart the API and wait for /health. If the API does not come
# back healthy, roll back to the previous commit and remember the bad one so it is not retried.
# The VM only reads from the public repo, so nothing on GitHub can log in to the VM.
#
# Settings (environment, all optional; the defaults are the VM's):
#   APP_DIR          checkout to deploy                              (the folder above this script)
#   DEPLOY_REMOTE    DEPLOY_BRANCH                                    (origin, main)
#   REPO_SLUG        CI_JOB      GitHub repo and CI job to require   (vishal-555/curius-search, ci-tests)
#   SKIP_CI_CHECK    1 = deploy without asking GitHub (tests only)
#   SERVICE          RESTART_CMD  what to restart                     (curius-api, sudo systemctl restart)
#   HEALTH_URL       HEALTH_TIMEOUT  seconds to wait for health        (http://127.0.0.1:8000/health, 240)
set -euo pipefail

APP="${APP_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
REMOTE="${DEPLOY_REMOTE:-origin}"
BRANCH="${DEPLOY_BRANCH:-main}"
REPO_SLUG="${REPO_SLUG:-vishal-555/curius-search}"
CI_JOB="${CI_JOB:-ci-tests}"
SERVICE="${SERVICE:-curius-api}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-240}"
PY="${PY:-$APP/.venv/bin/python}"
STATE="$APP/data/.deploy"

cd "$APP"
mkdir -p "$STATE"
if command -v flock >/dev/null; then
    exec 8>"$STATE/lock"
    flock -n 8 || { echo "deploy: another deploy is running"; exit 0; }
fi

log() { echo "deploy: $*"; }

restart() {
    if [ -n "${RESTART_CMD:-}" ]; then eval "$RESTART_CMD"; else sudo systemctl restart "$SERVICE"; fi
}

healthy() {
    local end=$((SECONDS + HEALTH_TIMEOUT))
    while [ "$SECONDS" -lt "$end" ]; do
        if curl -fsS -m 5 "$HEALTH_URL" 2>/dev/null | grep -Eq '"status": ?"ok"'; then return 0; fi
        sleep 2
    done
    return 1
}

# apply <commit> <commit it replaces>
apply() {
    git reset --quiet --hard "$1"
    if ! git diff --quiet "$2" "$1" -- requirements.txt; then
        log "requirements.txt changed: installing"
        "$APP/.venv/bin/pip" install --quiet -r requirements.txt
    fi
    if ! git diff --quiet "$2" "$1" -- deploy/systemd; then
        log "systemd units changed: installing"
        "$APP/deploy/install.sh"
    fi
    restart
}

git fetch --quiet "$REMOTE" "$BRANCH"
current=$(git rev-parse HEAD)
target=$(git rev-parse "$REMOTE/$BRANCH")
if [ "$current" = "$target" ]; then exit 0; fi  # nothing new; stay quiet, this runs every 5 minutes

if grep -qx "$target" "$STATE/bad" 2>/dev/null; then
    log "skipping ${target:0:7}: it failed its health check before"
    exit 0
fi

if [ "${SKIP_CI_CHECK:-0}" != 1 ]; then
    ci=$("$PY" "$APP/deploy/ci_status.py" "$REPO_SLUG" "$target" "$CI_JOB" || echo error)
    case "$ci" in
        success) ;;
        pending) log "waiting for CI on ${target:0:7}"; exit 0 ;;
        failure) log "not deploying ${target:0:7}: CI failed"; echo "$target" >>"$STATE/bad"; exit 0 ;;
        *) log "could not read CI status for ${target:0:7} ($ci); will try again"; exit 0 ;;
    esac
fi

log "deploying ${current:0:7} -> ${target:0:7}: $(git log -1 --format=%s "$target")"
apply "$target" "$current"
if healthy; then
    log "deployed ${target:0:7}, health ok"
    exit 0
fi

log "health check failed after ${HEALTH_TIMEOUT}s: rolling back to ${current:0:7}"
echo "$target" >>"$STATE/bad"
apply "$current" "$target"
if healthy; then
    log "rolled back to ${current:0:7}, health ok"
else
    log "ROLLBACK ALSO UNHEALTHY: see journalctl -u $SERVICE"
fi
exit 1
