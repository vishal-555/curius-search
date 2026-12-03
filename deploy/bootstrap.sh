#!/usr/bin/env bash
# One-time switch of ~/curius on the VM from copied files to a git checkout of
# github.com/vishal-555/curius-search (main), then install the systemd units and timers.
# Safe to re-run. Run on the VM as the ubuntu user:
#
#   curl -fsSL https://raw.githubusercontent.com/vishal-555/curius-search/main/deploy/bootstrap.sh | bash
#
# Keeps data/, .venv/ and .ops.env (all ignored by git). The old code files are copied to
# ~/curius-before-git-<date>/ first.
set -euo pipefail

APP="${APP_DIR:-$HOME/curius}"
REPO="${REPO_URL:-https://github.com/vishal-555/curius-search.git}"
cd "$APP"

if [ ! -d .git ]; then
    keep="$HOME/curius-before-git-$(date +%Y%m%d-%H%M)"
    mkdir -p "$keep"
    for f in *.py *.txt *.md; do
        if [ -e "$f" ]; then cp -p "$f" "$keep/"; fi
    done
    echo "bootstrap: copied the old code files to $keep"
    git init --quiet -b main
    git remote add origin "$REPO"
fi

git fetch --quiet origin main
git reset --quiet --hard origin/main
echo "bootstrap: code is now $(git log -1 --format='%h %s')"
chmod +x deploy/*.sh

if [ ! -f data/curius.db ]; then
    echo "bootstrap: WARNING: data/curius.db is missing. The daily update needs it (copy it from the laptop)."
fi

.venv/bin/pip install --quiet -r requirements.txt
deploy/install.sh
sudo systemctl restart curius-api

for _ in $(seq 1 60); do
    if curl -fsS -m 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "bootstrap: API healthy: $(curl -fsS -m 5 http://127.0.0.1:8000/health)"
        exit 0
    fi
    sleep 5
done
echo "bootstrap: the API did not become healthy within 5 minutes. See: journalctl -u curius-api -n 50"
exit 1
