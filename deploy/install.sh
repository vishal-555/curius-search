#!/usr/bin/env bash
# Install or update the systemd units in deploy/systemd and enable the timers. Safe to re-run.
# Run as the ubuntu user (uses sudo). deploy.sh calls this when the units change in git.
set -euo pipefail

APP="$(cd "$(dirname "$0")/.." && pwd)"
changed=0
for f in "$APP"/deploy/systemd/*.service "$APP"/deploy/systemd/*.timer; do
    dest="/etc/systemd/system/$(basename "$f")"
    if ! sudo cmp -s "$f" "$dest"; then
        sudo install -m 0644 "$f" "$dest"
        echo "install: $(basename "$f")"
        changed=1
    fi
done
if [ "$changed" = 1 ]; then sudo systemctl daemon-reload; fi

sudo systemctl enable --quiet curius-api.service
for t in curius-update curius-refresh curius-deploy curius-backup; do
    sudo systemctl enable --now --quiet "$t.timer"
done
systemctl list-timers --all --no-pager 'curius-*'
