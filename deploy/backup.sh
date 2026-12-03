#!/usr/bin/env bash
# Nightly backup, run by curius-backup.timer.
#
#   data/backups/curius-<stamp>.db.gz   consistent copy of data/curius.db (SQLite online backup),
#                                       checked with PRAGMA quick_check before it is kept
#   data/backups/vectors-<stamp>/       hard-link snapshot of data/vectors. update_index.py never
#                                       changes a chunk file in place (it adds new ones and replaces
#                                       ids.npy and manifest.json with new files), so a snapshot costs
#                                       almost no disk and is not affected by later updates.
# Keeps the newest BACKUP_KEEP (7) of each. Copy one off the VM with deploy/pull_backup.ps1.
# Test hooks: PY, BACKUP_STAMP
set -euo pipefail

APP="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$APP/.venv/bin/python}"
KEEP="${BACKUP_KEEP:-7}"
STAMP="${BACKUP_STAMP:-$(date +%Y%m%d-%H%M)}"
DEST="data/backups"

cd "$APP"
mkdir -p "$DEST"

"$PY" - "$DEST/curius-$STAMP.db" <<'EOF'
import gzip, os, shutil, sqlite3, sys

dst = sys.argv[1]
src = sqlite3.connect("data/curius.db")
out = sqlite3.connect(dst)
src.backup(out)
src.close()
check = out.execute("PRAGMA quick_check").fetchone()[0]
out.close()
if check != "ok":
    os.remove(dst)
    sys.exit(f"backup: quick_check failed: {check}")
with open(dst, "rb") as f, gzip.open(dst + ".gz", "wb", compresslevel=6) as g:
    shutil.copyfileobj(f, g)
os.remove(dst)
print(f"backup: {dst}.gz ({os.path.getsize(dst + '.gz') / 1e6:.0f} MB)")
EOF

rm -rf "$DEST/vectors-$STAMP"
cp -al data/vectors "$DEST/vectors-$STAMP"
echo "backup: $DEST/vectors-$STAMP (hard links)"

# keep the newest $KEEP of each kind (names sort by date)
find "$DEST" -maxdepth 1 -name 'curius-*.db.gz' | sort | head -n -"$KEEP" | xargs -r rm -f
find "$DEST" -maxdepth 1 -name 'vectors-*' -type d | sort | head -n -"$KEEP" | xargs -r rm -rf
echo "backup: kept $(find "$DEST" -maxdepth 1 -name 'curius-*.db.gz' | wc -l) database copies"
