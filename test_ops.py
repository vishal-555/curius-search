"""
Tests for the operations side: deploy/*.sh, deploy/ci_status.py and the /health update status.
No model and no network.

    python -m pytest test_ops.py -v

The shell-script tests need bash, git, curl and flock, so they run on Linux (CI and the VM) and are
skipped on Windows.
"""

import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from search_api import Engine, Settings, create_app, read_index
from test_update_index import index  # noqa: F401  (pytest fixture)

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "deploy"))
import ci_status  # noqa: E402

SHELL_OK = os.name != "nt" and all(shutil.which(t) for t in ("bash", "git", "curl", "flock"))
if os.environ.get("REQUIRE_SHELL_TESTS") == "1" and not SHELL_OK:  # set in CI: never skip silently there
    raise RuntimeError("REQUIRE_SHELL_TESTS=1 but bash, git, curl or flock is missing")
needs_posix = pytest.mark.skipif(not SHELL_OK, reason="needs bash, git, curl and flock (Linux)")


# ---------------------------------------------------------------------------
# ci_status.decide
# ---------------------------------------------------------------------------

def run(name, status="completed", conclusion="success", started="2026-12-01T00:00:00Z"):
    return {"name": name, "status": status, "conclusion": conclusion, "started_at": started}


def test_ci_status_decide():
    d = ci_status.decide
    assert d([], "ci-tests") == "pending"
    assert d([run("check")], "ci-tests") == "pending"  # other workflows do not count
    assert d([run("ci-tests", status="in_progress", conclusion=None)], "ci-tests") == "pending"
    assert d([run("ci-tests")], "ci-tests") == "success"
    assert d([run("ci-tests", conclusion="failure")], "ci-tests") == "failure"
    assert d([run("ci-tests", conclusion="cancelled")], "ci-tests") == "failure"
    # a re-run replaces the first attempt
    assert d([run("ci-tests", conclusion="failure", started="2026-12-01T00:00:00Z"),
              run("ci-tests", started="2026-12-01T01:00:00Z")], "ci-tests") == "success"


# ---------------------------------------------------------------------------
# /health reports the last data update
# ---------------------------------------------------------------------------

def test_health_reports_last_update(index, tmp_path):  # noqa: F811
    vec_dir, db = index
    status = tmp_path / "last_update.json"
    s = Settings(env="dev", vec_dir=vec_dir, db_path=db, status_file=status, reload_check_s=0)
    eng = Engine(s)
    eng.index, eng.ready = read_index(s), True
    c = TestClient(create_app(s, eng))

    assert "last_update" not in c.get("/health").json()  # no update has run yet

    status.write_text(json.dumps({"status": "ok", "mode": "daily", "finished_at": "2026-12-03T22:05:00Z",
                                  "last_success_at": "2026-12-03T22:05:00Z", "message": "x", "articles": 5}))
    body = c.get("/health").json()
    assert body["status"] == "ok" and body["articles"] == 5
    assert body["last_update"] == {"status": "ok", "mode": "daily", "finished_at": "2026-12-03T22:05:00Z",
                                   "last_success_at": "2026-12-03T22:05:00Z"}

    status.write_text("{not json")
    assert c.get("/health").status_code == 200 and "last_update" not in c.get("/health").json()


# ---------------------------------------------------------------------------
# Shell scripts, against a fake /health server
# ---------------------------------------------------------------------------

class FakeAPI:
    """Serves /health. state() -> (http code, body) is called on every request."""

    def __init__(self, state):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                code, body = state()
                data = json.dumps(body, separators=(",", ":")).encode()  # compact, like FastAPI
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/health"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def bash(script, *args, env):
    return subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=120)


@needs_posix
def test_deploy_rolls_forward_then_rolls_back(tmp_path):
    origin, work, app = tmp_path / "origin.git", tmp_path / "work", tmp_path / "app"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(work))
    git(work, "symbolic-ref", "HEAD", "refs/heads/main")  # whatever the machine's default branch is
    git(work, "config", "user.email", "test@example.com")
    git(work, "config", "user.name", "test")
    (work / "deploy").mkdir()
    shutil.copy(ROOT / "deploy" / "deploy.sh", work / "deploy" / "deploy.sh")
    commits = []

    def commit(health):  # the fake API is healthy when the checked-out file says "ok"
        commits.append(health)
        (work / "health_state").write_text(health)
        (work / "version").write_text(str(len(commits)))  # every commit changes something
        git(work, "add", "-A")
        git(work, "commit", "-q", "-m", f"commit {len(commits)}: health {health}")
        git(work, "push", "-q", "origin", "main")
        return git(work, "rev-parse", "HEAD")

    first = commit("ok")
    git(tmp_path, "clone", "-q", str(origin), str(app))
    api = FakeAPI(lambda: (200, {"status": "ok"}) if (app / "health_state").read_text() == "ok"
                  else (503, {"status": "loading"}))
    env = dict(os.environ, SKIP_CI_CHECK="1", HEALTH_URL=api.url, HEALTH_TIMEOUT="4", RESTART_CMD="true")
    script = app / "deploy" / "deploy.sh"
    try:
        r = bash(script, env=env)
        assert r.returncode == 0 and r.stdout == "" and git(app, "rev-parse", "HEAD") == first  # nothing new

        good = commit("ok")
        r = bash(script, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert git(app, "rev-parse", "HEAD") == good and "health ok" in r.stdout

        bad = commit("broken")
        r = bash(script, env=env)
        assert r.returncode == 1, r.stdout + r.stderr
        assert "rolling back" in r.stdout and "rolled back" in r.stdout
        assert git(app, "rev-parse", "HEAD") == good
        assert bad in (app / "data" / ".deploy" / "bad").read_text()

        r = bash(script, env=env)  # the bad commit is not retried every 5 minutes
        assert r.returncode == 0 and "skipping" in r.stdout and git(app, "rev-parse", "HEAD") == good
    finally:
        api.close()


@needs_posix
def test_run_update_waits_for_the_api_and_records_status(tmp_path):
    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True)
    (app / "data" / "vectors").mkdir(parents=True)
    shutil.copy(ROOT / "deploy" / "run_update.sh", app / "deploy" / "run_update.sh")
    (app / "data" / "vectors" / "manifest.json").write_text(json.dumps({"count": 7}))
    served = {"n": 5}
    api = FakeAPI(lambda: (200, {"status": "ok", "articles": served["n"]}))
    env = dict(os.environ, PY=sys.executable, HEALTH_URL=api.url, DB_CMD="true", INDEX_CMD="true",
               WAIT_TRIES="3", WAIT_SLEEP="0.2")
    env.pop("HC_PING_URL", None)
    script = app / "deploy" / "run_update.sh"
    status = app / "data" / "last_update.json"
    try:
        r = bash(script, "daily", env=env)  # the API never reaches the new count
        assert r.returncode == 1, r.stdout + r.stderr
        st = json.loads(status.read_text())
        assert st["status"] == "failed" and "last_success_at" not in st and "reports 5" in st["message"]

        served["n"] = 7
        r = bash(script, "daily", env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        st = json.loads(status.read_text())
        assert st["status"] == "ok" and st["articles"] == 7 and st["last_success_at"] == st["finished_at"]

        r = bash(script, "daily", env=dict(env, DB_CMD="false"))  # a failing step is recorded too
        assert r.returncode == 1
        st2 = json.loads(status.read_text())
        assert st2["status"] == "failed" and st2["last_success_at"] == st["last_success_at"]
    finally:
        api.close()


@needs_posix
def test_backup_keeps_newest_copies_and_hard_links_vectors(tmp_path):
    app = tmp_path / "app"
    vec = app / "data" / "vectors"
    (app / "deploy").mkdir(parents=True)
    vec.mkdir(parents=True)
    shutil.copy(ROOT / "deploy" / "backup.sh", app / "deploy" / "backup.sh")
    con = sqlite3.connect(app / "data" / "curius.db")
    con.execute("CREATE TABLE t (x INTEGER)")
    con.execute("INSERT INTO t VALUES (42)")
    con.commit()
    con.close()
    np.save(vec / "vec_000.npy", np.zeros((2, 3), np.float32))
    (vec / "manifest.json").write_text("{}")

    env = dict(os.environ, PY=sys.executable, BACKUP_KEEP="2")
    for day in (1, 2, 3):
        r = bash(app / "deploy" / "backup.sh", env=dict(env, BACKUP_STAMP=f"2026120{day}-0245"))
        assert r.returncode == 0, r.stdout + r.stderr

    b = app / "data" / "backups"
    dbs = sorted(p.name for p in b.glob("curius-*.db.gz"))
    snaps = sorted(p.name for p in b.glob("vectors-*"))
    assert dbs == ["curius-20261202-0245.db.gz", "curius-20261203-0245.db.gz"]
    assert snaps == ["vectors-20261202-0245", "vectors-20261203-0245"]

    restored = tmp_path / "restored.db"
    restored.write_bytes(gzip.decompress((b / dbs[-1]).read_bytes()))
    assert sqlite3.connect(restored).execute("SELECT x FROM t").fetchone()[0] == 42
    # a hard link, not a copy
    assert os.stat(b / snaps[-1] / "vec_000.npy").st_ino == os.stat(vec / "vec_000.npy").st_ino
