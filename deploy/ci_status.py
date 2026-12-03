"""
Print the CI result for one commit on GitHub: success, pending or failure. Used by deploy.sh.

    python deploy/ci_status.py vishal-555/curius-search <commit sha> ci-tests

Reads the public check-runs API without a token (60 requests an hour per IP; deploy.sh only asks
when there is a new commit). Prints "error" and exits 1 when GitHub cannot be reached.
"""

import json
import sys
import urllib.request


def decide(check_runs, job):
    """success / pending / failure for the newest run of `job` among a commit's check runs."""
    runs = [r for r in check_runs if r.get("name") == job]
    if not runs:
        return "pending"  # CI has not started yet
    latest = max(runs, key=lambda r: r.get("started_at") or "")  # a re-run replaces the first attempt
    if latest.get("status") != "completed":
        return "pending"
    return "success" if latest.get("conclusion") == "success" else "failure"


def main():
    repo, sha, job = sys.argv[1:4]
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits/{sha}/check-runs?per_page=100",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "curius-deploy"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
    except Exception as e:
        print(f"ci_status: {e}", file=sys.stderr)
        print("error")
        sys.exit(1)
    print(decide(data.get("check_runs", []), job))


if __name__ == "__main__":
    main()
