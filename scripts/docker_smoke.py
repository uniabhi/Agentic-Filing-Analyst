"""Check the Compose deployment from inside the API container without live inference."""
import argparse
import os
import time
from uuid import UUID

import httpx


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def verify(client, uid):
    path = f"/runs/{uid}"
    deadline = time.monotonic() + 90
    while True:
        job = client.get(path).raise_for_status().json()
        if job["status"] not in {"queued", "running"}:
            break
        check(time.monotonic() < deadline, "Timed out waiting for comparison")
        time.sleep(1)
    check(job["kind"] == "comparison" and job["status"] in {"partial", "complete"},
          f"Expected a comparison report, got {job['status']}")
    report = job["report"]
    check(report["offline"] and report["budget"]["calls"] == 0, "Expected zero model calls")
    check(report["pairs_scored"] == 23 * 26 and report["ticker"] == "MSFT",
          "Unexpected comparison scope")
    markdown = client.get(path + "/report").raise_for_status().text
    for side in ("old", "new"):
        ref = next(row[side][0] for row in report["rows"] if row[side])
        cid = ref["citation_id"]
        source = client.get("/evidence/" + cid).raise_for_status().json()
        check(source["period_end"] == report[side + "_period"]
              and source["ticker"] == report["ticker"]
              and source["url"] == ref["url"] and source["excerpt"] == ref["quote"]
              and cid in markdown, f"Could not verify {side} evidence")
    print(f"Verified {uid} | {job['status']} | {len(report['rows'])} groups | both periods cited")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=UUID, help="Recheck an existing comparison after restart")
    args = parser.parse_args()
    key = next((k.strip() for k in os.getenv("FILING_API_KEYS", "").split(",") if k.strip()), "")
    headers = {"X-API-Key": key} if key else {}
    # Keep the API credential out of the UI health request.
    httpx.get("http://127.0.0.1:8501/_stcore/health", trust_env=False).raise_for_status()
    with httpx.Client(base_url="http://127.0.0.1:8000", headers=headers, trust_env=False,
                      timeout=30) as client:
        ready = client.get("/ready").json()
        check(ready.get("indexes"), "Missing or stale indexes. Run the prepare service.")
        print("Both services healthy. Indexes verified. Model configuration present:",
              ready["model_config"])
        uid = args.run_id
        if not uid:
            response = client.post("/compare-years", json={
                "ticker": "MSFT", "start": 2025, "end": 2026, "limit": 0,
            })
            uid = UUID(response.raise_for_status().json()["run_id"])
            print("New offline run:", uid)
        verify(client, uid)


if __name__ == "__main__":
    main()
