import argparse
import json
import sys
import time
from pathlib import Path

from .scheduler import Lease, Request, sample_window, supervise


def main():
    p = argparse.ArgumentParser(description="Single-host GPU admission agent")
    p.add_argument("--db", default=str(Path.home() / ".gpu-lease.sqlite"))
    subs = p.add_subparsers(dest="action", required=True)
    subs.add_parser("serve")
    for name in ["plan", "run"]:
        q = subs.add_parser(name)
        q.add_argument("--mib", type=int, required=True)
        q.add_argument("--count", type=int, default=1)
        q.add_argument("--margin", type=int, default=512)
        q.add_argument("--max-busy", type=int, default=50)
        q.add_argument("--samples", type=int, default=3)
        q.add_argument("--interval", type=float, default=1)
        if name == "run":
            q.add_argument("--wait", type=int, default=0)
            q.add_argument("argv", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.action == "serve":
        from mcp.server.fastmcp import FastMCP

        app = FastMCP("gpu-lease")

        @app.tool()
        def plan_gpus(
            mib: int, count: int = 1, margin: int = 512, max_busy: int = 50
        ) -> dict:
            """Sample real NVIDIA GPUs three times. Advisory only. Cannot reserve devices or launch jobs."""
            r = Request(mib, count, margin, max_busy)
            return Lease(a.db).plan(sample_window(), r)

        return app.run()
    request = Request(a.mib, a.count, a.margin, a.max_busy)
    if a.action == "run":
        if a.argv[:1] != ["--"] or len(a.argv) < 2 or a.wait < 0:
            p.error(
                "run requires -- followed by a local command and a nonnegative wait budget"
            )
    lease = Lease(a.db)
    deadline = time.monotonic() + getattr(a, "wait", 0)
    try:
        while True:
            frames = sample_window(a.samples, a.interval)
            result = lease.plan(frames, request, claim=a.action == "run")
            print(
                json.dumps(result),
                flush=True,
                file=sys.stderr if a.action == "run" else sys.stdout,
            )
            if a.action == "plan":
                return 0
            if lease.keys:
                return supervise(lease, a.argv[1:])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 75
            time.sleep(min(remaining, 3))
    finally:
        if lease.keys:
            lease.release()


if __name__ == "__main__":
    sys.exit(main())
