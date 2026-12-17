"""Hardware acceptance check. Execute from the repository root."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def child(flag):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected a single visible GPU")
    a = torch.ones((512, 512), device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    if not bool((b == 512).all()):
        raise ValueError("matrix check failed")
    print(
        json.dumps(
            dict(
                model=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                mask_count=len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")),
                matrix_side=len(a),
                checksum=int(b.sum().item()),
            )
        ),
        flush=True,
    )
    Path(flag).touch()
    deadline = time.monotonic() + 40
    while not Path(flag + ".done").exists():
        if time.monotonic() > deadline:
            raise TimeoutError
        time.sleep(0.1)


def check():
    with tempfile.TemporaryDirectory() as tmp:
        base = [
            sys.executable,
            "-m",
            "gpu_lease",
            "--db",
            str(Path(tmp) / "lease.sqlite"),
        ]
        flag = str(Path(tmp) / "ready")
        opts = ["--mib", "1024", "--max-busy", "70"]

        def inspect():
            return json.loads(
                subprocess.check_output(base + ["plan", *opts], text=True)
            )

        with subprocess.Popen(
            base + ["run", *opts, "--", sys.executable, __file__, flag],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                deadline = time.monotonic() + 75
                while not Path(flag).exists():
                    if proc.poll() is not None:
                        raise RuntimeError(proc.stderr.read())
                    if time.monotonic() > deadline:
                        raise TimeoutError
                    time.sleep(0.1)
                other = inspect()
            finally:
                Path(flag + ".done").touch()
            output, log = proc.communicate(timeout=40)
            if proc.returncode:
                raise RuntimeError(log)
        plan = json.loads(log.splitlines()[0])
        after = inspect()
        reserved = plan["selected_indices"][0]

        def held(report):
            return any(
                d["index"] == reserved and "leased" in d["reasons"]
                for d in report["devices"]
            )

        if not held(other) or reserved in other["selected_indices"] or held(after):
            raise RuntimeError("exclusion or release failed")
        return dict(
            admission=plan,
            child=json.loads(output),
            competing_plan=other,
            after_exit=after,
        )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        child(sys.argv[1])
    else:
        print(json.dumps(check(), indent=2))
