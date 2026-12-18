import concurrent.futures
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from gpu_lease.scheduler import (
    Lease,
    Request,
    _nvidia_environment,
    decide,
    observe,
    parse,
    sample_window,
    supervise,
)

ONE = "0, Sample, GPU-a, 4096, 10"
TWO = ONE + "\n1, Sample, GPU-b, 8192, 0"


class Scheduling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "state.sqlite"
        self.req = Request(3000)
        self.frames = [parse(ONE)]

    def test_best_fit(self):
        self.assertEqual(decide([parse(TWO)], self.req, set())[1], ["GPU-a"])

    def test_peak_and_floor(self):
        spike = parse("0, Sample, GPU-a, 3000, 90")
        result, keys = decide(self.frames + [spike], self.req, set())
        self.assertFalse(keys)
        self.assertEqual(result["devices"][0]["reasons"], ["memory", "busy"])

    def test_disappearance(self):
        self.assertEqual(decide(self.frames + [{}], self.req, set())[1], [])

    def test_topology_change(self):
        results, keys = decide(
            self.frames + [parse("1, Sample, GPU-a, 4096, 10")], self.req, set()
        )
        self.assertFalse(keys)
        self.assertEqual(results["shortfall"], 1)
        self.assertIn("index_changed", results["devices"][0]["reasons"])

    def test_gang_or_none(self):
        a = Lease(self.db)
        a.plan(self.frames, Request(3000, 2), True)
        self.assertFalse(a.keys)
        self.assertEqual(
            Lease(self.db).plan(self.frames, self.req)["decision"], "admit"
        )

    def test_expiry_fencing(self):
        now = [100]
        a, b, c = [Lease(self.db, 10, clock=lambda: now[0]) for _ in range(3)]
        a.plan(self.frames, self.req, True)
        now[0] = 108
        a.renew()
        now[0] = 111
        self.assertEqual(b.plan(self.frames, self.req)["decision"], "wait")
        now[0] = 120
        b.plan(self.frames, self.req, True)
        with self.assertRaises(RuntimeError):
            a.renew()
        a.release()
        self.assertEqual(c.plan(self.frames, self.req)["decision"], "wait")

    def test_concurrent_claim(self):
        start = threading.Barrier(8)

        def race(_):
            start.wait(timeout=10)
            return Lease(self.db).plan(self.frames, self.req, True)["decision"]

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(race, range(8)))
        self.assertEqual(results.count("admit"), 1)

    def test_exit_and_mask(self):
        lease = Lease(self.db)
        lease.plan(self.frames, self.req, True)
        try:
            code = supervise(
                lease,
                [
                    sys.executable,
                    "-c",
                    "import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-a';raise SystemExit(7)",
                ],
            )
            self.assertEqual(code, 7)
        finally:
            lease.release()
        self.assertEqual(
            Lease(self.db).plan(self.frames, self.req)["decision"], "admit"
        )

    @patch("gpu_lease.scheduler.subprocess.check_output", return_value=TWO)
    def test_mask(self, _):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-b"):
            self.assertEqual(list(observe()), ["GPU-b"])
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            with self.assertRaises(ValueError):
                observe()

    @patch("gpu_lease.scheduler.subprocess.check_output")
    def test_explicitly_hidden_devices(self, smi):
        for mask in ("", "-1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask):
                self.assertEqual(observe(), {})
        smi.assert_not_called()

    @patch("gpu_lease.scheduler.os.name", "nt")
    def test_windows_nvml_isolation(self):
        for key in ("PROGRAMFILES", "PROGRAMW6432"):
            source = {
                key: r"C:\Programs",
                "CUDA_VISIBLE_DEVICES": "GPU-b",
                "PRIVATE_TEST_VARIABLE": "ignored",
            }
            with patch.dict(os.environ, source, clear=True):
                env = _nvidia_environment()
                self.assertEqual(
                    env, {key: r"C:\Programs", "CUDA_VISIBLE_DEVICES": "GPU-b"}
                )

    @unittest.skipUnless(os.name == "nt", "Windows registry fallback")
    def test_windows_minimal_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(_nvidia_environment()["PROGRAMFILES"])

    def test_invalid_resource_values(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Lease(self.db, ttl=value)
            with self.assertRaises(ValueError):
                Request(value)
        with self.assertRaises(ValueError):
            Request(3000, count=1.5)
        with self.assertRaises(ValueError):
            sample_window(samples=True)
        with self.assertRaises(ValueError):
            parse("0, Device, GPU-, 100, 20")

    def test_bad_input(self):
        for s in [ONE + "\n" + ONE, "0,B,GPU-a,300,N/A"]:
            with self.assertRaises(ValueError):
                parse(s)
        with self.assertRaises(ValueError):
            Request(-10)
