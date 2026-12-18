---
name: plan-gpu-job
description: Assess a single-host NVIDIA training job with GPU Lease using per-card memory, count, peak utilization and cooperative reservations. Use for admission decisions or diagnosing why a job must wait.
---

# Plan a GPU job

Use the connected MCP tool `plan_gpus` on the machine that will actually run the job. The CLI alternative is `python -m gpu_lease --db PATH plan --mib N --count K` with the same local lease database as the training launcher.

Pass peak MiB **per device**, plus separate headroom in margin (default 512). Count is the number needed simultaneously. Convert GiB with 1024 MiB per GiB. Do not substitute aggregate free memory for a per-device requirement. If the job's peak is unknown, give a conditional estimate or request a measured peak.

Interpret the lowest free memory and highest utilization across samples. Report eligible_count, shortfall and the specific reasons for blocked cards. If the result is wait, do not quietly shrink the request or bypass a lease. A new sample is useful after the load changes.

An admit result is advisory. Never claim a reservation from a planning call. Only launch when the user actually requests execution of a known command. The local CLI uses `run --mib N --count K -- COMMAND` and makes a fresh decision before dispatch. Keep the inherited device restrictions and use the same database. Never stop other jobs to free a device.
