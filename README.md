# GPU Lease Agent · 单机 GPU 协作调度

[![checks](https://github.com/shangdangejuyuan/gpu-lease-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/shangdangejuyuan/gpu-lease-agent/actions/workflows/ci.yml) · Python 3.11+ · MCP stdio · [Agent Skill](skills/plan-gpu-job/SKILL.md)

两个实验同时看到同一张空闲显卡时，谁先启动？调度器在本机连续采样，使用 SQLite 事务领取设备租约，给训练进程设置可见 GPU，并在子进程存活期间续租。MCP 客户端可以询问哪几张卡满足条件，执行入口留给本地操作者。

[单卡 CUDA 实测](evidence/gpu.json) · [MCP 调用](evidence/mcp.json) · [隐藏全部设备时的返回](evidence/mcp-hidden.json)

## 先看一次真实竞争

硬件为一张 NVIDIA GeForce RTX 5070 Ti，软件为 PyTorch 2.7.1+cu128。请求每卡 1,024 MiB，另留 512 MiB 余量。以下数据来自 [probe.py](probe.py) 的一次运行。

| 时刻 | 3 次采样中最低空闲显存 | 峰值利用率 | 决策 |
|---|---:|---:|---|
| 首个任务到达 | 14,150 MiB | 12% | 分配 GPU 0 |
| 首个任务持有租约，另一进程查询 | 13,865 MiB | 11% | 等待，原因是 `leased` |
| 子进程正常退出后 | 14,152 MiB | 11% | GPU 0 恢复可调度 |

子进程只看到一张卡，实际计算了两个 512 × 512 全一矩阵的乘积，元素校验和为 134,217,728。即使竞争期间显存仍然充足，整卡独占策略也会阻止重复分配。多卡逻辑使用测试夹具验证。

## 在训练机上使用

需要 Python 3.11+ 和可执行的 `nvidia-smi`。安装基础包后即可规划和调度。以下命令在仓库根目录执行，数据库路径应指向参与调度的进程共用的本地文件。

```bash
python -m pip install .
python -m gpu_lease --db leases.sqlite plan --mib 6144 --count 1 --margin 768 --max-busy 40
python -m gpu_lease --db leases.sqlite run --mib 1024 --wait 60 -- python -c "import torch; print(torch.cuda.get_device_name(0))"
```

第二个示例任务需要支持 CUDA 的 PyTorch。运行自己的训练时将 `--` 之后的部分换成实际训练命令。未指定 `--db` 时使用当前用户家目录下的 `.gpu-lease.sqlite`，不同账号需显式选择同一可读写的本地文件。

| 参数 | 含义 |
|---|---|
| `--mib` / `--count` | 每卡显存需求和同时需要的卡数。默认 1 张 |
| `--margin` / `--max-busy` | 每卡保留量和采样窗口内利用率上限，默认 512 MiB、50% |
| `--samples` / `--interval` | 默认 3 次采样，间隔 1 秒 |
| `--wait` | 仅用于 run。无合适设备时的重试预算，默认 0 秒。最后一次采样可能跨过预算 |

`plan` 在 stdout 返回 JSON。判断 `decision`、`eligible_count`、`shortfall` 和各卡的 `reasons`。建议只对采样当时有效。`run` 在 stderr 记录决定，保留子进程 stdout 和退出码，等待耗尽时返回 75。

## 设备与故障边界

1. [调度策略](gpu_lease/scheduler.py) 排除缺样、编号变化、被租用、显存不足或负载超限的卡。可用设备按最小够用显存、峰值负载、编号依次排序，尽量保留大显存卡。多卡请求全部满足才派发。
2. 用设备 UUID 作为唯一键，在 `BEGIN IMMEDIATE` 事务内重新核对租约。默认有效期 60 秒，每 20 秒续约。旧持有者不能删除新租约。租约丢失时管理进程会尝试终止它直接启动的子进程。
3. 已有 `CUDA_VISIBLE_DEVICES` 时接受完整 GPU UUID 列表。空值或 `-1` 隐藏设备。数字编号与 CUDA 枚举顺序可能不一致，因此拒绝数字掩码。
4. 这是单机、自愿协作的整卡租约。其他工具仍可占用 GPU。进程被强制结束后可能残留子孙进程，重新派发前应核实实际负载。它不提供显存硬隔离、MIG 实例分配、跨主机锁或抢占。

## 接入 Agent

```bash
python -m pip install ".[mcp]"
python check_mcp.py
```

给 stdio 客户端配置安装了依赖的 Python 解释器和以下参数。数据库路径应和 CLI 一致。宿主若限制可见设备，需将 `CUDA_VISIBLE_DEVICES` 传至服务进程。

```json
["-m", "gpu_lease", "--db", "/absolute/path/leases.sqlite", "serve"]
```

工具 `plan_gpus` 接收 `{"mib":6144,"count":1,"margin":768,"max_busy":40}`，只能给出建议。使用 [Agent Skill](skills/plan-gpu-job/SKILL.md) 可帮助宿主区分单卡峰值与总显存。Windows 最小环境中，程序可从系统注册表只读获取 NVIDIA 初始化所需的程序目录。

## 验证

```bash
python -m unittest discover -s tests -v
python probe.py
```

普通 CI 使用记录回放、并发测试和隐藏全部 GPU 的 MCP 检查。`probe.py` 需要真实显卡和 CUDA 版 PyTorch，使用独立临时租约库，请在可用的实验机上运行。另有一份由本项目调度器启动的 [训练诊断联合实验](https://github.com/shangdangejuyuan/train-triage-agent/tree/main/evidence/scheduled)。
