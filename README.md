# GPU Lease Agent

单机 NVIDIA GPU 协作调度器。按多次采样的最低空闲显存、最高繁忙度与现有租约做决策。SQLite 事务一次性锁定全部所需设备，子进程使用 UUID 掩码。MCP 仅提供调度建议，不能执行命令。

### 已验证

[单卡硬件记录](evidence/gpu.json) 来自 RTX 5070 Ti。子进程实际执行 CUDA 矩阵乘法，竞争进程因租约等待，退出后恢复可用。多卡条件目前只用测试夹具覆盖。使用同一台机器同一个本地租约文件才能互斥。无法隔离未使用本工具的程序或强制限制显存。

```bash
python -m gpu_lease plan --mib 4096
python -m gpu_lease run --mib 1024 -- python -c "import torch; print(torch.cuda.get_device_name(0))"
python probe.py
```

要求可用的 nvidia-smi。后两条需要与驱动兼容的 PyTorch CUDA 版本。Windows 下独立 MCP 子进程尚有 NVML 初始化问题，暂未通过协议验收。

使用 Python 3.11 或更高版本。在仓库根目录执行 `python -m unittest discover -s tests -v` 运行离线测试。
