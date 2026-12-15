# deepseek-scratch Test & Benchmark Cycle Results

- **Mode**: `Command` (`engine_mode=external`, `is_real_model=false`) | **Elapsed**: `285s` / `300s` cap (timed_out=`true`, exit=`124`)
- **GB300 HBM3e**: `0.237305 GiB` free / `250.686523 GiB` total (nvidia-smi (passive, no CUDA init))
- **Revision**: `7fca364` (dirty=`true`, model_snapshot=`1bae0e1088993b9b82de08f59de5be5a34e42170`)
- **Stages**: build=`not_run`, unit_tests=`not_run`, cuda_kernels=`not_run`, benchmark=`timeout`
- **Live Services**: `vllm-current.service=inactive` (modified=`false`)
- **Failure**: `External --command (python3) timed out after 285s (cap=300s, exit=124)`
- **Receipt**: `results/cycle-20261201-203624.json`

## Validation, Precision, Context & KV Capacity

- **Native Precision**: `NOT VALIDATED`
- **Full Context**: `NOT VALIDATED`
- **Output Quality**: `NOT VALIDATED`
- **KV Capacity**: `NOT MEASURED`
- **Single-Stream & Concurrent Throughput**: `not measured`
- **SM103 Kernel Benchmarks & Profiling**: `not measured`
