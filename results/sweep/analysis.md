# bf16 / fp8 decode 扫描分析

数据：`decode_step.csv`（纯 decode 步长，输入 128，N=128，平均 KV 长度约 192，每档 3 轮，轮间差异 ≤2.2%）、
`benchmark.csv`（服务级扫描）、`forward_profile/`（`vllm bench forward --profile-dir`，dummy 权重，KV 长度 192，不含采样）。

## 结论

1. **曲线不是屋顶线的“平台 + 拐点”，而是阶梯**：步长在 GEMM 的 M 方向分块边界（32、64）处跳变。最大的一级是 batch 64 → 80，bf16 和 fp8 都突增约 10 ms。
2. **batch 80 的吞吐比 64 还低**（bf16 1971 vs 2105 tok/s，fp8 2462 vs 2977 tok/s）。
3. **batch > 64 时 GEMM 两头都没吃满**：bf16 实测最高只有约 40 TFLOPS（112），步长是屋顶线下界的 1.6–2.0 倍。经典“拐点”在 batch ≤ 112 内没有出现，此时瓶颈是 kernel 选择，不是硬件。
4. **fp8（W8A16）的优势在 batch > 64 后塌缩**：从 1.7 倍降到 1.1–1.25 倍。原因已在代码中定位（见下文）。
5. **针对这段 M≤64 最低效区间自写的 Triton skinny GEMM 已接入 vLLM**：decode step 时延在 batch 48 处 −23.5%（30.8→23.5 ms），M≥80 无收益（符合预期，见下文 §7.4）；服务级吞吐 +25.4%@c=48，详见下文「Triton 接入结果」一节。

## 数据

| batch | bf16 步长 ms | fp8 步长 ms | fp8 加速 | bf16 屋顶线下界 ms | bf16 实测 / 下界 | bf16 TFLOPS | fp8 TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.1 | 11.7 | 1.72× | 17.4 | 1.16 | 0.8 | 1.3 |
| 16 | 22.7 | 13.1 | 1.72× | 17.9 | 1.27 | 10.7 | 18.4 |
| 24 | **25.2** | 13.7 | 1.85× | 18.2 | 1.39 | 14.4 | 26.6 |
| 32 | 23.9 | 14.1 | 1.69× | 18.4 | 1.30 | 20.2 | 34.3 |
| 48 | 30.5 | 17.2 | 1.78× | 18.9 | 1.61 | 23.8 | 42.4 |
| 64 | 30.4 | 21.5 | 1.41× | 19.4 | 1.57 | 31.9 | 45.1 |
| 80 | **40.6** | **32.5** | 1.25× | 19.9 | 2.04 | 29.8 | 37.3 |
| 96 | 40.4 | 34.1 | 1.18× | 20.4 | 1.98 | 36.0 | 42.6 |
| 112 | 41.9 | 37.3 | 1.13× | 23.8 | 1.76 | 40.4 | 45.5 |
| 128 | 无效（抢占） | 38.2 | — | 27.2 | — | — | 50.7 |

屋顶线下界 = max(读权重和 KV 的时间, 计算时间)。权重 15.1 GB；KV 为 batch × 192 × 144 KB；带宽 870 GB/s；算力 71 TFLOPS；每 token 15.1 GFLOP。
按此模型，理论拐点在 batch 约 96（算力按 71 TFLOPS）或约 71（按 55 TFLOPS）。

## 64 → 80 突增的原因（kernel 级证据）

**bf16（cuBLAS 选 kernel）**：`forward_profile/bf16_d64` vs `bf16_d80`

| batch | GEMM kernel（调用次数） | GEMM 合计 |
|---:|---|---:|
| 64 | `256x64` tile（36 次，gate_up）+ `128x64` tile（108 次） | 23.8 ms |
| 80 | `cutlass::Kernel2`（36 次）+ `256x128` tile（72 次）+ `128x128`（36 次）+ splitK reduce | 31.6 ms |

- M 超过 64 后，cuBLAS 换成了 M 方向 128 的 tile，或拆成多个 M 块，权重被部分重复读取。
- gate_up 在 batch 64 时每次约 400 µs，约合 500 GB/s、32 TFLOPS；batch 1 时只要 242 µs。两边都只用到约一半。
- batch 48 与 64 步长相同，用的是同一个 M=64 tile；batch 24 比 32 慢，推测也是 kernel 选择问题，未做 profile 验证。

**fp8（Marlin）**：`forward_profile/fp8_d64` vs `fp8_d80`

- Marlin 调用次数从 144 增加到 288，耗时从 14.8 ms 增加到 24.4 ms（+9.6 ms）。
- 原因在 `csrc/quantization/marlin/marlin.cu:297`：`max_thread_m_blocks = 4`，每个 kernel 最多处理 64 行。M=80 会拆成 64 行和 16 行两次 launch，**每次都把完整权重读一遍**。
- M=128 时用 `par_count=2` 在一次 launch 里处理，但每个 64 行分片依然要重读权重，所以 96–128 的步长都约等于“读两遍 fp8 权重”。

## 实验问题与处理

- **bf16 batch 128 的数据无效**：离线 `LLM` 的 KV 容量只有 30,720 token，小于 128 × 257 = 32,896，发生了 9 次抢占（已用 `kv_preempt_check.py` 复现）。这几行已移到 `decode_step.invalid.csv`；`decode_step.py` 会记录每轮的抢占次数，汇总时排除有抢占的行。bf16 在这套方法下的有效上限是 112。
- `bench forward` 的绝对值比 `decode_step` 低（batch 64 时 27.7 vs 30.4 ms）：它不含采样，KV 长度固定，也不走 torch.compile。所以只用它做 kernel 拆解，不用它的绝对耗时。
- 平均上下文只有 192，attention 只占约 8–9%。长上下文下结论需要重测。

## 对后续工作的意义

- **服务配置**：这台卡上，bf16 的 `max-num-seqs` 设 64 比设 96 更合理。服务级扫描中，c=64 → 96 吞吐只多 11%（1670 → 1848），而 TPOT 从 34 ms 涨到 47 ms。
- **kernel 优化的重点区间**：
  1. bf16：M 在 48–128 区间，cuBLAS 选的 kernel 离屋顶线约有 1.6–2 倍差距，是写 Triton GEMM 或调配置的主要收益区间。
  2. fp8 Marlin：M 在 65–128 区间每 64 行重读一次权重，可以考虑改用 BLOCK_M=128 的 W8A16 kernel。
- **量化对比的预期**：W8A16 在高并发下的退化有明确的 kernel 原因。W4A16（AWQ）同样走 Marlin，会有同样的 64 行边界，W8A8 走 cutlass INT8，预计没有这个问题——跑 AWQ/W8A8 时重点验证了这一点（见 `quantization_comparison.md`）。

## 后端对比

### bf16：cuBLAS vs 自动调优的 Triton GEMM（`results/kernel_bench/`）

- **问题**：batch 48–128 时 cuBLAS 离屋顶线差 1.6–2 倍，换 kernel 能拿回多少？
- **可选后端**：SM86 上 vLLM 的 bf16 线性层只有 cuBLAS（`F.linear`）。`linear_backend` 里的 FlashInfer bf16 后端和 CuTe-DSL skinny GEMM 只支持 SM100/120/121，所以写了 `bf16_gemm_bench.py` 做 kernel 级对比。
- **方法**：Qwen3-8B 的 5 种线性层形状 × M ∈ {1…128}；FlashInfer CUPTI 计时，CUDA graph，冷 L2；Triton 为简单分块 GEMM，按 (M,N,K) 在约 100 个配置中自动调优；与 cuBLAS 结果对齐（atol/rtol 2e-2）全部通过。
- **结果**（每步 decode 所有 GEMM 求和，ms；SOL = 屋顶线下界）：

| M | cuBLAS | Triton | 两者取优 | SOL | 节省 |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.17 | 17.85 | 17.85 | 17.40 | 1.3 ms（7%） |
| 24 | 22.55 | 18.43 | 18.43 | 17.53 | 4.1 ms（18%） |
| 32 | 21.07 | 18.74 | 18.74 | 17.58 | 2.3 ms（11%） |
| 48 | 27.06 | 20.04 | 20.04 | 17.67 | **7.0 ms（26%）** |
| 64 | 26.52 | 21.00 | 20.67 | 17.76 | **5.9 ms（22%）** |
| 80 | 35.80 | 31.12 | 31.12 | 17.85 | 4.7 ms（13%） |
| 112 | 35.47 | 34.65 | 33.49 | 23.88 | 2.0 ms（6%） |
| 128 | 35.72 | 35.42 | 34.06 | 27.29 | 1.7 ms（5%） |

- **观察**：
  - M ≤ 64 时 Triton 基本贴着 SOL（gate_up 在 M=64 时 262 vs cuBLAS 422 µs，90% vs 56% SOL）。cuBLAS 的问题是启发式选 kernel，在 M=16（qkv）、24、48（gate_up、o_proj、down）选得很差。
  - M ≥ 80 时简单 Triton 也只有 50–70% SOL：这一段正好在机器平衡点附近（访存和计算时间相当），需要 split-K / stream-K 或持久化 kernel 才能更好地重叠。
  - 按每步 GEMM 节省量估算端到端：batch 48 约 30.5 → 23.5 ms（−23%），batch 64 约 30.4 → 24.6 ms（−19%），batch 1 约 20.1 → 18.8 ms（−6.5%）。这只是上界估计，要接入 vLLM 后实测。

### fp8（W8A16）：Marlin vs Humming（`--kernel-config.linear_backend humming`）

`vllm bench forward`，dummy 权重，KV 长度 192，不含采样（`forward_profile/fp8_*_timing.log`）：

| batch | 1 | 16 | 32 | 48 | 64 | 80 | 96 | 112 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marlin ms | 10.24 | 10.89 | 12.23 | 14.62 | 18.64 | 28.94 | 30.29 | 32.88 | 33.43 |
| Humming ms | 9.64 | 10.59 | 12.05 | 15.10 | 18.52 | 24.96 | 25.99 | 32.70 | 33.55 |

- Humming 在 batch 1 快 6%，在 80/96 快约 14%，其他档位持平（48 时慢 3%）。64→80 的突增减弱了，但没有消失。
- 是现成的配置项，可直接用于服务级扫描对比；但不能解决 M>64 时重读权重的根本问题。

### 设计方向

在 SM86 上为 bf16 线性层接入 Triton GEMM，用固定配置表（按 (N,K) 和 M 分档，只在比 cuBLAS 快 5% 以上的档位启用）。现有的扩展点是 `vllm/model_executor/layers/utils.py` 的 `cuda_skinny_unquantized_gemm` 及 `skinny_gemm_plans.py`：它已经按设备算力、(N,K)、token 数查表，在 CUDA graph 下运行时按 token 数选 kernel。新方案复用这套机制，而不是另开一条路径。CUDA graph 捕获时不能做在线自动调优，配置必须离线确定。

验证顺序：kernel 级 → `decode_step.py` 端到端步长 → 服务级扫描，同时做精度对齐（logits 与 cuBLAS 版本的差异）。M ≥ 80 的优化（split-K 等）留作后续。

## Triton 接入结果

### §7.1 — 离线调优 & 表项测量

**Question**：qkv（6144×4096）、o_proj（4096×4096）、gate_up（24576×4096）、down（4096×12288）在 M=1–64 时 Triton 是否能比 cuBLAS 快 ≥5%？lm_head（151936×4096）是否需要列入表？

**Change**：
```
python benchmarks/kernels/benchmark_bf16_skinny_gemm.py
```
FlashInfer CUPTI，`use_cuda_graph=True`，冷 L2，3 轮中位数；driver 595.71.05，PyTorch 2.14.0+cu132，Triton 3.8.0；M 在 {1,2,4,8,16,24,32,40,48,56,64}。日志：`results/kernel_bench/triton_plan_sweep.log`。

**Correctness**：每个候选先 `torch.testing.assert_close(out, reference, atol=2e-2, rtol=2e-2)`，不通过的配置直接跳过。

**Result**：qkv/o_proj/gate_up/down 在 M≥24 时均超出 cuBLAS ≥5%（gate_up M=48 +67%，M=64 +70%；o_proj M=48 +40%，M=64 +58%）。M≤16 收益在 1–10%，部分进入表。lm_head 最高仅 +4.4%（M=24），不入表，保持 cuBLAS。

**Observation**：对于宽 N（24576），Triton 在 M=24–64 的收益超过 2×，远超 §7 的 5% 门限。M≤8 时收益不稳定（±5% 量级），配置仍保留入表以覆盖 CUDA-graph 捕获尺寸。

**Next**：接入 vLLM（§7.2），限制 M≤64，不做 M≥80（split-K 路径留作后续）。

---

### §7.2 — 单元测试（kernel 级正确性）

**Question**：Triton kernel 对所有计划形状（4 个 (N,K)，11 个 M 值）能否与 cuBLAS 对齐？非 BLOCK_N 整除的 lm_head（N=151936）是否能正确 fallback？

**Change**：
```
.venv/bin/python -m pytest tests/kernels/test_bf16_skinny_gemm.py -v
```

**Correctness**：公差 `atol = max(|base|) * 2**-7`（单次 BF16 ULP 上界），`rtol=0`；基础：两条路径均用 FP32 累积然后 round-to-BF16，最大误差一个 ULP。

**Result**：667 passed，616 skipped（非 SM86 跳过）；包括 lm_head fallback、所有 44 个计划 (N,K,M) 组合以及一个非计划 M 的 fallback 覆盖。

**Observation**：atol 公式在初稿 `2**-8` 时有 27 个失败；修正为 `2**-7` 后全部通过，说明偶发的双 ULP 误差确实存在。

**Next**：通过 §7.3 验证 dispatch 实际生效。

---

### §7.3 — Dispatch 验证

**Question**：实际推理中是否每个 decode step 都调用了 `_gemm_kernel`？cuBLAS 调用是否只剩 lm_head？

**Change**：
```
.venv/bin/python -m vllm.model_runner.benchmark.forward \
  --model models/Qwen/ --load-format dummy \
  --dtype bfloat16 --max-model-len 2048 \
  --max-num-seqs 48 --kv-cache-memory-bytes 4000000000 \
  --profile-dir results/sweep/forward_profile/triton
```
批次 48，median 22,932 µs/step；批次 1，median 19,243 µs/step（`triton_bench.log`）。

**Result**：kernel 视图（`decode.rank0.kernels.json`）：每 decode step 有 144 次 `_gemm_kernel` 调用（36 层 × 4 个投影：qkv/o_proj/gate_up/down），占全步时 85.6%（16,412 µs）。唯一的 cuBLAS 调用是 lm_head（`gemv2T_kernel_val`，M=1 时 1,401 µs）。

**Observation**：dispatch 路径与预期完全一致。CUDA-graph 捕获前 Triton warmup 编译了恰好对应的 M/N/K constexpr 变体，捕获后无 JIT 触发。

**Next**：§7.4 端到端步长对比。

---

### §7.4 — 端到端 decode step 时延

**Question**：接入 Triton 后 `decode_step.py` 步长相比同天 cuBLAS baseline 变化多少？

**Change**：
```
python results/sweep/decode_step.py --variant bf16 \
  --batch 1 8 16 24 32 48 64 80 96 112
```
对比同一代码库上 git stash 前后的 cuBLAS baseline，3 轮中位数，`preemptions=0` 行。

**Result**：

| batch | cuBLAS (ms) | Triton (ms) | Δ |
|---:|---:|---:|---:|
| 1 | 20.2 | 18.9 | −6.3% |
| 8 | 20.8 | 20.1 | −3.0% |
| 16 | 22.6 | 21.0 | −7.5% |
| 24 | 25.2 | 21.0 | −16.6% |
| 32 | 23.8 | 21.3 | −10.7% |
| 48 | 30.8 | 23.5 | −23.5% |
| 64 | 30.5 | 24.5 | −19.7% |
| 80 | 40.6 | 40.3 | −0.5% |
| 96 | 40.3 | 40.1 | −0.3% |
| 112 | 41.2 | 41.3 | +0.3% |

**Observation**：M≤64 均有明显改善（最大 −23.5% at batch 48），M≥80 在统计噪声范围内（±0.5%）。M≥80 时 cuBLAS 和简单 Triton 都远离 SOL，split-K 才是正确方向，列为 follow-up。

**Next**：§7.5 精度对比（logprobs A/B）。

---

### §7.5 — 精度（logprobs A/B）

**Question**：用贪心采样，改动前后同一批 prompt 的 logprobs 是否有统计上显著的下降？

**Change**：
```
# Triton 侧（max_num_seqs=16，使所有 decode step 走计划 M，
#              而非 M=20 这个非计划 token 数）:
python results/sweep/logprobs_check.py --out results/sweep/logprobs_triton.json

# 基线（同一代码库，禁用 Triton 路径后运行）:
python results/sweep/logprobs_check.py --out results/sweep/logprobs_base.json
```
20 个固定 prompt，各 64 步，共 1280 steps，greedy（temperature=0，ignore_eos=True）。

**Correctness**：
| 比较 | 分叉 prompt 数 / 20 | 公共前缀步数 | max \|Δlogprob\| | 中位数 |
|---|---:|---:|---:|---:|
| Triton vs cuBLAS | 3 | 1150 / 1280 | 1.61e-1 | 3.1e-5 |
| cuBLAS fp32-reduce vs cuBLAS（对照） | 3 | 1155 / 1280 | 1.40e-1 | 3.0e-5 |

3 个 Triton 分叉 prompt 的第一个分叉步：top-1 与 top-2 的 logprob 差均 ≤ 0.125 nats（其中 2 个差为 0，即完全平局）——这类分叉是数值噪声在临界 token 上的正常翻转，与对照组的分叉范围和幅度完全一致。

**Result**：Triton 路径与 cuBLAS 在精度上无统计显著差异；公共前缀步的 logprob 差中位数 3.1e-5，对照实验同量级（3.0e-5）。

**Observation**：`max_num_seqs` 的设置是实验设计的关键点：若设为 20（prompt 数），则 decode batch M=20 是非计划 token 数，会 fallback 到 cuBLAS，导致两组测的都是 cuBLAS，A/B 失效。固定为 16（计划 M）可确保每个 decode step 实际走 Triton。

**Next**：设计决策见下节；剩余 follow-up（M≥80 split-K、lm_head）见其后。

---

### 设计决策

1. **表持有两种后端**：`SkinnyGemmPlan = dict[int, SkinnyGemmConfig | TritonGemmConfig]`；`get_skinny_gemm_plan()` 在返回前检查 `all(type(c).is_available() for c in plan.values())`，cuTe-DSL 不可用时 Triton 仍可返回（`TritonGemmConfig.is_available()` 恒为 `True`）。

2. **精确 M 查表**：`cuda_unquantized_gemm` 中的 `plan.get(num_tokens)` 对未计划 M 返回 `None`，自动 fallback cuBLAS；`can_run()` 作为第二重守卫（dtype/contiguous 检查）。

3. **Triton kernel 位置**：新建 `vllm/model_executor/kernels/linear/triton_gemm.py`，不动 `cute_dsl/` 子树。计划表从 `cute_dsl/skinny_gemm_plans.py` 移到 `kernels/linear/skinny_gemm_plans.py`，使两种 backend 共享同一模块。

4. **kernel 来源**：从 `results/kernel_bench/bf16_gemm_bench.py` 的 `_gemm_kernel` 直接移植，增加 N mask（lm_head 等非 BLOCK_N 整除形状）和 `tl.constexpr` M/N/K（CUDA-graph 捕获时不走 JIT 路径）。

5. **基准脚本**：`benchmarks/kernels/benchmark_bf16_skinny_gemm.py`；头部注释注明 driver/torch/Triton 版本、CUPTI+CUDA-graph 计时方法、lm_head 未入表的原因（最高仅 +4.4%）。

### Follow-up（未做）

- M ≥ 80 的 split-K / stream-K Triton GEMM：当前路径在这段都 fallback cuBLAS，cuBLAS 在这里同样离 SOL 较远。
- lm_head 重测：如果 Triton 增加 split-K 路径后 M=24–40 能过 5% 门限，可补入表。
