# Qwen3-8B on RTX 3090：一张瓶颈图谱 + 一个 Triton GEMM

> 完整数据、CSV、复现步骤见各详细报告（下方链接）。

单卡 3090、Qwen3-8B，把 decode 性能从并发 1 扫到 128，画出瓶颈怎么随并发变化，再针对图谱里最低效的一段自己写 kernel 接进 vLLM。

## 反直觉的发现：拐点不是屋顶线，是一级台阶

正常直觉是"并发越高、算力瓶颈越明显、曲线平滑过渡"。实测完全不是：

| batch | 步长 | 吞吐 |
|---:|---:|---:|
| 64 | 30.4 ms | 2105 tok/s |
| 80 | **40.6 ms（+33%）** | **1971 tok/s（反降）** |

batch 从 64 涨到 80，延迟跳涨 33%，吞吐却掉了。根因不是算力不够，是两个后端各自的 kernel 分块边界：cuBLAS 在 M>64 换成更大的 tile 并拆块导致权重重复读取；Marlin（fp8/AWQ）的 `max_thread_m_blocks=4` 硬限制每次 launch 最多 64 行，M=80 被拆成两次 launch、权重读两遍。

→ [`sweep/analysis.md`](sweep/analysis.md) 并发 1 是纯带宽瓶颈，kernel 优化上限约 10%，真正空间在中高并发）

## 代码成果：SM86 bf16 线性层的 Triton skinny GEMM

针对台阶里最低效的 M≤64 区间，离线调优写了一个 Triton GEMM，接入 vLLM **已有的** `(N, K, num_tokens)` 查表 dispatch（不是新开一条路径），commit `9efcc2d4b6`，7 files **+466/−42**，未改动核心调度文件。

三层验证：

| 层级 | 结果 |
|---|---|
| kernel 级 | gate_up M=64：422→262 µs（56%→**90%** of SOL） |
| 模型级（纯 decode） | batch 48 步长 **−23.5%**（30.8→23.5 ms） |
| 服务级 | c=48 吞吐 **+25.4%**，c=96 归零——收益与查表命中率一一对应，不是"并发越高越好" |

→ [`sweep/analysis.md` §7](sweep/analysis.md)（离线调优、dispatch 验证、端到端时延、logprobs 精度对比）

## 对比基线：量化与投机解码（验证前面的台阶假说）

- **量化**：低并发 AWQ 领先，服务级 c≥48 起 W8A8 反超（c=96 高 44.7%），纯 decode 要到 batch 64 才反超；batch 64→80 时 AWQ（走 Marlin）涨 35.6%、W8A8（走 Cutlass INT8）只涨 17.6%——独立验证了上面台阶假说。GSM8K 200 题精度回归，四档 91.0/90.5/90.5/91.5%，统计上看不出退化。
  → [`sweep/quantization_comparison.md`](sweep/quantization_comparison.md)、[`sweep/gsm8k_comparison.md`](sweep/gsm8k_comparison.md)
- **EAGLE-3 投机解码**：加速比随并发单调衰减，c=1 2.03× → **c=64 0.88×（净亏）**，接受率几乎不降——亏损来自验证步与 decode 抢算力，不是草稿质量问题。
  → [`sweep/spec_decode_summary.md`](sweep/spec_decode_summary.md)

---

总的来说，**瓶颈不是"并发越高越吃算力"，而是一条由 kernel 分块边界决定的阶梯；抓住阶梯里最低效的一段重写了 GEMM，实现两位数吞吐提升，且每一分收益都能追到具体的 kernel 选择与查表命中率。**
