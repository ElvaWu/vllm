# EAGLE-3 acceptance / speedup vs concurrency

## 结论

加速比随并发单调衰减：c=1 2.03× → c=16 1.53× → **c=64 0.88×（净亏）**。接受率几乎不降（51.1%→48.5%），
所以变慢不是草稿质量的问题；根因是验证步的 token 数约为 decode batch 的 4 倍，低并发时用的是空闲算力，
高并发时 target 本身已吃满算力（见 `analysis.md`），验证 token 与正常 decode 抢算力，净收益转负。
c=64 还叠加了抢占（KV 预算收紧，172 次抢占），真实亏本点可能更早。

Median over valid formal repeats. mean_decoding = time-averaged decode batch size. Dataset: ShareGPT, no --ignore-eos, seed=42.

| variant | conc | ok/runs | output_tok_s | mean_decoding | tpot_p50_ms | ttft_p50_ms | spec_decode_acceptance_rate | spec_decode_acceptance_length | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eagle3 | 1 | 3/3 | 104.87 | 0.95 | 10.17 | 82.29 | 51.14 | 2.53 | 0 |
| eagle3 | 4 | 3/3 | 334.81 | 3.56 | 11.24 | 154.96 | 50.10 | 2.50 | 0 |
| eagle3 | 16 | 3/3 | 815.27 | 12.76 | 16.70 | 172.82 | 50.04 | 2.50 | 0 |
| eagle3 | 64 | 3/3 | 1023.52 | 55.60 | 62.34 | 521.97 | 48.53 | 2.46 | 172 |
| target | 1 | 3/3 | 51.63 | 0.98 | 19.03 | 76.09 |  |  | 0 |
| target | 4 | 3/3 | 180.63 | 3.74 | 20.21 | 139.99 |  |  | 0 |
| target | 16 | 3/3 | 533.28 | 13.12 | 24.23 | 118.25 |  |  | 0 |
| target | 64 | 3/3 | 1157.43 | 53.78 | 47.93 | 220.29 |  |  | 0 |
