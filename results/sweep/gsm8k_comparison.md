# bf16 / fp8 / AWQ / W8A8 GSM8K 精度回归

结论：200 题子集上四档方案的准确率都落在彼此的 95% 置信区间内（90.5%–91.5%），差异不显著,
看不出任何方案有明显精度退化。配对检验显示每档与 bf16 相比有 9–13 题意见分歧，分歧题目集中在
输出更长（平均 166.6 token vs 全体 115.3 token）、需要更多步推理的题目上，这与 Triton kernel 那次
`logprobs_check.py` A/B 的结论（分叉集中在临界 token）呼应：量化引入的数值扰动在模型本来就不确定
（logits 接近、推理链更长）的地方更容易把结果掰到另一侧，而不是系统性地让某个方案变差。

GPU：单张 RTX 3090。模型 revision、环境、后端与完整配置见
[quant_environment.json](quant_environment.json)（AWQ/W8A8）与
[quantization_comparison.md](quantization_comparison.md)（四档后端细节）。

## 方法

- 数据集：GSM8K 测试集前 200 题（`tests/evals/gsm8k/gsm8k_eval.py` 自带下载/加载逻辑，
  5-shot，few-shot 续写走 `/v1/completions`，不走 chat template）。
- 温度 0（贪心），seed=42，`--max-concurrency 32`，`--max-tokens 256`。
- 4 个 variant 用完全相同的 200 题、相同的 prompt 构造、相同 seed，可以做配对检验。
- 脚本：没有改 `tests/evals/gsm8k/gsm8k_eval.py` 本体；新增一个薄封装
  [`results/sweep/gsm8k/run_gsm8k_paired.py`](gsm8k/run_gsm8k_paired.py)，复用其
  `_build_gsm8k_prompts`/`call_vllm_api`/`get_answer_value`，额外把逐题的 pred/label/correct/
  output_tokens 存下来，支持配对比较。原始输出（含每题的模型回复全文）在
  `results/sweep/gsm8k/{bf16,fp8,awq,w8a8}.json`。
- bf16 用当前 HEAD（Triton kernel 已接入）；这次任务回答的是"量化方案之间精度差多少"，不是
  "Triton 改动精度差多少"——后者已由 `results/sweep/logprobs_check.py` 独立验证过（17/20 逐 token
  一致，分叉幅度与 cuBLAS 自身的归约噪声同量级）。

## 服务日志

| 方案 | 服务日志 |
|---|---|
| bf16 | `logs/20261210T072453Z_gsm8k_bf16_server.log` |
| fp8  | `logs/20261210T072703Z_gsm8k_fp8_server.log` |
| awq  | `logs/20261210T073333Z_gsm8k_awq_server.log` |
| w8a8 | `logs/20261210T073757Z_gsm8k_w8a8_server.log` |

四档依次单独起服务（bf16 → fp8 → awq → w8a8），全程单卡单任务，起下一个前确认
`nvidia-smi --query-compute-apps` 为空。AWQ/W8A8 按解压 → 校验 → 评测 → 清理 shard 的顺序执行，压缩包全程保留。

## 结果

| 方案 | 准确率 | 95% Wilson CI | invalid_rate | 评测耗时 (s) |
|---|---:|---:|---:|---:|
| bf16 (基准) | 91.0% (182/200) | [86.2%, 94.2%] | 0.0% | 57.0 |
| fp8  | 90.5% (181/200) | [85.6%, 93.8%] | 0.0% | 49.2 |
| awq  | 90.5% (181/200) | [85.6%, 93.8%] | 0.0% | 47.2 |
| w8a8 | 91.5% (183/200) | [86.8%, 94.6%] | 0.0% | 30.7 |

- 置信区间用 Wilson 区间（n=200 时比正态近似更稳，尤其在准确率接近边界时）。
- 四个区间两两重叠，点估计的差异（−0.5pt 到 +0.5pt）远小于 ±6–7 个百分点的区间宽度：**在这个
  题量下，统计上看不出任何一档比 bf16 基准掉点**。200 题不足以分辨 1–2 个百分点的精细差异，
  这是故意的取舍（见"解释范围"）。
- `invalid_rate` 全部为 0：四档都没有输出格式问题（找不到数字答案的情况一次都没发生），
  `accuracy` 数字不需要对 invalid 做任何特殊处理。
- 评测耗时随量化程度下降（bf16 57s → w8a8 30.7s），和吞吐扫描的结论方向一致，但这里的耗时是在
  `--max-concurrency 32`、200 题定长负载下测的，不能当作吞吐数字使用——吞吐结论以
  `quantization_comparison.md` 为准。

## 配对检验：同一批 200 题内的逐题比较

每个量化方案与 bf16 基准在相同题目上到底有没有翻转：

| 对比 | 分歧题数 | bf16 对 / 该方案错 | bf16 错 / 该方案对 |
|---|---:|---:|---:|
| bf16 vs fp8  | 11 | 6 | 5 |
| bf16 vs awq  | 13 | 7 | 6 |
| bf16 vs w8a8 | 9  | 4 | 5 |

- 每一档"bf16 对 / 该方案错"和"bf16 错 / 该方案对"的数量都接近 1:1（fp8 6:5、awq 7:6、w8a8
  4:5），没有哪个方案呈现"一边倒地比 bf16 差"的模式——这是**对称翻转**而不是单向退化，和总分
  在置信区间内持平的结论一致。
- 三个量化方案与 bf16 的分歧题目取并集，共 23 题（200 题中 11.5%）。这 23 题上 bf16 的平均输出
  长度是 166.6 token，而全体 200 题的平均输出长度只有 115.3 token——**分歧集中在需要更长推理链
  的题目**。这和 Triton kernel 精度 A/B 的结论呼应：两次都是"扰动在模型本来就不确定、链条更长
  的地方更容易改变结果"，而不是某种数值方法系统性地更差。
- 有 9 题四档全错（索引 2, 12, 54, 62, 119, 122, 147, 153, 155，0-based）：这些是模型本身解不出
  的题目，与量化无关，不计入"量化导致的退化"。
- 命中 `max_tokens=256` 截断的题数：bf16 7、fp8 5、awq 11、w8a8 6（满打满算 200 题中的小头，
  没有哪个方案明显更容易截断；AWQ 略高但样本太小，不足以下结论）。
- 逐题原始数据（label/pred/correct/output_tokens/完整回复文本）见
  `results/sweep/gsm8k/{bf16,fp8,awq,w8a8}.json` 的 `per_question` 字段。

## 解释范围

- **200 题，不是满量 1319 题**：二项分布在 95% 置信度下的误差约 ±6–7 个百分点，只够判断"明显
  退化 vs 噪声内"这种量级的差异，不足以分辨 1–2 个百分点的精细差异。要确认精度精确到小数点后
  一位没有变化，需要跑满 1319 题或多个 seed 做 bootstrap。
- **bf16 是参照基准，不是外部验收线**：这里不存在"标准答案应该是多少"，只有"和 bf16 比掉了多少、
  这个掉幅是否在置信区间内"。
- **配对检验基于单一 seed/单一次运行**：没有跑多个随机种子或多次重复，分歧题目里的"对称翻转"
  模式是单次观察，没有做显著性检验（比如 McNemar 检验），报告里只做描述性分析，不做因果或统计
  显著性声明。
- **仅覆盖四档方案本身的数值路径**（Triton/cuBLAS GEMM 选择不在比较范围内，由
  `logprobs_check.py` 独立覆盖）；没有测试其他 few-shot 数量、其他数据集（MMLU 未执行）、或
  chat/thinking 模式下的精度。
