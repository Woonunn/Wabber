# Codex 成功 trace 的阿里云双平台回放

本轮仅接受 `traces/catalog.json` 经 `plot_trace_state_vs_llm.load_rows` 审核的成功且完整记录。
Qwen3.5-27B 为 207 条（Filesystem 65、Retail 71、ScientificComputation 71），
DeepSeek V4.1 Flash 为 213 条（三类各 71），共 420 条、840 次平台执行。
Qwen 的 6 条失败记录不进入云端。双方成功的 207 个 task 用于模型间严格配对。

实验目录：`results/e3-codex-cloud-success-20261109/`。
`selection.json` 固定输入及哈希；`deployments.json` 固定函数、资源与镜像；
每次执行的 `result.json` 保存原生 Request/Session ID、工具结果、物理状态传输量与释放凭证。
原始 trace 和已有结果不覆盖，模型调用数为零。

## 本轮结果（2026-11-09）

840/840 次正式回放成功，840/840 次原生用量计价完整，形成 420 个平台配对。
实际工具 RPC 为 7614 次，420 个独立 MCP Session 全部释放，420 个 FC 快照全部删除。
Qwen 的 6 条失败记录没有执行。原始成功 trace 中的 6 次中间工具错误在两平台共重现 12 次。

| 模型 | trace | FC 较便宜 | Session 较便宜 | 全部固定 FC（元） | 全部固定 Session（元） |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-27B | 207 | 161 | 46 | 2.2432 | 1.7114 |
| DeepSeek V4.1 Flash | 213 | 167 | 46 | 2.4363 | 1.9689 |
| 合计 | 420 | 328 | 92 | 4.6795 | 3.6803 |

Filesystem 的 136 条、Retail 的 142 条全部 FC 较便宜；科学计算 50 条 FC 较便宜、92 条 Session 较便宜。
所有配对的两侧成本差均大于 5%（最小约 16.8%）。

| 模型 | FC 回放延迟均值 / P95（秒） | Session 回放延迟均值 / P95（秒） |
|---|---:|---:|
| Qwen3.5-27B | 75.84 / 232.74 | 61.38 / 135.30 |
| DeepSeek V4.1 Flash | 90.88 / 262.51 | 74.63 / 147.36 |

延迟表使用验证前的 `replay_latency_s`（含初始化与原始等待）；成本保留最终验证开销。
事后逐 trace 取较低成本合计 2.5920 元，比固定 Session 的估算成本低 29.57%，
比固定 FC 低 44.61%；这是离线取最小值，不是新增在线路由实验。

观测最优分隔阈值为 `ρ = 4.16255 MiB/s`，训练分类与按 task 分组五折分类均为 100%。
但相容阈值范围很宽：FC 胜者最大 `ρ=0.5024315`，Session 胜者最小 `ρ=34.4859856`；
该空隙内许多直线均能完全分开数据，因此不能确定唯一物理交叉点或证明一定过原点。
只使用 S 的同样五折检查也是 100%。双方成功的 207 个同任务配对中，更换模型没有改变平台胜者。
后续要区分 S 与 S/D 的预测作用，需要同类任务在交叉区域内的受控 S、D 扫描；本轮未追加这类任务。

逐点费用、延迟和物理状态量见 `formal/report/paired.csv`，完整统计见 `formal/report/summary.json`，
图见 `formal/report/cost_winners.{png,pdf,svg,html}`；原生 SLS 数据见 `formal/native/`。
29 项相关回归检查通过，含目录快照、MCP 常驻、工具校验和成本缺失拒绝检查。

## 运行与验证

复用 `atsuite.invoker.run_node` 执行原始部分序 ATG、原始 API 等待段及独立的顾客模拟等待。
只冻结模型决策，工具实际执行：Filesystem 使用原 upstream MCP server，Retail 使用官方 tau2 工具，
科学计算使用已有 tensor_workspace 实现。两端均使用 ATSuite 状态层，MCP 保留内存对象，
FC 在每个有状态调用恢复 OSS 快照、写后提交快照；共享状态层补齐了空目录快照恢复。

平台均为 2 vCPU、4096 MiB 内存、10240 MiB 磁盘，实例数采用原生弹性默认策略。
`ali_agentrun` 沿用本仓库的 FC `MCP_STREAMABLE` + `SESSION_EXCLUSIVE` 定义，
不代表独立 AgentRun API 产品部署。每个请求独占 Session，请求结束后主动 DELETE。
三类 workload 分别部署，以免无关 workload 的注册对象进入逻辑状态测量。

逐个检查冻结工具输出和最终状态：文件与 Retail 数据库使用哈希；科学解与原始解按
`rtol=1e-7, atol=1e-9` 比较并报告原系统残差。Filesystem 的 created/modified/accessed
时间戳会变化，比较时明确剔除；文件大小、权限及最终内容仍检查。
原始成功 trace 中合法保留的中间工具错误也实际重现，绝不改写成成功结果。

大型科学输入直接打包时遇到 Docker Hub 单连接上传瓶颈，因此 46 个大型合成输入使用原始
seed、shape、生成公式还原，准备时与封存输入逐元素比较，云端再次核对 A/B 数组 SHA256。
其余 25 个小输入直接打包。初始化和发生缓存缺失的工具调用分别记录
`immutable_input_preparation_s`，其耗时包括在原生用量内，不属于 D 或可变 Session 状态。
原始 `.npz` 文件不变，也不以容器生成的 ZIP 文件字节代替数组一致性校验。

```bash
.venv/bin/python -m experiments.e3.cloud_replay prepare
# 如果已存在本轮旧的大镜像准备目录，只调用一次 compact：
.venv/bin/python -m experiments.e3.cloud_replay compact
docker build -t e3-codex-replay:20261109-final results/e3-codex-cloud-success-20261109/compact-image
.venv/bin/python -m experiments.e3.cloud_replay deploy
.venv/bin/python -m experiments.e3.cloud_replay preflight --concurrency 2
.venv/bin/python -m experiments.e3.cloud_replay formal --concurrency 32
.venv/bin/python -m experiments.e3.cloud_replay_report collect --phase formal
.venv/bin/python -m experiments.e3.cloud_replay_report report --phase formal
```

`preflight` 跳过等待，仅检查真实云工具与状态；它不作为正式延迟或费用证据。
`formal` 保留原始等待。工具输出或最终状态不符时停止继续派发，已经启动的调用完成并保留记录。

## 成本口径与 ρ 假设

成本复用 `atsuite.analysis.api.price_metrics` 与统一 CNY tariff。FC 使用原生完整 HTTP
`invokeFunctionLatencyMs`（包含冷启动；仅用 handler `durationMs` 会遗漏冷启动），
Session 使用原生初始化、HTTP 区间并集与成功释放凭证恢复完整驻留窗口。
初始化、最终验证和 Session 释放开销保留在成本中，结果同时保存验证前的 `replay_latency_s`。
OSS 计入快照读写、写锁创建/删除、最终快照删除，并按最大快照体积估计请求内存储费。

这是**原生用量计价估算**，不是结算发票：FC 共享实例在调用间的空闲、默认延迟释放、
函数小时最低消费尚未按请求分摊，CDT、SLS 与镜像仓库费用亦未包括。
阿里云当前官方文档明确说明 FC 的空闲/延迟释放也可能计费，不能无条件假设 FC 在所有 LLM 等待期间零成本：

- [计费说明](https://www.alibabacloud.com/help/en/functioncompute/billing-overview-of-fc)
- [延迟释放与小时最低消费](https://www.alibabacloud.com/help/en/functioncompute/product-change-description-on-optimizing-function-billing-mode)

原图 S 是累计逻辑状态读写量，D 是完整 LLM API 响应耗时之和，并非纯 GPU 思考时间；
实际 FC 快照编码、锁和不可变输入准备会带来额外开销，物理字节数独立记录。

简化成本差可写为 `C_FC - C_Session ≈ a*S - b*D + c*N + d`。
仅当调用数 N、资源、计算及初始化差异受控，且常数项可忽略时，交叉才简化为
`S = ρ* D` 的过原点直线。在双对数坐标中，它表现为斜率 1 的直线，图中并不包含原点。
分段计费或资源变化可以产生折线，但数据应决定形状。

报告保持 workload 填充色和模型点形，用边框区分更便宜的平台；同时绘制 `ρ` 对成本比。
最佳阈值报告错误点、按 task 分组的五折准确率及满足数据的阈值区间，不强制形成两个分区。
即使完全分离，如果样本在两类之间有大空隙，也只能给出分界范围，不能确定物理交叉点。
还会统计相同成功 task 更换模型后是否真的改变平台胜负。
