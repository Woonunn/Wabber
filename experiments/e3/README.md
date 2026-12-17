# E3：跨 Workload 请求路由

最终成本与路由正确率的论文三线表、LaTeX 导出及多平台扩展见 [ROUTING_TABLE.md](ROUTING_TABLE.md)。

已录制 Codex trace 的本地路由、可选模型与固定 provider baseline 比较见 [LOCAL_ROUTING.md](LOCAL_ROUTING.md)。

新的 24 条保留 Capture + 189 条新增独立请求、空模型启动和费用平衡检查见 [INDEPENDENT.md](INDEPENDENT.md)。

最新两组真实测试的性能、计价、路由分布和问题分析见 [TWO_ARM.md](TWO_ARM.md)。

新一轮大状态、长计算任务集的设计、配对验证与 ¥30 开销范围见 [STATEFUL.md](STATEFUL.md)。
平衡后的 213 请求四平台重测、AWS 环境校准与 Lambda 额度等待状态见 [BALANCED_FOUR_PLATFORM.md](BALANCED_FOUR_PLATFORM.md)。
按用户要求，两侧额外成本平衡后的新请求流位于 `results/e3-stateful/trace-balanced`，
保留原 213 个到达时间与四类请求数量，任务频次、成本平衡误差和设计依据见其中的 `balance.json`。

正式实验仅比较两组：

1. `fixed`：213 条请求全部固定在预先选定的一个 Provider（当前为阿里 FC）。
2. `exploration`：OnlineRouter 根据到达时画像、Provider 成本预测与完成反馈选池，并进行在线探索。

两组共享原始 10 分钟到达记录、任务、Prompt、Capture、执行环境和原生弹性策略。不存在 Static 或独立纯 Online 实验选项，也不设置总预算、探索预算或请求费用上限。并发准入、执行超时和 Agent 最大轮数仍保留；不管理云端实例数量，不迁移运行中的 Session。

四种 Workload 各有独立 LangGraph Agent 和业务验证，共享 TracingAdapter、Tool Runtime、Session 绑定与反馈。请求只选择一次 Provider，全部 Tool 调用固定在该池。MCP Session 内保留状态；FaaS 每次调用恢复/提交对象存储快照。到达描述只使用原 Prompt、输入元数据、工具能力和 Workload 类型，不使用未来 DAG 或 task_id 匹配。

费用统一使用 `atsuite.analysis.api.price_metrics` 和 `atsuite.analysis.pricing`。E3 evidence 只负责把已关联原生 Request/Session ID 的测量转换成 ATSuite 的 ProviderMetric/StateObservation，不维护第二套计价公式。Lambda 使用原生计费时长、内存、请求与临时盘；AgentCore 使用原生 CPU-hours/Memory GB-hours；阿里 Session 使用原生完整生命周期，避免只统计 Tool 活跃时间。状态费用沿用 ATSuite，另行披露请求内 Trace 状态观测范围。结果是原生用量计价，不声称为已结算发票；CUR 和日账单不再是实验前置条件。

正式模型从空历史启动，不导入预检 Profile、成本或探索计数。`profile.initialize` 仅检查预检正确性与平台能力；`run.build_router` 忽略历史模型路径。Online 只在请求完成后更新画像，并在原生费用实际可用时补充成本观测。两组顺序运行，避免争用同一执行池。历史双组结果使用的旧初始化方式保留于原实验记录。

容量观察为只读：阿里原生 Active Session 与本地未释放预约共同进入准入。当前实验在任务验证结束后主动释放 Session；释放失败时保留预约，并由固定 idle 策略兜底。AgentCore 原生用量日志有交付延迟，计价须等待终止后的用量记录。观测失败时对应池停止新增准入，不调整实例、配额或弹性策略。

```bash
.venv/bin/python -m experiments.e3.run --sequence results/e3-two-arm/trace \
  --config results/e3-two-arm/initial-final/config.json --strategy fixed \
  --output results/e3-two-arm/fixed
.venv/bin/python -m experiments.e3.run --sequence results/e3-two-arm/trace \
  --config results/e3-two-arm/initial-final/config.json --strategy exploration \
  --output results/e3-two-arm/exploration
```

输入选取、官方 Travel 检查、真实 Review 项目与 Capture 谱系见 [TEN_MINUTE.md](TEN_MINUTE.md)。历史四平台测试保留于 [REAL_TEST.md](REAL_TEST.md)，旧 Pilot 保留于 [PROFILING.md](PROFILING.md)。新的双组协议只更新客户端/计价源码封存，原始 213 条逻辑请求与 Capture 字节不变。

正常路由中的经验/置信度不足仅作为诊断和探索信息，不排除仍具备可比较费用预测的廉价候选；容量、工具能力和执行截止时间仍是准入条件。超过历史负载范围本身不构成切换到更贵 Provider 的理由。原双组实验中 11 个错误决策已完成离线回归，见 TWO_ARM.md；没有将该回归描述为新云端收益。

## 测试集扩展

[任务族扩展与首轮实测](WORKLOAD_EXPANSION.md) 包含中型矩阵、三种派生文件任务、AgentBench 数据库和 BabyAI 导航的独立输入、校验方式与 D–S 散点图。

## 已停止的实验方向

**2026-11-25 · 跨平台事后估价：行不通，停止开发。** 用一次已完成运行的价格和执行日志去估算同一请求在另一平台的费用，在整类任务留出验证中未能稳定达到逐请求误差 10% 以内的目标。分开计算 LLM 等待费用、加入 CPU 和内存观测后，收益仍随平台和任务类型变化。四平台实测费用继续用于路由策略的回放比较。

清理时，11 月 11 日混合回放的三份源码快照也移除了 `executed-source/atsuite/provider_model/counterfactual.py`。原校验清单保留了该文件的历史哈希；复核历史产物时会看到这一项缺失。
