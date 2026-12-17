# E3 任务族扩集与 DeepSeek 实测

## 当前测试集

第五版费用比较清单包括 742 道题，全部具备逐轮模型等待和对应的工具顺序。先前的 85 道功能回放题通过 DeepSeek 官方 API 各重跑一次，440 次调用均有回执，85 道均完成独立本地回放。84 道通过并纳入清单。一道 SQL 题的答案值正确，返回格式未通过既有 JSON 校验，已从正式测试集剔除。按本轮全量输入取缓存未命中高峰价、输出取高峰价的口径，本轮费用上界 4.368816 元，累计上界 46.082504 元。先前批次沿用原有预算账本。539 道扩展题已完成四平台正式回放，逐题按原生用量计价；203 道原题采用已核对的历史费用。[新扩展集逐题四平台对照](../../results/e3-four-cloud-v5/task-cost-matrix.csv) · [实验口径及附加开销](../../results/e3-four-cloud-v5/README.md)

[第五版题单](../../traces/datasets/workload-expansion-v5/plan.json) · [费用回放清单](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v5/replay-selection.json) · [85 道逐题结果](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v5/manifest.json)

## 第四版

[第四版正式测试集](../../traces/datasets/workload-expansion-v4/plan.json) 有 743 道通过的题。新录的 432 道全部独立回放，405 道通过，27 道失败并剔除。旧小样本 135 道均复现。[保留准确等待顺序的回放清单](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v3/replay-selection.json) 包含 658 道（203 道原始、50 道重建、405 道新录）。另 85 道只作功能回放。累计 3015 次 API 调用，按预算口径费用上界 41.713688 元。云端尚未执行预检和回放。

[第三版清单](../../traces/datasets/workload-expansion-v3/plan.json) 已剔除两轮实测失败的 9 道题，共 770 道，其中 567 道为扩展题。第二版用于追溯原始实验。

## 第二版 · 每族 96 道

第二版保留首版的全部题目，又加入 456 道。六个扩展族各 96 道，共 576 道。加上原始 203 道，共 779 道独立输入（359 文件、61 零售、167 科学计算、96 数据库、96 导航）。生成时逐题校验参考答案。额外核对了任务族内部文件清单与哈希、矩阵哈希、数据库哈希、导航的初始地图/起点/朝向/任务，六族各有 96 份不同的输入。

数据库覆盖 96 张不同表，使用固定版本 AgentBench 的 37 道 standard 题和 59 道 db_out_new 题，均保留官方问法及答案。BabyAI 两个环境各 48 个种子，官方 bot 均成功。每个中型矩阵有 512 行、16 个右端向量。

沿用首轮每族 3 题，本轮每族再取 21 题。选题在模型运行前完成。文件按输入字节数、数据库按库大小和列数、导航按环境和参考步数、矩阵按种子排序，各分为 21 组，各取中间一题，六个任务族轮流执行。两轮共用同一本 30 元预算账。图中叉号表示有正数坐标的失败请求，零值记录可在结果明细中查看。对每个成功的新样本，在对数坐标图上寻找最近的五个其他成功新样本，统计其中同族的比例。

两轮共实测 144 道，通过 135 道。751 次模型调用均有用量回执，费用保守上界 10.35975 元。9 道失败都在图中保留：6 道导航和 1 道合同触及单次输出上限，2 道 SQL 与参考答案不一致。成功样本中，五个最近邻的平均同族比例为矩阵、论文和合同各 100%，媒体分类 93.3%，导航 85.6%，SQL 85.5%。该比例仅比较同一运行方式下六个新族的成功样本。

[第二版清单](../../traces/datasets/workload-expansion-v2/plan.json) · [实测明细](../../results/e3-workload-expansion-pilot-v2/summary.json) · [逐点数据](../../figure/e3/workload-expansion-v2/points.csv) · [散点图](../../figure/e3/workload-expansion-v2/state-vs-llm.png)

## 首版 · 探路小样本

输入版本 `workload-expansion-v1` 包含原来的 203 道题和 120 道新增独立题。原来的 406 条是两个 harness 各运行一次的执行记录。新版本列入 trace catalog 的 datasets 部分，四平台路由仍从已测量的原集合读取。

| 新任务族 | 独立题数 | 生成或选取方式 |
|---|---:|---|
| 媒体文件大小分类 | 24 | 从 MCPMark 媒体目录选真实文件，变更文件组合、名字、分类阈值；检查移动后的每个路径及内容哈希。 |
| 论文文件清点 | 24 | 选取不同的真实 HTML 文档子集，每题 15–61 篇；检查计数文本和全部原文件。 |
| 合同版本批注汇总 | 24 | 在三份真实版本中选带批注和不带批注的条款，按条款跨版本统计。这里使用节选，历史原型使用完整合同。 |
| 中型稠密矩阵 | 24 | 512 阶、16 个右端向量、24 个不同随机种子；沿用原 SVD 工具与保留分解结果的要求，验证原方程、独立 LU 解及保留的分解。 |
| AgentBench DBBench | 12 | 从官方 standard 集选出前 12 个不同表，要求原 SELECT 可在 SQLite 执行且与官方标签吻合；保留原问题、表、行号和标签。SQLite 是本地适配。 |
| BabyAI | 12 | 使用 MiniGrid 的原生 GoToRedBallGrey、PutNextLocalS5N3 环境，各 6 个种子。参考 bot 均能完成；模型仅看到局部观测，成功由环境奖励判定。 |

文件任务使用 MCPMark 的原题作为原型，新增变体使用逐题参考答案及校验器。历史 61 个完整点、历史原题到模板的映射与原图位于 [文件实验目录](../../traces/scattered/filesystem/analysis-input-sd/)。外部任务来自 [AgentBench（ICLR 2024）](https://github.com/THUDM/AgentBench) 和 [BabyAI（ICLR 2019）](https://github.com/mila-iqia/babyai)。

## 本次结果

只调用 DeepSeek 官方 `deepseek-flash`（V4.1-Flash-1017）。每个新族按 ID 排序预选首、中、尾各一题。18 题各一次，16 题通过。合同批注和导航各有一题未完成，两道题的最后一次响应均触及单次输出 2048 token 上限。三道矩阵题和一道 SQL 题的最终答案带了解释文字；保留第一次解析失败的记录，用原答案离线复核。矩阵还重放了原工具参数并验证数值结果。整个复核没有再次调用模型。

92 次模型调用全部取得 token 回执，按每百万输入 3 元、每百万输出 10 元（包括缓存命中输入在内）的保守算法，费用上界为 1.324757 元。共用 SQLite 预算账本在每次发送前预留 3.20 元，收到用量后才释放余额；没有回执的调用保留预留金额。预算是整轮 30 元。平台接口及费率见[官方说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

D 是候选模型 API 调用到完整响应的实测墙钟时间之和。S 是 SDK 每次调用记录的逻辑读取和写入字节之和：文件采用文件工作区，矩阵采用张量工作区，SQL 采用 SQLite 文件，导航采用序列化的环境状态。S 随状态序列化边界而变。旧图中的点来自 Codex，新样本来自直接工具调用循环，两者在图上采用不同标记。图上同时展示 3 个历史 MCPMark 原型点，它们不计入 120 道新增题。

[完整输入清单](../../traces/datasets/workload-expansion-v1/plan.json) · [选样与用量结果](../../results/e3-workload-expansion-pilot-v1/summary.json) · [逐点数据](../../figure/e3/workload-expansion-v1/points.csv) · [实测散点图](../../figure/e3/workload-expansion-v1/state-vs-llm.png)

## 复现

使用已有 combined-203、scattered MCPMark 输入及 factorial-selection 的官方文件工具。AgentBench 放在 `results/e3-expansion-sources/AgentBench`，提交固定为 `d1e4a10db08c87075c78972e48ecc182be03e2d5`。在该目录旁的 `babyai-deps/` 安装 `minigrid==3.0.0`、`gymnasium==1.4.0`、`pygame==2.6.1`。下列生成和付费录制入口要求新输出目录；在当前工作区可直接读取已生成的结果或重绘图。

```sh
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m experiments.e3.expand_workloads
.venv/bin/python -m experiments.e3.capture_expansion pilot
.venv/bin/python -m experiments.e3.plot_workload_expansion
```

第二版使用同一组入口，在运行命令前设置 `export WABBER_EXPANSION_REVISION=v2`。第二版从首版密封输入、已录制结果和已有预算账本继续。

这些新请求目前是本地候选输入和模型小样本。用它们测试在线路由策略之前，仍需在所比较的平台上取得同一请求的配对执行结果。

## 本地重建与完整录制

历史小样本的 135 道成功题以原工具顺序、原始输入、原业务答案和实测模型等待时间重建。第一次在新的 MCP 工作区执行真实工具、重建返回值并检查业务结果。第二次换一个新工作区，使用 ATSuite 的 `run_node` 读取导出的图，逐步核对工具返回值、总等待时间及最终结果。文件元数据中的创建、访问和修改时间会随重建改变，比较时跳过这三项。历史工具返回值来自重建。50 道历史题的轮次边界能唯一确定。其余 85 道仅用于功能回放，图中保留总模型等待时长，禁止用来比较云端保活成本。

其余题目用 DeepSeek V4.1 Flash 在本地工具环境各执行一次。每个模型请求、响应、起止时间、每次调用的轮次、调用 ID、参数、未截断的工具返回、耗时和 SDK 状态读写均写入 `recordings/<id>/`。模型实际看到的工具消息可能按录制器的上下文限制截断，完整工具返回另存。新轨迹以原始响应作校对，在新的本地工作区重放。等待时长由本地验算器核对，验证时跳过真实睡眠。

本地入口为 `python -m experiments.e3.expansion_replay`。使用 `history` 重建旧题，`new` 录制并验证其余题，`seal` 核验并封存结果。已有录制会复用。可使用 `verify <题号> --dest <该题回放目录>` 逐题检查，此命令需提供一个空的本地 MCP 会话根目录（`ATSUITE_RUNTIME=mcp`、`ATSUITE_SESSION_ROOT=<绝对路径>`，`PROVIDER` 为空）。运行依赖与上面的首版及第二版相同。

[本地验证清单](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v3/manifest.json) · [逐题回放文件](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v3/captures/) · [新录制原始记录](../../traces/direct-chat/deepseek-v4.1-flash/workload-expansion-v3/recordings/)
