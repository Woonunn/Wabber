# 路由策略论文表格

`plot_routing_table.py` 直接读取本地路由重放的 `requests.csv`，绘制两行三线表：
第一行是所有请求的最终成本，第二行是选择最低成本平台的请求比例。
列顺序为 Random、各固定平台、Wabber，最后一列为 Wabber 相对所有基线的收益范围。
不调用模型、不重新执行工具、不修改原始结果。使用现有 Matplotlib，无新增依赖。

## 生成图片对应的 203 条请求表格

```bash
.venv/bin/python -m experiments.e3.plot_routing_table \
  --input results/e3-deepseek-routing-local-20261109/requests.csv \
  --output figure/e3/routing-table/deepseek-203-relative \
  --accuracy-gain pct
```

输出同名 PDF、SVG、400 DPI PNG、LaTeX `tabular`、HTML 和 JSON。
最优成本和最高正确率加粗；LaTeX 需要 `\usepackage{booktabs}`，可通过
`\input{figure/e3/routing-table/deepseek-203-relative.tex}` 插入论文。
JSON 保留未舍入成本、正确请求数、逐基线收益、输入 SHA256 和随机种子。
若任意目标文件存在，会拒绝覆盖；重绘请更换 `--output`。

## 指标口径

- 每行输入必须是同一个请求的配对测量，成本列是**增量成本**，不能填累计值。
- 固定平台成本是该平台成本列的总和；Wabber 成本为 `cost_cny + routing_model_cost_cny` 的总和，包含检索开销。
- 正确率为 `选中平台成本等于该请求所有候选平台最低成本的请求数 / 总请求数`。
  同价的最低成本平台都算正确，使用原始十进制成本判断相等；正确率不包含检索开销。
  这是路由正确率，与任务答案正确率不同。所有请求都进入分母，不按胜负或成功状态过滤。
- Random 是按每个完整请求在所有配置平台间独立均匀选择的**离线重放**，默认 `--seed 42`。
  它使用同一批请求、同一顺序和同一批已测平台费用，不计检索开销，不冒充新增云端实测。
  这是单个种子的实际重放结果，不是多次随机实验均值。
- 成本降低率为 `(基线总成本 − Wabber 总成本) / 基线总成本 × 100%`。
- `--accuracy-gain pct` 使用相对提升：`(Wabber 正确率 − 基线正确率) / 基线正确率 × 100%`。
- 默认 `--accuracy-gain pp` 使用百分点差：`(Wabber 正确率 − 基线正确率) × 100`，单位为 pp。
  例如从 50% 到 75%，是提升 25 pp 或相对提升 50%，两者不同。
- 最后一列取 Wabber 分别对比 Random 和全部固定平台的最小值、最大值，**不是置信区间**。
  负数照常显示，表示成本增加或正确率下降，不会裁成零。
  任一基线的分母为零时，该行范围显示 `N/A`；其余逐基线比较仍保存在 JSON 中。

输入必需列为 `request_index`、`arrival_id`、`selected_provider`、`cost_cny`、
`routing_model_cost_cny`、`routing_cost_complete`，以及所有配置的平台成本列。
默认平台成本列为 `fc_cost_cny` 和 `agentrun_cost_cny`。
请求序号必须从 1 连续增长，arrival ID 唯一，选中平台必须存在于配置中，
`cost_cny` 必须等于选中平台费用，`routing_cost_complete` 必须为 true。
缺失成本、负数、非有限数值和不完整计费会报错，不会默认为零。
所有费用沿用原生用量估算的 CNY 口径，不是结算账单，也没有新增原始数据中未计入的费用。

## 扩展 Lambda、AgentCore

平台列表是数据驱动的；每个 `--provider` 指定 ID、列标题和增量成本列。
指定该参数后**替换完整默认平台列表**，因此请列出所有参与比较的平台：

```bash
.venv/bin/python -m experiments.e3.plot_routing_table \
  --input results/four-platform/requests.csv \
  --output figure/e3/routing-table/four-platform \
  --provider ali_fc 'Fixed FC' fc_cost_cny \
  --provider ali_agentrun 'Fixed AgentRun' agentrun_cost_cny \
  --provider aws_lambda 'Fixed Lambda' lambda_cost_cny \
  --provider aws_agentcore 'Fixed AgentCore' agentcore_cost_cny \
  --accuracy-gain pct
```

新增平台自动加入固定策略列、随机选择候选集、逐请求最低成本判断和收益范围；
不需要修改绘图代码。必须补齐每个请求在新增平台上的配对成本。
新增平台后最低成本的候选集发生变化，因此正确率和收益会重新计算。

图中 203 条请求的结果如下；Random 为本脚本 seed 42 的重放：

| 指标 | Random | Fixed FC | Fixed AgentRun | Wabber | Wabber 收益范围 |
|---|---:|---:|---:|---:|---:|
| 最终成本（CNY） | 2.364605 | 2.445859 | 2.002887 | **1.551834** | 22.52–36.55% |
| 路由正确率 | 50.25% | 77.34% | 22.66% | **89.16%** | 15.29–293.48%（相对提升） |

成本与原图三个终点逐项一致；正确率对应 Random 102/203、FC 157/203、
AgentRun 46/203、Wabber 181/203。正确率的百分点差范围为 11.82–66.50 pp。
这些数值属于当前封存结果，不代表新增平台或其他请求集的表现。

```bash
.venv/bin/python -m unittest tests.test_routing_table tests.test_cumulative_cost_plot -q
```
