# 本地 trace 路由与累计成本比较

同题集的 Codex203 + DeepSeek Harness203 混合回放入口：

```bash
.venv/bin/python -m experiments.e3.replay_mixed_harness_routing \
  --seed 9 --random-seed 9 --output results/mixed-harness-wabber-406-new
```

读取 `results/e3-deepseek-four-platform-matched406-20261111/` 中已封存的 1,624 条统一计价测量，
将两套各 203 条请求整体打乱；种子 9 与测量库保存的 406 条顺序逐项一致。
保留真实 Harness/工具版本身份和连续反馈历史，只接收已完成所选平台的反馈。
两条原始业务失败也参与成本回放，业务标签保持失败；云端回放一致性不改写业务判定。
本地测试不调用任务模型或云端工具，上下文检索使用配置的 embedding/rerank 服务。
输出六条累计成本曲线、逐请求 CSV 和决策/完成日志，不绘制表格。
`--validate-only` 只校验并保存输入材料，不发起检索请求。

四平台数据齐全后的六策略对比入口：

```bash
.venv/bin/python -m experiments.e3.compare_four_platforms \
  --model deepseek-v4.1-flash --seed 9 --random-seed 9 \
  --feedback-mode measured --output results/four-platform-routing-new
```

使用同一批 203 条任务、同一个到达顺序，对比固定 Aliyun FC、Aliyun AgentRun、AWS Lambda、
AWS AgentCore、四平台等概率随机选择，以及当前 Wabber。`--random-seed` 独立控制随机策略的生成器；
`--seed` 控制任务顺序，Wabber 的探索参数保持当前配置。可加 `--validate-only` 仅校验输入，或 `--limit N` 小规模运行。

每条任务只开放其四个实测配置。14 个具体部署池保留 workload、账户、镜像和资源差异，
特别是 Lambda 原 179 条为 3008 MB、补跑 24 条为 6144 MB；AgentCore 托管资源仍记为未知。
模型反馈保持原生 USD/CNY，路由目标和报告按同一封存汇率换算为 CNY。
Wabber 从空历史开始，只读取已完成所选平台的反馈；随机策略不查询成本后再选择。

结果包含 `cumulative_cost.{csv,png,svg,pdf}`、`comparison.{csv,html}`、
`comparison_table.{png,svg,pdf}`、`REPORT.md` 和逐请求/决策/反馈日志。
累计图横轴是任务到达序号，Wabber 费用包含检索配置对应的费用。随机结果是一组固定种子的实现，
不代表多种子平均。本地回放复用已采集的费用与延迟，不重新执行云端工具，也不模拟用量日志投递延迟。

同一批任务连续两轮、第二轮重新打乱且只绘制累计图：

```bash
.venv/bin/python -m experiments.e3.compare_four_platforms \
  --seed 9 --random-seed 9 --repeat-seed 10 --no-table \
  --feedback-mode measured --output results/four-platform-routing-406-new
```

第一轮保留种子 9 的 203 条顺序，第二轮用种子 10 打乱第一轮任务；请求 ID 独立，原始 task ID 保留。
到达流从 10 分钟扩展为 20 分钟，两轮使用相同的到达槽和速率，不重置 Wabber 历史，
不强制等待第一轮全部完成后才接收第二轮。未完成的请求继续按实测延迟提供反馈。
每条源 trace 的同平台费用和延迟复用两次，实际仍是 203 条不同任务、812 条不同平台测量；
`summary.json` 同时保留总成本、逐轮成本和第二轮首个请求可见的历史样本数。
`--no-table` 不生成表格图片或表格 CSV，图中用竖线标出第 203 次后的轮次分界。

以下是保留的阿里云双平台回放入口。

入口为 `experiments/e3/replay_codex_routing.py`，从仓库根目录运行。
脚本读取已录制的 Codex trace，调用当前 `OnlineRouter`，按所选平台的实测延迟安排完成反馈，
并使用同模型、同任务、同 trace 的原生用量计价计算累计成本。
工具和任务模型不会重新执行；上下文检索会调用 `--retrieval` 配置的服务。

```bash
# 当前 DeepSeek 任务集；与固定 FC、固定 MCP Session 比较
.venv/bin/python -m experiments.e3.replay_codex_routing \
  --model deepseek-v4.1-flash \
  --baselines ali_fc ali_agentrun \
  --output results/deepseek-routing-new

# Qwen；只把固定 FC 当作 baseline
.venv/bin/python -m experiments.e3.replay_codex_routing \
  --model qwen3.5-27b --baselines ali_fc \
  --output results/qwen-routing-new

# 只校验输入、费用配对、源 ATG 哈希，不调用检索服务
.venv/bin/python -m experiments.e3.replay_codex_routing \
  --model deepseek-v4.1-flash --validate-only

# 仅选最新 Retail 数据；单独指定数据集和工作负载
.venv/bin/python -m experiments.e3.replay_codex_routing \
  --model qwen3.5-27b --datasets retail-official61-qwen-passed-v1 \
  --workloads Retail --baselines ali_agentrun \
  --output results/qwen-retail-routing-new

# 小规模试跑；不生成图片
.venv/bin/python -m experiments.e3.replay_codex_routing \
  --model deepseek-v4.1-flash --limit 5 --seed 21 --no-plots

.venv/bin/python -m experiments.e3.replay_codex_routing --help
```

不指定模型时读取 `traces/catalog.json` 的 `active_model`。
当前默认 DeepSeek 使用 `combined-203-v1`（Filesystem71、Retail61、ScientificComputation71）；
指定 Qwen 后默认选它的原始 `easy-142-v1` 与 `scientific-71-v1`，共 207 条通过的记录，
6 条失败记录会列在 `input-summary.json` 的 `excluded` 中。
`--model` 选择已有 trace 的模型，不能给已有 trace 改模型名。

| 参数 | 用途 |
|---|---|
| `--model ID` | catalog 中的已录制模型 ID，例如 `deepseek-v4.1-flash`、`qwen3.5-27b` |
| `--datasets ID ...` | 明确选择一个或多个 catalog 数据集；重叠的 task ID 会报错 |
| `--baselines PROVIDER ...` | 要比较的固定策略，默认 `ali_fc ali_agentrun` |
| `--workloads NAME ...` | 筛选 Filesystem、Retail、ScientificComputation，默认全部 |
| `--catalog PATH` | 替换 trace catalog |
| `--cloud DIR ...` | 原生费用证据目录，每个目录应含 `deployments.json` 和 `formal/priced.json` |
| `--arrivals PATH` | 含 `duration_ms` 和 `requests` 的到达流 manifest |
| `--seed N` | 任务到到达槽的分配种子，默认 9；不修改路由策略自己的探索种子 |
| `--feedback-mode measured` | 默认；所选平台的实测延迟加路由耗时结束后提供反馈 |
| `--feedback-mode rounds` | 逐轮即时查表反馈，单独记录协议，不代表原到达流下的时序表现 |
| `--retrieval PATH` | 检索服务、模型、密钥环境变量名及 CNY 费率配置 |
| `--limit N` | 打乱后只使用前 N 条，适合小规模试跑 |
| `--validate-only` | 只验证并保存输入与计划，无检索/模型 API 调用 |
| `--no-plots` | 保留报告和 CSV，跳过 PNG/SVG/PDF/HTML |
| `--output DIR` | 新输出目录；省略时自动使用 UTC 时间戳，已有目录绝不覆盖 |

baseline 选择只改变比较表和累计比较图，路由候选始终是 `ali_fc` 与 `ali_agentrun`。
即使只比较一个 baseline，仍需两个候选平台的配对费用与延迟。
目前只支持这两个已有 CNY 配对证据的 provider；添加其他云平台需要对应的计价证据和路由池支持。
默认费用目录为 `results/e3-codex-cloud-success-20261109` 与
`results/e3-codex-cloud-retail-new-20261109`；用 `--cloud` 可整体替换，重复配对会拒绝。

先对任务 ID 排序，用 `--seed` 打乱，再取指定流的前 N 个到达槽；槽数不足会报错。
这不代表原始任务到达顺序，也不会把先前运行的历史画像导入新实验。
检索耗时会影响模拟完成时刻，因此固定种子不能保证外部服务耗时变化后决策逐条相同。
正式运行前需在环境变量或 `.env` 中提供检索配置指定的密钥；默认配置使用 `SILICONFLOW_API_KEY`。
生成图片需要项目 dev 依赖中的 Matplotlib；`--no-plots` 会跳过绘图。

正常运行输出：

- `summary.json`：累计路由成本、独立检索成本、所选 baseline 的费用、节省金额与比例、按工作负载统计。
- `REPORT.md`：可直接查看的比较表与成本边界。
- `requests.csv`：原始逐请求决策和费用。为审计保留两个候选平台的费用列。
- `cumulative_cost.csv`：逐到达顺序累计费用，只包含请求的 baseline 和路由/检索累计值。
- `cumulative_cost.{png,svg,pdf,html}`：累计曲线；`--no-plots` 时不生成。
- `decisions.jsonl`、`completions.jsonl`：因果反馈审计记录。
- `input-summary.json`、`plan.json`、`contexts.json`、`pools.json`、`source-seal.json`：输入、资源与源码哈希。

`--validate-only` 只写输入摘要、计划、描述和哈希，不生成带费用的结果或图片。
费用以 Decimal 累计，运行后检查全部累计前缀，以及历史和成本训练 ID 都早于决策时刻。
检索计费不完整时，保留已知金额并标记 `routing_cost_complete=false`，不报告节省比例。
零成本 baseline 的节省比例为 `null`，避免除零。

结果为已有原生用量计价的本地策略重放，未新增云端工具执行，未核对结算账单。
不含任务 LLM API、FC 共享空闲/延迟释放/小时最低消费分摊、CDT、SLS 和镜像仓库费用，
也不模拟原生日志交付延迟；检索费用按所选配置的费率计算。
