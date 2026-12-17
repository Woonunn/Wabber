# OMP + Qwen3.6-35B-A3B trace 捕获

实验已获准运行；先检查三类真实任务，再由 `results/e3-omp-qwen/run_batch.py` 启动正式批次。
复用 `results/e3-three-workloads` 的 213 条已封存任务（每类 71 条）、输入校验、独立 Docker MCP Session、并发控制和 receipt 续跑机制。

## 接入与前提

- Agent：Oh My Pi CLI，固定 `18.17.0`。核对接口的上游源码 commit：`684eb58c54d6927d6844800c98eb43176e61009a`。
- 模型：OpenRouter `qwen/qwen3.6-35b-a3b`；沿用已有 Qwen 配置，只选 PrimeIntellect，`allow_fallbacks=false`。不自动换模型或上游。
- 模型配置：[config/omp_qwen3_6_35b_a3b.json](config/omp_qwen3_6_35b_a3b.json)。密钥读取 `.env` / 环境中的 `OPENROUTER_API_KEY`，不会写入生成的配置或启动命令。
- 本机已安装 `/root/.local/bin/omp`，版本输出为 `omp/18.17.0`；官方 Linux x86_64 预编译文件的 SHA-256 已核验，CLI 启动和实验预检通过。安装记录见 `results/e3-omp-qwen/installation.json`。其他机器需安装该版本并加入 PATH，或设置 `OMP_BINARY` 为可执行文件路径。
- 实际启动前会检查 CLI 版本、文件 SHA-256 和密钥是否存在；缺失时在创建 Docker 之前退出。

上游参考：[安装](https://github.com/can1357/oh-my-pi/blob/684eb58c54d6927d6844800c98eb43176e61009a/README.md)、[MCP 配置](https://github.com/can1357/oh-my-pi/blob/684eb58c54d6927d6844800c98eb43176e61009a/docs/mcp-config.md)、[模型配置](https://github.com/can1357/oh-my-pi/blob/684eb58c54d6927d6844800c98eb43176e61009a/docs/models.md)。

## 先进行三类冒烟检查

以下命令生成每类一条的选择文件，不复用旧模型的回答。

```bash
mkdir -p results/e3-omp-qwen
.venv/bin/python - <<'PY'
import json
from pathlib import Path
plan = json.loads(Path('results/e3-three-workloads/plan.json').read_text())
ids = [next(t['id'] for t in plan['tasks'] if t['workload'] == workload)
       for workload in ('TravelPlanner', 'ClaudeCodeReview', 'ScientificComputation')]
Path('results/e3-omp-qwen/smoke-selection.json').write_text(json.dumps({'ids': ids}, indent=2))
PY
.venv/bin/python -m experiments.e3.capture_model \
  --source results/e3-three-workloads \
  --config experiments/e3/config/omp_qwen3_6_35b_a3b.json \
  --output results/e3-omp-qwen/smoke \
  --selection results/e3-omp-qwen/smoke-selection.json \
  --concurrency 3 --heavy-concurrency 1
```

检查每条 receipt 的 `capture_status=complete`、`llm_api_timing.complete=true`、`successful_tool_calls>0`，并确认有业务验证结果、没有协议或认证错误后再启动完整批次。业务失败仍保留，不筛掉失败任务。

首次真实预检发现并修复 `--no-ui` 与 JSON 模式冲突，以及 session 文件标题行导致续接定位失败。原记录保留在 `smoke-cli-preflight/` 和 `smoke/`；续接修复复测分别在 `smoke-resume/`、`smoke-review/`。监督脚本要求三类各有完整计时、实际工具调用及验证结果的轮次，并要求 TravelPlanner 的真实会话续接修复成功后才启动；CodeReview 补充复测可与正式批次并行。所有预检 API 调用（包括失败尝试）单独汇总，不混入正式 213 条。

```bash
.venv/bin/python -m experiments.e3.capture_model \
  --source results/e3-three-workloads \
  --config experiments/e3/config/omp_qwen3_6_35b_a3b.json \
  --output results/e3-omp-qwen/batch \
  --concurrency 10 --heavy-concurrency 4
```

并发值按 12 核、16 GB 且没有其他重负载批次的主机准备。到达时间保留为元数据，不按原十分钟时间轴回放。
相同目录续跑只读取已有 receipt；失败记录不会按业务结果自动重跑。配置、CLI 或代码哈希变化需新建输出目录。

## 捕获内容与边界

每条请求在 `trace/rounds/NN/` 保留 `events.jsonl`、`timed-events.jsonl`、`sessions/` 原生 session、`answer.txt`、`stderr.log`、`result.json`、`validation.json`，以及现有捕获器的 `receipt.json`、`service.log` 和 Docker 配置。
`message_end` 的 assistant 消息提供实际模型和用量；`agent_end` 的重复消息不重复计数。超时保留已有字节并标记捕获不完整，最终消息未正常结束或模型标识不匹配不算 agent 成功。历史错误若已被 OMP 自动重试恢复，不再阻止最终答案进入业务验证；错误事件仍完整保留。

复用 Luna 的任务提示词构造函数，排除 sealed verification 答案；每条请求使用仓库外空目录和独立 OMP 配置目录，只选择 benchmark MCP 工具，关闭内置工具、扩展、skills、上下文文件、记忆、规划模式与标题生成。MCP Session 内复用状态，每次调用使用相同 uid，不恢复快照。

原始验证器在每轮结束后、MCP 容器销毁前运行；失败反馈原样传入同一个 OMP session，最多修复 3 次。续接前复制 session 文件，保留上一轮原始证据。数值计算验证读取实际保存的结果，验证工具调用另存为 `validation-tools.jsonl`。

每个 OMP 进程使用独立 loopback HTTP 转发器，记录上游 HTTP 请求开始到完整响应流 EOF 的时间。`llm-api-events.jsonl` 先写 start，再写 end；`llm-api-calls.jsonl` 包含每次请求的 UTC/ns 起止时间、耗时、模型、HTTP 状态和流结束状态。每次 HTTP 重试单独记录，凭据、请求体和响应正文不写入计时日志。缺失响应结束标志、异常退出或无法核对模型响应数时，汇总标为 `complete=false`，不把缺失时间计作零。

异常恢复批次另外记录 `termination`、`attempt_timing_complete`、`attempt_duration_sum_s` 和 `incomplete_response_streams`，区分“代理观察到请求终止、起止时间齐全”和“响应完整正常结束”。中断请求的耗时保留在请求尝试总和里，不冒充成功响应的完整生成时间。

`results/e3-omp-qwen-recovery/` 专门处理原批次 28 条未验证任务：原生事件复核发现 15 条已自动恢复但被旧捕获器误判，另 13 条实际超时。配置 `config/omp_qwen3_6_35b_a3b_recovery.json` 保持模型、供应商、采样参数及验证器不变，新增明确的工具/原始 JSON 输出说明，单轮超时设为 1800 秒；6 路总并发、2 路科学计算。保存独立的选择列表、诊断、API 明细与结果，不覆盖原 213 条实验；合并通过率应标注恢复批次的提示词和时限变化。

恢复批次的两类补充重跑各涉及两条任务，独立保存在 `svd-retry/`、`svd-retry-2/`、`sampling-retry/` 和 `sampling-retry-2/`：前两者补充公开工具参数中 summary_only 必须指定全部三个存储名称的要求；后两者针对超过 1100 秒且多次达到输出长度上限的旅行任务（其中一条已输出 105700 token），采用 `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5` 等[Qwen 官方通用思考任务采样设置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)。中止原因保存在 intervention JSON 文件；被替代的尝试及耗时保留并纳入 `all-recovery-api-calls.*`，最终覆盖关系由 `audit_run.py` 核对。中断导致原生 JSON 事件截断时保留可读前缀并标记捕获不完整，不再因解析错误丢失汇总。

批次结束后输出 `summary.json`、`llm-api-calls.csv` 和 `llm-api-calls.jsonl`，汇总包含修复和传输重试；冒烟耗时单列。累计调用耗时与并行去重墙钟耗时分别统计。此处耗时含网络和本地转发开销，不是 GPU 纯推理时间，也不使用事件接收间隔估算。

这是 OMP 原生 trace，不是 LangGraph Replay 格式。原 LangGraph 的 `max_iterations`、`max_parallel` 和 seed 不控制 OMP；复用任务的 session 超时，模型传输重试为 2 次。未显式覆盖 OMP 的 thinking 默认值。

## 离线验证

```bash
.venv/bin/python -m unittest \
  tests.test_e3_omp_api_timing tests.test_e3_omp_capture \
  tests.test_e3_codex_validated tests.test_capture_model
```

模拟 OMP 进程覆盖配置隔离、工具白名单、密钥不落盘、事件与 session 留存、用量去重、错误模型、超时和原会话续接。本地真实 HTTP 流测试检查响应结束边界、失败重试计时和计时日志脱敏。真实端到端可用性以保存的冒烟结果为准。
