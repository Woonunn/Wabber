# Codex + Luna：在线验证和反馈修复

配置：`experiments/e3/config/codex_luna_validated.json`。首次生成答案后，在原工具容器仍存活时调用原有 workload validator；失败则 `codex exec resume` 恢复同一会话、保持相同 uid，将验证器结果作为下一轮输入。最多 3 轮修复（共 4 次生成），通过即停止。验证器运行异常不当作业务反馈，也不算通过。

TravelPlanner 使用固定版本的官方 commonsense / hard-constraint 检查。CodeReview 使用仓库的缺陷位置检查及真实上下游回归结果。ScientificComputation 使用原会话中的实际解张量，与独立求解和残差比较；验证工具返回的数值会保存，避免只保留名称和形状。

每个 `trace/rounds/NN/` 保存该轮 prompt、原生 Codex JSONL、接收时间戳、answer、rollout 及 `validation.json`。验证器读取 MCP 状态的调用另存 `validation-tools.jsonl`，明确区分验证器调用和 agent 调用。根目录的 answer 为最终答案；所有轮次仍然保留。`receipt.json` 分别记录 `capture_status`、`business_success`、`first_attempt_success`、`rounds` 和 `repairs`。

本次重新执行的选择文件为 `results/e3-codex-luna-repair/selection.json`，固定第一轮原始证据评分失败的 77 条：CodeReview 10、TravelPlanner 67。第一轮结果保持不变；科学计算的 71 条数值重放通过，不在本次重跑集合。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python -u -m experiments.e3.capture_model \
  --source results/e3-three-workloads \
  --config experiments/e3/config/codex_luna_validated.json \
  --selection results/e3-codex-luna-repair/selection.json \
  --output results/e3-codex-luna-repair/batch \
  --concurrency 10 --heavy-concurrency 4
```

官方 TravelPlanner evaluator 同时最多 2 个，避免十份数据库同时加载。总并发是上限，不等于每时刻恰好十个模型调用。

原始完整基线、额外冒烟检查、77 条修复批次分开统计。不能将允许反馈修复后的通过率标成第一轮通过率，也不能将成功落盘标成业务通过。达到修复上限仍失败的案例保留为 `business_failed`。恢复捕获进程会复用已有 receipt，不根据失败结果自动重新抽样。

## 每次模型 API 调用的计时

新增 `codex_api_timing.py` 使用 Codex CLI 0.167.0 的原生 OpenTelemetry trace，经 loopback OTLP/HTTP JSON 收集器写入本地，不改动模型接口或认证。只保存计时和关联字段，不保存遥测中的用户邮箱、请求正文或认证信息。

- `otel-spans.jsonl`：原生跨度的起止纳秒与父子关联。
- `llm-api-calls.jsonl`：每次 WebSocket Responses 请求的 `api_call_id`、`started_ns` / `ended_ns`、UTC 起止时间、`duration_s`、模型、turn、预热标记。调用标识是原生 span ID；不冒充服务端 response ID。
- `llm-api-summary.json`：`llm_api_total_s` 为各次非预热请求时长之和；`llm_api_wall_s` 为时间区间并集，避免并行重复计时。验证和工具本身不作为模型请求计入。
- 修复批次根目录合并所有轮次，批次索引仅在全部请求计时覆盖完整后提供总和。多任务并发时，调用耗时总和不等于整批墙钟耗时。

边界是 Codex 客户端的 WebSocket 请求生命周期，涵盖响应流完成，包含网络、排队及客户端开销，不是纯 GPU 推理时间。预热请求单独保留且排除于 LLM 总时间。用当前轮 rollout 的响应数核对跨度覆盖，恢复会话时不把旧轮次重复计数。

当前适配已实测本机 ChatGPT 登录通道的 WebSocket 请求。HTTP/SSE 的原生请求 span 可能在响应头到达时就结束，不能当成完整流式响应时长；如出现 HTTP 回退、缺失遥测、响应数不匹配（含无法完整核对的重试）、异常退出，总时间设为 null，保留已观测跨度，不用估计值补齐。

历史 213 条基线与 77 条修复运行时未启用该导出，现有已保存 trace 无法精确补回请求起点；既有图仍然是明确标注的估计值。本次只做了最小真实调用和恢复会话验证，没有重跑这些批次。
