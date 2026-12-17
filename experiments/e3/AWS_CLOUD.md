# DeepSeek trace 的 AWS 回放与费用

本轮复用 `combined-203-v1` 的 DeepSeek V4.1 Flash 冻结 trace：工具真实执行，
保留原始模型等待和顾客等待，不再次调用模型。按
`results/e3-deepseek-memory-over-3008-20261110.json` 的保守集合排除 24 个任务
（20 个请求日志确认超限，4 个仅实例采样疑似超限），剩余 179 个任务分别运行
AWS Lambda 和 AgentCore，共 358 次正式执行。

Lambda 使用 3008 MB 内存、2048 MB 临时盘、x86_64；AgentCore 使用平台管理的
ARM64 资源分配。Lambda 每个有状态调用从 S3 恢复并提交快照，任务结束删除快照；
AgentCore 在 Session 内保留状态，任务结束显式 StopRuntimeSession。

## 数据位置与格式

Filesystem、ScientificComputation 放在
`results/e3-codex-cloud-success-20261109/`，Retail 放在
`results/e3-codex-cloud-retail-new-20261109/`，与对应阿里云数据同目录：

- `formal/<model--task>/aws_lambda/result.json`、`aws_agentcore/result.json`：与阿里云相同的执行记录结构。
- `formal/native/e3codexaws*.json`：原始 CloudWatch 日志窗口。
- `formal/priced-aws.json`：与阿里云 `priced.json` 相同的 `records` 和成本明细结构。
- `formal/priced-four-platform.json`：同一批筛选任务的阿里云和 AWS 四平台记录。
- `deployments-aws.json`：AWS 资源和固定镜像摘要。

AWS 成本保留 `total_usd`、`native_lines`；`total_cny`、`lines` 使用仓库封存的
2026-10-30 汇率换算，便于与阿里云原字段比较。`native_metrics` 仍是列表。
缺少原生证据时总价为 `null`，不会填零。原始阿里云文件不覆盖。

运行汇总、筛选清单、哈希、镜像构建文件和四平台配对 CSV 位于：
`results/e3-codex-cloud-success-20261109/aws-deepseek-3008-20261110/`。
最终 `summary.json` 和 `collection-seal.json` 仅在正式执行及计价全部通过后生成。
预检与技术重试独立保留，不计入 358 次正式执行的合计。

## 继续执行与重新采集

```bash
# 已有 selection、镜像和部署时，不要重新 prepare/deploy。
.venv/bin/python -m experiments.e3.cloud_replay_aws formal --concurrency 32
.venv/bin/python -m experiments.e3.cloud_replay_aws collect
```

`formal` 跳过已有记录，包括失败记录；检查并单独保留失败记录后才能重试。
不要同时运行两个 formal，也不要在执行过程中用 collect 的中间汇总作为最终结果。
AgentCore 原生用量日志可能延迟，重复 collect 只重新采集和计价，不执行工具。

Lambda 使用原生 REPORT 的 Billed Duration（包含初始化计费）和 S3 状态操作计价；
AgentCore 使用原生 Session vCPU-hours、GB-hours，并要求成功释放凭证及释放尾段用量。
两者均复用 `atsuite.analysis.api.price_metrics`，属于原生用量按费率估算，非结算账单。
不包含模型 API、镜像仓库、日志和网络费用；阿里云原资源为 4096 MB，比较时需保留这一差异。

## 更换账户后补跑排除任务

补跑目录为 `results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110/`。
`prepare-remaining` 从上轮封存清单选取 24 个排除任务，不重复已有成功执行；
其 Dockerfile 仅在验证过的本地 AWS 镜像上替换任务清单。首次准备和执行命令如下；
已有清单与镜像时跳过前三条：

```bash
.venv/bin/python -m experiments.e3.cloud_replay_aws prepare-remaining --output results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110
docker build --platform linux/amd64 -f results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110/image/Dockerfile.aws_lambda -t e3codex-aws-remaining-20261110-aws_lambda results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110/image
docker build --platform linux/arm64 -f results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110/image/Dockerfile.aws_agentcore -t e3codex-aws-remaining-20261110-aws_agentcore results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110/image
.venv/bin/python -m experiments.e3.cloud_replay_aws deploy --memory-mb 6144 --output results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110
.venv/bin/python -m experiments.e3.cloud_replay_aws preflight --concurrency 2 --output results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110
.venv/bin/python -m experiments.e3.cloud_replay_aws formal --concurrency 32 --output results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110
.venv/bin/python -m experiments.e3.cloud_replay_aws collect --output results/e3-codex-cloud-success-20261109/aws-deepseek-remaining-20261110
```

补跑只部署科学计算 workload，Lambda 使用 6144 MB，其余状态语义与验证不变。
费用记录按任务追加到原目录的 `priced-aws.json`、`priced-four-platform.json`，
合并前旧汇总备份到补跑目录 `prior-artifacts/`，不同 uid 的同任务记录拒绝覆盖。
新部署单独保存，不替换旧账户的部署清单；费用比较应区分账户和 3008/6144 MB 两组资源。
