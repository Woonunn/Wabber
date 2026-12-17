# 四平台原生用量计价校验

本实验只读取封存文件，不执行云工具、不调用 LLM、不重采云日志，不覆盖历史费用文件。
参考费率为 [美东部署计费参考](../../docs/billing.zh.md)，排除账户免费额度及已到期优惠。
203 个 Codex + DeepSeek V4.1 Flash 请求各有四个平台执行，共 812 份原生用量记录。

## 复现

```sh
.venv/bin/python -m experiments.e3.calibrate_pricing \
  --output results/e3-pricing-calibration-new
.venv/bin/python -m unittest tests.test_pricing_calibration -q
```

输出目录必须不存在。默认读取：

- `results/e3-codex-cloud-success-20261109/formal/priced-four-platform.json`
- `results/e3-codex-cloud-retail-new-20261109/formal/priced-four-platform.json`

脚本先从这两个目录的原始 `formal/native/` 日志重新提取用量，并要求与封存的
`native_metrics` 完全一致。阿里云 Session 使用初始化到成功释放的生命周期与原生
活跃区间；Lambda 使用 REPORT 的 Billed Duration，不重复叠加初始化；AgentCore
使用 Session 的原生 vCPU-hours 与 GB-hours。用量重提取复用现有采集解析器，
金额参考另写公开费率方程，不调用被验证的计价函数，也不使用旧的总价作为标签。

## 校验范围

每条执行记录使用本平台的原生用量，分别经过 `price_metrics`、`price_usage` 和独立费率公式计价。输出目录中的 `native.json` 保存逐条金额，`summary.json` 保存各平台的误差和输入来源。

2026 年 11 月 11 日，203 个请求在四个平台上的 812 条原生用量记录均与独立费率公式吻合，差异只有浮点舍入。此校验覆盖可归属的计算与快照存储费用；网络、共享实例空闲等费用仍按[计费范围](../../docs/billing.zh.md)披露。
