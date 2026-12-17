# 美东部署计费参考

价格核对日期：2026-11-11。

## 适用范围与计价口径

- 地域：Aliyun 美国（弗吉尼亚）和 AWS 美国东部（弗吉尼亚北部），地域代码均为 `us-east-1`，但属于各自独立的云基础设施。
- 阿里云使用中国站人民币账户价格；AWS 使用美元价格，不在本表中换汇。
- Lambda 采用项目使用的 x86 按需模式；AgentCore 采用 Runtime v1；OSS 采用标准本地冗余存储，S3 采用 Standard。
- 不扣月度免费额度、试用金、优惠券或资源包折扣，也不采用已到期的促销价格。
- 规格自带的磁盘容量仍按官方计费规则处理，不人为对已包含的容量重复收费。
- 本表是公开费率参考，不是实际账单；不包含模型推理、日志、镜像仓库、税费等额外费用。

## 计费表

表中 FC 资源单价按第一阶梯 CU 价格换算，具体阶梯见表后说明。请求和公网流量均不扣赠送额度。

| 服务 | 计费项 | 公开按量单价 | 计量规则 |
|---|---|---|---|
| [Aliyun FC](https://help.aliyun.com/zh/functioncompute/pay-as-you-go-billing-methods) | 活跃 CPU | **¥0.00011/vCPU·秒**¹ | 配置 vCPU × 活跃时长；CPU 按量实例按 1 ms 计量 |
| Aliyun FC | 内存 | **¥0.0000165/GB·秒**¹ | 配置内存 × 占用时长；浅休眠期间仍收费 |
| Aliyun FC | 调用请求 | **¥0.825/百万次**¹ | 按实际函数调用数计算 |
| Aliyun FC | 临时磁盘 | **¥0.0000055/GB·秒**¹ | 活跃、浅休眠状态下，按量付费专页规定前 10 GB 属于自带容量，仅超出部分收费 |
| Aliyun FC | 最低收费 | **¥0.01/函数·小时** | 该小时有调用或持续占用资源时适用 |
| [Aliyun MCP Session](https://help.aliyun.com/zh/functioncompute/what-is-a-function-session) | 活跃计算与请求 | **沿用上述 FC 单价** | 初始化、工具调用等协议请求分别计数；后台执行也需计量 |
| Aliyun MCP Session | 浅休眠保活 | CPU **¥0**；内存 **¥0.0000165/GB·秒**¹；收费磁盘同 FC | 请求之间保留状态，内存持续收费，直至释放或进入其他状态 |
| [AWS Lambda](https://aws.amazon.com/lambda/pricing/) | 执行计算 | **$0.0000166667/GB·秒**² | 配置内存 × 计费执行时长，向上取整到 1 ms；调用内的 I/O 等待计费 |
| AWS Lambda | 调用请求 | **$0.20/百万次** | 普通请求按调用次数计；大异步载荷有额外请求计量规则 |
| AWS Lambda | 临时磁盘 | **$0.0000000309/GB·秒** | 配置容量超过自带 512 MB 的部分 × 执行时长 |
| [AWS AgentCore Runtime v1](https://aws.amazon.com/bedrock/agentcore/pricing/) | CPU | **$0.0895/vCPU·小时** | 按实际 CPU 消耗计量；按秒收费，最低 1 秒；无 CPU 消耗的 I/O 等待不收 CPU 费 |
| AWS AgentCore Runtime v1 | 内存 | **$0.00945/GB·小时** | 按平台计量的会话内存使用量收费；会话驻留内存仍计费 |
| [Aliyun OSS：美东](https://www.aliyun.com/price/detail/oss) | 标准本地冗余容量 | **¥0.126/GB·月** | 根据存储容量和留存时间计算 |
| Aliyun OSS：美东 | PUT 类请求 | **¥0.01/万次**，即 **¥1/百万次** | 按实际存储 API 请求数计量 |
| Aliyun OSS：美东 | GET 类请求 | **¥0.01/万次**，即 **¥1/百万次** | 状态恢复产生 GET；HEAD 等操作也可能计入请求 |
| [Amazon S3 Standard：美东](https://aws.amazon.com/s3/pricing/) | 存储容量 | **$0.023/GB·月**³ | 根据容量和留存时间计算 |
| Amazon S3 Standard：美东 | PUT/COPY/POST/LIST | **$0.005/千次**，即 **$5/百万次** | 按实际存储 API 请求数计量 |
| Amazon S3 Standard：美东 | GET | **$0.0004/千次**，即 **$0.40/百万次** | 状态恢复产生 GET；其他读操作按对应 API 分类计量 |
| [Aliyun FC / Session 的 CDT 公网出流量](https://help.aliyun.com/zh/cdt/internet-data-transfers/) | 北美公网流出 | **¥0.50 / 0.47 / 0.45 / 0.31 每 GB** | 分别对应月累计 0–10、10–50、50–150、超过 150 TB 的部分 |
| [Aliyun OSS 美东公网出流量](https://www.aliyun.com/price/detail/oss) | 公网下载 | **¥0.48 / 0.44 / 0.38 / 0.27 每 GB** | 不扣免费量，按原收费阶梯对应至 10、10–50、50–150、超过 150 TB 的部分 |
| [AWS 美东公网出流量](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSDataTransfer/current/us-east-1/index.json) | 普通公网流出 | **$0.09 / 0.085 / 0.07 / 0.05 每 GB** | 分别对应月累计 0–10、10–50、50–150、超过 150 TB 的收费部分 |

### 阶梯说明

¹ **FC**：CPU、内存、请求、磁盘分别按 `1 CU/vCPU·秒`、`0.15 CU/GB·秒`、`0.0075 CU/次`、`0.05 CU/GB·秒` 换算为 CU。每月每地域前 2 亿 CU 为 **¥0.00011/CU**，2 亿至 10 亿部分为 **¥0.00010/CU**，超过 10 亿部分为 **¥0.00009/CU**。各阶梯分段累计，不能对全部用量直接套用最高用量所在阶梯的价格。[官方规则](https://help.aliyun.com/zh/functioncompute/pay-as-you-go-billing-methods)

² **Lambda x86**：每月前 60 亿 GB·秒采用表中价格，60 亿至 150 亿部分为 **$0.000015/GB·秒**，超过 150 亿部分为 **$0.0000133334/GB·秒**。[官方区域价格数据](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSLambda/current/us-east-1/index.json)

³ **S3 Standard**：前 50 TB 采用表中价格，50–500 TB 部分为 **$0.022/GB·月**，超过 500 TB 部分为 **$0.021/GB·月**。[官方区域价格数据](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json)

## 项目中的成本归属

- **FaaS**：每次 Tool 调用前从对象存储恢复状态，结束后同步最新状态。成本应包含实际存储请求、状态留存、收费传输，以及读写和序列化期间的函数执行时间。锁、HEAD、LIST、删除、重试等请求应按实际 API 分类统计，不能固定假设只有一次 GET 和一次 PUT。
- **MCP Session**：会话内部持续保留状态，不需要每次 Tool 都恢复和上传完整状态；成本应包含初始化、协议请求、后台执行，以及工具调用间的内存保活时间。一次会话可以包含多次工具调用，不能为每次 Tool 重复计入一次会话初始化。
- 同地域通过 OSS 内网 Endpoint 传输状态，不产生 OSS 公网流出费，但存储费和请求费仍计入。E3 部署代码设置了 `ATSUITE_OSS_INTERNAL=true`，参见 [部署代码](../experiments/e3/cloud_replay.py) 和 [官方 OSS 流量规则](https://help.aliyun.com/zh/oss/traffic-fees)。

## 使用限制

- 表内费率适用于上述地域、账户币种和运行模式；AgentCore Runtime v2、Lambda Arm、预置并发及其他存储类型不能直接套用本表。
- FC 官方按量付费专页写明 10 GB 自带磁盘容量，部分概述示例仍保留 512 MB 的表述；本表采用按量付费专页口径，落账时应核对实际 SKU。
- [通用计价代码](../atsuite/analysis/pricing.py) 和 [平台模型费率](../experiments/exp1/configs/stage6-tariffs.json) 已同步第一阶梯原价、10 GB 自带磁盘及本表 OSS 容量费；单请求无法推断账户月累计阶梯，因此本实验采用第一阶梯，不扣免费额度。历史 `priced*.json` 保留当时旧费率，不会自动重算。[本平台计价校验](../experiments/e3/PRICING_CALIBRATION.md) 记录原生用量与费率的核对方法。
- 未查询最新云端账单；新增地域、运行模式或官方调价后，应重新核对来源及实际用量。
