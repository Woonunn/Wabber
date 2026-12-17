# 百炼连接配置

复用项目 `.env` 中已有的 `DASHSCOPE_API_KEY`，以及已有检索配置中的北京地域业务空间地址。配置文件不保存密钥，不修改 `.env`、选定实验轴或已有实验记录。

| 文件 | 百炼模型 ID | 推理服务商 |
|---|---|---|
| `bailian_qwen3_5_397b_a17b.json` | `qwen3.5-397b-a17b` | 阿里云百炼 |
| `bailian_deepseek_r1_0528.json` | `siliconflow/deepseek-r1-0528` | 硅基流动，经百炼结算 |

配置沿用项目 `{"model": ...}` 格式，无需安装新依赖。Qwen 开启思考；R1 为思考模型，无需添加 OpenRouter 的 `reasoning` 或 `provider` 参数。关闭自动重试，减少发生错误时的重复请求。

读取示例（仅创建客户端，不发送请求）：

```python
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path("/root/Wabber/.env"))
model = json.loads(Path("experiments/e3/config/bailian_qwen3_5_397b_a17b.json").read_text())["model"]
client = OpenAI(
    api_key=os.environ[model["api_key_env"]],
    base_url=model["base_url"],
    max_retries=model["retries"],
)
# 后续调用时传入 model["name"]、max_tokens、extra_body 等参数。
client.close()
```

本次配置不会启动任何实验。使用已有 Key 的两次只读模型目录查询均返回 HTTP 200，精确模型 ID 均在目录中；这不证明模型调用授权或三方服务已经开通。真实生成/工具调用尚需另行验证；思考模式优先使用流式请求，不沿用原实验 JSON 控制器强制工具调用的假设。连接配置不代表 Codex、DeepSeek harness、OMP 的完整适配，也不替换原有模型筛选结果。更换服务商后的 D 需要重新测量。

如果百炼返回三方模型未开通，需要在北京地域模型广场找到 SiliconFlow DeepSeek-R1-0528 并开通相应服务；子业务空间还需要管理员授权模型访问。

参考：[API Key 与地域](https://help.aliyun.com/zh/model-studio/get-api-key)、[业务空间兼容接口](https://help.aliyun.com/zh/model-studio/first-api-call-to-qwen)、[R1 三方模型详情](https://help.aliyun.com/zh/model-studio/deepseek-r1-by-siliconflow)。
