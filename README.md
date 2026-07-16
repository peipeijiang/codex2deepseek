# codex2deepseek

将 OpenAI Codex CLI 的 **Responses API** 请求转换为 **DeepSeek Chat Completions API** 请求的代理服务。让你用 DeepSeek API 替代 OpenAI API 来运行 Codex CLI。

## 🆕 升级说明（2026-07-16）

本次升级修复了用 DeepSeek 驱动 Codex 时的多个关键问题，让整套链路真正稳定可用。全部改动均已端到端实测通过。

### 1. 思考模式（Thinking）现在能在多轮对话中正常用了
- **问题**：DeepSeek 思考模式在部分多轮场景要求把上一轮的 `reasoning_content`（思维链）原样回传，而 Codex 的 Responses 协议不保存该字段，导致「第一轮能答、第二轮就 400 中断」。
- **修复**：代理内部新增 **`reasoning_content` 自动捕获 / 缓存 / 回填**机制——流式响应时捕获思维链，按 assistant 回复内容指纹 + `call_id` 双键存入 LRU 缓存（上限 200 条），下一轮构建历史时自动补回给 DeepSeek。Codex 全程无感。
- **默认开启**，可用环境变量 `ENABLE_THINKING=0` 强制关闭，或用 Codex 的 `model_reasoning_effort` 前端控制。

### 2. 工具调用不再泄漏乱码标签
- **问题**：DeepSeek 用自己的原生 `｜｜DSML｜｜` 标记格式输出工具调用，代理不认识，原样透传给用户 → 界面出现 `<｜｜DSML｜｜tool_calls>...` 一坨乱码。控制标签 `<thinking_mode>`、`<commentary>` 等也会泄漏到回复里。
- **修复**：新增 **DSML 归一化补丁**，把原生格式转换成标准 `<function_calls>` 再解析成结构化工具调用；同时清洗所有泄漏的控制标签；并在系统提示里明确禁止模型输出这些标记，双重保障。

### 3. 未知模型名自动兜底，不再 400
- **问题**：Codex 或第三方网关有时发来 `deepseek-vision`、`gpt-5.6-sol` 等 DeepSeek API 不认识的模型名 → 直接 400。
- **修复**：改为**白名单校验**——只放行真实存在的 DeepSeek 模型名，其余一律归一化到 `DEEPSEEK_MODEL`（默认 `deepseek-v4-pro`），无论前端怎么配都能跑通。

### 4. 图片识别参数兼容性修复
- **问题**：视觉桥接发送的 `detail: "auto"` 参数被 MiniMax 等视觉 API 拒绝 → 400，图片分析失败。
- **修复**：去掉不兼容的 `detail` 字段（仅在上游显式指定非 auto 值时才带上）。实测 MiniMax-M3 可正确识别图片中的形状、颜色和文字。

### 环境变量新增
| 变量 | 默认值 | 说明 |
|------|--------|------|
| `ENABLE_THINKING` | `1` | 是否启用思考模式（`0` 强制关闭） |

> 详细技术说明见 [CHANGELOG.md](./CHANGELOG.md)。

## 功能

- **协议转换**：Codex CLI 的 Responses API → DeepSeek Chat Completions API
- **模型映射**：自动将 OpenAI 模型名映射到 DeepSeek 模型（gpt-5.5 → deepseek-v4-pro 等）
- **流式转发**：支持 SSE 流式响应，实时展示输出，并映射 `finish_reason`、token usage 等
- **视觉支持**：图片消息自动路由到视觉模型（默认千问 qwen3-vl-flash），分析结果注入上下文
- **同轮缓存**：同一轮对话中重复的图片请求复用视觉模型结果
- **安全网**：强制清理图片/多模态内容，避免 DeepSeek 纯文本模型报错
- **Windows 兼容**：修复 asyncio ProactorEventLoop 的 ConnectionResetError 问题

## 快速开始

### 1. 安装依赖

```bash
pip install fastapi uvicorn httpx
```

### 2. 启动代理

```bash
set DEEPSEEK_API_KEY=sk-你的DeepSeek密钥
python codex2deepseek.py
```

Linux / macOS:
```bash
DEEPSEEK_API_KEY=sk-xxx python codex2deepseek.py
```

### 3. 配置 Codex CLI

编辑 `~/.codex/config.toml`，添加以下内容：

```toml
model_provider = "deepseek"
model = "gpt-5.5"

[model_providers.deepseek]
name = "deepseek"
wire_api = "responses"
requires_openai_auth = false
base_url = "http://localhost:18888/v1"
env_key = "DEEPSEEK_API_KEY"
stream_idle_timeout_ms = 300000
```

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `DEEPSEEK_API_KEY` | ✅ | - | DeepSeek API 密钥 |
| `DEEPSEEK_BASE_URL` | | `https://api.deepseek.com` | DeepSeek API 地址 |
| `DEEPSEEK_MODEL` | | `deepseek-v4-pro` | 默认模型 |
| `PROXY_PORT` | | `18888` | 代理监听端口 |
| `VISION_API_KEY` | | 复用 `DEEPSEEK_API_KEY` | 视觉模型 API 密钥 |
| `VISION_BASE_URL` | | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 视觉模型 API 地址 |
| `VISION_MODEL` | | `qwen3-vl-flash` | 视觉模型名称 |

## 模型映射

| OpenAI 模型 | DeepSeek 模型 |
|-------------|---------------|
| `gpt-5.5` | `deepseek-v4-pro` |
| `gpt-5.3-codex` | `deepseek-v4-pro` |
| `gpt-5.1-codex` | `deepseek-v4-pro` |
| `o3` | `deepseek-v4-pro` |
| `deepseek-reasoner` | `deepseek-v4-pro` |
| `gpt-5.4-mini` | `deepseek-v4-flash` |
| `o4-mini` | `deepseek-v4-flash` |
| `codex-mini` | `deepseek-v4-flash` |
| `deepseek-chat` | `deepseek-v4-flash` |

## reasoning 强度映射

Codex 的 `reasoning.effort` 参数会自动映射：

| Codex effort | DeepSeek thinking |
|-------------|-------------------|
| `low` | `high` |
| `medium` | `high` |
| `high` | `high` |
| `xhigh` | `max` |

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/v1/responses` | POST | 核心转换端点 |
| `/v1/models` | GET | 模型列表（Codex CLI 兼容） |
| `/health` | GET | 健康检查 |

## 视觉模型流程

1. 代理检测最新用户消息是否包含图片
2. 若有图片，将图片 + 对话上下文发送到视觉模型获取文字描述
3. 同轮缓存：相同图片指纹复用结果，避免重复调用
4. 视觉分析结果注入到消息列表，再转发 DeepSeek 纯文本模型

默认视觉模型为阿里云百炼的 `qwen3-vl-flash`，可通过 `VISION_API_KEY`、`VISION_BASE_URL`、`VISION_MODEL` 自由切换。

## License

MIT
