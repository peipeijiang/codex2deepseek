# Changelog

## 2026-07-16 - 重大功能升级

### 🎯 核心改进

#### 1. DeepSeek 思考模式 (Thinking Mode) 完整支持
- **自动 `reasoning_content` 缓存回填机制**:代理侧捕获、缓存并自动回传思维链,满足 DeepSeek V4 Pro 思考模式的多轮约束
- **默认启用**:`ENABLE_THINKING=1`,支持通过环境变量或 Codex `model_reasoning_effort` 前端控制
- **LRU 缓存**(上限 200 条):按 assistant 回复内容指纹和 `call_id` 双键存储,自动淘汰旧条目
- **多轮对话稳定**:解决之前"第一轮能答、第二轮自动停"的问题

#### 2. 工具调用增强 - DSML 格式归一化
- **运行时补丁**:检测并转换 DeepSeek 原生的 `｜｜DSML｜｜` 标记格式,归一化为标准 `<function_calls>` XML
- **控制标签清洗**:自动过滤 `<thinking_mode>`, `<commentary>`, `<max_thinking_length>` 等泄漏到用户侧的控制标签
- **提示词注入**:在 system message 里明确禁止模型输出 DSML 和控制标签,双重保障输出干净

#### 3. 模型名兜底机制
- **白名单验证**:只放行真实存在的 DeepSeek 模型名(`deepseek-v4-pro`, `deepseek-v4-flash`, `deepseek-chat`, `deepseek-reasoner`)
- **自动回退**:未知模型名(如 OmniRoute 的 `deepseek-vision` combo 名)统一归一化为 `DEEPSEEK_MODEL` 环境变量配置的模型
- **避免 400 错误**:解决因模型名不匹配导致的 API 拒绝

#### 4. 视觉识别修复
- **参数兼容性**:去掉 MiniMax 不支持的 `detail: "auto"` 参数
- **端到端验证**:图片 → MiniMax 视觉模型(文字描述)→ 注入上下文 → DeepSeek 处理,全链路测试通过

### 🔧 技术细节

#### 新增函数
```python
_rc_key(text: str) -> str           # reasoning_content 缓存键生成(SHA256 指纹)
_rc_store(key: str, reasoning: str) # 存储思维链到 LRU 缓存
_rc_get(key: str) -> str            # 按键取回思维链
strip_control_tags(text: str) -> str # 清洗控制标签
```

#### 改进逻辑
- `convert_reasoning()`:默认开启 thinking,支持前端 `reasoning_effort` 控制
- `convert_input_to_messages()`:assistant 消息自动回填 `reasoning_content`
- `ResponseConverter`:累积并缓存流式返回的思维链
- `resolve_model()`:白名单 + 兜底机制

### 📊 测试覆盖
- ✅ 单轮 thinking:响应正确,reasoning_content 捕获
- ✅ 多轮 thinking:上下文保留,自动回填,无 400 错误
- ✅ 工具调用 + thinking:格式正确,零 DSML 泄漏,零控制标签
- ✅ 图片识别:MiniMax 视觉桥接,准确识别形状/颜色/文字
- ✅ 模型名兜底:任意未知模型名自动归一化,请求稳定

### ⚙️ 配置说明

#### 环境变量(代理侧)
```bash
ENABLE_THINKING=1      # 默认开启思考模式(0 强制禁用)
DEEPSEEK_MODEL=deepseek-v4-pro  # 兜底模型名
```

#### Codex 前端(`~/.codex/config.toml`)
```toml
model_reasoning_effort = "high"    # 推理努力程度:high/medium/none
```

### 🔐 安全提醒
- MiniMax API Key 在日志中被明文输出过,建议轮换
- 代理通过 `nohup` 启动,重启电脑后需手动重新运行

### 📝 已知限制
- `reasoning_content` 回填靠内容指纹匹配,如果 Codex 改写历史文本可能对不上(但不影响正确性,缺失回填不会导致 400)
- 缓存是进程内存,重启代理后清空(不影响功能,最多一轮不回填)

---

## 历史版本
- 2026-06-15:初始版本,基础 Codex → DeepSeek 转发
- 2026-07-12:工具调用补丁早期尝试
