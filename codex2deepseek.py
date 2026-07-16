#!/usr/bin/env python3
"""
Codex CLI Responses API -> DeepSeek Chat Completions 代理服务

将 OpenAI Codex CLI 的 Responses API 请求转换为 DeepSeek Chat Completions API 请求，
实现用 DeepSeek API 替代 OpenAI API 运行 Codex CLI。

依赖: pip install fastapi uvicorn httpx

启动: DEEPSEEK_API_KEY=sk-xxx python codex2deepseek.py
"""

import json
import os
import sys
import time
import uuid
import logging
from typing import Optional

# Windows asyncio 修复：使用 SelectorEventLoop 避免 ProactorEventLoop 的 ConnectionResetError
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    # 抑制 ProactorEventLoop 残留的 ConnectionResetError（无害，仅日志噪音）
    import ctypes
    _orig_excepthook = sys.excepthook
    def _silent_connection_reset(exc_type, exc_value, exc_tb):
        if exc_type is ConnectionResetError and "10054" in str(exc_value):
            return
        _orig_excepthook(exc_type, exc_value, exc_tb)
    sys.excepthook = _silent_connection_reset

import httpx

# 工具调用增强模块
try:
    from tool_calling_patch import (
        inject_tool_instruction,
        parse_tool_calls_from_text,
        has_tool_open,
        has_tool_close,
        split_flushable_text,
        strip_all_markup,
        strip_control_tags,
    )
    TOOL_CALLING_ENABLED = True
    print("[工具调用增强] 已加载 (支持 DSML 方言 + 控制标签清洗)")
except ImportError:
    TOOL_CALLING_ENABLED = False
    print("[工具调用增强] 未找到 tool_calling_patch.py，工具调用将禁用")
    def inject_tool_instruction(messages, tools):
        return messages
    def parse_tool_calls_from_text(text):
        return text, []
    def has_tool_open(buffer):
        return False
    def has_tool_close(buffer):
        return False
    def split_flushable_text(buf):
        return buf, ""
    def strip_all_markup(text):
        return text
    def strip_control_tags(text):
        return text

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ─── 日志配置 ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,  # 改为 DEBUG 查看详细日志
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("codex2deepseek")

# ─── 环境变量 ──────────────────────────────────────────────
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
PROXY_PORT = int(os.environ.get("PROXY_PORT", "18888"))
VISION_API_KEY = os.environ.get("VISION_API_KEY", "")
VISION_BASE_URL = os.environ.get("VISION_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen3-vl-flash")
# 思考模式:默认开启。DeepSeek 思考模式在某些多轮场景要求把上一轮的
# reasoning_content 原样回传,而 Codex 协议不保存该字段。代理通过
# _reasoning_cache 自行捕获/缓存/回填 reasoning_content 来兜住这个约束,
# 因此可以安全默认开启。设 ENABLE_THINKING=0 可强制关闭。
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "1").lower() in ("1", "true", "yes")

# reasoning_content 缓存:key = assistant 回复的内容指纹 或 tool_call_id,
# value = 该轮的 reasoning_content。用于下一轮把思维链回填给 DeepSeek。
import hashlib
from collections import OrderedDict
_reasoning_cache: "OrderedDict[str, str]" = OrderedDict()
_REASONING_CACHE_MAX = 200

def _rc_key(text: str) -> str:
    """由 assistant 文本内容生成稳定缓存键。"""
    norm = (text or "").strip()
    return "c:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24] if norm else ""

def _rc_store(key: str, reasoning: str) -> None:
    if not key or not reasoning:
        return
    _reasoning_cache[key] = reasoning
    _reasoning_cache.move_to_end(key)
    while len(_reasoning_cache) > _REASONING_CACHE_MAX:
        _reasoning_cache.popitem(last=False)

def _rc_get(key: str) -> str:
    return _reasoning_cache.get(key, "") if key else ""

# ─── 模型映射 ──────────────────────────────────────────────
MODEL_MAP = {
    "gpt-5.5": "deepseek-v4-pro",
    "gpt-5.4-mini": "deepseek-v4-flash",
    "gpt-5.3-codex": "deepseek-v4-pro",
    "gpt-5.1-codex": "deepseek-v4-pro",
    "o3": "deepseek-v4-pro",
    "o4-mini": "deepseek-v4-flash",
    "codex-mini": "deepseek-v4-flash",
    "deepseek-reasoner": "deepseek-v4-pro",
    "deepseek-chat": "deepseek-v4-flash",
}

# ─── reasoning effort 映射 ─────────────────────────────────
EFFORT_MAP = {
    "minimal": None,     # 极低 → 禁用 thinking(最快响应)
    "low": None,         # 轻度 → 禁用 thinking
    "medium": "high",    # 中   → DeepSeek high(标准推理)
    "high": "high",      # 高   → DeepSeek high
    "xhigh": "max",      # 极高 → DeepSeek max(深度推理)
    "max": "max",        # 最高 → DeepSeek max
}

# ─── 视觉模型触发策略 ─────────────────────────────────
# 每个请求独立判断：仅当最新一条用户消息包含图片时才调用视觉模型
# 同轮缓存：Codex 在同一条消息的处理中会连续多次请求，图片不变时复用视觉结果

# 格式: {"fingerprint": (url1,url2,...), "text": "视觉模型返回的文本"}
_vision_turn_cache: dict = {}

# ─── FastAPI 应用 ──────────────────────────────────────────
app = FastAPI(title="Codex -> DeepSeek Proxy")


# ═══════════════════════════════════════════════════════════
# 请求转换
# ═══════════════════════════════════════════════════════════

def resolve_model(requested_model: str) -> str:
    """将 Codex 请求的模型名映射为 DeepSeek 模型名"""
    # 精确匹配
    if requested_model in MODEL_MAP:
        return MODEL_MAP[requested_model]
    # 前缀匹配
    for prefix in sorted(MODEL_MAP, key=len, reverse=True):
        if requested_model.startswith(prefix):
            return MODEL_MAP[prefix]
    # 仅放行真实存在的 DeepSeek 模型名;其余(如 OmniRoute 的 combo 名
    # "deepseek-vision")虽以 deepseek- 开头但 API 不认识,一律兜底,避免 400。
    VALID_DEEPSEEK_MODELS = {"deepseek-v4-pro", "deepseek-v4-flash",
                             "deepseek-chat", "deepseek-reasoner"}
    if requested_model in VALID_DEEPSEEK_MODELS:
        return requested_model
    # 默认(未知模型名统一兜底到配置的 DEEPSEEK_MODEL)
    return DEEPSEEK_MODEL


def extract_text_from_content(content) -> str:
    """从 Responses API 的 content 数组中提取纯文本"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content) if content else ""
    texts = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            part_type = part.get("type", "")
            if part_type in ("input_text", "output_text", "text"):
                texts.append(part.get("text", ""))
            elif part_type in ("input_image", "image_url", "image"):
                # 图片类型直接跳过（由视觉模型预处理）
                continue
            # 未知类型也跳过，避免不兼容的 content 传递到 DeepSeek
    return "\n".join(texts)


def convert_input_to_messages(input_items: list, instructions: Optional[str] = None) -> list:
    """将 Responses API 的 input 数组转换为 Chat Completions 的 messages 数组"""
    messages = []

    # instructions -> system message
    if instructions:
        messages.append({"role": "system", "content": instructions})

    for item in input_items:
        # 纯字符串输入
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue

        item_type = item.get("type", "")

        if item_type == "message":
            role = item.get("role", "user")
            # developer 角色映射为 system
            if role == "developer":
                role = "system"
            content = extract_text_from_content(item.get("content", []))
            msg = {"role": role, "content": content}
            # 回填 reasoning_content:上一轮由本代理缓存,按内容指纹取回,
            # 满足 DeepSeek 思考模式的多轮回传约束。
            if role == "assistant" and ENABLE_THINKING:
                rc = _rc_get(_rc_key(content))
                if rc:
                    msg["reasoning_content"] = rc
            messages.append(msg)

        elif item_type in ("input_image", "image", "image_url"):
            # 图片类型：在不支持图片的模型中会被剥离，
            # 实际图片理解由视觉模型预处理阶段完成
            log.info("跳过 input_image 项目（将由视觉模型预处理）")
            continue

        elif item_type == "function_call":
            fc = {
                "id": item.get("call_id", f"call_{uuid.uuid4().hex[:8]}"),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            }
            # 合并到前一个 assistant 消息
            if messages and messages[-1].get("role") == "assistant" and messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"].append(fc)
            else:
                new_msg = {"role": "assistant", "content": None, "tool_calls": [fc]}
                # 回填 reasoning_content:按 call_id 从缓存取回上一轮思维链
                if ENABLE_THINKING:
                    rc = _rc_get("id:" + fc["id"])
                    if rc:
                        new_msg["reasoning_content"] = rc
                messages.append(new_msg)

        elif item_type == "function_call_output":
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": item.get("output", ""),
            })

    return messages


def convert_tools(tools: Optional[list]) -> Optional[list]:
    """将 Responses API 扁平化工具定义转换为 Chat Completions 嵌套格式"""
    if not tools:
        return None
    converted = []
    for tool in tools:
        tool_type = tool.get("type", "")
        if tool_type == "function":
            converted.append({
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    "strict": tool.get("strict", False),
                },
            })
        # 其他类型（web_search, file_search 等）忽略
    return converted or None


def convert_reasoning(reasoning: Optional[dict]) -> Optional[dict]:
    """将 Responses API reasoning 配置转换为 DeepSeek thinking 配置。

    代理已实现 reasoning_content 自动捕获/缓存/回填,满足思考模式的多轮
    约束,因此默认开启。前端可通过 model_reasoning_effort 控制,或代理侧
    设 ENABLE_THINKING=0 强制禁用(环境变量优先级最高)。

    前端 reasoning_effort 映射:
    - minimal/low(极低/轻度) → 禁用 thinking,最快响应
    - medium/high(中/高) → thinking high,标准推理
    - xhigh/max(极高/最高) → thinking max,深度推理
    """
    if not ENABLE_THINKING:
        return {"type": "disabled"}
    if not reasoning:
        return {"type": "enabled", "reasoning_effort": "high"}
    effort = reasoning.get("effort", "medium")
    if effort in ("none", "minimal"):
        return {"type": "disabled"}

    # EFFORT_MAP 可能返回 None(表示该档位禁用 thinking)
    ds_effort = EFFORT_MAP.get(effort, "high")
    if ds_effort is None:
        return {"type": "disabled"}

    return {
        "type": "enabled",
        "reasoning_effort": ds_effort,
    }


def convert_text_format(text_config: Optional[dict]) -> Optional[dict]:
    """将 Responses API text.format 转换为 response_format"""
    if not text_config:
        return None
    fmt = text_config.get("format")
    if not fmt:
        return None
    if fmt.get("type") == "json_schema":
        return {"type": "json_object"}
    return None


def _collect_turn_image_urls(input_items: list) -> tuple:
    """收集当前轮次中所有图片 URL，返回排序元组作为缓存指纹"""
    if not input_items:
        return ()
    # 找最新 user message
    latest_user_idx = -1
    for i in range(len(input_items) - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "user":
            latest_user_idx = i
            break
    if latest_user_idx < 0:
        return ()
    # 向前找上一个 assistant，确定本轮范围
    scan_start = 0
    for i in range(latest_user_idx - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "assistant":
            scan_start = i + 1
            break
    urls = []
    for item in input_items[scan_start:latest_user_idx + 1]:
        if isinstance(item, dict):
            if item.get("type") == "input_image":
                u = item.get("image_url", "")
                if u:
                    urls.append(u)
            elif item.get("type") == "message":
                c = item.get("content", [])
                if isinstance(c, list):
                    for p in c:
                        if isinstance(p, dict):
                            u = p.get("image_url", p.get("url", ""))
                            if u:
                                urls.append(u)
    return tuple(sorted(urls))


def convert_request(body: dict) -> dict:
    """将完整的 Responses API 请求转换为 Chat Completions 请求"""
    model = resolve_model(body.get("model", ""))

    messages = convert_input_to_messages(
        body.get("input", []),
        body.get("instructions"),
    )

    result = {
        "model": model,
        "messages": messages,
        "stream": True,
    }

    # 工具
    tools = convert_tools(body.get("tools"))
    if tools:
        result["tools"] = tools
        if "tool_choice" in body:
            result["tool_choice"] = body["tool_choice"]
        if "parallel_tool_calls" in body:
            result["parallel_tool_calls"] = body["parallel_tool_calls"]

    # 推理/思考
    reasoning = convert_reasoning(body.get("reasoning"))
    if reasoning:
        result["thinking"] = reasoning

    # 响应格式
    response_format = convert_text_format(body.get("text"))
    if response_format:
        result["response_format"] = response_format

    # 直接传递的参数
    for key, ds_key in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("max_output_tokens", "max_tokens"),
    ]:
        if key in body:
            result[ds_key] = body[key]


    # 工具调用增强：注入格式指令到 messages
    if tools and TOOL_CALLING_ENABLED:
        result["messages"] = inject_tool_instruction(result["messages"], tools)
        log.info("[工具调用增强] 已注入工具调用格式指令")
        # 移除原生工具定义，因为 DeepSeek 不支持
        result.pop("tools", None)
        result.pop("tool_choice", None)
        result.pop("parallel_tool_calls", None)

    return result


# ═══════════════════════════════════════════════════════════
# 响应转换
# ═══════════════════════════════════════════════════════════

def format_sse_event(event_data: dict) -> str:
    """将事件数据格式化为 SSE 格式"""
    event_type = event_data.get("type", "")
    data = json.dumps(event_data, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n"


# ══════════════════════════════════════════
# 图片检测 & 视觉模型预处理
# ══════════════════════════════════════════


def sanitize_messages_for_text_model(messages: list) -> list:
    """递归确保所有消息的 content 为纯文本字符串，移除所有图片/多模态内容"""
    result = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            result.append(msg)
        elif isinstance(content, list):
            texts = []
            for part in content:
                if isinstance(part, str):
                    texts.append(part)
                elif isinstance(part, dict):
                    ptype = part.get("type", "")
                    if ptype in ("input_text", "output_text", "text"):
                        texts.append(part.get("text", ""))
            new_msg = dict(msg)
            new_msg["content"] = "\n".join(texts) if texts else ""
            result.append(new_msg)
        elif content is None:
            result.append(msg)
        else:
            new_msg = dict(msg)
            new_msg["content"] = str(content)
            result.append(new_msg)
    return result

def has_images_in_input(input_items: list) -> bool:
    """检查最新一轮用户消息是否包含图片（顶层 input_image 或消息内嵌图片）
    
    Responses API 中 input_image 通常出现在引用它的 message 之前，
    因此需要向前扫描到上一个 assistant 消息为止。
    """
    if not input_items:
        return False

    # 1. 找到最新的 user message
    latest_user_idx = -1
    for i in range(len(input_items) - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "user":
            latest_user_idx = i
            break
    if latest_user_idx < 0:
        return False

    # 2. 向前找到上一个 assistant message，确定本轮输入图片的扫描起点
    scan_start = 0
    for i in range(latest_user_idx - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "assistant":
            scan_start = i + 1
            break

    # 3. 在 [scan_start, latest_user_idx] 范围内扫描顶层 input_image
    for i in range(scan_start, latest_user_idx + 1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "input_image":
            return True
        # 同时检查消息内嵌图片
        if isinstance(item, dict) and item.get("type") == "message":
            content = item.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("input_image", "image_url"):
                        return True
                    if isinstance(part, dict) and part.get("image_url"):
                        return True
    return False


def _convert_response_content_to_chat(content) -> list:
    """将 Responses API content 转为 Chat Completions 格式的 content 数组"""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content)}]
    result = []
    for part in content:
        if isinstance(part, str):
            result.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            ptype = part.get("type", "")
            if ptype in ("input_text", "output_text", "text"):
                result.append({"type": "text", "text": part.get("text", "")})
            elif ptype == "input_image":
                # Responses API input_image -> Chat Completions image_url
                img_url = part.get("image_url", "")
                if not img_url:
                    file_id = part.get("file_id", "")
                    if file_id:
                        img_url = f"data:;file_id={file_id}"
                if img_url:
                    # 不发 detail 字段:部分视觉 API(如 MiniMax)不接受 detail:"auto",
                    # 会报 400 (invalid image detail)。仅当上游显式给了非 auto 值才带上。
                    image_url_obj = {"url": img_url}
                    detail = part.get("detail")
                    if detail and detail != "auto":
                        image_url_obj["detail"] = detail
                    result.append({"type": "image_url", "image_url": image_url_obj})
                else:
                    log.warning("视觉模型: 无效的图片项，既无 image_url 也无 file_id")
            elif ptype in ("image_url", "image"):
                # 已是 Chat 格式或类似格式
                if "image_url" in part:
                    result.append({"type": "image_url", "image_url": part["image_url"]})
                else:
                    img_url = part.get("url", part.get("image_url", ""))
                    if img_url:
                        result.append({"type": "image_url", "image_url": {"url": img_url}})
    return result


def build_vision_messages_from_input(input_items: list, instructions: str = "") -> list:
    """基于最新用户消息及关联图片构建发给视觉模型的 messages（不包含历史对话）"""
    if not input_items:
        return []

    # 1. 从后往前找最新的 user message
    latest_user_idx = -1
    for i in range(len(input_items) - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "user":
            latest_user_idx = i
            break
    if latest_user_idx < 0:
        return []

    # 2. 向前找到上一个 assistant message，确定本轮 items 范围
    scan_start = 0
    for i in range(latest_user_idx - 1, -1, -1):
        item = input_items[i]
        if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "assistant":
            scan_start = i + 1
            break

    # 3. 在 [scan_start, latest_user_idx] 范围内构建视觉消息
    vision_msgs = []
    if instructions:
        vision_msgs.append({"role": "system", "content": instructions})

    for item in input_items[scan_start:latest_user_idx + 1]:
        if isinstance(item, str):
            vision_msgs.append({"role": "user", "content": item})
            continue
        item_type = item.get("type", "")
        if item_type == "message":
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            content = item.get("content", "")
            vision_msgs.append({"role": role, "content": _convert_response_content_to_chat(content)})
        elif item_type == "input_image":
            img_url = item.get("image_url", "")
            if not img_url:
                file_id = item.get("file_id", "")
                if file_id:
                    img_url = f"data:;file_id={file_id}"
            if img_url:
                vision_msgs.append({
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": img_url, "detail": item.get("detail", "auto")}}]
                })
            else:
                log.warning("视觉模型: 无效的顶层 input_image")
    vision_msgs.append({
        "role": "user",
        "content": "请详细描述你看到的图片内容，包括其中的文字、布局、图表、界面元素等所有视觉细节。"
    })
    return vision_msgs


def inject_vision_response(messages: list, vision_text: str) -> list:
    """将视觉模型的文字描述注入到消息列表中（追加到最后一条用户消息之后）"""
    if not vision_text:
        return messages

    result = list(messages)

    # 在最后一条 user 消息后插入视觉分析结果
    vision_msg = {
        "role": "user",
        "content": f"[视觉模型已分析图片，内容如下]\n{vision_text}\n\n请根据以上视觉分析结果继续处理用户请求。"
    }

    # 找到最后一条 user 消息的位置
    insert_idx = len(result)
    for i in range(len(result) - 1, -1, -1):
        if result[i].get("role") == "user":
            insert_idx = i + 1
            break

    result.insert(insert_idx, vision_msg)
    log.info("已将视觉分析结果注入到消息列表 (位置 %d)，长度 %d 字符", insert_idx, len(vision_text))
    return result


async def call_vision_model(messages: list, api_key: str) -> str:
    """调用视觉模型分析图片，返回纯文本描述（非流式）"""
    if not api_key:
        log.warning("未配置 VISION_API_KEY，跳过视觉模型调用")
        return ""

    request_body = {
        "model": VISION_MODEL,
        "messages": messages,
        "stream": False,
        "max_tokens": 4096,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0)) as client:
            response = await client.post(
                f"{VISION_BASE_URL}/chat/completions",
                json=request_body,
                headers=headers,
            )
            if response.status_code != 200:
                error_body = response.text[:300]
                log.error("视觉模型 API 错误 %d: %s", response.status_code, error_body)
                return f"[视觉模型调用失败: HTTP {response.status_code}]"

            data = response.json()
            choices = data.get("choices", [])
            if choices:
                msg = choices[0].get("message", {})
                vision_text = msg.get("content", "")
                log.info("视觉模型返回: %d 字符", len(vision_text))
                return vision_text
            else:
                log.warning("视觉模型未返回有效内容")
                return "[视觉模型未返回内容]"

    except httpx.TimeoutException:
        log.error("视觉模型 API 超时")
        return "[视觉模型调用超时]"
    except Exception as e:
        log.error("视觉模型调用异常: %s", e)
        return f"[视觉模型调用异常: {e}]"


class ResponseConverter:
    """管理有状态的流转换：DeepSeek Chat Completions SSE -> Responses API SSE"""

    def __init__(self, model: str, request_model: str):
        self.response_id = f"resp_{uuid.uuid4().hex[:24]}"
        self.output_item_id = f"msg_{uuid.uuid4().hex[:24]}"
        self.model = model
        self.request_model = request_model

        self.started = False
        self.text_started = False
        self.output_index = 0
        self.current_tool_calls: dict[int, dict] = {}  # index -> info
        self.output_text = ""
        self.usage: Optional[dict] = None
        self.created_at = int(time.time())
        self.tool_call_buffer = ""  # 缓冲工具调用文本
        self.parsed_tool_calls = []  # 已解析的工具调用
        self.reasoning_buffer = ""  # 累积本轮 reasoning_content(用于缓存回填)

    def _get_created_event(self) -> dict:
        return {
            "type": "response.created",
            "response": {
                "id": self.response_id,
                "object": "response",
                "created_at": self.created_at,
                "status": "in_progress",
                "model": self.request_model,
                "output": [],
                "usage": None,
            },
        }

    def _start_message_item(self) -> dict:
        return {
            "type": "response.output_item.added",
            "output_index": self.output_index,
            "item": {
                "type": "message",
                "id": self.output_item_id,
                "role": "assistant",
                "content": [],
                "status": "in_progress",
            },
        }

    def _start_content_part(self) -> dict:
        return {
            "type": "response.content_part.added",
            "output_index": self.output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": ""},
        }

    def convert_chunk(self, chunk_data: dict) -> tuple[list[dict], bool]:
        """将一个 DeepSeek chunk 转换为 Responses API 事件列表，返回 (events, is_done)"""
        events = []

        # 首个 chunk：发送创建事件
        if not self.started:
            events.append(self._get_created_event())
            self.started = True

        choices = chunk_data.get("choices", [])
        if not choices:
            # 可能是 usage-only chunk
            if chunk_data.get("usage"):
                self.usage = chunk_data["usage"]
            return events, False

        choice = choices[0]
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        # 处理 reasoning_content (DeepSeek Pro 思维链)
        # 累积起来,流结束时按 assistant 回复内容/工具调用入缓存,
        # 供下一轮回填给 DeepSeek(满足思考模式的 reasoning_content 回传约束)。
        # 注意:不作为可见文本输出,避免污染给用户的回答。
        reasoning_content = delta.get("reasoning_content")
        if reasoning_content:
            self.reasoning_buffer += reasoning_content

        # 处理文本内容
        content = delta.get("content")
        if content is not None:
            if content and TOOL_CALLING_ENABLED:
                # 全部文本先进缓冲区,统一决定:是工具调用(缓冲/解析)还是普通文本(即时输出)。
                # 关键:普通文本会在本轮就被 flush 出去、不长期驻留 buffer,
                # 这样流结束的兜底不会把已发文本再发一遍(避免重复输出)。
                self.tool_call_buffer += content
                text_to_emit = None

                if has_tool_close(self.tool_call_buffer):
                    # 工具调用闭合标签已到齐,解析
                    regular_text, tool_calls = parse_tool_calls_from_text(self.tool_call_buffer)

                    if tool_calls and not self.parsed_tool_calls:
                        self.parsed_tool_calls = tool_calls
                        if regular_text.strip():
                            text_to_emit = regular_text

                        for i, tc in enumerate(tool_calls):
                            tc_id = f"call_{uuid.uuid4().hex[:12]}"
                            events.append({
                                "type": "response.output_item.added",
                                "output_index": self._next_output_index() + i,
                                "item": {
                                    "type": "function_call",
                                    "id": tc_id,
                                    "call_id": tc_id,
                                    "name": tc["name"],
                                    "arguments": tc["arguments"],
                                    "status": "completed",
                                },
                            })
                            self.current_tool_calls[i] = {
                                "id": tc_id,
                                "call_id": tc_id,
                                "name": tc["name"],
                                "arguments_buffer": tc["arguments"],
                            }
                        self.tool_call_buffer = ""
                    else:
                        # 有闭合标签但没解析出工具(畸形): 剥标签当纯文本发,清空缓冲
                        text_to_emit = strip_all_markup(self.tool_call_buffer)
                        self.tool_call_buffer = ""

                elif has_tool_open(self.tool_call_buffer):
                    # 已进入工具调用但闭合标签未到: 继续缓冲,本轮不输出任何文本
                    pass

                else:
                    # 尚无工具标记: 把可安全输出的普通文本立即发出,
                    # 只把可能是标记前缀的尾部(如结尾的 '<')留在缓冲区。
                    flushable, tail = split_flushable_text(self.tool_call_buffer)
                    self.tool_call_buffer = tail
                    cleaned = strip_control_tags(flushable)
                    if cleaned:
                        text_to_emit = cleaned

                content = text_to_emit

            elif content and not TOOL_CALLING_ENABLED:
                pass  # 未启用增强,content 原样输出

            # content 为 None 表示本轮无文本可输出(正在缓冲/已转为工具调用)
            if content:
                if not self.text_started:
                    events.append(self._start_message_item())
                    events.append(self._start_content_part())
                    self.text_started = True
                events.append({
                    "type": "response.output_text.delta",
                    "output_index": self.output_index,
                    "content_index": 0,
                    "delta": content,
                })
                self.output_text += content

        # 处理工具调用
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            for tc_delta in tool_calls:
                tc_index = tc_delta.get("index", 0)

                if tc_index not in self.current_tool_calls:
                    # 新工具调用开始
                    fc_id = tc_delta.get("id", f"fc_{uuid.uuid4().hex[:12]}")
                    fc_name = tc_delta.get("function", {}).get("name", "")
                    self.current_tool_calls[tc_index] = {
                        "id": fc_id,
                        "call_id": fc_id,
                        "name": fc_name,
                        "arguments_buffer": "",
                    }

                    # 如果还没开始消息项且有文本，先关闭文本
                    # 如果没有文本输出，需要先开始输出
                    if not self.text_started and not self.current_tool_calls:
                        # 纯工具调用，不需要消息项
                        pass

                    # 发送 function_call 输出项开始
                    events.append({
                        "type": "response.output_item.added",
                        "output_index": self._next_output_index(),
                        "item": {
                            "type": "function_call",
                            "id": fc_id,
                            "call_id": fc_id,
                            "name": fc_name,
                            "arguments": "",
                            "status": "in_progress",
                        },
                    })

                # 追加函数调用参数
                args_chunk = tc_delta.get("function", {}).get("arguments", "")
                if args_chunk:
                    self.current_tool_calls[tc_index]["arguments_buffer"] += args_chunk
                    events.append({
                        "type": "response.function_call_arguments.delta",
                        "output_index": self._tc_output_index(tc_index),
                        "item_id": self.current_tool_calls[tc_index]["id"],
                        "delta": args_chunk,
                    })

        # 处理 usage
        if chunk_data.get("usage"):
            self.usage = chunk_data["usage"]

        # 处理完成
        if finish_reason is not None:
            # 缓存本轮 reasoning_content:以 assistant 回复文本指纹为键,
            # 并对每个工具调用的 call_id 也各存一份,供下一轮按需回填。
            if self.reasoning_buffer:
                if self.output_text:
                    _rc_store(_rc_key(self.output_text), self.reasoning_buffer)
                for tc in self.current_tool_calls.values():
                    _rc_store("id:" + tc["call_id"], self.reasoning_buffer)

            # Flush 兜底:流结束时缓冲区可能还攒着工具调用内容(尤其 DSML 与
            # finish_reason 同批到达,或闭合标签始终没出现)。做最后一次解析:
            # 能解析出工具就补发工具;否则剥掉所有标签当纯文本发,绝不泄漏原始标签。
            if (TOOL_CALLING_ENABLED and self.tool_call_buffer
                    and not self.parsed_tool_calls):
                regular_text, tool_calls = parse_tool_calls_from_text(self.tool_call_buffer)
                if tool_calls:
                    self.parsed_tool_calls = tool_calls
                    if regular_text.strip():
                        if not self.text_started:
                            events.append(self._start_message_item())
                            events.append(self._start_content_part())
                            self.text_started = True
                        events.append({
                            "type": "response.output_text.delta",
                            "output_index": self.output_index,
                            "content_index": 0,
                            "delta": regular_text,
                        })
                        self.output_text += regular_text
                    for i, tc in enumerate(tool_calls):
                        tc_id = f"call_{uuid.uuid4().hex[:12]}"
                        self.current_tool_calls[i] = {
                            "id": tc_id,
                            "call_id": tc_id,
                            "name": tc["name"],
                            "arguments_buffer": tc["arguments"],
                        }
                else:
                    # 没解析出工具:剥掉残留标签,把纯文本补发出去
                    leftover = strip_all_markup(self.tool_call_buffer)
                    if leftover.strip():
                        if not self.text_started:
                            events.append(self._start_message_item())
                            events.append(self._start_content_part())
                            self.text_started = True
                        events.append({
                            "type": "response.output_text.delta",
                            "output_index": self.output_index,
                            "content_index": 0,
                            "delta": leftover,
                        })
                        self.output_text += leftover
                self.tool_call_buffer = ""

            # 关闭文本输出
            if self.text_started:
                events.append({
                    "type": "response.output_text.done",
                    "output_index": self.output_index,
                    "content_index": 0,
                    "text": self.output_text,
                })
                events.append({
                    "type": "response.content_part.done",
                    "output_index": self.output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": self.output_text},
                })

            # 关闭工具调用
            for idx in sorted(self.current_tool_calls):
                tc = self.current_tool_calls[idx]
                events.append({
                    "type": "response.function_call_arguments.done",
                    "output_index": self._tc_output_index(idx),
                    "item_id": tc["id"],
                    "arguments": tc["arguments_buffer"],
                })

            # 构建输出项列表
            output_items = []
            if self.output_text:
                output_items.append({
                    "type": "message",
                    "id": self.output_item_id,
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": self.output_text}],
                    "status": "completed",
                })
            for idx in sorted(self.current_tool_calls):
                tc = self.current_tool_calls[idx]
                output_items.append({
                    "type": "function_call",
                    "id": tc["id"],
                    "call_id": tc["call_id"],
                    "name": tc["name"],
                    "arguments": tc["arguments_buffer"],
                    "status": "completed",
                })

            # 发送 output_item.done 事件
            for i, item in enumerate(output_items):
                events.append({
                    "type": "response.output_item.done",
                    "output_index": i,
                    "item": item,
                })

            # 构建 usage
            usage_data = None
            if self.usage:
                usage_data = {
                    "input_tokens": self.usage.get("prompt_tokens", 0),
                    "output_tokens": self.usage.get("completion_tokens", 0),
                    "total_tokens": self.usage.get("total_tokens", 0),
                }

            # 发送 response.completed
            events.append({
                "type": "response.completed",
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "completed",
                    "model": self.request_model,
                    "output": output_items,
                    "usage": usage_data,
                },
            })

            return events, True

        return events, False

    def _next_output_index(self) -> int:
        """计算下一个输出项的索引"""
        idx = 0
        if self.output_text:
            idx += 1
        idx += len([k for k in sorted(self.current_tool_calls)])
        return idx

    def _tc_output_index(self, tc_index: int) -> int:
        """计算工具调用的输出索引"""
        base = 1 if self.output_text else 0
        sorted_indices = sorted(self.current_tool_calls.keys())
        if tc_index in sorted_indices:
            return base + sorted_indices.index(tc_index)
        return base


# ═══════════════════════════════════════════════════════════
# 流式转发
# ═══════════════════════════════════════════════════════════

async def stream_to_deepseek(ds_request: dict, request_model: str, api_key: str):
    """流式转发请求到 DeepSeek，并转换为 Responses API SSE 格式"""
    converter = ResponseConverter(
        model=ds_request["model"],
        request_model=request_model,
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            async with client.stream(
                "POST",
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                json=ds_request,
                headers=headers,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    error_msg = error_body.decode("utf-8", errors="replace")
                    log.error("DeepSeek API error %d: %s", response.status_code, error_msg[:200])
                    yield format_sse_event({
                        "type": "error",
                        "error": {
                            "code": "server_error",
                            "message": f"DeepSeek API returned {response.status_code}: {error_msg[:500]}",
                        },
                    })
                    # 发送一个失败的 completed 事件
                    yield format_sse_event({
                        "type": "response.completed",
                        "response": {
                            "id": converter.response_id,
                            "object": "response",
                            "created_at": converter.created_at,
                            "status": "failed",
                            "model": request_model,
                            "output": [],
                            "usage": None,
                        },
                    })
                    return

                buffer = ""
                async for chunk in response.aiter_text():
                    buffer += chunk
                    # 按行处理 SSE
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()

                        if not line:
                            continue

                        if line.startswith("data: "):
                            data_str = line[6:]
                            if data_str.strip() == "[DONE]":
                                break

                            try:
                                chunk_data = json.loads(data_str)
                            except json.JSONDecodeError:
                                log.warning("SSE parse error: %s", data_str[:100])
                                continue

                            events, is_done = converter.convert_chunk(chunk_data)
                            for event in events:
                                yield format_sse_event(event)

                            if is_done:
                                return

                # 如果流正常结束但没有收到 finish_reason，手动完成
                if converter.started and not converter.usage:
                    log.warning("Stream ended without finish_reason, completing manually")
                    # 发送空的完成事件
                    output_items = []
                    if converter.output_text:
                        output_items.append({
                            "type": "message",
                            "id": converter.output_item_id,
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": converter.output_text}],
                            "status": "completed",
                        })
                    yield format_sse_event({
                        "type": "response.completed",
                        "response": {
                            "id": converter.response_id,
                            "object": "response",
                            "created_at": converter.created_at,
                            "status": "completed",
                            "model": request_model,
                            "output": output_items,
                            "usage": None,
                        },
                    })

    except httpx.TimeoutException:
        log.error("DeepSeek API timeout")
        yield format_sse_event({
            "type": "error",
            "error": {"code": "timeout", "message": "DeepSeek API request timed out"},
        })
    except httpx.ConnectError as e:
        log.error("DeepSeek API connection error: %s", e)
        yield format_sse_event({
            "type": "error",
            "error": {"code": "connection_error", "message": f"Cannot connect to DeepSeek API: {e}"},
        })
    except Exception as e:
        log.error("Unexpected error: %s", e, exc_info=True)
        yield format_sse_event({
            "type": "error",
            "error": {"code": "internal_error", "message": str(e)},
        })


# ═══════════════════════════════════════════════════════════
# API 路由
# ═══════════════════════════════════════════════════════════

@app.post("/v1/responses")
async def proxy_responses(request: Request):
    """Codex CLI 的 Responses API 代理端点"""
    try:
        body = await request.json()
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "invalid_request", "message": f"Invalid JSON: {e}"}},
        )

    request_model = body.get("model", "gpt-5.5")
    log.info("Request: model=%s → %s", request_model, resolve_model(request_model))

    # 调试：记录请求的关键信息
    log.info("请求包含 tools: %s, input items: %d",
             "是" if body.get("tools") else "否",
             len(body.get("input", [])))

    # 获取 API Key：提前获取，视觉模型也需要用
    api_key = DEEPSEEK_API_KEY
    if not api_key:
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            api_key = auth_header[7:]

    if not api_key:
        return JSONResponse(
            status_code=401,
            content={"error": {"code": "auth_error", "message": "No DeepSeek API key configured"}},
        )

    # ── 图片检测与视觉模型预处理 ──
    input_items = body.get("input", [])
    instructions = body.get("instructions", "")
    vision_text = ""

    # 仅当最新用户消息中包含图片时，才调用视觉模型
    if has_images_in_input(input_items):
        # 计算本轮图片指纹，同轮复用缓存避免重复调用视觉模型
        turn_fingerprint = _collect_turn_image_urls(input_items)
        if _vision_turn_cache.get("fingerprint") == turn_fingerprint and _vision_turn_cache.get("text"):
            vision_text = _vision_turn_cache["text"]
            log.info("本轮图片已在缓存中（%d 个 URL），复用视觉结果", len(turn_fingerprint))
        else:
            log.info("用户消息检测到图片，调用视觉模型 %s ...", VISION_MODEL)
            # 构建视觉模型请求的 messages（仅发送含图片的最新用户消息）
            vision_messages = build_vision_messages_from_input(input_items, instructions)

            # 获取视觉模型 API Key
            vision_api_key = VISION_API_KEY or api_key
            if vision_api_key != api_key:
                log.info("使用独立的 VISION_API_KEY")
            else:
                log.info("复用 DEEPSEEK_API_KEY 作为视觉模型密钥")

            # 调用视觉模型（非流式，直接 await）
            vision_text = await call_vision_model(vision_messages, vision_api_key)
            log.info("视觉模型分析完成，结果长度: %d", len(vision_text))
            # 保存到同轮缓存
            _vision_turn_cache["fingerprint"] = turn_fingerprint
            _vision_turn_cache["text"] = vision_text
    else:
        log.info("用户消息未检测到图片，直接转发 DeepSeek")

    # 请求转换
    ds_request = convert_request(body)

    # 如果有视觉模型结果，注入到消息中
    if vision_text:
        ds_request["messages"] = inject_vision_response(ds_request["messages"], vision_text)
        log.info("已将视觉模型结果注入消息列表")

    # 安全网：强制清理所有消息中的图片/多模态内容
    ds_request["messages"] = sanitize_messages_for_text_model(ds_request["messages"])

    # 记录请求信息
    msg_count = len(ds_request.get("messages", []))
    tool_count = len(ds_request.get("tools", []))
    log.info("Converted: %d messages, %d tools, model=%s", msg_count, tool_count, ds_request["model"])

    # 调试：记录发送给 DeepSeek 的完整请求（仅前 2000 字符）
    log.debug("DeepSeek 请求: %s", json.dumps(ds_request, ensure_ascii=False, indent=2)[:2000])

    # 保存完整请求到文件用于调试
    try:
        with open("/tmp/deepseek_request.json", "w", encoding="utf-8") as f:
            json.dump(ds_request, f, ensure_ascii=False, indent=2)
        log.debug("完整请求已保存到 /tmp/deepseek_request.json")
    except Exception as e:
        log.warning("保存请求失败: %s", e)

    # 流式转发
    return StreamingResponse(
        stream_to_deepseek(ds_request, request_model, api_key),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/v1/models")
async def list_models():
    """模拟模型列表端点（Codex CLI 可能会请求）"""
    return {
        "object": "list",
        "data": [
            {"id": k, "object": "model", "owned_by": "deepseek"}
            for k in list(MODEL_MAP.keys()) + ["deepseek-v4-pro", "deepseek-v4-flash"]
        ],
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "model": DEEPSEEK_MODEL, "api": DEEPSEEK_BASE_URL}


# ═══════════════════════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import asyncio
    import uvicorn

    if not DEEPSEEK_API_KEY:
        print("=" * 60)
        print("ERROR: DEEPSEEK_API_KEY environment variable is required!")
        print("Usage: DEEPSEEK_API_KEY=sk-xxx python codex2deepseek.py")
        print("=" * 60)
        exit(1)

    print("=" * 60)
    print("  Codex -> DeepSeek Proxy")
    print(f"  Listening:  http://0.0.0.0:{PROXY_PORT}")
    print(f"  DeepSeek:   {DEEPSEEK_BASE_URL}")
    print(f"  Model:      {DEEPSEEK_MODEL}")
    print(f"  API Key:    {DEEPSEEK_API_KEY[:8]}...")
    if VISION_API_KEY:
        print(f"  Vision:     {VISION_MODEL} @ {VISION_BASE_URL}")
        print(f"  Vision Key: {VISION_API_KEY[:8]}...")
    else:
        print(f"  Vision:     {VISION_MODEL} @ {VISION_BASE_URL} (复用 DeepSeek Key)")
    print()
    print("  Codex CLI config (~/.codex/config.toml):")
    print('  model_provider = "deepseek"')
    print('  model = "gpt-5.5"')
    print()
    print("  [model_providers.deepseek]")
    print('  name = "deepseek"')
    print('  wire_api = "responses"')
    print('  requires_openai_auth = false')
    print(f'  base_url = "http://localhost:{PROXY_PORT}/v1"')
    print('  env_key = "DEEPSEEK_API_KEY"')
    print(f'  stream_idle_timeout_ms = 300000')
    print("=" * 60)

    # 使用 config 启动，确保 Windows SelectorEventLoop 生效
    config = uvicorn.Config(app, host="0.0.0.0", port=PROXY_PORT, log_level="info", loop="asyncio")
    server = uvicorn.Server(config)

    # Windows: 设置事件循环异常处理器，静默 ConnectionResetError
    if sys.platform == "win32":
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        def _suppress_connection_reset(loop, context):
            exc = context.get("exception")
            if isinstance(exc, ConnectionResetError):
                return
            if exc and "10054" in str(exc):
                return
            loop.default_exception_handler(context)

        loop.set_exception_handler(_suppress_connection_reset)
        log.info("Windows: SelectorEventLoop + ConnectionReset 抑制已启用")

    asyncio.run(server.serve())





