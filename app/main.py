"""代码对话 Agent 的 FastAPI 后端。"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Literal, Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel, Field


# 加载 `.env`，让本地开发可以直接用环境变量配置。
load_dotenv()


# 系统提示词放在入口文件里，方便快速审查 Agent 的默认行为。
SYSTEM_PROMPT = """You are a senior coding assistant.
Help the user plan, implement, and explain software clearly.
Prefer practical code, concrete steps, and honest assumptions.
When you provide code, make it runnable and easy to adapt.
"""


def env(name: str, fallback: str = "") -> str:
    """读取环境变量，并提供安全的字符串兜底。"""
    return os.getenv(name, fallback).strip()


def normalize_base_url(api_url: str) -> str:
    """兼容 base_url 或完整 endpoint，最终返回 SDK 需要的 base_url。"""
    url = api_url.strip().rstrip("/")
    if not url:
        raise ValueError("API URL is required.")
    if url.endswith("/chat/completions"):
        return url[: -len("/chat/completions")]
    if url.endswith("/responses"):
        return url[: -len("/responses")]
    return url


def usage_to_dict(usage: object) -> Optional[dict]:
    """把 SDK 的 usage 对象转成普通 dict，便于 JSON 返回。"""
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if hasattr(usage, "dict"):
        return usage.dict()
    return None


@dataclass
class RunState:
    """保存一次模型流式生成的全部状态，支持前端按 eventId 断点续流。"""

    id: str
    events: list[dict] = field(default_factory=list)
    status: Literal["running", "paused", "done", "error", "cancelled"] = "running"
    next_event_id: int = 1
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel_requested: bool = False
    condition: threading.Condition = field(default_factory=threading.Condition)

    def append_event(self, payload: dict) -> None:
        """追加一条 SSE 事件，并唤醒所有正在订阅这个 run 的连接。"""
        with self.condition:
            event = {
                "id": self.next_event_id,
                "payload": {
                    **payload,
                    "runId": self.id,
                    "eventId": self.next_event_id,
                },
            }
            self.events.append(event)
            self.next_event_id += 1
            self.updated_at = time.time()
            self.condition.notify_all()

    def mark_status(self, status: Literal["running", "paused", "done", "error", "cancelled"]) -> None:
        """更新 run 状态，并唤醒订阅端重新检查是否结束。"""
        with self.condition:
            self.status = status
            self.updated_at = time.time()
            self.condition.notify_all()

    @property
    def finished(self) -> bool:
        """当前 run 是否已经不会再产生新事件。"""
        return self.status in {"done", "error", "cancelled"}


class Message(BaseModel):
    """前端传来的单条对话消息。"""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """Vue 前端调用后端时使用的请求体。"""

    credential_mode: Literal["server", "user"] = Field(default="server", alias="credentialMode")
    api_url: Optional[str] = Field(default=None, alias="apiUrl")
    api_key: Optional[str] = Field(default=None, alias="apiKey")
    model: Optional[str] = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    messages: list[Message]


class ChatResponse(BaseModel):
    """非流式接口返回给前端的响应体。"""

    ok: bool = True
    content: str
    model: str
    usage: Optional[dict] = None


# 启动时解析默认值，确保运行时行为稳定。
DEFAULT_API_URL = env(
    "AGENT_DEFAULT_API_URL",
    "https://ws-jnefwues8byo66qg.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)
DEFAULT_API_KEY = env("AGENT_DEFAULT_API_KEY")
DEFAULT_MODEL = env("AGENT_DEFAULT_MODEL", "qwen-plus")
DEFAULT_CORS_ORIGIN = env("AGENT_CORS_ORIGIN", "http://127.0.0.1:5173")


# MVP 阶段用内存保存流式事件；生产环境建议替换成 Redis，避免服务重启丢失续流状态。
RUNS: dict[str, RunState] = {}
RUNS_LOCK = threading.Lock()
MAX_RUNS = 40
RUN_TTL_SECONDS = 30 * 60


# 创建 FastAPI 应用，并保留轻量元信息。
app = FastAPI(title="Code Agent Backend", version="1.0.0")


# 开发环境允许 Vue dev server 跨域访问后端。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[DEFAULT_CORS_ORIGIN, "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Run-Id"],
)


@app.get("/")
def root() -> dict:
    """根路径用于部署后快速确认 FastAPI 已经被 Vercel 正确加载。"""
    return {
        "ok": True,
        "service": "backend-python",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    """健康检查接口，用来确认后端是否已经启动。"""
    return {"ok": True, "service": "backend-python"}


def resolve_provider_config(payload: ChatRequest) -> tuple[str, str, str]:
    """根据密钥模式选择模型服务配置。"""
    model = (payload.model or DEFAULT_MODEL).strip()

    if payload.credential_mode == "server":
        # 平台 Key 模式忽略前端传来的 Key/URL，只信任后端环境变量。
        api_key = DEFAULT_API_KEY
        api_url = DEFAULT_API_URL
    else:
        # 用户 Key 模式才读取前端输入，后端不落库、不打印。
        api_key = (payload.api_key or "").strip()
        api_url = (payload.api_url or "").strip()

    return api_key, normalize_base_url(api_url), model


def prepare_chat(payload: ChatRequest) -> tuple[str, str, str, list[dict]]:
    """校验请求并组装上游模型需要的 messages。"""
    try:
        api_key, api_url, model = resolve_provider_config(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 本地配置不完整时尽早失败，避免把模糊错误传给模型服务。
    if not api_key:
        if payload.credential_mode == "server":
            raise HTTPException(status_code=400, detail="后端平台 Key 未配置，请设置 AGENT_DEFAULT_API_KEY。")
        raise HTTPException(status_code=400, detail="用户 API Key 不能为空。")
    if not model:
        raise HTTPException(status_code=400, detail="Missing model name.")
    if not payload.messages:
        raise HTTPException(status_code=400, detail="At least one message is required.")

    # 后端统一注入 system prompt，前端只关心真实聊天消息。
    upstream_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    upstream_messages.extend(message.model_dump() for message in payload.messages[-16:])
    return api_key, api_url, model, upstream_messages


def format_provider_error(exc: Exception, api_url: str, model: str) -> tuple[int, dict]:
    """把 OpenAI SDK 异常整理成前端更容易展示的结构。"""
    status = getattr(exc, "status_code", 502)
    body = getattr(exc, "body", None)
    body_text = json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else str(exc)
    detail = {
        "message": body_text,
        "model": model,
        "base_url": api_url,
        "upstream": f"{api_url}/chat/completions",
    }
    return status, detail


def sse_event(payload: dict, event_id: Optional[int] = None) -> str:
    """把普通 dict 包装成浏览器可读取的 SSE 数据帧。"""
    event_name = payload.get("type", "message")
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event_name}")
    lines.append(f"data: {json.dumps(payload, ensure_ascii=False)}")
    return "\n".join(lines) + "\n\n"


def cleanup_runs() -> None:
    """清理过旧的 run，避免长期开发时内存无限增长。"""
    now = time.time()
    with RUNS_LOCK:
        ordered_runs = sorted(RUNS.values(), key=lambda item: item.updated_at, reverse=True)
        keep_ids = {item.id for item in ordered_runs[:MAX_RUNS]}
        expired_ids = [
            run_id
            for run_id, run in RUNS.items()
            if run_id not in keep_ids or (run.finished and now - run.updated_at > RUN_TTL_SECONDS)
        ]
        for run_id in expired_ids:
            RUNS.pop(run_id, None)


def create_run() -> RunState:
    """创建新的流式 run，并放入全局内存仓储。"""
    cleanup_runs()
    run = RunState(id=f"run-{uuid4().hex}")
    with RUNS_LOCK:
        RUNS[run.id] = run
    return run


def get_run(run_id: str) -> RunState:
    """按 runId 获取流状态，不存在时返回 404。"""
    with RUNS_LOCK:
        run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return run


def stream_cached_events(run: RunState, last_event_id: int = 0):
    """把 run 中 eventId 大于 last_event_id 的事件持续推给前端。"""
    cursor = max(0, last_event_id)

    while True:
        with run.condition:
            # 没有新事件且上游还在生成时，等待后台线程继续写入。
            while not run.finished and not any(event["id"] > cursor for event in run.events):
                run.condition.wait(timeout=1)

            events = [event for event in run.events if event["id"] > cursor]
            finished = run.finished and not events

        if finished:
            break

        for event in events:
            cursor = event["id"]
            yield sse_event(event["payload"], event["id"])

        if run.finished and cursor >= run.next_event_id - 1:
            break


def generate_run_events(run: RunState, client: OpenAI, payload: ChatRequest, model: str, upstream_messages: list[dict], api_url: str) -> None:
    """后台读取上游模型流，并把每个片段写入 run 缓存。"""
    current_model = model
    final_usage = None
    upstream_stream = None

    try:
        run.append_event({"type": "start", "model": model})
        upstream_stream = client.chat.completions.create(
            model=model,
            messages=upstream_messages,
            temperature=payload.temperature,
            stream=True,
            stream_options={"include_usage": True},
        )

        for chunk in upstream_stream:
            if run.cancel_requested:
                run.append_event({"type": "done", "model": current_model, "usage": final_usage})
                run.mark_status("cancelled")
                break

            if getattr(chunk, "model", None):
                current_model = chunk.model

            if getattr(chunk, "usage", None):
                final_usage = usage_to_dict(chunk.usage)
                run.append_event({"type": "usage", "usage": final_usage, "model": current_model})
                continue

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content:
                run.append_event({"type": "delta", "content": content})

        if not run.cancel_requested:
            run.append_event({"type": "done", "model": current_model, "usage": final_usage})
            run.mark_status("done")
    except Exception as exc:  # noqa: BLE001 - 后台线程需要把错误写成 SSE 事件给前端读取。
        _, detail = format_provider_error(exc, api_url, model)
        run.append_event({"type": "error", "detail": detail})
        run.mark_status("error")
    finally:
        if upstream_stream and hasattr(upstream_stream, "close"):
            upstream_stream.close()


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """非流式接口，保留给简单调试或兼容使用。"""
    api_key, api_url, model, upstream_messages = prepare_chat(payload)

    # 使用官方 SDK，保持和百炼/OpenAI-compatible 文档一致。
    client = OpenAI(api_key=api_key, base_url=api_url)

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=upstream_messages,
            temperature=payload.temperature,
            stream=False,
        )
    except Exception as exc:  # noqa: BLE001 - 这里需要透传上游错误，便于定位配置问题。
        status, detail = format_provider_error(exc, api_url, model)
        raise HTTPException(status_code=status, detail=detail) from exc

    # 返回模型文本和 token 使用量，前端用于展示状态。
    return ChatResponse(
        content=completion.choices[0].message.content or "",
        model=completion.model or model,
        usage=usage_to_dict(completion.usage),
    )


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    """流式接口，让前端像 Codex 一样逐字显示模型输出。"""
    api_key, api_url, model, upstream_messages = prepare_chat(payload)
    client = OpenAI(api_key=api_key, base_url=api_url)
    run = create_run()

    # 上游模型读取放到后台线程里，这样浏览器暂停/断开后，后端仍能继续缓存事件。
    thread = threading.Thread(
        target=generate_run_events,
        args=(run, client, payload, model, upstream_messages, api_url),
        daemon=True,
    )
    thread.start()

    return StreamingResponse(
        stream_cached_events(run),
        media_type="text/event-stream",
        headers={"X-Run-Id": run.id},
    )


@app.get("/api/chat/stream/resume")
def chat_stream_resume(
    run_id: str = Query(alias="runId"),
    last_event_id: int = Query(default=0, alias="lastEventId"),
) -> StreamingResponse:
    """根据 runId 和 lastEventId 继续订阅缓存事件。"""
    run = get_run(run_id)
    if run.status == "paused":
        run.mark_status("running")
    return StreamingResponse(
        stream_cached_events(run, last_event_id),
        media_type="text/event-stream",
        headers={"X-Run-Id": run.id},
    )


@app.post("/api/chat/runs/{run_id}/pause")
def pause_run(run_id: str) -> dict:
    """标记 run 进入暂停态；后台仍会继续缓存模型输出，等待前端续流。"""
    run = get_run(run_id)
    if not run.finished:
        run.mark_status("paused")
    return {"ok": True, "runId": run.id, "status": run.status}


@app.post("/api/chat/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> dict:
    """取消 run；主要用于后续扩展“停止生成”按钮。"""
    run = get_run(run_id)
    run.cancel_requested = True
    if not run.finished:
        run.mark_status("cancelled")
    return {"ok": True, "runId": run.id, "status": run.status}
