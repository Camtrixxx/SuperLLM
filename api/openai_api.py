import json
import time
import uuid
from typing import AsyncGenerator, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from config.model_config import MODEL_NAME
from schemas.openai_schema import (
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    Usage,
)
from service.chat_service import ChatService

router = APIRouter()
chat_service = ChatService()


def _extract_last_user_message(messages: List[Message]) -> str:
    """
    从 messages 中提取最后一条 user 消息内容。
    当前版本仍沿用服务端 session 管理历史，所以这里只取本轮用户输入。
    """
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content.strip()
    return ""


def _build_session_id(session_id: str | None) -> str:
    """
    避免默认使用 'default' 导致不同请求串会话。
    """
    if session_id and session_id.strip():
        return session_id.strip()
    return f"anonymous-{uuid.uuid4().hex}"


@router.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    user_message = _extract_last_user_message(req.messages)
    session_id = _build_session_id(req.session_id)

    if not user_message:
        raise HTTPException(status_code=400, detail="messages 中缺少有效的 user 消息")

    if not req.stream:
        try:
            response_text = await chat_service.chat(session_id, user_message)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"模型生成失败: {str(e)}") from e

        resp = ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex}",
            created=int(time.time()),
            model=MODEL_NAME,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionChoiceMessage(
                        role="assistant",
                        content=response_text,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            ),
        )
        return JSONResponse(content=resp.model_dump())

    async def event_generator() -> AsyncGenerator[str, None]:
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        created_ts = int(time.time())

        # 首包先发 assistant role，更接近 OpenAI 流式格式
        first_chunk = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

        try:
            async for delta in chat_service.stream_chat(session_id, user_message):
                chunk = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": delta},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            end_chunk = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        except Exception as e:
            error_chunk = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": f"\n[ERROR] 模型流式生成失败: {str(e)}"},
                        "finish_reason": "stop",
                    }
                ],
            }
            yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/v1/sessions/{session_id}/clear")
async def clear_session(session_id: str):
    if not session_id.strip():
        raise HTTPException(status_code=400, detail="session_id 不能为空")

    chat_service.clear_session(session_id)
    return {"message": f"session '{session_id}' cleared"}