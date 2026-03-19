from typing import AsyncGenerator

from manager.engine_manager import EngineManager
from service.session_manager import SessionManager
from utils.prompt_builder import build_prompt


class ChatService:
    def __init__(self) -> None:
        self.engine = EngineManager.get_engine()
        self.session_manager = SessionManager()

    async def chat(self, session_id: str, message: str) -> str:
        old_history = list(self.session_manager.get_history(session_id))
        new_history = old_history + [{"role": "user", "content": message}]

        prompt = build_prompt(new_history)

        try:
            response = await self.engine.generate(prompt)
        except Exception as e:
            raise RuntimeError(f"模型生成失败: {e}") from e

        new_history.append({"role": "assistant", "content": response})
        self.session_manager.set_history(session_id, new_history)

        return response

    async def stream_chat(
        self,
        session_id: str,
        message: str,
    ) -> AsyncGenerator[str, None]:
        old_history = list(self.session_manager.get_history(session_id))
        new_history = old_history + [{"role": "user", "content": message}]

        prompt = build_prompt(new_history)
        full_response = ""

        try:
            async for delta in self.engine.stream_generate(prompt):
                full_response += delta
                yield delta
        except Exception as e:
            raise RuntimeError(f"模型流式生成失败: {e}") from e

        new_history.append({"role": "assistant", "content": full_response})
        self.session_manager.set_history(session_id, new_history)

    def clear_session(self, session_id: str) -> None:
        self.session_manager.clear(session_id)