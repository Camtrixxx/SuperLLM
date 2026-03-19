from manager.engine_manager import EngineManager
from service.session_manager import SessionManager
from utils.prompt_builder import build_prompt


class ChatService:
    def __init__(self):
        self.engine = EngineManager.get_engine()
        self.session_manager = SessionManager()

    async def stream_chat_async(self, session_id: str, message: str):
        history = list(self.session_manager.get_history(session_id))

        history.append({
            "role": "user",
            "content": message
        })

        prompt = build_prompt(history)
        full_response = ""

        try:
            async for delta in self.engine.stream_generate(prompt):
                full_response += delta
                print(delta, end="", flush=True)

            print()

            history.append({
                "role": "assistant",
                "content": full_response
            })
            self.session_manager.set_history(session_id, history)

        except Exception as e:
            print(f"\n[ERROR] 生成失败: {e}")