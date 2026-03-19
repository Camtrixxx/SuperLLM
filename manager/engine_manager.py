from engine.vllm_engine import VLLMEngine


class EngineManager:
    _engine: VLLMEngine | None = None

    @classmethod
    def get_engine(cls) -> VLLMEngine:
        if cls._engine is None:
            print("Initializing vLLM engine...")
            cls._engine = VLLMEngine()
        return cls._engine