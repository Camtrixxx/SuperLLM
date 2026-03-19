from typing import AsyncGenerator

from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
from vllm.utils import random_uuid
from vllm.sampling_params import RequestOutputKind

from config.model_config import (
    MODEL_PATH,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    TEMPERATURE,
    TOP_P,
    MAX_TOKENS,
)


class VLLMEngine:
    def __init__(self) -> None:
        engine_args = AsyncEngineArgs(
            model=MODEL_PATH,
            trust_remote_code=True,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_model_len=MAX_MODEL_LEN,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

    def _build_sampling_params(self) -> SamplingParams:
        return SamplingParams(
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            output_kind=RequestOutputKind.DELTA,
        )

    async def generate(self, prompt: str) -> str:
        request_id = random_uuid()
        sampling_params = self._build_sampling_params()

        final_text_parts = []

        async for output in self.engine.generate(prompt, sampling_params, request_id):
            if not output.outputs:
                continue

            delta = output.outputs[0].text
            if delta:
                final_text_parts.append(delta)

            if output.finished:
                break

        return "".join(final_text_parts)

    async def stream_generate(self, prompt: str) -> AsyncGenerator[str, None]:
        request_id = random_uuid()
        sampling_params = self._build_sampling_params()

        async for output in self.engine.generate(prompt, sampling_params, request_id):
            if not output.outputs:
                continue

            delta = output.outputs[0].text
            if delta:
                yield delta

            if output.finished:
                break