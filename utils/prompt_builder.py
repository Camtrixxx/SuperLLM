from typing import List

from config.model_config import SYSTEM_PROMPT


def build_prompt(messages: List[dict]) -> str:
    lines = [f"System: {SYSTEM_PROMPT}"]

    for msg in messages:
        role = msg["role"].strip().lower()
        content = msg["content"].strip()

        if role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        elif role == "system":
            lines.append(f"System: {content}")

    lines.append("Assistant:")
    return "\n".join(lines)