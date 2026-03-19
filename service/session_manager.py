from typing import Dict, List


class SessionManager:
    _instance = None
    _sessions: Dict[str, List[dict]] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SessionManager, cls).__new__(cls)
        return cls._instance

    def get_history(self, session_id: str) -> List[dict]:
        return self._sessions.get(session_id, []).copy()

    def set_history(self, session_id: str, history: List[dict]) -> None:
        self._sessions[session_id] = history.copy()

    def append_message(self, session_id: str, role: str, content: str) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append({"role": role, "content": content})

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)