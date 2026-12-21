from dataclasses import dataclass
import dataclasses
import datetime
import json
import sys
from typing import Any, Callable
import uuid
from datetime import datetime, timezone

from src.models import StopReason, _json_default
import logging

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("ai_agent")

@dataclass
class TicketOrchestratorLog:
    timestamp: str
    level: str
    run_id: uuid.UUID
    event: str
    infos: dict[str, str] | None = None

    def __init__(self, level: str, run_id: uuid.UUID, event: str, infos: Any = None):
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.level = level
        self.run_id = str(run_id)
        self.event = event
        self.infos = infos
        pass

    def to_dict(self):
        return dataclasses.asdict(self)

class TicketOrchestratorLogger:
    run_id: uuid.UUID
    logs: list[TicketOrchestratorLog]

    def __init__(self):
        self.logs = []
        pass

    def _log(self, level: str, event: str, infos: Any = None):
        log = TicketOrchestratorLog(level, self.run_id, event, infos)
        self.logs.append(log)
        log_fnc: dict[str, Callable] = {
            "INFO": logger.info,
            "DEBUG": logger.debug,
            "WARNING": logger.warning,
            "ERROR": logger.error
        }

        if (level in log_fnc):
            log_fnc[level](json.dumps(log.to_dict()))

    def agent_started(self):
        self.run_id = uuid.uuid4()

        self._log("INFO", "agent_started")
        pass

    def llm_started(self, call_nb: int):
        self._log("INFO", "llm_started", {
            "call_nb": call_nb
        })
        pass

    def llm_completed(self, call_nb: int, duration_ms: int, tokens: int):
        self._log("INFO", "llm_completed", {
            "call_nb": call_nb,
            "duration_ms": duration_ms,
            "tokens": tokens
        })
        pass

    def tool_started(self, tool_name: str):
        self._log("INFO", "tool_started", {
            "tool_name": tool_name
        })
        pass

    def tool_completed(self, tool_name: str, duration_ms: int):
        self._log("INFO", "tool_completed", {
            "tool_name": tool_name,
            "duration_ms": duration_ms,
        })
        pass

    def agent_completed(self, final_count: Any):
        self._log("INFO", "agent_completed", {
            "final_count": final_count,
        })
        pass

    def agent_stopped(self, stop_reason: StopReason, final_count: Any):
        self._log("INFO", "agent_stopped", {
            "stop_reason": stop_reason,
            "final_count": final_count
        })
        pass

    def to_json(self):
        d = []
        for log in self.logs:
            d.append(log.to_dict())

        return json.dumps(d, ensure_ascii=False, indent=4, default=_json_default)