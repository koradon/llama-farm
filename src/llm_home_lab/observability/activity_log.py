from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

DEFAULT_ACTIVITY_BUFFER_SIZE = 500
MAX_ACTIVITY_AGE_S = 31_536_000

ActivityStatus = Literal["completed", "failed", "loading"]


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    at: datetime
    model: str
    node: str | None
    duration_ms: float
    status: ActivityStatus
    client: str

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["at"] = self.at.isoformat()
        payload["duration_ms"] = round(self.duration_ms, 2)
        return payload


def client_label_from_headers(
    *,
    x_client: str | None,
    user_agent: str | None,
) -> str:
    if x_client and x_client.strip():
        return x_client.strip()[:128]
    if not user_agent or not user_agent.strip():
        return "unknown"
    token = user_agent.strip().split()[0]
    if "/" in token:
        return token.split("/", 1)[0][:128]
    return token[:128]


class ActivityLog:
    """Bounded in-memory ring of recent chat-completion outcomes."""

    def __init__(self, *, max_entries: int = DEFAULT_ACTIVITY_BUFFER_SIZE) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: deque[ActivityRecord] = deque(maxlen=max_entries)

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def record(
        self,
        *,
        at: datetime,
        model: str,
        node: str | None,
        duration_ms: float,
        status: ActivityStatus,
        client: str,
    ) -> None:
        self._entries.append(
            ActivityRecord(
                at=at,
                model=model,
                node=node,
                duration_ms=duration_ms,
                status=status,
                client=client,
            )
        )

    def recent(
        self,
        *,
        limit: int,
        model: str | None = None,
        client: str | None = None,
        max_age: timedelta | None = None,
        at: datetime | None = None,
    ) -> list[ActivityRecord]:
        if limit <= 0:
            return []
        limit = min(limit, self._max_entries)
        now = at or datetime.now(UTC)
        cutoff = now - max_age if max_age is not None else None

        selected: list[ActivityRecord] = []
        for entry in reversed(self._entries):
            if cutoff is not None and entry.at < cutoff:
                continue
            if model is not None and entry.model != model:
                continue
            if client is not None and entry.client != client:
                continue
            selected.append(entry)
            if len(selected) >= limit:
                break
        return selected

    def snapshot(self) -> Iterable[ActivityRecord]:
        return tuple(self._entries)
