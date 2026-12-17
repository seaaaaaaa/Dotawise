"""Multi-window rate limiter that keeps STRATZ usage under 90% of every limit.

Two independent safeguards:
1. Our own sliding windows (second/minute/hour/day) at 90% of each limit. Call timestamps are
   persisted (via the `on_call` callback / `history` argument), so restarts don't reset the
   hour and day budgets.
2. The server's x-ratelimit-remaining-* headers: if any window has less than 10% left (e.g.
   because another process used the same token), we pause.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping

from .config import LIMIT_FRACTION, STRATZ_LIMITS


class RateLimiter:
    def __init__(
        self,
        limits: Mapping[str, tuple[float, int]] = STRATZ_LIMITS,
        fraction: float = LIMIT_FRACTION,
        history: Iterable[float] = (),
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        on_call: Callable[[float], None] | None = None,
    ) -> None:
        self.windows = {
            name: (span, max(1, int(limit * fraction))) for name, (span, limit) in limits.items()
        }
        self.raw_limits = dict(limits)
        self.fraction = fraction
        self.clock = clock
        self.sleep = sleep
        self.on_call = on_call
        longest = max(span for span, _ in self.windows.values())
        now = clock()
        self.stamps: deque[float] = deque(sorted(t for t in history if now - t < longest))
        self.server_pause_until = 0.0

    def _count_since(self, since: float) -> tuple[int, float | None]:
        """Number of stamps newer than `since`, and the oldest such stamp."""
        n, oldest = 0, None
        for t in reversed(self.stamps):
            if t <= since:
                break
            n += 1
            oldest = t
        return n, oldest

    def wait_time(self) -> float:
        now = self.clock()
        longest = max(span for span, _ in self.windows.values())
        while self.stamps and now - self.stamps[0] >= longest:
            self.stamps.popleft()
        wait = max(0.0, self.server_pause_until - now)
        for span, cap in self.windows.values():
            n, _ = self._count_since(now - span)
            if n >= cap:
                # The (n - cap + 1)-th oldest stamp inside the window must expire first.
                inside = [t for t in self.stamps if t > now - span]
                expire_at = inside[n - cap] + span
                wait = max(wait, expire_at - now)
        return wait

    def acquire(self) -> None:
        while (w := self.wait_time()) > 0:
            self.sleep(w + 0.01)
        t = self.clock()
        self.stamps.append(t)
        if self.on_call:
            self.on_call(t)

    def observe_headers(self, headers: Mapping[str, str]) -> None:
        """Pause if the server says any window is below 10% remaining."""
        h = {k.lower(): v for k, v in headers.items()}
        pauses = {"second": 1.0, "minute": 60.0, "hour": 300.0, "day": 1800.0}
        for name, (_, limit) in self.raw_limits.items():
            rem = h.get(f"x-ratelimit-remaining-{name}")
            if rem is None or not rem.lstrip("-").isdigit():
                continue
            if int(rem) <= limit * (1 - self.fraction):
                self.server_pause_until = max(self.server_pause_until, self.clock() + pauses[name])

    def used(self, name: str) -> int:
        span, _ = self.windows[name]
        return self._count_since(self.clock() - span)[0]
