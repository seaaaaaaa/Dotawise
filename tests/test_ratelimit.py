from dotawise.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def make(limits, history=()):
    clk = FakeClock()
    rl = RateLimiter(limits=limits, fraction=0.9, history=history, clock=clk, sleep=clk.sleep)
    return rl, clk


def test_caps_are_90_percent():
    rl, _ = make({"second": (1.0, 8), "minute": (60.0, 150), "hour": (3600, 1500)})
    assert rl.windows["second"][1] == 7
    assert rl.windows["minute"][1] == 135
    assert rl.windows["hour"][1] == 1350


def test_never_exceeds_any_window():
    limits = {"second": (1.0, 8), "minute": (60.0, 150)}
    rl, clk = make(limits)
    stamps = []
    for _ in range(400):
        rl.acquire()
        stamps.append(clk.t)
    for span, cap in [(1.0, 7), (60.0, 135)]:
        for i, t in enumerate(stamps):
            in_window = sum(1 for u in stamps[i:] if u - t < span)
            assert in_window <= cap


def test_history_survives_restart():
    limits = {"hour": (3600.0, 10)}
    clk = FakeClock()
    history = [clk.t - 100 + i for i in range(9)]  # 9 calls in the last 100 s; cap is 9
    rl = RateLimiter(limits=limits, history=history, clock=clk, sleep=clk.sleep)
    assert rl.wait_time() > 3000  # must wait for the oldest to expire


def test_server_headers_trigger_pause():
    rl, clk = make({"minute": (60.0, 150)})
    rl.observe_headers({"X-RateLimit-Remaining-Minute": "10"})  # < 10% of 150
    assert rl.wait_time() >= 59
    rl2, _ = make({"minute": (60.0, 150)})
    rl2.observe_headers({"x-ratelimit-remaining-minute": "100"})
    assert rl2.wait_time() == 0
