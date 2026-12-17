import logging

import pytest

from dotawise.ratelimit import RateLimiter
from dotawise.stratz import (
    ComplexityError,
    MissingTokenError,
    StratzClient,
    StratzError,
    detail_query,
)

SECRET = "tok_SUPER_SECRET_123"


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body if body is not None else {"data": {}}
        self.headers = headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers: dict[str, str] = {}
        self.posts = 0

    def post(self, url, data, timeout):
        self.posts += 1
        return self.responses.pop(0)


def client(responses, sleeps=None):
    rl = RateLimiter(limits={"second": (1.0, 1000)}, sleep=lambda s: None)
    sess = FakeSession(responses)
    c = StratzClient(
        rl,
        token=SECRET,
        session=sess,
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )
    return c, sess


def test_missing_token(monkeypatch):
    monkeypatch.delenv("STRATZ_TOKEN", raising=False)
    with pytest.raises(MissingTokenError):
        StratzClient(RateLimiter())


def test_backs_off_on_429_and_honours_retry_after():
    sleeps: list[float] = []
    c, sess = client(
        [Resp(429, headers={"Retry-After": "7"}), Resp(429), Resp(200, {"data": {"x": 1}})],
        sleeps,
    )
    assert c.query("{x}") == {"x": 1}
    assert sess.posts == 3
    assert sleeps[0] == 7.0 and sleeps[1] >= 5


def test_complexity_error_is_typed():
    c, _ = client([Resp(200, {"errors": [{"message": "Query is too complex to execute"}]})])
    with pytest.raises(ComplexityError):
        c.query("{x}")


def test_token_never_in_repr_errors_or_logs(caplog):
    caplog.set_level(logging.DEBUG)
    c, _ = client([Resp(401)] + [Resp(500)] * 10)
    assert SECRET not in repr(c)
    with pytest.raises(StratzError) as e:
        c.query("{x}")
    assert SECRET not in str(e.value)
    c2, _ = client([Resp(500)] * 10)
    with pytest.raises(StratzError) as e2:
        c2.query("{x}")
    assert SECRET not in str(e2.value)
    assert SECRET not in caplog.text


def test_detail_query_aliases():
    q = detail_query([11, 22, 33])
    assert "m0: match(id: 11)" in q and "m2: match(id: 33)" in q
    assert q.count("...D") == 3
