import re

from dotawise.crawl import connect
from dotawise.enrich import enrich_query, iter_enriched, run, todo
from dotawise.stratz import ComplexityError


class FakeClient:
    """Answers aliased match(id:) queries; can reject big batches as too complex."""

    def __init__(self, max_batch: int = 10, missing: frozenset[int] = frozenset()):
        self.max_batch = max_batch
        self.missing = missing
        self.calls = 0

    def query(self, q, variables=None):
        ids = [int(x) for x in re.findall(r"match\(id: (\d+)\)", q)]
        if len(ids) > self.max_batch:
            raise ComplexityError("query too complex")
        self.calls += 1
        return {f"m{i}": None if mid in self.missing else {"id": mid} for i, mid in enumerate(ids)}


def test_query_aliases():
    q = enrich_query("fragment E on MatchType { id }", [5, 6])
    assert "m0: match(id: 5)" in q and "m1: match(id: 6)" in q and "fragment E" in q


def test_resumable_dedup_and_missing(tmp_path):
    con = connect(tmp_path / "s.sqlite")
    ids = list(range(100, 125)) + [100, 101]  # duplicates ignored
    c = FakeClient(missing=frozenset({103}))
    s1 = run(c, con, "inventory", ids, max_calls=2, raw_root=tmp_path)
    assert s1["calls"] == 2 and s1["done"] + s1["missing"] == 20 and s1["missing"] == 1
    assert len(todo(con, "inventory", ids)) == 5
    s2 = run(c, con, "inventory", ids, raw_root=tmp_path)
    assert s2["calls"] == 1 and s2["remaining"] == 0
    assert todo(con, "inventory", ids) == []
    got = sorted(m["id"] for m in iter_enriched("inventory", raw_root=tmp_path))
    assert got == [i for i in range(100, 125) if i != 103]
    assert not list((tmp_path / "enrich_inventory").glob("*.tmp"))


def test_halves_batch_on_complexity(tmp_path):
    con = connect(tmp_path / "s.sqlite")
    c = FakeClient(max_batch=4)
    s = run(c, con, "inventory", list(range(1, 13)), raw_root=tmp_path)
    assert s["done"] == 12 and c.calls == 6  # 10 and 5 rejected, then six batches of 2
