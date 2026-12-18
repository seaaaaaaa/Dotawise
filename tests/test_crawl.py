import copy
import gzip
import json
from pathlib import Path

from dotawise.crawl import Crawler, add_players, connect, stats
from dotawise.filters import detail_reason, listing_reason, medal

FIX = Path(__file__).parent / "fixtures"


def full_match(mid: int, rank: int = 33, players: list[int] | None = None, **over) -> dict:
    """A detail response that passes every filter, built on a real STRATZ sample."""
    base = json.loads((FIX / "stratz_detail_partial.json").read_text())[0]
    m = copy.deepcopy(base)
    m.update(
        id=mid,
        rank=rank,
        gameVersionId=191,
        gameMode="ALL_PICK_RANKED",
        lobbyType="UNRANKED",
        durationSeconds=1900,
        didRadiantWin=True,
        startDateTime=1795000000 + mid,
    )
    ids = players or [mid * 100 + i for i in range(10)]
    for p, sid in zip(m["players"], ids, strict=True):
        p["steamAccountId"] = sid
        p["leaverStatus"] = "NONE"
    m.update(over)
    return m


class FakeStratz:
    """Each player has a few matches; match ids are deterministic so overlaps happen."""

    def __init__(self, per_player: int = 4, bad_every: int = 5):
        self.per_player = per_player
        self.bad_every = bad_every
        self.list_calls = 0
        self.detail_calls = 0
        self.detail_ids: list[int] = []

    def _mids(self, sid: int) -> list[int]:
        return [(sid * 7 + k) % 997 + 1 for k in range(self.per_player)]

    def list_player_matches(self, steam_ids):
        self.list_calls += 1
        out = []
        for sid in steam_ids:
            ms = []
            for mid in self._mids(sid):
                ms.append(
                    {
                        "id": mid,
                        "rank": 33 if mid % 3 else 55,
                        "gameVersionId": 191,
                        "lobbyType": "UNRANKED",
                        "gameMode": "ALL_PICK_RANKED" if mid % self.bad_every else "TURBO",
                        "startDateTime": 1795000000 + mid,
                        "durationSeconds": 1900,
                    }
                )
            out.append({"steamAccountId": sid, "matches": ms})
        return out

    def match_details(self, ids):
        self.detail_calls += 1
        assert len(ids) <= 10
        self.detail_ids += list(ids)
        return {i: full_match(i, players=[(i * 13 + k) % 5000 + 1 for k in range(10)]) for i in ids}


def test_medal_and_listing_filter():
    assert medal(32) == 3 and medal(45) == 4 and medal(None) is None and medal(0) is None
    ok = {"gameVersionId": 192, "gameMode": "ALL_PICK_RANKED", "lobbyType": "RANKED", "rank": 21}
    assert listing_reason(ok) is None
    assert listing_reason({**ok, "gameVersionId": 190}) == "patch"
    assert listing_reason({**ok, "gameMode": "THE_DIRETIDE"}).startswith("mode")
    assert listing_reason({**ok, "lobbyType": "COOP_VS_BOTS"}).startswith("lobby")
    assert listing_reason({**ok, "rank": 55}) == "bracket"


def test_listing_filter_on_real_sample():
    players = json.loads((FIX / "stratz_listing.json").read_text())
    ms = [m for p in players for m in p["matches"]]
    kept = [m for m in ms if listing_reason(m) is None]
    assert 0 < len(kept) < len(ms)  # sample holds Legend (5x) matches that must be dropped
    assert all(medal(m["rank"]) in {1, 2, 3, 4} for m in kept)


def test_detail_filter():
    assert detail_reason(full_match(1)) is None
    assert detail_reason(None) == "missing"
    assert detail_reason(full_match(1, durationSeconds=600)) == "short"
    m = full_match(1)
    m["players"][3]["leaverStatus"] = "ABANDONED"
    assert detail_reason(m) == "leaver"
    m = full_match(1)
    m["players"][3]["leaverStatus"] = "DISCONNECTED"  # reconnected: allowed
    assert detail_reason(m) is None
    m = full_match(1)
    m["players"][0]["stats"] = None
    assert detail_reason(m) == "unparsed_player"


def test_crawl_dedup_resume_and_target(tmp_path):
    db = tmp_path / "s.sqlite"
    con = connect(db)
    add_players(con, [1, 2, 3, 4, 5, 6], depth=0, via_match=999, priority=0)
    fake = FakeStratz()
    cr = Crawler(fake, con, raw_dir=tmp_path / "raw", yield_window=1000)
    assert cr.run(target=60, max_calls=4) == "max_calls"
    s1 = stats(con)
    con.close()

    # Resume from disk with a fresh connection and crawler.
    con = connect(db)
    cr = Crawler(fake, con, raw_dir=tmp_path / "raw", yield_window=1000)
    assert cr.run(target=60) == "target"
    s2 = stats(con)
    assert s2.kept >= 60 and s1.kept < 60
    # No match is ever fetched twice, and every kept match has provenance.
    assert len(fake.detail_ids) == len(set(fake.detail_ids))
    n_noprov = con.execute(
        "SELECT COUNT(*) FROM matches WHERE found_via_player IS NULL"
    ).fetchone()[0]
    assert n_noprov == 0
    # Filtered-out modes/brackets were never detail-fetched.
    bad = con.execute(
        "SELECT COUNT(*) FROM matches WHERE status='skipped' AND fetched_at IS NOT NULL"
    ).fetchone()[0]
    assert bad == 0
    # Raw batches exist and hold what was fetched.
    files = list((tmp_path / "raw").glob("*.json.gz"))
    n_raw = 0
    for f in files:
        with gzip.open(f, "rt") as fh:
            n_raw += len(json.load(fh)["matches"])
    assert n_raw == len(fake.detail_ids)


def test_crusader_players_listed_first(tmp_path):
    con = connect(tmp_path / "s.sqlite")
    add_players(con, [10, 11], depth=1, via_match=1, priority=1)
    add_players(con, [12], depth=1, via_match=2, priority=0)
    add_players(con, [10], depth=1, via_match=3, priority=0)  # upgrade
    order = [
        r[0] for r in con.execute("SELECT steam_id FROM players ORDER BY priority, depth, added_at")
    ]
    assert order[:2] == [10, 12] or order[:2] == [12, 10]
    assert order[-1] == 11


def test_low_yield_and_exhausted_stops(tmp_path):
    con = connect(tmp_path / "s.sqlite")
    add_players(con, list(range(1, 200)), depth=0, via_match=1)
    fake = FakeStratz(per_player=1, bad_every=1)  # every match is TURBO -> yield 0
    cr = Crawler(fake, con, raw_dir=tmp_path / "raw", yield_window=5, min_yield=1)
    assert cr.run(target=10) == "low_yield"
    assert fake.list_calls == 5

    con2 = connect(tmp_path / "t.sqlite")
    cr2 = Crawler(FakeStratz(), con2, raw_dir=tmp_path / "raw2")
    assert cr2.run(target=10) == "exhausted"  # no seed players at all


def test_build_tables_prefers_parsed_and_keeps_my_games(tmp_path):
    """Unparsed STRATZ copies never shadow a parse; my games skip the bracket filter."""
    import copy
    import gzip
    import json

    import polars as pl

    from dotawise.tables import build_tables

    with gzip.open(FIX / "both_9101296315_stratz.json.gz", "rt") as fh:
        parsed = json.load(fh)
    me = parsed["players"][0]["steamAccountId"] or 123
    parsed["players"][0]["steamAccountId"] = me
    parsed["rank"] = 51  # Legend: outside the training bracket
    unparsed = copy.deepcopy(parsed)
    unparsed["parsedDateTime"] = None
    unparsed["radiantNetworthLeads"] = None
    a, b = tmp_path / "a", tmp_path / "b"
    for d, m in ((a, unparsed), (b, parsed)):
        d.mkdir()
        with gzip.open(d / "x.json.gz", "wt") as fh:
            json.dump({"matches": [m]}, fh)
    build_tables((a, b), tmp_path / "od", tmp_path / "out", my_account_id=me)
    row = pl.read_parquet(tmp_path / "out" / "matches.parquet").row(0, named=True)
    assert row["keep"] and row["is_mine"] and row["source"] == "stratz"


def test_new_round_requeues_players_and_revives_patch_skips(tmp_path):
    from dotawise.crawl import connect, start_new_round, stats

    con = connect(tmp_path / "s.sqlite")
    con.execute(
        "INSERT INTO players(steam_id, status, depth, added_at) "
        "VALUES (1,'listed',0,0),(2,'queued',1,0)"
    )
    rows = [
        (10, "kept", None, 191), (11, "skipped", "patch", 194),
        (12, "skipped", "bracket", 194), (13, "kept", None, 194),
    ]  # fmt: skip
    con.executemany(
        "INSERT INTO matches(match_id, status, reason, game_version_id, first_seen_at) "
        "VALUES (?,?,?,?,0)",
        rows,
    )
    con.commit()
    assert stats(con, (191, 192)).kept == 1
    assert stats(con, (194,)).kept == 1  # target counts only the active patch
    assert start_new_round(con, (194,)) == (1, 1)
    st = dict(con.execute("SELECT match_id, status FROM matches").fetchall())
    assert st == {10: "kept", 11: "pending", 12: "skipped", 13: "kept"}
    assert con.execute("SELECT COUNT(*) FROM players WHERE status='queued'").fetchone()[0] == 2


def test_seeded_match_gets_prematch_facts(tmp_path, monkeypatch):
    """A match seeded by id (no listing row) has its rank and patch filled by the detail step,
    and a Legend+ bracket keeps a rank-55 match the default bracket rejects (D41)."""
    import dotawise.filters as filters

    monkeypatch.setattr(filters, "TRAIN_MEDALS", frozenset({5, 6, 7, 8}))
    con = connect(tmp_path / "s.sqlite")
    con.execute(
        "INSERT INTO matches(match_id, status, found_depth, first_seen_at) "
        "VALUES (7, 'pending', 0, 0)"
    )

    class OneMatch(FakeStratz):
        def match_details(self, ids):
            return {i: full_match(i, rank=55) for i in ids}

    Crawler(OneMatch(), con, raw_dir=tmp_path / "raw").detail_step()
    row = con.execute("SELECT status, rank, game_version_id, game_mode FROM matches").fetchone()
    assert row == ("kept", 55, 191, "ALL_PICK_RANKED")
    assert detail_reason(full_match(1, rank=33)) == "bracket"


def test_medal_bracket_from_environment(monkeypatch):
    import importlib

    import dotawise.config as cfg

    monkeypatch.setenv("DOTAWISE_MEDALS", "5,6,7,8")
    try:
        assert {5, 6, 7, 8} == importlib.reload(cfg).TRAIN_MEDALS
    finally:
        monkeypatch.delenv("DOTAWISE_MEDALS")
        assert {1, 2, 3, 4} == importlib.reload(cfg).TRAIN_MEDALS
