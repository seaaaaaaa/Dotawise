import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from dotawise.benchmarks import Benchmarks
from dotawise.public import (
    SharedOpenDota,
    average_medal,
    load_schema,
    match_tables,
    match_warnings,
    parse_match_id,
    players_of,
    save_schema,
)

FIX = Path(__file__).parent / "fixtures"
MID = 9101296315


@pytest.fixture(scope="module")
def raw() -> dict:
    with gzip.open(FIX / f"both_{MID}_opendota.json.gz", "rt") as f:
        return json.load(f)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("9101296315", 9101296315),
        (" 9101296315 ", 9101296315),
        ("https://www.opendota.com/matches/9101296315/overview", 9101296315),
        ("https://stratz.com/matches/9101296315", 9101296315),
        ("https://www.dotabuff.com/matches/9101296315", 9101296315),
        ("12345", None),
        ("", None),
        ("abc9101296315", None),
    ],
)
def test_parse_match_id(text, want):
    assert parse_match_id(text) == want


def test_average_medal_and_warnings():
    base = {"game_mode": 22, "lobby_type": 7, "patch": 61, "duration": 2400}
    crus = {**base, "players": [{"rank_tier": 33}, {"rank_tier": 31}, {"rank_tier": None}]}
    assert average_medal(crus) == "Crusader"
    assert match_warnings(crus) == []
    turbo = {**crus, "game_mode": 23, "patch": 60, "duration": 600}
    assert len(match_warnings(turbo)) == 3
    divine = {**base, "players": [{"rank_tier": 75}] * 10}
    assert "Divine" in match_warnings(divine)[0]


def test_schema_round_trip_and_match_tables(tmp_path, raw):
    ref = {
        "events": pl.DataFrame(
            {"match_id": [1], "time_s": [1], "kind": ["x"], "time_dead": [1.0], "npc_id": [1]},
            schema_overrides={"time_dead": pl.Float64},
        )
    }
    save_schema(ref, tmp_path)
    like = load_schema(tmp_path)
    assert like["events"].height == 0 and like["events"].schema == ref["events"].schema
    t = match_tables(raw, like)
    assert t["events"].schema["time_dead"] == pl.Float64
    assert "npc_id" in t["events"].columns
    ps = players_of(t)
    assert len(ps) == 10 and sum(p.is_radiant for p in ps) == 5
    assert ps[0].label.endswith("(Radiant)")


def test_benchmarks_save_load_and_one_match(tmp_path, raw):
    b = Benchmarks(
        peers=pl.DataFrame(
            {"hero_id": [1], "pos": [1], "metric": ["kp"], "mu": [50.0], "sd": [10.0], "n": [40]}
        ),  # fmt: skip
        pos_peers=pl.DataFrame(
            {
                "pos": [1, 2, 3, 4, 5],
                "metric": ["kp"] * 5,
                "mu": [50.0] * 5,
                "sd": [10.0] * 5,
                "n": [100] * 5,
            }
        ),  # fmt: skip
        items=pl.DataFrame(
            schema={"hero_id": pl.Int64, "pos": pl.Int64, "item_id": pl.Int64, "share": pl.Float64}
        ),  # fmt: skip
        priors={("carry", "kp"): {"tau2_role": 0.2, "tau2_hero": 0.1, "sigma2": 1.0}},
        n_matches=7,
    )
    b.save(tmp_path)
    b2 = Benchmarks.load(tmp_path)
    assert b2.priors == b.priors and b2.n_matches == 7 and b2.peers.equals(b.peers)
    like = {"players": pl.DataFrame(schema={"position": pl.String})}  # as the saved schema has
    rows = b2.match_players(match_tables(raw, like), MID)
    kp = rows.filter(pl.col("metric") == "kp")
    assert kp["slot"].n_unique() == 10
    assert kp["z"].drop_nulls().len() == 10  # every position has a kp reference


class FakeOD:
    def __init__(self):
        self.posts = []

    def request(self, method, path, ttl=0):
        self.posts.append(path)

    def match(self, mid, fresh=False):
        return {"match_id": mid}


def test_shared_client_caps_parse_requests(monkeypatch):
    import dotawise.public as pub

    monkeypatch.setattr(pub, "PARSE_SPACING", 0.0)
    s = SharedOpenDota(FakeOD(), per_hour=2)  # type: ignore[arg-type]
    assert s.request_parse(1) == "requested"
    assert s.request_parse(1) == "already"
    assert s.request_parse(2) == "requested"
    assert s.request_parse(3) == "busy"
    assert s.od.posts == ["/request/1", "/request/2"]  # type: ignore[attr-defined]
    assert s.parse_budget_left(now=1e12) == 2  # an hour later the budget is back


def _bundle_dir(root: Path) -> Path:
    b = root / "bundle"
    for part in ("models", "public", "reports"):
        (b / part).mkdir(parents=True)
        (b / part / "x.txt").write_text(part)
    (b / "raw").mkdir()  # cached API data must not go into the archive
    (b / "raw" / "secret.json").write_text("{}")
    return b


def test_bundle_archive_round_trip(tmp_path):
    from dotawise.public import BUNDLE_MARK, ensure_bundle, write_bundle_archive

    archive = tmp_path / "b.tar.gz"
    sha = write_bundle_archive(_bundle_dir(tmp_path), archive)
    calls = []

    def fetch(url):
        calls.append(url)
        return archive.read_bytes()

    dest = tmp_path / "data" / "public_bundle"
    assert ensure_bundle(dest, "u", sha, fetch=fetch) is True
    assert (dest / "models" / "x.txt").read_text() == "models"
    assert not (dest / "raw").exists()
    assert (dest / BUNDLE_MARK).read_text() == sha
    assert ensure_bundle(dest, "u", sha, fetch=fetch) is False  # already there: no download
    assert calls == ["u"]


def test_bundle_with_wrong_checksum_is_not_unpacked(tmp_path):
    from dotawise.public import ensure_bundle, write_bundle_archive

    archive = tmp_path / "b.tar.gz"
    write_bundle_archive(_bundle_dir(tmp_path), archive)
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="checksum"):
        ensure_bundle(dest, "u", "0" * 64, fetch=lambda _: archive.read_bytes())
    assert not dest.exists()


def test_prune_cache_keeps_newest(tmp_path):
    import os

    from dotawise.public import prune_cache

    for i in range(5):
        f = tmp_path / f"m{i}.json"
        f.write_text("{}")
        os.utime(f, (1000 + i, 1000 + i))
    assert prune_cache(tmp_path, keep=2) == 3
    assert sorted(f.name for f in tmp_path.iterdir()) == ["m3.json", "m4.json"]
