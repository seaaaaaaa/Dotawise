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
    assert "Divine" in match_warnings(divine)[0]  # Herald..Archon model: outside its ranks
    assert "Herald to Archon" in match_warnings(divine)[0]
    every = list(range(1, 9))
    assert "early leader" in match_warnings(divine, every)[0]  # every-rank model: a mild note
    assert match_warnings(crus, every) == []
    from dotawise.public import rank_span, trained_medals

    assert rank_span(every) == "Herald to Immortal"
    assert trained_medals({}) == [1, 2, 3, 4] and trained_medals({"medals": every}) == every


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


def test_habit_picks_medal_and_rows(raw):
    from dotawise.public import NOT_PARSED, READY, habit_medal, habit_picks, habit_rows

    games = pl.DataFrame(
        {
            "match_id": [1, 2, 3, 4],
            "slot": [0, 7, 3, 1],
            "fits": [True, True, False, True],
            "status": [READY, READY, READY, NOT_PARSED],
        }
    )
    assert habit_picks(games) == [(1, 0), (2, 7)]  # parsed and like the training data only

    def ranked(*tiers):
        return {"players": [{"rank_tier": t} for t in tiers]}

    assert habit_medal([ranked(33), ranked(43), ranked(35), ranked(75)]) == 3
    assert habit_medal([ranked(33), ranked(43)]) == 3  # a tie goes to the lower medal
    assert habit_medal([{"players": []}]) is None

    class Bench:
        def match_players(self, t, mid):
            return t["players"].select("match_id", "slot", "hero_id")

    rows = habit_rows([(raw, 2), (raw, 8)], {}, Bench())
    assert rows["slot"].to_list() == [2, 8] and rows["match_id"].to_list() == [MID, MID]
    assert habit_rows([], {}, Bench()).is_empty()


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


@pytest.mark.parametrize(
    "text,expected",
    [
        ("123456789", 123456789),
        ("76561198083722517", 123456789),  # Steam64
        ("https://www.opendota.com/players/123456789", 123456789),
        ("https://stratz.com/players/123456789/matches", 123456789),
        ("https://www.dotabuff.com/players/123456789", 123456789),
        ("https://steamcommunity.com/profiles/76561198083722517/", 123456789),
        ("[U:1:123456789]", 123456789),
        ("https://www.opendota.com/matches/9101296315", None),  # a match, not an account
        ("https://steamcommunity.com/id/somename", None),  # custom URL: needs Steam's API
        ("hello", None),
        ("", None),
    ],
)
def test_parse_account(text, expected):
    from dotawise.public import parse_account

    assert parse_account(text) == expected


def test_steam_custom_url_detected():
    from dotawise.public import is_steam_custom_url

    assert is_steam_custom_url("https://steamcommunity.com/id/somename/")
    assert not is_steam_custom_url("https://steamcommunity.com/profiles/76561198083722517")


def test_recent_games_rows():
    from dotawise.public import recent_games

    rows = [
        # Dire slot 2, Dire won; All Draft ranked, 40 min, parsed
        {"match_id": 9000000001, "player_slot": 130, "radiant_win": False, "hero_id": 27,
         "start_time": 1797000000, "duration": 2400, "game_mode": 22, "lobby_type": 7,
         "version": 21, "kills": 1, "deaths": 2, "assists": 3},
        # Radiant slot 0, Radiant lost: a loss; Turbo, not parsed
        {"match_id": 9000000002, "player_slot": 0, "radiant_win": False, "hero_id": 1,
         "start_time": 1797000000, "duration": 1300, "game_mode": 23, "lobby_type": 0,
         "version": None, "kills": 0, "deaths": 0, "assists": 0},
    ]  # fmt: skip
    g = recent_games(rows)
    assert g["slot"].to_list() == [7, 0]
    assert g["result"].to_list() == ["Win", "Loss"]
    assert g["mode"].to_list() == ["All Pick", "Turbo"]
    assert g["lobby"].to_list() == ["Ranked", "Normal"]
    assert g["parsed"].to_list() == [True, False]
    assert g["fits"].to_list() == [True, False]
    assert g["kda"][0] == "1/2/3"
    assert recent_games([]).height == 0


class FakeAccountOD:
    def __init__(self, profile=None, recent=()):
        self.profile = profile
        self.recent = list(recent)
        self.calls = []

    def request(self, method, path, params=None, ttl=0, store=True):
        self.calls.append((path, params, store))
        if path.endswith("/matches"):
            return self.recent
        return {"profile": self.profile} if self.profile is not None else {}


def test_recent_matches_cached_in_memory_not_on_disk():
    od = FakeAccountOD(recent=[{"match_id": 1}])
    s = SharedOpenDota(od)  # type: ignore[arg-type]
    assert s.recent_matches(5) == [{"match_id": 1}]
    assert s.recent_matches(5) == [{"match_id": 1}]
    # one call, All Pick only, never written to disk
    assert od.calls == [("/players/5/matches", {"limit": 20, "game_mode": 22}, False)]


@pytest.mark.parametrize(
    "profile,expected",
    [(None, "unknown"), ({"fh_unavailable": True}, "private"),
     ({"fh_unavailable": False}, "no_games")],
)  # fmt: skip
def test_account_status(profile, expected):
    assert SharedOpenDota(FakeAccountOD(profile)).account_status(1) == expected  # type: ignore[arg-type]


def test_account_status_404_is_unknown():
    import requests

    class NotFound(FakeAccountOD):
        def request(self, method, path, params=None, ttl=0, store=True):
            r = requests.Response()
            r.status_code = 404
            raise requests.HTTPError(response=r)

    assert SharedOpenDota(NotFound()).account_status(1) == "unknown"  # type: ignore[arg-type]


def test_average_medal_number():
    from dotawise.public import average_medal, average_medal_number

    raw = {"players": [{"rank_tier": r} for r in (75, 75, 80, None)]}
    assert average_medal_number(raw) == 7 and average_medal(raw) == "Divine"  # 1 of 3 Immortal
    mostly = [80, 80, 75, 80, 74, 80, 80, 80, 80, 80]  # a real Immortal game, mean 78.9
    assert average_medal_number({"players": [{"rank_tier": r} for r in mostly]}) == 8
    assert average_medal_number({"players": [{"rank_tier": 80}]}) == 8
    assert average_medal_number({"players": [{}]}) is None
    assert average_medal({"players": []}) is None


# ---------------------------------------------------------------- automatic parse requests (D45)

NOW = 1797600000.0
DAY = 86400


def _game(mid, days_ago, version=None, mode=22, lobby=7, duration=2400):
    return {"match_id": mid, "player_slot": 0, "radiant_win": True, "hero_id": 1,
            "start_time": int(NOW - days_ago * DAY), "duration": duration, "game_mode": mode,
            "lobby_type": lobby, "version": version}  # fmt: skip


def test_recent_games_status():
    from dotawise.public import recent_games

    rows = [_game(1, 1, version=22), _game(2, 1), _game(3, 2), _game(4, 3), _game(5, 18)]
    g = recent_games(rows, known_parsed={2}, asked={3}, failed={4})
    assert g["status"].to_list() == ["Ready", "Ready", "Parsing", "Couldn't parse", "Not parsed"]
    assert g["parsed"].to_list() == [True, True, False, False, False]


def test_parse_candidates_recent_unparsed_games_like_the_training_data():
    from dotawise.public import parse_candidates, recent_games

    rows = [
        _game(1, 1, version=22),  # parsed
        _game(2, 2),  # yes
        _game(3, 1, duration=600),  # too short to fit
        _game(4, 1, lobby=4),  # not normal or ranked
        _game(5, 18),  # yes: a game of mine parsed at 18 days
        _game(6, 0.5),  # yes, newest
        _game(7, 40),  # older than AUTO_PARSE_DAYS
    ]
    assert parse_candidates(recent_games(rows), now=NOW) == [6, 2, 5]
    asked = recent_games(rows, asked={6}, failed={2})
    assert parse_candidates(asked, now=NOW) == [5]  # never re-asked automatically


class ParseOD:
    """Fake OpenDota: records parse requests, serves matches from a dict."""

    def __init__(self, matches=None, fail=()):
        self.posts = []
        self.matches = matches or {}
        self.fail = set(fail)
        self.fetches = []

    def request(self, method, path, params=None, ttl=0, store=True):
        mid = int(path.rsplit("/", 1)[1])
        if mid in self.fail:
            import requests

            raise requests.ConnectionError("down")
        self.posts.append(mid)

    def match(self, mid, fresh=False):
        self.fetches.append((mid, fresh))
        return self.matches[mid](fresh)


def test_parse_queue_sends_in_order_within_the_hourly_cap(monkeypatch):
    import dotawise.public as pub

    monkeypatch.setattr(pub, "PARSE_SPACING", 0.0)
    od = ParseOD(fail={3})
    s = SharedOpenDota(od, per_hour=4, background=False)  # type: ignore[arg-type]
    assert s.request_parse(1) == "requested"
    assert s.queue_parses([2, 1, 3, 2, 4, 5, 6]) == 3  # 1 asked already; room for 3 more
    assert s.request_parse(2) == "already"  # queued counts as asked
    assert s.asked([1, 2, 3, 4, 5]) == {1, 2, 3, 4}
    s.drain()
    assert od.posts == [1, 2, 4]  # 3 failed and isn't marked as asked
    assert s.asked([1, 2, 3, 4]) == {1, 2, 4}
    assert s.queue_parses([7]) == 0  # the failed request still used the hour's budget
    assert s.worker is None and not s.queue


def test_parse_counts_as_in_progress_only_for_a_while(monkeypatch):
    import dotawise.public as pub

    monkeypatch.setattr(pub, "PARSE_SPACING", 0.0)
    s = SharedOpenDota(ParseOD(), background=False)  # type: ignore[arg-type]
    s.request_parse(1)
    t = s.requested[1]
    assert s.asked([1], now=t + 60) == {1}
    assert s.asked([1], now=t + pub.PARSE_WATCH_S + 1) == set()
    assert s.failed([1], now=t + 60) == set()
    assert s.failed([1], now=t + pub.PARSE_WATCH_S + 1) == {1}
    s.requested[1] = t - pub.PARSE_WATCH_S - 1  # a request that didn't lead to a parse
    assert s.request_parse(1) == "requested"  # can be repeated by hand
    s.parsed_ids.add(1)
    assert s.asked([1], now=t + 60) == set()
    assert s.failed([1], now=t + pub.PARSE_WATCH_S + 1) == set()


def test_queue_runs_in_the_background(monkeypatch):
    import dotawise.public as pub

    monkeypatch.setattr(pub, "PARSE_SPACING", 0.0)
    od = ParseOD()
    s = SharedOpenDota(od)  # type: ignore[arg-type]
    assert s.queue_parses([1, 2]) == 2
    worker = s.worker
    assert worker is not None
    worker.join(timeout=5)
    assert od.posts == [1, 2] and s.worker is None


def test_match_refetched_when_known_parsed_but_cached_unparsed():
    parsed = {"match_id": 1, "version": 22, "players": [{"lh_t": [0, 1]}]}
    od = ParseOD(matches={1: lambda fresh: parsed if fresh else {"match_id": 1}})
    s = SharedOpenDota(od, background=False)  # type: ignore[arg-type]
    assert s.match(1) == {"match_id": 1}  # nothing says it's parsed: the cached copy stands
    s.parsed_ids.add(1)  # e.g. the account's list now shows it parsed
    assert s.match(1) == parsed
    assert od.fetches == [(1, False), (1, False), (1, True)]


def test_recent_matches_refresh_and_note_parsed_games():
    od = FakeAccountOD(recent=[{"match_id": 1, "version": 22}, {"match_id": 2}])
    s = SharedOpenDota(od)  # type: ignore[arg-type]
    s.recent_matches(5)
    assert s.known_parsed() == {1}
    s.recent_matches(5, max_age=0)  # a waiting page re-reads the list
    assert len(od.calls) == 2
