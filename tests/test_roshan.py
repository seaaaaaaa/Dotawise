"""Aegis/Roshan features: minute m uses snapshot m + 1 only (DECISIONS D21)."""

import polars as pl

from dotawise.roshan import AEGIS_ID, add_roshan_features, aegis_table, match_rows


def snap(*items):
    s = {f"item{i}": None for i in range(6)} | {f"backPack{i}": None for i in range(3)}
    for k, it in zip(s, items, strict=False):
        s[k] = {"itemId": it}
    return s


def match(rad_aegis_snaps=(), dire_aegis_snaps=(), n_snaps=12, mid=1):
    def player(rad, aegis_at):
        return {
            "isRadiant": rad,
            "stats": {
                "inventoryReport": [snap(AEGIS_ID if i in aegis_at else 1) for i in range(n_snaps)]
            },
        }

    ps = [player(True, set(rad_aegis_snaps))] + [player(True, set()) for _ in range(4)]
    ps += [player(False, set(dire_aegis_snaps))] + [player(False, set()) for _ in range(4)]
    return {"id": mid, "players": ps}


def test_minute_uses_next_snapshot():
    rows = match_rows(match(rad_aegis_snaps={5, 6}, n_snaps=12))
    assert len(rows) == 11  # snapshots 1..11 -> minutes 0..10
    held = [r["rad_aegis"] for r in rows]
    assert held[4] == 1 and held[5] == 1 and held[3] == 0 and held[6] == 0


def test_roshan_kills_count_pickups():
    rows = match_rows(match(rad_aegis_snaps={3, 4, 9}, dire_aegis_snaps={6}, n_snaps=12))
    by = {r["minute"]: r for r in rows}
    assert by[1]["rad_rosh"] == 0 and by[2]["rad_rosh"] == 1 and by[3]["rad_rosh"] == 1
    assert by[8]["rad_rosh"] == 2 and by[5]["dire_rosh"] == 1 and by[4]["dire_rosh"] == 0


def test_truncated_snapshots_do_not_change_past_minutes():
    """Dropping snapshots after index m+1 leaves every minute <= m identical."""
    full = match(rad_aegis_snaps={3, 4, 9}, dire_aegis_snaps={6, 7}, n_snaps=14)
    a = {r["minute"]: r for r in match_rows(full)}
    for m in range(0, 12):
        cut = match(rad_aegis_snaps={3, 4, 9}, dire_aegis_snaps={6, 7}, n_snaps=m + 2)
        b = {r["minute"]: r for r in match_rows(cut)}
        assert max(b) == m
        for k in range(m + 1):
            assert a[k] == b[k], (m, k)


def test_unknown_matches_are_null_not_zero():
    f = pl.DataFrame({"match_id": [1, 1, 2], "minute": [0, 1, 0]})
    a = aegis_table([match(rad_aegis_snaps={2}, n_snaps=4, mid=1)])
    out = add_roshan_features(f, a)
    assert out.filter(pl.col("match_id") == 2)["rad_aegis"].is_null().all()
    assert out.filter((pl.col("match_id") == 1) & (pl.col("minute") == 1))["rad_aegis"][0] == 1
    assert out.filter((pl.col("match_id") == 1) & (pl.col("minute") == 1))["aegis_diff"][0] == 1


def test_held_items_counted_per_side():
    m = match(n_snaps=6)
    m["players"][1]["stats"]["inventoryReport"][3] = snap(33)  # Radiant Cheese at minute 2
    m["players"][6]["stats"]["inventoryReport"][3] = snap(133, 30)  # Dire Rapier + Gem
    rows = {r["minute"]: r for r in match_rows(m)}
    assert rows[2]["rad_cheese"] == 1 and rows[2]["dire_rapier"] == 1 and rows[2]["dire_gem"] == 1
    assert rows[1]["rad_cheese"] == 0 and rows[3]["dire_rapier"] == 0
    f = add_roshan_features(pl.DataFrame({"match_id": [1], "minute": [2]}), aegis_table([m]))
    r = f.row(0, named=True)
    assert r["cheese_diff"] == 1 and r["rapier_diff"] == -1 and r["gem_diff"] == -1
