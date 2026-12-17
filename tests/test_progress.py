"""Weekly habits and the key-moment review log."""

import polars as pl

from dotawise.progress import load_reviews, review_summary, save_review, weekly


def test_review_log_keeps_latest_verdict(tmp_path):
    f = tmp_path / "r.csv"
    assert review_summary(f)["moments"] == 0
    save_review(1, 20, True, f)
    save_review(1, 33, False, f)
    save_review(1, 20, False, f)  # changed my mind
    save_review(2, 10, True, f)
    r = load_reviews(f)
    assert r.height == 3
    s = review_summary(f)
    assert (s["games"], s["moments"], s["useful"]) == (2, 3, 1)
    assert abs(s["hit_rate"] - 1 / 3) < 1e-9


def test_weekly_groups_by_bangkok_monday_and_orients_scores():
    # 2026-12-13 20:00 UTC = Monday 14 Dec 03:00 in Bangkok -> week of 14 Dec, not 7 Dec
    sun_utc_mon_bkk = 1797192000
    rows = [
        {"match_id": 1, "start_time": sun_utc_mon_bkk, "won": True, "role_group": "support",
         "metric": "deaths_10", "z": 1.0},
        {"match_id": 2, "start_time": sun_utc_mon_bkk - 7 * 86400, "won": False,
         "role_group": "support", "metric": "deaths_10", "z": -0.5},
    ]  # fmt: skip
    w = weekly(pl.DataFrame(rows), [("support", "deaths_10")])
    assert [str(d) for d in w["week"]] == ["2026-12-07", "2026-12-14"]
    col = "support: deaths before 10:00"
    # deaths: lower is better, so a z of +1 (more deaths) scores -1
    assert w[col].to_list() == [0.5, -1.0]
    assert w["win_rate"].to_list() == [0.0, 100.0]
