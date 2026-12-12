import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.pilot_strikerapi_xg import fetch_sample
from src.ingestion.strikerapi_xg_pilot import (
    PilotSchemaError,
    extract_striker_team_xg,
    match_local_understat_xg,
    stratified_month_sample,
    summarize_xg_differences,
)


def _queue() -> pd.DataFrame:
    rows = []
    game_id = 1
    for month, count in ((8, 4), (9, 3), (10, 5)):
        for day in range(1, count + 1):
            rows.append({
                "provider_game_id": str(game_id),
                "season_label": "2025/2026",
                "normalized_status": "final",
                "kickoff_utc": f"2025-{month:02d}-{day:02d}T12:00:00Z",
                "home_team_id": str(game_id + 100),
                "away_team_id": str(game_id + 200),
                "home_team": f"Home {game_id}",
                "away_team": f"Away {game_id}",
                "home_goals": 1,
                "away_goals": 0,
                "home_xg": game_id / 10,
                "away_xg": game_id / 20,
            })
            game_id += 1
    return pd.DataFrame(rows)


def test_month_stratified_sample_is_reproducible_and_xg_blind():
    queue = _queue()
    first = stratified_month_sample(queue, sample_size=6, random_seed=71)
    shuffled = queue.sample(frac=1, random_state=5)
    shuffled["home_xg"] = 100000
    shuffled["away_xg"] = 0
    second = stratified_month_sample(shuffled, sample_size=6, random_seed=71)

    assert first["provider_game_id"].tolist() == second["provider_game_id"].tolist()
    assert first["calendar_month_utc"].value_counts().sort_index().to_dict() == {
        8: 2,
        9: 2,
        10: 2,
    }
    assert "home_xg" not in first.columns
    assert "away_xg" not in first.columns


def test_month_stratified_sample_rejects_bad_or_insufficient_queue():
    queue = _queue()
    with pytest.raises(ValueError, match="unique provider game IDs"):
        stratified_month_sample(pd.concat([queue, queue.iloc[[0]]]), 6, 1)
    with pytest.raises(ValueError, match="from 12 eligible fixtures"):
        stratified_month_sample(queue, 13, 1)


def test_extract_striker_xg_maps_by_team_id_not_array_order():
    fixture = {
        "provider_game_id": "77",
        "kickoff_utc": "2025-08-17T14:00:00Z",
        "home_team_id": "10",
        "away_team_id": "20",
        "home_team": "AFC Bournemouth",
        "away_team": "Brighton & Hove Albion",
        "home_goals": 2,
        "away_goals": 1,
    }
    payload = {
        "data": {
            "game": {
                "game_id": 77,
                "starts_at": "2025-08-17T14:00:00Z",
                "status": "final",
                "home": {"team_id": 10, "score": 2},
                "away": {"team_id": 20, "score": 1},
            },
            "team_stats": [
                {"team_id": 20, "xg": 0.8},
                {"team_id": 10, "xg": 1.7},
            ],
        }
    }

    result = extract_striker_team_xg(payload, fixture)

    assert result["striker_home_xg"] == 1.7
    assert result["striker_away_xg"] == 0.8
    payload["data"]["game"]["away"]["score"] = 2
    with pytest.raises(PilotSchemaError, match="score orientation"):
        extract_striker_team_xg(payload, fixture)


def test_local_understat_match_uses_date_team_score_orientation_and_rejects_ambiguity():
    striker = pd.DataFrame([{
        "provider_game_id": "77",
        "kickoff_utc": "2025-08-17T14:00:00Z",
        "home_team": "AFC Bournemouth",
        "away_team": "Brighton & Hove Albion",
        "home_goals": 2,
        "away_goals": 1,
        "striker_home_xg": 1.7,
        "striker_away_xg": 0.8,
    }])
    local = pd.DataFrame([
        {
            "date": "2025-08-17",
            "team": "Bournemouth",
            "opponent": "Brighton",
            "venue": "Home",
            "GF": 2,
            "GA": 1,
            "fixture_id": "local-1",
            "xG": 1.5,
        },
        {
            "date": "2025-08-17",
            "team": "Brighton",
            "opponent": "Bournemouth",
            "venue": "Away",
            "GF": 1,
            "GA": 2,
            "fixture_id": "local-1",
            "xG": 0.9,
        },
    ])

    matched, rejected = match_local_understat_xg(striker, local)
    assert len(matched) == 1
    assert rejected.empty
    assert matched.iloc[0]["understat_home_xg"] == 1.5
    assert matched.iloc[0]["understat_away_xg"] == 0.9

    duplicate = pd.concat([local, local.assign(fixture_id="local-2")], ignore_index=True)
    matched, rejected = match_local_understat_xg(striker, duplicate)
    assert matched.empty
    assert rejected.iloc[0]["reason"] == "ambiguous_understat_match"


def test_xg_metrics_use_striker_minus_understat_signed_difference():
    matches = pd.DataFrame([
        {
            "striker_home_xg": 1.0,
            "understat_home_xg": 0.5,
            "striker_away_xg": 0.2,
            "understat_away_xg": 0.4,
        },
        {
            "striker_home_xg": 2.0,
            "understat_home_xg": 1.0,
            "striker_away_xg": 0.8,
            "understat_away_xg": 0.6,
        },
    ])
    result = summarize_xg_differences(matches)

    assert result["home"]["mean_signed_difference"] == 0.75
    assert result["home"]["mae"] == 0.75
    assert result["home"]["pearson"] == pytest.approx(1.0)
    assert result["home"]["spearman"] == pytest.approx(1.0)
    assert result["away"]["mean_signed_difference"] == pytest.approx(0.0)
    assert result["away"]["mae"] == pytest.approx(0.2)


def test_fetch_persists_pending_reservation_and_uses_only_get_game(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "pilot"
    audit_dir = tmp_path / "audit"
    run_dir.mkdir()
    audit_dir.mkdir()
    rows = []
    for index in range(30):
        rows.append({
            "provider_game_id": str(700 + index),
            "season_label": "2025/2026",
            "normalized_status": "final",
            "kickoff_utc": f"2025-08-{(index % 28) + 1:02d}T12:00:00Z",
            "home_team_id": str(100 + index * 2),
            "away_team_id": str(101 + index * 2),
            "home_team": f"Home {index}",
            "away_team": f"Away {index}",
            "home_goals": 1,
            "away_goals": 0,
            "calendar_month_utc": 8,
            "selection_order": index + 1,
            "selection_seed": 20261201,
        })
    sample_path = run_dir / "sample_list.csv"
    pd.DataFrame(rows).to_csv(sample_path, index=False)
    (run_dir / "sample_selection.json").write_text(json.dumps({
        "audit_run_id": audit_dir.name,
        "sample_size": 30,
        "random_seed": 20261201,
        "sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
    }))
    (audit_dir / "source_request_ledger.json").write_text(json.dumps({
        "entries": [{"reported_credits_remaining": "500"}],
    }))
    calls = []

    class FakeClient:
        def __init__(self, session):
            self.session = session

        def call(self, tool, body):
            assert tool == "get_game"
            ledger = json.loads((run_dir / "ledger.json").read_text())
            assert ledger["entries"][-1]["attempt_status"] == "pending"
            assert ledger["entries"][-1]["body"] == body
            calls.append((tool, body))
            row = next(item for item in rows if item["provider_game_id"] == body["game_id"])
            remaining = 500 - len(calls) * 5
            return SimpleNamespace(
                status_code=200,
                content_type="application/json",
                raw_content=b'{"data":{}}',
                retrieved_at_utc="2026-12-01T00:00:00+00:00",
                credits_used="5",
                credits_remaining=str(remaining),
                payload={"data": {
                    "game": {
                        "game_id": body["game_id"],
                        "starts_at": row["kickoff_utc"],
                        "status": "final",
                        "home": {"team_id": row["home_team_id"], "score": 1},
                        "away": {"team_id": row["away_team_id"], "score": 0},
                    },
                    "team_stats": [
                        {"team_id": row["away_team_id"], "xg": 0.4},
                        {"team_id": row["home_team_id"], "xg": 1.2},
                    ],
                }},
            )

    monkeypatch.setattr("scripts.pilot_strikerapi_xg.StrikerAPIClient", FakeClient)
    stop_reason, ledger = fetch_sample(run_dir, audit_dir)

    assert stop_reason == "completed_all_30"
    assert len(calls) == 30
    assert {tool for tool, _ in calls} == {"get_game"}
    assert ledger["attempt_count"] == 30
    assert ledger["conservative_estimated_usage"] == 150
    assert all(entry["attempt_status"] == "completed" for entry in ledger["entries"])
    assert all(entry["reported_credits_used"] == "5" for entry in ledger["entries"])
    assert len(pd.read_csv(run_dir / "normalized_strikerapi_xg.csv")) == 30
