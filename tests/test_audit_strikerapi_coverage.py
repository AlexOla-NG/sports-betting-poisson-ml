import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_strikerapi_coverage import (
    GET_GAME_COST,
    LIST_GAMES_COST,
    build_next_page_body,
    build_queues,
    build_season_coverage,
    finite_non_negative,
    merge_inventory_pages,
    normalize_game,
    replay_audit,
)


PROOF_GAMES = {
    2024: {
        "game_id": "proof-2024",
        "season": 2024,
        "date": "2025-05-25",
        "starts_at": "2025-05-25T15:00:00.000Z",
        "status": "final",
        "home": {"team_id": "349", "name": "Bournemouth", "score": 2},
        "away": {"team_id": "375", "name": "Leicester City", "score": 0},
    },
    2025: {
        "game_id": "proof-2025",
        "season": 2025,
        "date": "2026-05-24",
        "starts_at": "2026-05-24T15:00:00.000Z",
        "status": "final",
        "home": {"team_id": "331", "name": "Brighton", "score": 0},
        "away": {"team_id": "360", "name": "Manchester United", "score": 3},
    },
    2026: {
        "game_id": "proof-2026",
        "season": 2026,
        "date": "2026-11-22",
        "starts_at": "2026-11-22T16:30:00.000Z",
        "status": "final",
        "home": {"team_id": "364", "name": "Liverpool", "score": 4},
        "away": {"team_id": "360", "name": "Manchester United", "score": 0},
    },
}


def _game(game_id, season, kickoff, home_id, away_id, status="final"):
    """Create one small list_games fixture for audit unit tests."""
    parsed = pd.Timestamp(kickoff)
    return {
        "game_id": str(game_id),
        "season": season,
        "date": parsed.date().isoformat(),
        "starts_at": parsed.isoformat().replace("+00:00", "Z"),
        "status": status,
        "home": {"team_id": str(home_id), "name": f"Team {home_id}", "score": 1 if status == "final" else None},
        "away": {"team_id": str(away_id), "name": f"Team {away_id}", "score": 0 if status == "final" else None},
    }


def _write_replay_inputs(root: Path):
    """Write three synthetic first pages and matching saved proof responses."""
    source_dir = root / "input"
    proof_dir = root / "proof"
    source_dir.mkdir()
    proof_dir.mkdir()
    entries = []

    for season, proof_game in PROOF_GAMES.items():
        season_slug = f"{season}-{season + 1}"
        games = [proof_game]
        kickoff_base = pd.Timestamp(proof_game["starts_at"])
        teams = [
            (proof_game["home"]["team_id"], proof_game["away"]["team_id"]),
        ]
        used = set(teams[0])
        available = [str(team_id) for team_id in range(1000 + season, 1020 + season) if str(team_id) not in used]
        for index in range(9):
            teams.append((available[index * 2], available[index * 2 + 1]))
        for index, (home_id, away_id) in enumerate(teams[1:], start=1):
            games.append(_game(
                f"game-{season}-{index}",
                season,
                kickoff_base - pd.Timedelta(days=index),
                home_id,
                away_id,
            ))
        response_path = source_dir / f"{season_slug}_first_response.json"
        response_path.write_text(json.dumps({
            "data": {"games": games, "count": len(games), "next_offset": None if season < 2026 else len(games)}
        }))
        entries.append({
            "sequence": len(entries) + 1,
            "tool": "list_games",
            "attempt_status": "completed",
            "body": {"league": "soccer", "season": season, "stage": "league", "limit": 200},
            "response_at_utc": f"{season}-12-01T00:00:00+00:00",
            "reported_credits_remaining": str(500 - len(entries) * 2 - 2),
            "saved_artifact": str(response_path.relative_to(root)),
        })

        stats = [
            {"team_id": proof_game["home"]["team_id"], "xg": 0 if season == 2024 else 1.25},
            {"team_id": proof_game["away"]["team_id"], "xg": 1.1},
        ]
        (proof_dir / f"{season}_get_game_response.json").write_text(json.dumps({
            "data": {"game": proof_game, "team_stats": stats}
        }))

    (source_dir / "ledger.json").write_text(json.dumps({
        "entries": entries,
        "attempt_count": 3,
        "conservative_estimated_usage": 6,
    }))
    (proof_dir / "ledger.json").write_text(json.dumps({
        "entries": [{
            "response_at_utc": "2026-12-01T00:00:00+00:00",
            "reported_credits_remaining": "494",
        }]
    }))
    return source_dir, proof_dir


def _page(root: Path, name: str, season: int, games, offset=0, next_offset=None, body=None):
    """Persist one synthetic page and return the audit page descriptor."""
    path = root / name
    path.write_text(json.dumps({
        "data": {"games": games, "count": len(games), "next_offset": next_offset}
    }))
    return {
        "season_label": f"{season}/{season + 1}",
        "request_body": body or {
            "league": "soccer", "season": season, "stage": "league",
            "limit": 200, **({"offset": offset} if offset else {}),
        },
        "response_path": path,
        "retrieved_at_utc": "2026-12-01T00:00:00+00:00",
        "source_description": name,
    }


def test_normalize_game_preserves_raw_fields_and_zero_score():
    row = normalize_game(
        PROOF_GAMES[2025], "2025/2026", "saved.json", "2026-12-01T00:00:00Z", 200
    )
    assert row["provider_game_id"] == "proof-2025"
    assert row["home_team_id"] == "331"
    assert row["home_goals"] == 0
    assert row["page_offset"] == 200


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), (0, True), ("0", True), (1.25, True),
     ("bad", False), (float("inf"), False), (-0.1, False), (True, False)],
)
def test_missing_zero_and_invalid_xg(value, expected):
    assert finite_non_negative(value) is expected


def test_next_page_body_uses_documented_offset_and_preserves_filters():
    first = {
        "league": "soccer", "season": 2025, "stage": "league", "limit": 200,
        "status": "final", "from": "2025-08-01",
    }
    assert build_next_page_body(first, 200) == {
        **first, "offset": 200,
    }
    with pytest.raises(ValueError):
        build_next_page_body(first, "200")
    with pytest.raises(ValueError):
        build_next_page_body({**first, "limit": 201}, 200)


def test_page_overlap_and_conflicting_duplicate_ids_are_reported(tmp_path):
    initial = _game("same-id", 2024, "2025-05-25T15:00:00Z", "10", "20")
    identical = _game("same-id", 2024, "2025-05-25T15:00:00Z", "10", "20")
    conflict = _game("same-id", 2024, "2025-05-25T15:00:00Z", "11", "21", status="scheduled")
    pages = [
        _page(tmp_path, "first.json", 2024, [initial], next_offset=1),
        _page(tmp_path, "overlap.json", 2024, [identical], offset=1, next_offset=2),
        _page(tmp_path, "conflict.json", 2024, [conflict], offset=2, next_offset=None),
    ]
    inventory, _, duplicates, conflicts = merge_inventory_pages(pages)
    assert inventory["provider_game_id"].tolist() == ["same-id"]
    assert duplicates["duplicate_kind"].tolist() == [
        "identical_duplicate", "conflicting_duplicate",
    ]
    assert conflicts == {"same-id"}
    assert duplicates.loc[0, "conflicting_fields"] == ""
    assert duplicates.loc[1, "conflicting_fields"] != ""


def test_nonterminal_pagination_is_partial(tmp_path):
    game = _game("1", 2024, "2025-05-25T15:00:00Z", "10", "20")
    pages = [_page(tmp_path, "first.json", 2024, [game], next_offset=1)]
    inventory, page_summary, duplicates, conflicts = merge_inventory_pages(pages)
    coverage = build_season_coverage(
        pages, inventory, page_summary, duplicates, conflicts, []
    )
    row = coverage[coverage["season_label"] == "2024/2025"].iloc[0]
    assert row["pagination_state"] == "nonterminal"
    assert row["completeness"] == "PARTIAL"


def test_queues_are_disjoint_and_incomplete_rows_are_not_execution_ready():
    classified = pd.DataFrame([
        {
            "provider_game_id": "historical", "season_label": "2024/2025",
            "normalized_status": "final", "detail_class": "detail_not_fetched",
            "kickoff_utc": "2025-05-01T00:00:00Z",
        },
        {
            "provider_game_id": "current", "season_label": "2026/2027",
            "normalized_status": "final", "detail_class": "detail_not_fetched",
            "kickoff_utc": "2026-11-01T00:00:00Z",
        },
        {
            "provider_game_id": "review", "season_label": "2025/2026",
            "normalized_status": "final",
            "detail_class": "saved_detail_missing_or_invalid_xg",
            "detail_validation_reason": "paired_team_xg_invalid",
            "source_artifact": "proof.json",
            "kickoff_utc": "2026-05-01T00:00:00Z",
        },
    ])
    coverage = pd.DataFrame([
        {"season_label": "2024/2025", "completeness": "COMPLETE_AS_OF_SNAPSHOT"},
        {"season_label": "2025/2026", "completeness": "PARTIAL"},
        {"season_label": "2026/2027", "completeness": "PARTIAL"},
    ])
    historical, current, review, _, _ = build_queues(classified, [], coverage)
    historical_ids = set(historical["provider_game_id"])
    current_ids = set(current["provider_game_id"])
    review_ids = set(review["provider_game_id"])
    assert historical_ids.isdisjoint(current_ids | review_ids)
    assert current_ids.isdisjoint(review_ids)
    assert historical.iloc[0]["queue_readiness"] == "FINAL INVENTORY / NOT EXECUTION-READY"
    assert current.iloc[0]["queue_readiness"] == "PROVISIONAL / NOT EXECUTION-READY"


def test_replay_is_offline_reuses_three_proofs_and_hashes_final_files(tmp_path, monkeypatch):
    source_dir, proof_dir = _write_replay_inputs(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not make any network request")

    monkeypatch.setattr("scripts.audit_strikerapi_coverage.StrikerAPIClient", forbidden)
    result = replay_audit(tmp_path, source_dir, proof_dir)
    out = result["out"]
    manifest = json.loads((out / "manifest.json").read_text())

    reused = pd.read_csv(out / "reusable_details.csv")
    assert len(reused) == 3
    assert set(reused["season_label"]) == {"2024/2025", "2025/2026", "2026/2027"}
    assert reused.loc[reused["season_label"] == "2024/2025", "home_xg"].iloc[0] == 0
    historical = pd.read_csv(out / "historical_backfill_queue.csv")
    current = pd.read_csv(out / "current_season_catchup_queue.csv")
    review = pd.read_csv(out / "saved_detail_review_queue.csv")
    assert set(historical["provider_game_id"]).isdisjoint(current["provider_game_id"])
    assert set(historical["provider_game_id"]).isdisjoint(review["provider_game_id"])
    assert set(current["provider_game_id"]).isdisjoint(review["provider_game_id"])
    assert set(reused["provider_game_id"]).isdisjoint(
        set(historical["provider_game_id"]) | set(current["provider_game_id"])
    )
    assert current["queue_readiness"].str.startswith(
        "PROVISIONAL / NOT EXECUTION-READY"
    ).all()

    for relative, expected_hash in manifest["output_sha256"].items():
        assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == expected_hash
    for relative, expected_hash in manifest["input_sha256"].items():
        assert hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest() == expected_hash
    expected_manifest_hash = (out / "manifest.sha256").read_text().split()[0]
    assert hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest() == expected_manifest_hash
    assert manifest["input_sha256"]
    assert (source_dir / "ledger.json").exists()
    assert result["ledger"]["attempt_count"] == 0


def test_cost_constants_match_verified_contract():
    assert LIST_GAMES_COST == 2
    assert GET_GAME_COST == 5
