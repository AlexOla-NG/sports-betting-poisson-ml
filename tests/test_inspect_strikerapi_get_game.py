import csv
import hashlib
import json
import socket
import urllib.request
from pathlib import Path

import pytest
import requests

from scripts.inspect_strikerapi_get_game import IntegrityError, inspect_saved_runs


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _response(game_id: str, season: int = 2025) -> dict:
    return {
        "data": {
            "game": {
                "game_id": game_id,
                "season": season,
                "starts_at": "2025-08-17T14:00:00Z",
                "status": "final",
                "home": {"team_id": "10", "name": "Home FC", "score": 1},
                "away": {"team_id": "20", "name": "Away FC", "score": 0},
            },
            "team_stats": [
                {"team_id": "10", "xg": 1.1},
                {"team_id": "20", "xg": 0.3},
            ],
            "odds": [{
                "provider": "Example Book",
                "source": "archive",
                "home_ml_open": -110,
                "draw_ml_open": 220,
                "away_ml_open": 300,
                "home_ml_close": -105,
                "draw_ml_close": 220,
                "away_ml_close": 290,
                "home_handicap_open": -0.5,
                "home_handicap_close": -0.5,
                "total_open": 2.5,
                "total_close": 2.5,
                "over_odds": -105,
                "under_odds": -105,
            }],
            "players": [
                {"team_id": "10", "starter": True, "minute_on": 0, "minute_off": None,
                 "position": "Forward"},
                {"team_id": "10", "starter": False, "minute_on": 70, "minute_off": None,
                 "position": "Midfielder"},
                {"team_id": "20", "starter": True, "minute_on": 0, "minute_off": None,
                 "position": "Goalkeeper"},
                {"team_id": "20", "starter": False, "minute_on": None, "minute_off": None,
                 "position": "Defender"},
            ],
            "key_events": [],
        }
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(directory: Path, manifest: dict) -> None:
    path = directory / "manifest.json"
    _write_json(path, manifest)
    (directory / "manifest.sha256").write_text(f"{_digest(path)}  manifest.json\n")


def _fixture_inputs(root: Path) -> tuple[Path, list[Path]]:
    probes = root / "data" / "processed" / "probes"
    pilot = probes / "strikerapi_xg_pilot_20261201T063750278848Z"
    proof = probes / "strikerapi_probe_20261124T062151Z"
    audit = probes / "strikerapi_audit_20261201T061505123221Z"
    pilot_outputs = {}
    pilot_entries = []
    input_files = []
    for sequence in range(1, 31):
        response_path = pilot / "responses" / f"{sequence:02d}_get_game_response.json"
        game_id = str(1000 + sequence)
        _write_json(response_path, _response(game_id))
        pilot_outputs[str(response_path.relative_to(pilot))] = _digest(response_path)
        pilot_entries.append({
            "sequence": sequence,
            "tool": "get_game",
            "body": {"game_id": game_id},
            "response_at_utc": "2026-12-01T00:00:00Z",
        })
        input_files.append(response_path)
    _write_manifest(pilot, {
        "output_sha256": pilot_outputs,
        "ledger": {"entries": pilot_entries},
    })

    proof_entries = []
    audit_inputs = {}
    for sequence in range(4, 7):
        response_path = proof / f"{sequence:02d}_get_game_response.json"
        game_id = str(2000 + sequence)
        _write_json(response_path, _response(game_id, season=2024))
        proof_entries.append({
            "sequence": sequence,
            "tool": "get_game",
            "body": {"game_id": game_id},
            "response_at_utc": "2026-11-24T00:00:00Z",
        })
        audit_inputs[str(response_path.relative_to(root))] = _digest(response_path)
        input_files.append(response_path)
    _write_json(proof / "manifest.json", {"run_id": proof.name})
    _write_json(proof / "ledger.json", {"entries": proof_entries})
    _write_manifest(audit, {"input_sha256": audit_inputs})
    return probes, input_files


def test_inspector_uses_only_saved_files_and_never_uses_network(tmp_path, monkeypatch):
    probes, input_files = _fixture_inputs(tmp_path)
    before = {path: _digest(path) for path in input_files}

    def forbidden(*args, **kwargs):
        pytest.fail("The saved-response inspector must not make network requests")

    monkeypatch.setattr(requests.sessions.Session, "request", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    original_read_text = Path.read_text

    def reject_dotenv(self, *args, **kwargs):
        if self.name == ".env":
            pytest.fail("The inspector must not read .env")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", reject_dotenv)
    output = inspect_saved_runs(tmp_path)

    assert output.parent == probes
    assert {path.name for path in output.iterdir()} == {
        "field_inventory.csv",
        "odds_summary.csv",
        "availability_summary.csv",
        "findings.md",
    }
    assert {path: _digest(path) for path in input_files} == before
    with (output / "field_inventory.csv").open(newline="", encoding="utf-8") as handle:
        inventory = list(csv.DictReader(handle))
    assert any(row["field_path"] == "data.team_stats[].xg" for row in inventory)
    with (output / "odds_summary.csv").open(newline="", encoding="utf-8") as handle:
        odds = list(csv.DictReader(handle))
    assert len(odds) == 33
    assert odds[0]["closing_before_kickoff"] == "UNKNOWN"
    assert len(json.loads(odds[0]["closing_1x2_no_margin_by_book_json"])) == 1
    with (output / "availability_summary.csv").open(newline="", encoding="utf-8") as handle:
        availability = list(csv.DictReader(handle))
    assert len(availability) == 33
    with (output / "field_inventory.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    per_response = [row for row in rows if row["row_scope"] == "per_response"]
    aggregate = [row for row in rows if row["row_scope"] == "aggregate"]
    assert len(per_response) == 33 * len(aggregate)
    assert {row["documentation_status"] for row in rows} == {"undocumented"}


def test_hash_mismatch_stops_before_creating_output(tmp_path):
    probes, input_files = _fixture_inputs(tmp_path)
    input_files[0].write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(IntegrityError, match="hash mismatch"):
        inspect_saved_runs(tmp_path)
    assert sorted(path.name for path in probes.iterdir()) == [
        "strikerapi_audit_20261201T061505123221Z",
        "strikerapi_probe_20261124T062151Z",
        "strikerapi_xg_pilot_20261201T063750278848Z",
    ]
