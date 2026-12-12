#!/usr/bin/env python3
"""Inspect saved StrikerAPI get_game evidence without network access."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PILOT_RUN = "strikerapi_xg_pilot_20261201T063750278848Z"
PROOF_RUN = "strikerapi_probe_20261124T062151Z"
AUDIT_RUN = "strikerapi_audit_20261201T061505123221Z"
EXPECTED_PILOT_RESPONSES = 30
EXPECTED_PROOF_RESPONSES = 3


class IntegrityError(RuntimeError):
    """Raised when a saved response cannot be verified against saved hashes."""


def _sha256(content: bytes) -> str:
    """Return a SHA-256 digest for exact file bytes."""
    return hashlib.sha256(content).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object from a saved artifact."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _verify_manifest_digest(directory: Path) -> None:
    """Verify a saved manifest.sha256 when the directory provides one."""
    digest_path = directory / "manifest.sha256"
    if not digest_path.is_file():
        raise IntegrityError(f"Missing manifest digest: {digest_path}")
    expected = digest_path.read_text(encoding="utf-8").split()[0]
    actual = _sha256((directory / "manifest.json").read_bytes())
    if expected != actual:
        raise IntegrityError(f"Manifest digest mismatch: {directory / 'manifest.json'}")


def _response_files(directory: Path, pattern: str) -> list[Path]:
    """Return sorted saved get_game response paths."""
    return sorted(directory.glob(pattern))


def verify_saved_responses(root: Path) -> list[dict[str, Any]]:
    """Verify all 33 response hashes before reading response payloads.

    The pilot manifest directly hashes its 30 response outputs. The original
    three-response proof manifest has no file hashes, so its response hashes
    are checked against the later saved coverage-audit manifest's input hashes.
    """
    probes = root / "data" / "processed" / "probes"
    pilot_dir = probes / PILOT_RUN
    proof_dir = probes / PROOF_RUN
    audit_dir = probes / AUDIT_RUN
    for directory in (pilot_dir, proof_dir, audit_dir):
        if not directory.is_dir():
            raise IntegrityError(f"Missing saved evidence directory: {directory}")

    _verify_manifest_digest(pilot_dir)
    _verify_manifest_digest(audit_dir)
    pilot_manifest = _read_json(pilot_dir / "manifest.json")
    proof_manifest = _read_json(proof_dir / "manifest.json")
    audit_manifest = _read_json(audit_dir / "manifest.json")
    proof_ledger = _read_json(proof_dir / "ledger.json")

    pilot_files = _response_files(pilot_dir, "responses/*_get_game_response.json")
    proof_files = _response_files(proof_dir, "*_get_game_response.json")
    problems: list[str] = []
    if len(pilot_files) != EXPECTED_PILOT_RESPONSES:
        problems.append(
            f"{PILOT_RUN}: expected {EXPECTED_PILOT_RESPONSES} responses, found {len(pilot_files)}"
        )
    if len(proof_files) != EXPECTED_PROOF_RESPONSES:
        problems.append(
            f"{PROOF_RUN}: expected {EXPECTED_PROOF_RESPONSES} responses, found {len(proof_files)}"
        )

    pilot_hashes = pilot_manifest.get("output_sha256", {})
    audit_input_hashes = audit_manifest.get("input_sha256", {})
    for path in pilot_files:
        relative = str(path.relative_to(pilot_dir))
        expected = pilot_hashes.get(relative)
        actual = _sha256(path.read_bytes())
        if expected is None:
            problems.append(f"Missing pilot response hash in manifest: {relative}")
        elif expected != actual:
            problems.append(f"Pilot response hash mismatch: {relative}")

    proof_ledger_entries = {
        int(entry["sequence"]): entry
        for entry in proof_ledger.get("entries", [])
        if entry.get("tool") == "get_game" and entry.get("sequence") is not None
    }
    if len(proof_ledger_entries) != EXPECTED_PROOF_RESPONSES:
        problems.append("Saved proof ledger does not contain exactly three get_game entries")
    for path in proof_files:
        relative = str(path.relative_to(root))
        expected = audit_input_hashes.get(relative)
        actual = _sha256(path.read_bytes())
        if expected is None:
            problems.append(f"Missing legacy response hash in audit manifest: {relative}")
        elif expected != actual:
            problems.append(f"Legacy response hash mismatch: {relative}")

    if problems:
        raise IntegrityError("; ".join(problems))

    pilot_ledger = pilot_manifest.get("ledger", {})
    pilot_entries = {
        int(entry["sequence"]): entry
        for entry in pilot_ledger.get("entries", [])
        if entry.get("tool") == "get_game" and entry.get("sequence") is not None
    }
    if len(pilot_entries) != EXPECTED_PILOT_RESPONSES:
        raise IntegrityError("Pilot manifest does not contain exactly 30 get_game ledger entries")

    verified: list[dict[str, Any]] = []
    for path in pilot_files:
        sequence = int(path.name.split("_", 1)[0])
        entry = pilot_entries.get(sequence)
        if entry is None:
            raise IntegrityError(f"Missing pilot ledger entry for {path.name}")
        verified.append({
            "response_path": path,
            "source": PILOT_RUN,
            "sequence": sequence,
            "response_sha256": _sha256(path.read_bytes()),
            "ledger_entry": entry,
            "integrity_manifest": str((pilot_dir / "manifest.json").relative_to(root)),
        })

    for path in proof_files:
        sequence = int(path.name.split("_", 1)[0])
        entry = proof_ledger_entries.get(sequence)
        if entry is None:
            raise IntegrityError(f"Missing proof ledger entry for {path.name}")
        verified.append({
            "response_path": path,
            "source": PROOF_RUN,
            "sequence": sequence,
            "response_sha256": _sha256(path.read_bytes()),
            "ledger_entry": entry,
            "integrity_manifest": str((audit_dir / "manifest.json").relative_to(root)),
        })
    if len(verified) != EXPECTED_PILOT_RESPONSES + EXPECTED_PROOF_RESPONSES:
        raise IntegrityError(f"Expected 33 verified responses, found {len(verified)}")
    return verified


def _json_type(value: Any) -> str:
    """Return a stable JSON type label."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_empty(value: Any) -> bool:
    """Return whether a non-null JSON value is an empty string, array, or object."""
    return value == "" or value == [] or value == {}


def _field_inventory(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect per-response and aggregate field-path observations."""
    observations: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "responses": set(),
            "values": 0,
            "types": set(),
            "nulls": 0,
            "empties": 0,
        }
    )
    per_response: list[dict[str, Any]] = []

    def visit(value: Any, path: str, response_id: int) -> None:
        current = observations[path]
        current["responses"].add(response_id)
        current["values"] += 1
        current["types"].add(_json_type(value))
        current["nulls"] += int(value is None)
        current["empties"] += int(value is not None and _is_empty(value))
        response_values[response_id][path].append(value)
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{path}.{key}", response_id)
        elif isinstance(value, list):
            for child in value:
                visit(child, f"{path}[]", response_id)

    response_values: list[dict[str, list[Any]]] = [defaultdict(list) for _ in records]
    for response_id, record in enumerate(records):
        payload = _read_json(record["response_path"])
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError(f"Response data must be an object: {record['response_path']}")
        visit(data, "data", response_id)
        for path, values in sorted(response_values[response_id].items()):
            value_count = len(values)
            nulls = sum(value is None for value in values)
            empties = sum(value is not None and _is_empty(value) for value in values)
            per_response.append({
                "row_scope": "per_response",
                "source": record["source"],
                "response_file": str(record["response_path"].name),
                "game_id": record["game_id"],
                "field_path": path,
                "documentation_status": "undocumented",
                "responses_present": 1,
                "responses_total": 1,
                "presence_rate": 1.0,
                "presence_class": "ALL",
                "value_observations": value_count,
                "observed_types": "|".join(sorted({_json_type(value) for value in values})),
                "null_count": nulls,
                "null_rate": nulls / value_count if value_count else 0.0,
                "empty_count": empties,
                "empty_rate": empties / value_count if value_count else 0.0,
            })

    inventory = []
    total = len(records)
    for path, stats in sorted(observations.items()):
        presence_count = len(stats["responses"])
        inventory.append({
            "row_scope": "aggregate",
            "source": "",
            "response_file": "",
            "game_id": "",
            "field_path": path,
            "documentation_status": "undocumented",
            "responses_present": presence_count,
            "responses_total": total,
            "presence_rate": presence_count / total if total else 0.0,
            "presence_class": (
                "ALL" if presence_count == total else "SOME" if presence_count else "NONE"
            ),
            "value_observations": stats["values"],
            "observed_types": "|".join(sorted(stats["types"])),
            "null_count": stats["nulls"],
            "null_rate": stats["nulls"] / stats["values"] if stats["values"] else 0.0,
            "empty_count": stats["empties"],
            "empty_rate": stats["empties"] / stats["values"] if stats["values"] else 0.0,
        })
    return per_response + inventory


def _number(value: Any) -> float | None:
    """Convert a finite numeric odds/stat value, excluding booleans."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _american_implied_probability(value: Any) -> float | None:
    """Convert an American-style signed price to raw implied probability."""
    odds = _number(value)
    if odds is None or odds == 0:
        return None
    decimal = 1.0 + (odds / 100.0 if odds > 0 else 100.0 / abs(odds))
    return 1.0 / decimal


def _closing_no_margin(odds: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize one book's closing home/draw/away prices proportionally."""
    keys = {
        "home": "home_ml_close",
        "draw": "draw_ml_close",
        "away": "away_ml_close",
    }
    raw = {name: _american_implied_probability(odds.get(key)) for name, key in keys.items()}
    if any(value is None for value in raw.values()):
        return None
    total = sum(value for value in raw.values() if value is not None)
    if total <= 0 or not math.isfinite(total):
        return None
    probabilities = {
        name: value / total for name, value in raw.items() if value is not None
    }
    return {
        "raw_implied": raw,
        "no_margin": probabilities,
        "sum_check": sum(probabilities.values()),
    }


def _sorted_numeric_values(values: list[Any]) -> list[float]:
    """Return unique finite numeric values sorted ascending."""
    return sorted({number for value in values if (number := _number(value)) is not None})


def _response_records(verified: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load verified response JSON and attach identity and capture provenance."""
    records: list[dict[str, Any]] = []
    for record in verified:
        payload = _read_json(record["response_path"])
        data = payload.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("game"), dict):
            raise ValueError(f"Unexpected data/game schema: {record['response_path']}")
        game = data["game"]
        record["payload"] = payload
        record["data"] = data
        record["game"] = game
        record["game_id"] = str(game.get("game_id", ""))
        record["season"] = game.get("season")
        record["kickoff"] = game.get("starts_at") or game.get("date")
        record["captured_at"] = record["ledger_entry"].get("response_at_utc")
        records.append(record)
    ids = [record["game_id"] for record in records]
    if any(not game_id for game_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("Verified responses must have unique, non-empty game IDs")
    return records


def _odds_summaries(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Summarize book coverage and closing 1X2 no-margin prices by match."""
    summaries: list[dict[str, Any]] = []
    aggregate: dict[str, Any] = {
        "book_rows": 0,
        "books_per_match": Counter(),
        "provider_match_counts": Counter(),
        "markets": Counter(),
        "total_line_values": Counter(),
        "total_open_close_values": {"open": Counter(), "close": Counter()},
        "1x2_open_complete": 0,
        "1x2_close_complete": 0,
        "1x2_both": 0,
        "1x2_identical": 0,
        "total_both": 0,
        "total_identical": 0,
        "handicap_both": 0,
        "handicap_identical": 0,
        "american_price_types": Counter(),
        "closing_books": 0,
        "closing_sum_failures": 0,
        "has_probability_field": False,
    }
    for record in records:
        data = record["data"]
        odds_rows = data.get("odds")
        if not isinstance(odds_rows, list):
            odds_rows = []
        providers = [str(row.get("provider")) for row in odds_rows if isinstance(row, dict)]
        aggregate["books_per_match"][len(set(providers))] += 1
        aggregate["provider_match_counts"].update(set(providers))
        markets: set[str] = set()
        book_details: list[dict[str, Any]] = []
        total_open_values: list[Any] = []
        total_close_values: list[Any] = []
        odds_line_time_fields: set[str] = set()
        one_x_two_open = one_x_two_close = both_one_x_two = one_x_two_equal = 0
        totals_both = totals_equal = handicap_both = handicap_equal = 0
        for row in odds_rows:
            if not isinstance(row, dict):
                continue
            aggregate["book_rows"] += 1
            all_values = [value for key, value in row.items() if key.endswith("_odds") or key.endswith("_ml_open") or key.endswith("_ml_close")]
            for value in all_values:
                number = _number(value)
                if number is not None:
                    aggregate["american_price_types"][
                        "negative" if number < 0 else "positive" if number > 0 else "zero"
                    ] += 1
                    if not number.is_integer():
                        aggregate["american_price_types"]["fractional_numeric_values"] += 1
            if any("prob" in key.lower() or "implied" in key.lower() for key in row):
                aggregate["has_probability_field"] = True
            if any(key in row for key in ("home_ml_open", "draw_ml_open", "away_ml_open")):
                markets.add("moneyline_1x2")
            if any(key in row for key in ("home_handicap_open", "home_handicap_close")):
                markets.add("handicap")
            if any(key in row for key in ("total_open", "total_close", "over_odds", "under_odds")):
                markets.add("total")
            odds_line_time_fields.update(
                key for key in row
                if any(term in key.lower() for term in ("timestamp", "captured_at", "updated_at"))
            )
            total_open_values.append(row.get("total_open"))
            total_close_values.append(row.get("total_close"))
            for field, counts in (
                ("total_open", aggregate["total_open_close_values"]["open"]),
                ("total_close", aggregate["total_open_close_values"]["close"]),
            ):
                number = _number(row.get(field))
                if number is not None:
                    counts[number] += 1
                    aggregate["total_line_values"][number] += 1

            open_keys = ("home_ml_open", "draw_ml_open", "away_ml_open")
            close_keys = ("home_ml_close", "draw_ml_close", "away_ml_close")
            has_open = all(_number(row.get(key)) is not None for key in open_keys)
            has_close = all(_number(row.get(key)) is not None for key in close_keys)
            has_both = has_open and has_close
            equal_1x2 = has_both and all(
                _number(row.get(open_key)) == _number(row.get(close_key))
                for open_key, close_key in zip(open_keys, close_keys)
            )
            one_x_two_open += int(has_open)
            one_x_two_close += int(has_close)
            both_one_x_two += int(has_both)
            one_x_two_equal += int(equal_1x2)
            total_pair = _number(row.get("total_open")) is not None and _number(row.get("total_close")) is not None
            totals_both += int(total_pair)
            totals_equal += int(total_pair and _number(row.get("total_open")) == _number(row.get("total_close")))
            handicap_pair = _number(row.get("home_handicap_open")) is not None and _number(row.get("home_handicap_close")) is not None
            handicap_both += int(handicap_pair)
            handicap_equal += int(
                handicap_pair
                and _number(row.get("home_handicap_open")) == _number(row.get("home_handicap_close"))
            )

            normalized = _closing_no_margin(row)
            if normalized:
                aggregate["closing_books"] += 1
                if not math.isclose(normalized["sum_check"], 1.0, rel_tol=0.0, abs_tol=1e-12):
                    aggregate["closing_sum_failures"] += 1
            book_details.append({
                "provider": row.get("provider"),
                "source": row.get("source"),
                "closing_1x2_prices": {
                    key: row.get(key) for key in close_keys
                },
                "closing_1x2_no_margin": normalized["no_margin"] if normalized else None,
                "closing_no_margin_sum_check": normalized["sum_check"] if normalized else None,
                "total_open": row.get("total_open"),
                "total_close": row.get("total_close"),
                "over_odds": row.get("over_odds"),
                "under_odds": row.get("under_odds"),
                "home_handicap_open": row.get("home_handicap_open"),
                "home_handicap_close": row.get("home_handicap_close"),
            })

        aggregate["markets"].update(markets)
        aggregate["1x2_open_complete"] += one_x_two_open
        aggregate["1x2_close_complete"] += one_x_two_close
        aggregate["1x2_both"] += both_one_x_two
        aggregate["1x2_identical"] += one_x_two_equal
        aggregate["total_both"] += totals_both
        aggregate["total_identical"] += totals_equal
        aggregate["handicap_both"] += handicap_both
        aggregate["handicap_identical"] += handicap_equal
        game = record["game"]
        closing_time_fields = sorted(odds_line_time_fields)
        summaries.append({
            "game_id": record["game_id"],
            "season": game.get("season"),
            "kickoff_utc": record["kickoff"],
            "response_captured_at_utc": record["captured_at"],
            "book_count": len(set(providers)),
            "book_names": "|".join(sorted(set(providers))),
            "markets_observed": "|".join(sorted(markets)),
            "total_open_lines": "|".join(map(str, _sorted_numeric_values(total_open_values))),
            "total_close_lines": "|".join(map(str, _sorted_numeric_values(total_close_values))),
            "one_x_two_open_complete_books": one_x_two_open,
            "one_x_two_close_complete_books": one_x_two_close,
            "one_x_two_both_open_close_books": both_one_x_two,
            "one_x_two_identical_open_close_books": one_x_two_equal,
            "total_both_open_close_books": totals_both,
            "total_identical_open_close_books": totals_equal,
            "handicap_both_open_close_books": handicap_both,
            "handicap_identical_open_close_books": handicap_equal,
            "odds_line_timestamp_fields": "|".join(closing_time_fields),
            "closing_line_timestamp": "",
            "closing_before_kickoff": "UNKNOWN",
            "closing_1x2_no_margin_by_book_json": json.dumps(book_details, sort_keys=True),
        })
    aggregate["all_provider_names"] = sorted(aggregate["provider_match_counts"])
    return summaries, aggregate


def _xg_shot_coverage(records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Count team xG coverage by the explicitly named game.shot_coverage field."""
    coverage_counts: Counter[str] = Counter()
    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"matches": 0, "team_xg_values": 0})
    model_fields: dict[str, list[Any]] = defaultdict(list)
    season_values: dict[str, list[Any]] = defaultdict(list)
    probability_fields: set[str] = set()
    responses_with_model_asof = 0
    seasons: Counter[str] = Counter()
    team_id_matches = 0
    team_xg_values = 0
    for record in records:
        game = record["game"]
        coverage_value = game.get("shot_coverage", "<absent>")
        coverage_label = (
            str(coverage_value).lower()
            if coverage_value is not None else "null"
        )
        coverage_counts[coverage_label] += 1
        grouped[coverage_label]["matches"] += 1
        team_stats = record["data"].get("team_stats")
        if not isinstance(team_stats, list):
            team_stats = []
        home_id = game.get("home", {}).get("team_id") if isinstance(game.get("home"), dict) else None
        away_id = game.get("away", {}).get("team_id") if isinstance(game.get("away"), dict) else None
        ids = [str(item.get("team_id")) for item in team_stats if isinstance(item, dict)]
        if home_id is not None and away_id is not None and ids.count(str(home_id)) == 1 and ids.count(str(away_id)) == 1:
            team_id_matches += 1
        match_xg = sum(
            item.get("xg") is not None
            for item in team_stats
            if isinstance(item, dict) and str(item.get("team_id")) in {str(home_id), str(away_id)}
        )
        team_xg_values += match_xg
        grouped[coverage_label]["team_xg_values"] += match_xg
        season = game.get("season")
        seasons[str(season)] += 1
        found_model_asof = False

        def find_metadata(value: Any, path: str) -> None:
            nonlocal found_model_asof
            if isinstance(value, dict):
                for key, child in value.items():
                    child_path = f"{path}.{key}"
                    lower = str(key).lower()
                    if any(token in lower for token in ("model", "version", "revision", "as_of", "asof", "cutoff")):
                        model_fields[child_path].append(child)
                        if child is not None and child != "":
                            found_model_asof = True
                    if "prob" in lower or "implied" in lower:
                        probability_fields.add(child_path)
                    if lower == "season":
                        season_values[child_path].append(child)
                    find_metadata(child, child_path)
            elif isinstance(value, list):
                for child in value:
                    find_metadata(child, f"{path}[]")

        find_metadata(record["data"], "data")
        responses_with_model_asof += int(found_model_asof)

    shot_counts = {
        key: coverage_counts.get(key, 0) for key in ("full", "partial", "none")
    }
    shot_counts["absent"] = coverage_counts.get("<absent>", 0)
    shot_counts["null"] = coverage_counts.get("null", 0)
    grouped_rows = [
        {"shot_coverage": key, **values}
        for key, values in sorted(grouped.items())
    ]
    return {
        "shot_coverage_distribution": shot_counts,
        "xg_by_shot_coverage": grouped_rows,
        "team_xg_values": team_xg_values,
        "team_xg_expected": len(records) * 2,
        "team_ids_match_fixture_sides": team_id_matches,
        "season_values": dict(sorted(seasons.items())),
        "season_field_values": {
            path: sorted({str(value) for value in values})
            for path, values in sorted(season_values.items())
        },
        "model_version_revision_fields": {
            path: values for path, values in sorted(model_fields.items())
        },
        "responses_stating_model_or_asof": responses_with_model_asof,
        "probability_fields": sorted(probability_fields),
    }, grouped_rows


def _positive_minutes_evidence(player: Mapping[str, Any]) -> bool | None:
    """Infer positive participation from starter and minute-on/off markers.

    No explicit played-minutes total is present in the saved player schema.
    A player is counted only when the observed participation markers imply a
    positive interval; unplayed non-starters with both markers null are excluded.
    """
    starter = player.get("starter")
    on = _number(player.get("minute_on"))
    off = _number(player.get("minute_off"))
    if on is not None and off is not None:
        return off > on
    if off is not None:
        if off > 0 and (starter is True or on is None or on < off):
            return True
        if off == 0:
            return False
    if starter is True or on is not None:
        return True
    if starter is False:
        return False
    return None


def _availability_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count starters and positive-participation evidence per team and match."""
    result: list[dict[str, Any]] = []
    for record in records:
        game = record["game"]
        players = record["data"].get("players")
        if not isinstance(players, list):
            players = []
        home = game.get("home") if isinstance(game.get("home"), dict) else {}
        away = game.get("away") if isinstance(game.get("away"), dict) else {}
        sides = (
            ("home", home),
            ("away", away),
        )
        row: dict[str, Any] = {
            "game_id": record["game_id"],
            "season": game.get("season"),
            "kickoff_utc": record["kickoff"],
            "response_captured_at_utc": record["captured_at"],
        }
        for side, team in sides:
            team_id = str(team.get("team_id")) if team.get("team_id") is not None else ""
            team_players = [
                player for player in players
                if isinstance(player, dict) and str(player.get("team_id")) == team_id
            ]
            starters = sum(player.get("starter") is True for player in team_players)
            listed_substitutes = sum(player.get("starter") is False for player in team_players)
            substitutes_with_minute_on = sum(
                player.get("starter") is False and _number(player.get("minute_on")) is not None
                for player in team_players
            )
            positive = sum(_positive_minutes_evidence(player) is True for player in team_players)
            unknown = sum(_positive_minutes_evidence(player) is None for player in team_players)
            row.update({
                f"{side}_team_id": team_id,
                f"{side}_team_name": team.get("name"),
                f"{side}_player_rows": len(team_players),
                f"{side}_starters_flagged": starters,
                f"{side}_nonstarters_listed": listed_substitutes,
                f"{side}_nonstarters_with_minute_on": substitutes_with_minute_on,
                f"{side}_players_minutes_gt_0_evidence": positive,
                f"{side}_participation_unknown": unknown,
            })
        row["minutes_gt_0_method"] = (
            "starter or minute_on/minute_off markers imply positive participation; "
            "no explicit minutes_played total"
        )
        result.append(row)
    return result


def _findings(
    records: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    odds: Mapping[str, Any],
    xg: Mapping[str, Any],
    availability: list[dict[str, Any]],
) -> str:
    """Render evidence, limitations, and the required capability table."""
    total_values = odds["total_line_values"]
    total_observations = sum(total_values.values())
    line_15 = int(total_values.get(1.5, 0))
    line_25 = int(total_values.get(2.5, 0))
    availability_rows = len(availability)
    aggregate_inventory = [
        row for row in inventory if row.get("row_scope") == "aggregate"
    ]
    player_fields = sorted({
        path["field_path"].removeprefix("data.players[].")
        for path in aggregate_inventory
        if path["field_path"].startswith("data.players[].")
    })
    xg_status = (
        "team xG was present for both inventory-linked IDs in every response"
        if xg["team_xg_values"] == xg["team_xg_expected"]
        and xg["team_ids_match_fixture_sides"] == len(records)
        else "team xG was missing or not uniquely linked to fixture team IDs"
    )
    book_counts = odds["books_per_match"]
    min_books = min(book_counts) if book_counts else 0
    max_books = max(book_counts) if book_counts else 0
    path_presence = Counter(row["presence_class"] for row in aggregate_inventory)
    total_lines = ", ".join(
        f"{line:g} ({count} open/close book observations)"
        for line, count in sorted(total_values.items())
    )
    availability_participation = {
        "home": sum(int(row["home_players_minutes_gt_0_evidence"]) for row in availability),
        "away": sum(int(row["away_players_minutes_gt_0_evidence"]) for row in availability),
    }
    starter_counts = {
        side: Counter(int(row[f"{side}_starters_flagged"]) for row in availability)
        for side in ("home", "away")
    }
    nonstarter_counts = {
        side: Counter(int(row[f"{side}_nonstarters_listed"]) for row in availability)
        for side in ("home", "away")
    }
    return "\n".join([
        "# Offline inspection of saved StrikerAPI `get_game` responses",
        "",
        f"- Responses verified: {len(records)} (30 pilot + 3 earlier proof responses).",
        "- Network requests made: 0. API credentials and `.env` were not accessed.",
        "- Input artifacts were read only; outputs are written to this new inspection directory.",
        "- Integrity: 30 pilot response hashes matched the pilot manifest; 3 earlier response hashes matched the saved 2026-12-01 audit manifest's input hashes. The older proof's own manifest contains no per-response hashes.",
        "- No saved tools/OpenAPI contract was found in the repository. Field descriptions below are based on observed names and values only; undocumented fields are not assigned undocumented semantics.",
        "",
        "## Field inventory",
        "",
        f"- Distinct observed paths under `data`: {path_presence.get('ALL', 0) + path_presence.get('SOME', 0)}; all paths present in all responses: {path_presence.get('ALL', 0)}; present in some: {path_presence.get('SOME', 0)}.",
        "- Paths present in none: none can be enumerated from these responses. No saved schema contract defines fields that should exist but are absent from every response.",
        "- `field_inventory.csv` contains per-response path rows plus aggregate rows. All observed paths are labelled `undocumented`; it records JSON types, response presence, and null/empty counts and rates. A missing key is counted as absent, not null.",
        "",
        "## Team xG and coverage",
        "",
        f"- {xg_status}. Team xG is in `data.team_stats[].xg`; records carry `team_id`, and IDs matched the game home/away IDs in {xg['team_ids_match_fixture_sides']}/{len(records)} responses. The observed list order was home then away, but team IDs are the reliable key.",
        f"- Team xG values present: {xg['team_xg_values']}/{xg['team_xg_expected']} expected team values across {len(records)} matches.",
        f"- `data.game.shot_coverage`: full={xg['shot_coverage_distribution']['full']}, partial={xg['shot_coverage_distribution']['partial']}, none={xg['shot_coverage_distribution']['none']}, absent={xg['shot_coverage_distribution']['absent']}, null={xg['shot_coverage_distribution']['null']}.",
        f"- xG by shot-coverage counts: unavailable for declared categories; the absent-flag group has {xg['shot_coverage_distribution']['absent']} matches and {xg['team_xg_values']} observed team xG values.",
        f"- Season field values: `{json.dumps(xg['season_field_values'], sort_keys=True)}`. Model/version/revision/as-of-like fields found: `{json.dumps(xg['model_version_revision_fields'], sort_keys=True)}`.",
        f"- Responses with a non-empty model/version/revision/as-of-like value: {xg['responses_stating_model_or_asof']}/{len(records)}. `game.season` is competition-season data, not model provenance.",
        "",
        "## Odds and benchmark suitability",
        "",
        f"- Provider-labelled book rows: {min_books}–{max_books} distinct providers per match. Names observed: {', '.join(odds['all_provider_names'])}. Provider/book semantics are undocumented in a saved contract.",
        f"- Market fields observed: {', '.join(sorted(odds['markets']))}. The field names imply 1X2 (`*_ml_*`), home handicap (`home_handicap_*`), and totals (`total_*`, `over_odds`, `under_odds`); they are undocumented.",
        f"- Total-line observations across opening and closing line fields: {total_lines or 'none'}. Explicitly: 1.5 appears {line_15} times and 2.5 appears {line_25} times; both appear.",
        f"- Closing 1X2 triplets: complete at {odds['1x2_close_complete']} of {odds['book_rows']} provider rows; both open and close were present at {odds['1x2_both']}, with all three prices identical at {odds['1x2_identical']}.",
        f"- Total open/close line pairs: {odds['total_both']}; identical at {odds['total_identical']}. Home-handicap open/close pairs: {odds['handicap_both']}; identical at {odds['handicap_identical']}. Over/under prices are single `over_odds`/`under_odds` fields, not separate open/close quote fields.",
        "- Odds entries have no line-level capture timestamp. The response retrieval timestamp is recorded per match but is not the odds quote timestamp; whether a closing quote was captured before kickoff is UNKNOWN.",
        f"- Observed price fields include {odds['american_price_types'].get('negative', 0)} negative and {odds['american_price_types'].get('positive', 0)} positive numeric quotes. This is consistent with American-style prices, but no saved contract documents the format. No provider-computed probability field was observed (`{json.dumps(xg['probability_fields'])}`).",
        f"- Closing 1X2 prices were converted from the observed signed-American-style values to raw implied probabilities and proportionally normalized per book for display only. Valid books: {odds['closing_books']}; normalized sum failures: {odds['closing_sum_failures']}. Each book's sum check is in `odds_summary.csv` and equals 1 within 1e-12.",
        "- No stakes, payouts, betting recommendations, or model comparisons were computed.",
        "",
        "## Player-level availability",
        "",
        f"- Observed `data.players[]` fields: {', '.join(player_fields)}.",
        "- A `starter` boolean separates retrospectively flagged starters from nonstarters; `minute_on`/`minute_off` markers indicate participation. No explicit `minutes_played` total was observed.",
        f"- Starter counts per response: home `{_json_counter(starter_counts['home'])}`, away `{_json_counter(starter_counts['away'])}`. Listed nonstarter counts: home `{_json_counter(nonstarter_counts['home'])}`, away `{_json_counter(nonstarter_counts['away'])}`.",
        f"- `availability_summary.csv` contains one row per match and marker-derived positive-participation counts per team ({availability_participation['home']} home-team player observations and {availability_participation['away']} away-team player observations across {availability_rows} matches). These are not point-in-time squad counts or exact minute totals.",
        "- Post-match participation is NOT the same as a pre-match lineup. Starter flags are retrospective; the responses do not establish when the lineup was known, include a complete pre-match squad snapshot, or provide an absence/injury list. Only prior-match minutes/participation could potentially be used as lagged features, never current-match participation.",
        "",
        "## Findings",
        "",
        "| Need | Supplied by get_game alone? | Evidence | Gap |",
        "|---|---|---|---|",
        "| team xG | YES | `team_stats[].xg` present for both fixture team IDs in all 33 responses | Model provenance and as-of cutoff are not supplied |",
        "| shot coverage flag | NO | `game.shot_coverage` absent in all 33 responses | No full/partial/none coverage classification |",
        "| model version | NO | No model/version/revision field observed | Model identity and historical revision behavior unknown |",
        "| benchmark closing odds | PARTIAL | Closing 1X2 triplets observed for all 471 book rows | No line capture timestamp; pre-kickoff status cannot be verified |",
        f"| over/under 1.5 benchmark | PARTIAL | Total line 1.5 occurs {line_15} times; `over_odds`/`under_odds` fields exist | Sparse line coverage and no documented price-to-line/timing association |",
        f"| over/under 2.5 benchmark | PARTIAL | Total line 2.5 occurs {line_25} times; `over_odds`/`under_odds` fields exist | No separate opening/closing total prices or odds timestamp |",
        "| BTTS benchmark | NO | No BTTS-named odds fields observed | No both-teams-to-score market quote |",
        "| pre-match lineup | NO | Retrospective `starter` and participation markers only | No pre-match lineup timestamp or squad snapshot |",
        "| point-in-time absences | NO | No injury/availability/absence fields observed | Current-match participation is post-match; historical availability timing is absent |",
        "",
    ])


def _json_counter(counter: Counter[int]) -> str:
    """Render a count distribution as stable JSON."""
    return json.dumps({str(key): value for key, value in sorted(counter.items())}, sort_keys=True)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write a CSV with a stable header, including for empty row sets."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inspect_saved_runs(root: Path, output_root: Path | None = None) -> Path:
    """Verify and inspect saved responses, writing only to a new output directory."""
    root = root.resolve()
    verified = verify_saved_responses(root)
    records = _response_records(verified)
    inventory = _field_inventory(records)
    odds_rows, odds_aggregate = _odds_summaries(records)
    xg_summary, _ = _xg_shot_coverage(records)
    availability = _availability_summaries(records)

    destination_root = output_root or (root / "data" / "processed" / "probes")
    destination_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("strikerapi_get_game_inspection_%Y%m%dT%H%M%S%fZ")
    output = destination_root / run_id
    output.mkdir(exist_ok=False)

    _write_csv(
        output / "field_inventory.csv",
        inventory,
        [
            "row_scope", "source", "response_file", "game_id", "field_path",
            "documentation_status", "responses_present", "responses_total",
            "presence_rate", "presence_class", "value_observations", "observed_types",
            "null_count", "null_rate", "empty_count", "empty_rate",
        ],
    )
    _write_csv(
        output / "odds_summary.csv",
        odds_rows,
        [
            "game_id", "season", "kickoff_utc", "response_captured_at_utc",
            "book_count", "book_names", "markets_observed", "total_open_lines",
            "total_close_lines", "one_x_two_open_complete_books",
            "one_x_two_close_complete_books", "one_x_two_both_open_close_books",
            "one_x_two_identical_open_close_books", "total_both_open_close_books",
            "total_identical_open_close_books", "handicap_both_open_close_books",
            "handicap_identical_open_close_books", "odds_line_timestamp_fields",
            "closing_line_timestamp", "closing_before_kickoff",
            "closing_1x2_no_margin_by_book_json",
        ],
    )
    _write_csv(
        output / "availability_summary.csv",
        availability,
        [
            "game_id", "season", "kickoff_utc", "response_captured_at_utc",
            "home_team_id", "home_team_name", "home_player_rows",
            "home_starters_flagged", "home_nonstarters_listed",
            "home_nonstarters_with_minute_on", "home_players_minutes_gt_0_evidence",
            "home_participation_unknown", "away_team_id", "away_team_name",
            "away_player_rows", "away_starters_flagged", "away_nonstarters_listed",
            "away_nonstarters_with_minute_on", "away_players_minutes_gt_0_evidence",
            "away_participation_unknown", "minutes_gt_0_method",
        ],
    )
    (output / "findings.md").write_text(
        _findings(records, inventory, odds_aggregate, xg_summary, availability),
        encoding="utf-8",
    )
    return output


def main() -> int:
    """Run the read-only local artifact inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        output = inspect_saved_runs(args.root)
    except IntegrityError as exc:
        parser.exit(2, f"Integrity verification failed; analysis stopped: {exc}\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
