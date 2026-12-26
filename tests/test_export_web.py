"""The explainer site's exported model: repeatable, current, and consistent with the results."""

import json
import re
from pathlib import Path

import pytest

from cokeeper.export_web import EXPORT, FIXTURE, MODEL, SITE, export
from cokeeper.report import pct


@pytest.fixture(scope="module")
def exported():
    return export()


def same(a, b, path="$"):
    """Equal apart from floating-point noise between machines."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert abs(a - b) < 1e-5, path
    else:
        assert a == b, path


def test_export_is_deterministic(exported):
    assert export() == exported


@pytest.mark.parametrize("name", [MODEL, EXPORT, FIXTURE])
def test_committed_export_is_current(name, exported):
    """If this fails, run `make web-model` and commit the result."""
    committed = json.loads((SITE / name).read_text(encoding="utf-8"))
    same(json.loads(exported[name]), committed)


def test_export_agrees_with_published_results(exported):
    results = json.loads(Path("results/results.json").read_text())
    final = results["final_year"]["models"][results["final_model"]]
    rows = json.loads(exported[FIXTURE])["ledger"]
    assert len(rows) >= 300
    accuracy = sum(r["top3"][0] == r["actual"] for r in rows) / len(rows)
    assert accuracy == pytest.approx(final["accuracy"], abs=1e-9)
    tiers = results["splits"]["year"][-1]["confidence"][results["final_model"]]["tiers"]
    at_green = next(
        p
        for p in json.loads(exported[EXPORT])["curve"]
        if p["threshold"] == results["thresholds"]["green"]
    )
    assert at_green["rows"] == tiers["green"]["n"]
    assert at_green["accuracy"] == pytest.approx(tiers["green"]["accuracy"], abs=1e-9)


def test_readme_summary_matches_results():
    """The 60-second read is typed by hand, so check each of its percentages."""
    results = json.loads(Path("results/results.json").read_text())
    final, rule = results["final_model"], results["rule_selected_model"]
    last = results["splits"]["year"][-1]
    green = last["confidence"][final]["tiers"]["green"]
    random = [f["models"][final]["accuracy"] for f in results["splits"]["random"]]
    expected = [
        last["models"][final]["accuracy"],
        last["models"]["vendor_lookup_matched"]["accuracy"],
        green["share"],
        green["accuracy"],
        sum(random) / len(random),
        last["models"][rule]["accuracy"],
    ]
    summary = Path("README.md").read_text().split("## 60-second read")[1].split("\n## ")[0]
    assert re.findall(r"[\d.]+%", summary) == [pct(x) for x in expected]
