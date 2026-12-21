"""Reconcile the original and corrected paired blocks of a relay study."""

import argparse
import json
from pathlib import Path
from statistics import median

from bandwidth_calibrate import calibrate
from bandwidth_study import load, replay, separate_depths
from bandwidth_summary import groups, require, summarize


def comparison_key(record):
    spec = record["spec"]
    return tuple(spec[k] for k in ("n", "length", "w", "k", "seed"))


def verify_replacements(original, corrected, replacements, index, dirty):
    """Every depth at the affected split must be replaced, even clean peers."""
    keys = {comparison_key(r) for r in original if r["name"] in dirty}
    expected = {r["name"] for r in original if comparison_key(r) in keys}
    mapping = {item["window"]: item for item in index}
    require(
        dirty <= expected and set(mapping) == expected and len(mapping) == len(index),
        "missing peer, duplicate or extraneous replacement",
    )
    for a, b in zip(original, corrected, strict=True):
        name = a["name"]
        if name not in mapping:
            require(a == b, "unaffected row changed")
            continue
        m = mapping[name]
        require(
            b["spec"] == a["spec"]
            and b == dict(replacements[m["index"]], name=name)
            and m["retry"] == (name in dirty)
            and m["old_gib_s"] == a["gib_s"]
            and m["new_gib_s"] == b["gib_s"],
            "bad replacement or plan",
        )
    return len(keys)


def grid_changes(original, corrected, dirty):
    """Quantify rerun sensitivity. No original measurements enter calibration."""
    paired = []
    for old, new in zip(original, corrected, strict=True):
        require(
            old["spec"] == new["spec"] and old["name"] == new["name"],
            "grid or order changed",
        )
        paired.append(
            dict(
                retry=old["name"] in dirty,
                change=100 * (new["gib_s"] / old["gib_s"] - 1),
            )
        )
    deltas = {}
    for (retry,), part in groups(paired, ["retry"]).items():
        changes = [r["change"] for r in part]
        deltas["retry" if retry else "other"] = dict(
            windows=len(part),
            median_change_pct=median(changes),
            median_abs_change_pct=median(map(abs, changes)),
            faster=sum(x > 0 for x in changes),
        )
    return deltas


def fit_summary(raw):
    rows = [summarize(r) for r in raw]
    result = calibrate(rows)
    return dict(
        choice=result["choice"],
        profile=result["profile"],
        peaks=[
            {k: v[k] for k in ("p", "w", "n", "k", "peak")}
            for v in separate_depths(rows)
        ],
    )


def audit(root):
    evidence = load(root / "retry-evidence.json")
    counts = evidence["counts"]
    failures = evidence["incidents"]
    repairs = list(replay(root, "p1repair"))
    index = evidence["replacements"]
    require(
        sorted(r["index"] for r in index) == list(range(len(repairs))),
        "repair ledger is incomplete",
    )
    dirty = {}
    for name, cnt in counts.items():
        bad = [r for r in failures if r["phase"] == name]
        dirty[name] = {r["id"] for r in bad}
        require(
            len(dirty[name]) == cnt["impacted"]
            and sum(r["wqe"] for r in bad) == cnt["wqe"]
            and sum(r["paused"] for r in bad) == cnt["paused"],
            "inconsistent incident counts",
        )
    phases = {r["phase"] for r in index}
    require(
        set(counts) >= {r["phase"] for r in failures} == phases | {"ratio"},
        "unaccounted incident",
    )
    out = {"repeated_groups": {}}
    for name in sorted(phases):
        out["repeated_groups"][name] = verify_replacements(
            list(replay(root, name + "pilot")),
            list(replay(root, name)),
            repairs,
            [r for r in index if r["phase"] == name],
            dirty[name],
        )
    if "ratio" in load(root / "archives.json"):
        original = list(replay(root, "ratiopilot"))
        corrected = list(replay(root, "ratio"))
        out["grid_change"] = grid_changes(original, corrected, dirty["ratio"])
        out["corrected"] = fit_summary(corrected)
        out["discarded"] = fit_summary(original)
        if (root / "calibration.json").is_file():
            require(
                load(root / "calibration.json")["profile"]
                == out["corrected"]["profile"],
                "published profile differs from corrected fit",
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
