import argparse
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


def quantile(values, fraction):
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = math.floor(index)
    return ordered[lower] + (ordered[math.ceil(index)] - ordered[lower]) * (
        index - lower
    )


def load(directory):
    with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    evidence = json.loads((directory / "evidence.json").read_text())
    return rows, evidence


def statistics(rows, window):
    duration = (window["end_ns"] - window["start_ns"]) / 1e9
    result = {
        "requests": len(rows),
        "duration_s": duration,
        "input_tokens": sum(row["prompt_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "external_hit_requests": sum(
            (row["cache"] or {}).get("host", 0) > 0 for row in rows
        ),
        "external_hit_tokens": sum((row["cache"] or {}).get("host", 0) for row in rows),
        "device_hit_tokens": sum((row["cache"] or {}).get("device", 0) for row in rows),
        "multi_token_first_chunks": sum(row["first_chunk_tokens"] != 1 for row in rows),
    }
    for metric in ("ttft_ms", "e2e_ms", "tpot_ms", "lag_ms"):
        values = [row[metric] for row in rows if row[metric] is not None]
        result[metric] = {
            name: quantile(values, fraction)
            for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
        }
        result[metric]["mean"] = mean(values)
    result["completed_rps"] = len(rows) / duration
    result["output_tok_s"] = result["output_tokens"] / duration
    return result


def interval(pairs):
    blocks = defaultdict(list)
    for direct, relay in pairs:
        blocks[int(direct["scheduled_s"] // 30)].append(
            (direct["ttft_ms"], relay["ttft_ms"])
        )
    groups = list(blocks.values())
    rng = random.Random(27183)
    estimates = defaultdict(list)
    for _ in range(2000):
        sample = [
            pair for group in rng.choices(groups, k=len(groups)) for pair in group
        ]
        baseline, treatment = map(sorted, zip(*sample))
        for name, fraction in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
            estimates[name].append(
                quantile(treatment, fraction) - quantile(baseline, fraction)
            )
    return {
        name: [quantile(values, 0.025), quantile(values, 0.975)]
        for name, values in estimates.items()
    }


def analyze(directory):
    observations = {}
    report = {}
    bindings = set()
    configs = {}
    for arm in ("direct", "relay"):
        rows, evidence = load(directory / arm)
        bindings.add(evidence["binding_sha256"])
        config = json.loads((directory / arm / "engine.json").read_text())
        if arm == "relay":
            for engine in config.values():
                if engine["policy"][0].pop("gpu_read_relay") != {
                    "destination": 0,
                    "via": 1,
                }:
                    raise ValueError("Unexpected GPU relay rule")
        configs[arm] = config
        observations[arm] = {(row["phase"], row["index"]): row for row in rows}
        if len(observations[arm]) != len(rows) or any("error" in row for row in rows):
            raise ValueError(f"Duplicate or failed requests in {arm}")
        report[arm] = {}
        for phase, observation in evidence["phases"].items():
            selection = [row for row in rows if row["phase"] == phase]
            if observation["window"]["requests"] != len(selection):
                raise ValueError(f"Request count mismatch in {arm}/{phase}")
            report[arm][phase] = dict(
                statistics(selection, observation["window"]), **observation["totals"]
            )
        seed = {row["index"]: row for row in rows if row["phase"] == "seed"}
        repeat = [row for row in rows if row["phase"] == "repeat"]
        if seed.keys() != {row["index"] for row in repeat} or any(
            seed[row["index"]]["input_sha"] != row["input_sha"]
            or seed[row["index"]]["instance"] == row["instance"]
            for row in repeat
        ):
            raise ValueError(f"Repeated inputs or instance reversal differ in {arm}")
        report[arm]["repeat"]["equal_seed_output_hash"] = sum(
            seed[row["index"]]["output_sha"] == row["output_sha"] for row in repeat
        )
    if len(bindings) != 1 or configs["direct"] != configs["relay"]:
        raise ValueError("Different Store binaries or engine settings")
    if observations["direct"].keys() != observations["relay"].keys():
        raise ValueError("Different trace selection")
    report["comparison"] = {}
    for phase in ("seed", "repeat"):
        pairs = [
            (row, observations["relay"][key])
            for key, row in observations["direct"].items()
            if key[0] == phase
        ]
        for direct, relay in pairs:
            for field in (
                "rid",
                "input_sha",
                "instance",
                "scheduled_s",
                "output_tokens",
                "prompt_tokens",
            ):
                if direct[field] != relay[field]:
                    raise ValueError(f"Unmatched request: {direct['index']} {field}")
        report["comparison"][phase] = {
            "ttft_quantile_delta_ci_ms": interval(pairs),
            "equal_cache_breakdown": sum(
                direct["cache"] == relay["cache"] for direct, relay in pairs
            ),
            "equal_external_hit_tokens": sum(
                (direct["cache"] or {}).get("host", 0)
                == (relay["cache"] or {}).get("host", 0)
                for direct, relay in pairs
            ),
            "equal_output_hash": sum(
                direct["output_sha"] == relay["output_sha"] for direct, relay in pairs
            ),
        }
        matched = [
            (direct["ttft_ms"], relay["ttft_ms"])
            for direct, relay in pairs
            if direct["cache"] == relay["cache"]
            and direct["output_sha"] == relay["output_sha"]
        ]
        if matched:
            baseline, treatment = zip(*matched)
            report["comparison"][phase]["same_cache_and_output"] = {
                "requests": len(matched),
                "ttft_quantile_delta_ms": {
                    name: quantile(treatment, fraction) - quantile(baseline, fraction)
                    for name, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))
                },
            }
    if report["direct"]["repeat"].get("relay_bytes", 0) or not report["relay"][
        "repeat"
    ].get("relay_bytes"):
        raise ValueError("Missing A/B route separation")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
