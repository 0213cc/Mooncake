import argparse
import csv
import json
from bisect import bisect_left
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from adaptive_load_summary import (
    RELAY_READS_48,
    compare,
    load_arm,
    verify_config,
)
from analyze import read_shards
from engine_config import MAX_PROFILE_PAGES
from prefix_summary import LAYER_BYTES, LAYERS, require, verify_pages


ARMS = ("direct4", "adaptive", "adaptive16")
TIERS = (16, 32, 48)
PROFILE_PAGES = range(TIERS[0], MAX_PROFILE_PAGES + 1)
ROUTES = {(32, 16): "adaptive16", (48, 22): "adaptive", (48, 26): "adaptive16"}
SLOTS = 32
BYTE_LIMIT = 18 * 1024**2
WORKERS = 8


def limit(pages, slots=SLOTS, capacity=BYTE_LIMIT):
    return min(max(0, pages - 1), slots, capacity // LAYER_BYTES)


def pipeline(count, first, second, startup, workers=WORKERS):
    if not count:
        return 0.0
    available = [0.0] * workers
    ingress = startup
    delivery = 0.0
    for index in range(count):
        worker = index % workers
        ingress = max(ingress, available[worker]) + first
        delivery = max(delivery, ingress) + second
        available[worker] = delivery
    return delivery


@dataclass(frozen=True)
class Model:
    fixed_us: float
    direct_us: float
    local_us: float
    shared_us: float
    first_us: float
    second_us: float
    startup_us: float
    ready_ms: float
    post_ms: float

    def typical_us(self, pages, local):
        return self.fixed_us + self.direct_us * pages + self.local_us * local

    def saving_us(self, pages, count, ideal=False):
        require(0 <= count <= limit(pages), "Infeasible number of relay reads")
        direct = (pages - count) * self.direct_us + count * self.shared_us
        relay = pipeline(
            count, self.first_us, 0.0 if ideal else self.second_us, self.startup_us
        )
        return pages * self.direct_us - max(direct, relay)


@dataclass(frozen=True)
class Trace:
    local: np.ndarray
    service_ms: np.ndarray
    idle_ms: np.ndarray

    def select(self, indices):
        return Trace(
            self.local[indices], self.service_ms[indices], self.idle_ms[indices]
        )

    def finish(self, fraction=1.0):
        return (self.idle_ms + self.service_ms * fraction).max(axis=1)

    def replay(self, model, pages, count, ideal=False):
        gain = model.saving_us(pages, count, ideal)
        fraction = 1 - gain / model.typical_us(pages, self.local)
        return self.finish(fraction[:, None])


@dataclass(frozen=True)
class Observations:
    pages: np.ndarray
    minute: np.ndarray
    traces: dict
    ttft_ms: dict
    since_start_ms: np.ndarray
    all_ttft_ms: dict


def read_archive(root):
    verify_pages(root, ARMS, RELAY_READS_48)
    routes = json.loads((root.parent / "route-checks.json").read_text())
    rows, confirmed, layers = {}, {}, {}
    for name in ARMS:
        directory = root / name
        verify_config(name, json.loads((directory / "config.json").read_text()))
        rows[name], confirmed[name], stats = load_arm(directory)
        if name == "direct4":
            binding = stats["binding_sha256"]
        else:
            compare(rows["direct4"], rows[name])
            require(binding == stats["binding_sha256"], "Build mismatch")
        counts = stats["layer_calls_by_remote_pages"]
        expected_tx = 0
        for (pages, count), arm in ROUTES.items():
            if name != arm:
                continue
            for rank in range(2):
                check = routes[f"br{12 if name == 'adaptive' else 16}-{rank}-{pages}"]
                admitted = check["admissions"][f"{rank}->{rank + 2}"]
                require(
                    check["planned_bytes_per_layer"] == count * LAYER_BYTES
                    and admitted["requests"] == count * LAYERS,
                    "Inconsistent relay count",
                )
            expected_tx += counts[pages] * count * LAYER_BYTES
        actual_tx = sum(stats["hardware"]["donor_tx_bytes"])
        require(abs(expected_tx - actual_tx) <= 4096, "Unexpected donor traffic")
        layers[name] = [
            list(read_shards(directory, f"layers-{rank}")) for rank in range(2)
        ]
    matched = sorted(
        set.intersection(*(set(batches) for batches in confirmed.values()))
    )
    pages = np.array([2 * confirmed["direct4"][batch][0] for batch in matched])
    traces, ttft, full = {}, {}, {}
    for name in ARMS:
        starts, spans, local, times = [], [], [], []
        for batch, size in zip(matched, pages, strict=True):
            pair = rows[name][2 * batch : 2 * batch + 2]
            require(all(row["batch_id"] == batch for row in pair), "Unsorted pairs")
            start = min(row["send_ns"] for row in pair)
            ranks = []
            for rank in layers[name]:
                begin = bisect_left(rank, [start])
                ranks.append([entry[:2] for entry in rank[begin : begin + LAYERS]])
            spans.append(ranks)
            local.append(sum(row["pages"] for row in pair) - size)
            starts.append([row["send_ns"] for row in pair])
            times.append([row["ttft_ms"] for row in pair])
        clock = np.array(spans, dtype=np.int64)
        origin = clock[:, :, 0, 0].min(axis=1)
        service = clock[:, :, :, 1] - clock[:, :, :, 0]
        require(np.all(clock[:, :, 1:, 0] >= clock[:, :, :-1, 1]), "Overlapping reads")
        idle = clock[:, :, -1, 1] - origin[:, None] - service.sum(axis=2)
        traces[name] = Trace(np.array(local), service.sum(axis=2) / 1e6, idle / 1e6)
        ttft[name] = np.array(times)
        if name == "direct4":
            since_start = ttft[name] + (np.array(starts) - origin[:, None]) / 1e6
        full[name] = {
            size: np.array(
                [row["ttft_ms"] for row in rows[name] if row["target"] * 2 == size]
            )
            for size in TIERS
        }
    return Observations(
        pages, np.array(matched) // 360, traces, ttft, since_start, full
    )


def fit(data):
    train = data.minute < 6
    direct = data.traces["direct4"].select(train)
    features = np.column_stack((np.ones(train.sum()), data.pages[train], direct.local))
    service_us = direct.service_ms.mean(axis=1) * 1000 / LAYERS
    fixed, marginal, local = least_squares(
        lambda params: features @ params - service_us,
        np.linalg.lstsq(features, service_us, rcond=None)[0],
        loss="soft_l1",
        f_scale=50,
    ).x
    gains = {}
    for (pages, count), name in ROUTES.items():
        indices = data.pages[train] == pages
        relay = data.traces[name].service_ms[train][indices].mean(axis=1)
        gains[pages, count] = np.median(service_us[indices] - relay * 1000 / LAYERS)
    relief = max(gain / count for (_, count), gain in gains.items())
    constrained = [
        (count, marginal * pages - gain)
        for (pages, count), gain in gains.items()
        if gain < relief * count - 1e-6
    ]
    require(len(constrained) == 2, "Cannot identify two donor-limited anchors")
    first, offset = np.polyfit(*zip(*constrained), 1)
    second = first / 2
    require(0 < relief <= marginal and 0 < first <= offset, "Infeasible path costs")
    finish = direct.finish()
    target = data.since_start_ms[train].mean(axis=1)
    ready, post = least_squares(
        lambda params: np.maximum(finish, params[0]) + params[1] - target,
        [np.median(finish), np.median(target - finish)],
        bounds=(0, np.inf),
        loss="soft_l1",
    ).x
    model = Model(
        fixed,
        marginal,
        local,
        marginal - relief,
        first,
        second,
        offset - second,
        ready,
        post,
    )
    for (pages, count), gain in gains.items():
        require(abs(model.saving_us(pages, count) - gain) < 1e-6, "Anchor mismatch")
    return model


def workload(data, model, pages):
    def training(size):
        return data.traces["direct4"].select((data.minute < 6) & (data.pages == size))

    require(pages >= TIERS[0], "Below the smallest observed batch")
    if pages in TIERS:
        return training(pages)
    if pages > TIERS[-1]:
        trace = training(TIERS[-1])
        scale = model.typical_us(pages, trace.local) / model.typical_us(
            TIERS[-1], trace.local
        )
        return replace(trace, service_ms=trace.service_ms * scale[:, None])
    lower = max(size for size in TIERS if size < pages)
    upper = min(size for size in TIERS if size > pages)
    left, right = training(lower), training(upper)
    length = min(len(left.local), len(right.local))

    def ordered(trace):
        ranks = np.linspace(0, len(trace.local) - 1, length).round().astype(int)
        return trace.select(np.argsort(trace.finish())[ranks])

    left, right = ordered(left), ordered(right)
    weight = (pages - lower) / (upper - lower)
    return Trace(
        left.local * (1 - weight) + right.local * weight,
        left.service_ms * (1 - weight) + right.service_ms * weight,
        left.idle_ms * (1 - weight) + right.idle_ms * weight,
    )


def waits(finish, ready):
    return np.maximum(finish - ready, 0.0)


def tail_change(baseline, candidate):
    return float(np.percentile(candidate, 95) - np.percentile(baseline, 95))


def simulate(trace, model, pages, count, ready):
    direct = waits(trace.finish(), ready)
    ideal = waits(trace.replay(model, pages, count, ideal=True), ready)
    relay = waits(trace.replay(model, pages, count), ready)
    return dict(
        pages=pages,
        relay=count,
        direct=pages - count,
        pct=100 * count / pages,
        mib=count * LAYER_BYTES / 1024**2,
        ingress_ms=(direct - ideal).mean(),
        exposed_ms=(relay - ideal).mean(),
        gain_ms=(direct - relay).mean(),
        p95_delta_ms=tail_change(direct, relay),
    )


def choose(candidates, margin):
    eligible = [
        row
        for row in candidates
        if row["relay"] > 0 and row["gain_ms"] > margin and row["p95_delta_ms"] <= 0
    ]
    return max(
        eligible, key=lambda row: (row["gain_ms"], -row["relay"]), default=candidates[0]
    )


def margin_sensitivity(checks, decisions):
    findings = []
    for minutes, percentile in (
        ((7, 8), 90),
        ((7, 8), 95),
        ((7, 8), 100),
        ((7,), 95),
        ((8,), 95),
    ):
        errors = [
            item["overestimate_ms"] for item in checks if item["minute"] in minutes
        ]
        margin = max(0.0, np.percentile(errors, percentile))
        first = next(
            (row["pages"] for row in decisions if row["peak_gain_ms"] > margin), None
        )
        findings.append(
            dict(
                minutes=minutes, percentile=percentile, margin_ms=margin, first_on=first
            )
        )
    return findings


def validate(data, model):
    checks = []
    for (pages, count), name in ROUTES.items():
        for minute in range(6, 10):
            mask = (data.pages == pages) & (data.minute == minute)
            trace = data.traces["direct4"].select(mask)
            prediction = simulate(trace, model, pages, count, model.ready_ms)
            direct = waits(trace.finish(), model.ready_ms)
            observed = waits(data.traces[name].select(mask).finish(), model.ready_ms)
            ttft_gain = (
                data.ttft_ms["direct4"][mask] - data.ttft_ms[name][mask]
            ).mean()
            checks.append(
                dict(
                    minute=minute + 1,
                    pages=pages,
                    relay=count,
                    batches=int(mask.sum()),
                    predicted_ms=prediction["gain_ms"],
                    observed_proxy_ms=(direct - observed).mean(),
                    ttft_gain_ms=ttft_gain,
                    overestimate_ms=prediction["gain_ms"] - ttft_gain,
                )
            )
    errors = [check["overestimate_ms"] for check in checks if check["minute"] <= 8]
    return max(0.0, np.percentile(errors, 95)), checks


def evidence(data, model):
    records = []
    for (pages, count), name in ROUTES.items():
        full = data.pages == pages
        test = full & (data.minute >= 8)
        direct = data.traces["direct4"].select(test)
        relay = data.traces[name].select(test)
        prediction = simulate(direct, model, pages, count, model.ready_ms)
        baseline = data.all_ttft_ms["direct4"][pages]
        trial = data.all_ttft_ms[name][pages]
        records.append(
            dict(
                pages=pages,
                relay=count,
                test_batches=int(test.sum()),
                test_predicted_ms=prediction["gain_ms"],
                test_proxy_ms=(
                    waits(direct.finish(), model.ready_ms)
                    - waits(relay.finish(), model.ready_ms)
                ).mean(),
                test_proxy_p95_delta_ms=tail_change(
                    waits(direct.finish(), model.ready_ms),
                    waits(relay.finish(), model.ready_ms),
                ),
                test_ttft_gain_ms=(
                    data.ttft_ms["direct4"][test] - data.ttft_ms[name][test]
                ).mean(),
                test_ttft_p95_delta_ms=tail_change(
                    data.ttft_ms["direct4"][test].ravel(),
                    data.ttft_ms[name][test].ravel(),
                ),
                all_ttft_gain_ms=(baseline - trial).mean(),
                all_ttft_p95_delta_ms=tail_change(baseline, trial),
            )
        )
    return records


def scenarios(model):
    yield "reference", model, model.ready_ms
    for ratio in (0.1, 1.0):
        second = ratio * model.first_us
        startup = model.startup_us + model.second_us - second
        yield (
            f"same_offset_b_{ratio}a",
            replace(model, second_us=second, startup_us=startup),
            model.ready_ms,
        )
    for ratio in (1.5, 2.0):
        yield (
            f"congested_b_{ratio}a",
            replace(model, second_us=ratio * model.first_us),
            model.ready_ms,
        )


def sweep(data, model, margin, measured):
    candidates, decisions, sensitivity = [], [], []
    workloads = {pages: workload(data, model, pages) for pages in PROFILE_PAGES}
    selected_sizes = (32, 40, 42, 48, 56, 60, 64, 90, 108, 120, MAX_PROFILE_PAGES)
    for name, variant, ready in scenarios(model):
        points = {}
        for pages, trace in workloads.items():
            options = [
                simulate(trace, variant, pages, count, ready)
                for count in range(limit(pages) + 1)
            ]
            best = choose(options, margin)
            if name == "reference":
                candidates.extend(options)
                peak = max(options, key=lambda row: (row["gain_ms"], -row["relay"]))
                supported = choose(
                    [
                        row
                        for row in options
                        if not row["relay"] or (pages, row["relay"]) in ROUTES
                    ],
                    margin,
                )
                passed = any(
                    record["pages"] == pages
                    and record["relay"] == supported["relay"]
                    and record["test_proxy_p95_delta_ms"] <= 0
                    and record["all_ttft_p95_delta_ms"] <= 0
                    for record in measured
                )
                decisions.append(
                    dict(
                        **best,
                        peak_k=peak["relay"],
                        peak_gain_ms=peak["gain_ms"],
                        supported_k=supported["relay"],
                        strict_k=supported["relay"] if passed else 0,
                        support="extrapolated"
                        if pages > TIERS[-1]
                        else "observed_size"
                        if pages in TIERS
                        else "interpolated",
                    )
                )
            points[pages] = best
        sensitivity.append(
            dict(
                scenario=name,
                ready_ms=ready,
                second_us=variant.second_us,
                startup_us=variant.startup_us,
                first_on=next(
                    (size for size, row in points.items() if row["relay"]), None
                ),
                selected=[points[size] for size in selected_sizes],
            )
        )
    return candidates, decisions, sensitivity


def historical_mix(data, decisions):
    def metrics(values):
        return dict(
            mean_ms=values.mean(),
            p50_ms=np.percentile(values, 50),
            p95_ms=np.percentile(values, 95),
        )

    selected = [
        data.all_ttft_ms[ROUTES.get((row["pages"], row["supported_k"]), "direct4")][
            row["pages"]
        ]
        for row in decisions
        if row["pages"] in TIERS
    ]
    return dict(
        direct=metrics(np.concatenate(list(data.all_ttft_ms["direct4"].values()))),
        spliced=metrics(np.concatenate(selected)),
    )


def plot(candidates, decisions, margin, path):
    import matplotlib.pyplot as plt

    figure, (gate, split) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    sizes = [row["pages"] for row in decisions]
    gate.axvspan(TIERS[-1], sizes[-1], color="#edf0f3", label="Beyond trace range")
    gate.step(
        sizes,
        [row["pct"] for row in decisions],
        where="post",
        color="#007765",
        label="Selected share",
    )
    gate.plot(
        sizes,
        [100 * limit(size) / size for size in sizes],
        "--",
        color="#6b7584",
        label="Slot / byte cap",
    )
    gate.set(
        xlim=(sizes[0], sizes[-1]),
        ylim=(-3, 105),
        xticks=[16, 32, 41, 48, 60, 90, 108, sizes[-1]],
        xlabel="Remote pages per rank and layer",
        ylabel="Relay share (%)",
        title="Reference simulation",
    )
    for size, color in (
        (32, "#64788e"),
        (42, "#b45c22"),
        (48, "#007765"),
        (60, "#784c92"),
        (108, "#2665b0"),
    ):
        options = [row for row in candidates if row["pages"] == size]
        split.plot(
            [row["relay"] for row in options],
            [row["gain_ms"] for row in options],
            color=color,
            label=f"{size} pages",
        )
        best = choose(options, margin)
        if best["relay"]:
            split.scatter(best["relay"], best["gain_ms"], color=color, zorder=3)
    split.axhline(
        margin, color="#424750", linestyle="--", label=f"Margin {margin:.2f} ms"
    )
    split.set(
        xlim=(0, 32),
        xticks=range(0, 33, 4),
        xlabel="Relayed reads per rank and layer",
        ylabel="Predicted wait saved (ms)",
        title="Benefit of each split",
    )
    for axis in (gate, split):
        axis.grid(axis="y", alpha=0.18)
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            frameon=False,
            fontsize=8,
            ncol=2,
        )
    figure.savefig(path, dpi=170)
    plt.close(figure)


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: round(value, 6) if isinstance(value, float) else value
                    for key, value in row.items()
                }
            )


def queue_profile(model, decisions):
    initial = [0] * (MAX_PROFILE_PAGES + 1)
    for row in decisions:
        size = row["pages"]
        if size in PROFILE_PAGES:
            count = row["relay"]
            require(0 <= count < size and count <= limit(size), "Invalid split")
            initial[size] = count
    return dict(
        version=1,
        page_bytes=LAYER_BYTES,
        direct_us=model.direct_us,
        shared_us=model.shared_us,
        relay_us=max(model.first_us, model.second_us),
        initial_reads=initial,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read_archive(args.archive)
    model = fit(data)
    margin, checks = validate(data, model)
    measured = evidence(data, model)
    candidates, decisions, sensitivity = sweep(data, model, margin, measured)
    results = dict(
        matched={size: int((data.pages == size).sum()) for size in TIERS},
        fitted=asdict(model),
        margin_ms=margin,
        measured_routes=measured,
        validation=checks,
        sensitivity=sensitivity,
        margin_sensitivity=margin_sensitivity(checks, decisions),
        historical_mix=historical_mix(data, decisions),
    )
    args.output.mkdir(exist_ok=True, parents=True)
    write_table(args.output / "candidates.csv", candidates)
    write_table(args.output / "decisions.csv", decisions)
    (args.output / "queue-profile.json").write_text(
        json.dumps(queue_profile(model, decisions), indent=2, allow_nan=False) + "\n"
    )
    (args.output / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    plot(candidates, decisions, margin, args.output / "policy.png")
    print(f"{len(candidates)} plans per scenario, margin {margin:.3f} ms")
    for scenario in sensitivity:
        print(
            scenario["scenario"],
            scenario["first_on"],
            [(row["pages"], row["relay"]) for row in scenario["selected"]],
        )


if __name__ == "__main__":
    main()
