import argparse
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


LOG_EVENT = re.compile(
    r"^I(\d{8} \d\d:\d\d:\d\d)\.(\d{6}) (\d+) "
    r"(?:segment_manager\.cpp:\d+\] Opened segment #\d+: (\S+):\d+|"
    r"proxy_manager\.cpp:\d+\] GPU read relay: RDMA -> cuda:\d+ -> NVLink -> cuda:(\d+), bytes=(\d+))"
)


def rank_events(log, window):
    events = defaultdict(list)
    submitters = defaultdict(set)
    sizes = set()
    with log.open() as stream:
        for line in stream:
            match = LOG_EVENT.match(line)
            if not match:
                continue
            second, micros, thread, host, rank, size = match.groups()
            stamp = datetime.strptime(second, "%Y%m%d %H:%M:%S").replace(
                tzinfo=timezone.utc
            )
            stamp_ns = int(stamp.timestamp()) * 10**9 + int(micros) * 1000
            if window["start_ns"] <= stamp_ns <= window["end_ns"]:
                events[thread].append((stamp_ns, host))
                if rank is not None:
                    submitters[rank].add(thread)
                    sizes.add(int(size))
    if len(sizes) != 1 or any(len(threads) != 1 for threads in submitters.values()):
        raise ValueError("Expected uniform fragments and one submitter per TP rank")
    return {
        rank: sorted(events[next(iter(threads))])
        for rank, threads in submitters.items()
    }, sizes.pop()


def admissions_by_layer(events, layers):
    opens = defaultdict(list)
    admissions = []
    for stamp, host in events:
        if host is None:
            admissions.append(stamp)
        else:
            opens[host].append(stamp)
    candidates = set()
    for starts in opens.values():
        if len(starts) != layers:
            continue
        counts = [0] * layers
        for stamp in admissions:
            index = bisect_right(starts, stamp) - 1
            if index < 0:
                raise ValueError("Admission precedes the first layer submit")
            counts[index] += 1
        candidates.add(tuple(counts))
    if len(candidates) != 1:
        raise ValueError(
            "Segment open events do not uniquely identify layer boundaries"
        )
    return candidates.pop()


def audit(directory, placements, remote_host):
    evidence = json.loads((directory / "route-evidence.json").read_text())
    window = evidence["window"]
    events, fragment_bytes = rank_events(directory / "B.log", window)
    if set(events) != set(evidence["rank_bytes"]):
        raise ValueError("Missing TP ranks in relay admissions")
    ranks = {}
    for rank, entries in sorted(events.items()):
        times = [stamp for stamp, _ in entries]
        histogram = Counter()
        sessions = 0
        consumed = 0
        with (directory / f"reads-B-{rank}.jsonl").open() as stream:
            next(stream)
            for record in map(json.loads, stream):
                if not window["start_ns"] <= record["ns"] <= window["end_ns"]:
                    continue
                sessions += 1
                end = bisect_right(times, record["ns"])
                layers = len(record["layer_ms"])
                counts = admissions_by_layer(entries[consumed:end], layers)
                consumed = end
                remote_reads = 0
                for key, size in record["bytes"].items():
                    if placements[key][0].rsplit(":", 1)[0] == remote_host:
                        pages, rem = divmod(size, layers * fragment_bytes)
                        if rem:
                            raise ValueError("Session contains a partial remote page")
                        remote_reads += pages
                if max(counts) > remote_reads:
                    raise ValueError("Relay admissions exceed successful remote reads")
                histogram.update((remote_reads, count) for count in counts)
        expected = evidence["rank_bytes"][rank]["remote_bytes"]
        admitted = evidence["measured_proxy_admissions"][f"{rank}->{int(rank) + 2}"]
        checks = [(expected, 0), (admitted["bytes"], 1)]
        for target, column in checks:
            total = sum(pair[column] * count for pair, count in histogram.items())
            if total * fragment_bytes != target:
                raise ValueError(
                    "Layer reconstruction differs from recorded byte totals"
                )
        if consumed != len(entries):
            raise ValueError("Unmatched diagnostic events after the last session")
        ranks[rank] = dict(
            sessions=sessions,
            submit_threads=1,
            layer_batches=sum(histogram.values()),
            mixed=sum(
                count
                for (reads, relay), count in histogram.items()
                if 0 < relay < reads
            ),
            direct_only=sum(
                count
                for (reads, relay), count in histogram.items()
                if reads and not relay
            ),
            relay_only=sum(
                count
                for (reads, relay), count in histogram.items()
                if reads and reads == relay
            ),
            no_remote=histogram[0, 0],
            histogram=[
                dict(remote_reads=reads, relay_reads=relay, layers=count)
                for (reads, relay), count in sorted(histogram.items())
            ],
        )
    return dict(fragment_bytes=fragment_bytes, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("placements", type=Path)
    parser.add_argument("remote_host")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                args.directory,
                json.loads(args.placements.read_text()),
                args.remote_host,
            ),
            indent=2,
        )
    )
