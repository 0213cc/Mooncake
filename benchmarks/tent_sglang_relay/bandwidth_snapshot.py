"""Bind an unstarted spacing study to a repeated, audited prefill of the same keys."""

import argparse
import shutil
from pathlib import Path

from bandwidth_copy import SPACING, verify
from bandwidth_open import audit_warm, load, records, require, sha256, write
from bandwidth_share import inputs


def rebind(root, replacement):
    source, blocks = verify(root)
    require(
        source["study"] == SPACING
        and not any((root / name).exists() for b in blocks for name in b.values())
        and "recovery" not in source,
        "Expected a fresh spacing study",
    )
    old = root / "snapshot"
    _, cases, prior = inputs(root)
    for name in ("setup.json", "prompts.json"):
        require(
            (old / name).read_bytes() == (replacement / name).read_bytes(),
            "Prefix, placement requirement or schedule changed",
        )
    clock = load(replacement / "warm_window.json")
    require(
        clock["warm_mode"] == "prefix"
        and clock["start_ns"] > source["previous_end_ns"],
        "Repeated prefill should follow the previous experiment",
    )
    current = audit_warm(records(replacement / "warm.jsonl.gz"), cases, clock)
    require(
        all(
            a["input_sha"] == b["input_sha"]
            for a, b in zip(current, prior, strict=True)
        ),
        "Changed warm input",
    )
    report = dict(
        prior_warm_sha256=sha256(old / "warm.jsonl.gz"),
        actual_warm_sha256=sha256(replacement / "warm.jsonl.gz"),
        repeated_inputs=len(current),
        output_differences=sum(
            a["output_sha"] != b["output_sha"]
            for a, b in zip(current, prior, strict=True)
        ),
    )
    for file in ("warm.jsonl.gz", "warm_window.json"):
        shutil.copyfile(replacement / file, old / file)
    write(root / "source.json", dict(source, recovery=report))
    inputs(root)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("replacement", type=Path)
    args = parser.parse_args()
    print(rebind(args.study, args.replacement))
