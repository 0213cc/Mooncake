import argparse
import json
import re
from pathlib import Path


def model_keys(path):
    return {key for key in path.read_text().splitlines() if key.endswith("_cp0_pp0_k")}


def verify(root, bundle):
    summary = json.loads((bundle / "summary.json").read_text())
    runs = summary["runs"]
    seed = model_keys(root / "seed/keys.txt")
    proof = json.loads((bundle / "diagnostic/route/evidence.json").read_text())
    routes = proof["measured_proxy_admissions"]
    if set(routes) != {"0->2", "1->3"}:
        raise ValueError(f"Unexpected diagnostic routes {routes}")
    seed_run = runs["seed/seed"]
    if seed_run["requests"] != 503 or seed_run["errors"]:
        raise ValueError("Incomplete A-only warmup")
    checks = {}
    pages = None
    bindings = {
        json.loads(proof.read_text())["binding_sha256"]
        for proof in bundle.glob("*/*/evidence.json")
    }
    if len(bindings) != 1:
        raise ValueError("Arms used different Store bindings")
    for arm in ("single", "dual", "relay"):
        for directory in (arm, f"holdout-{arm}", f"trace-{arm}"):
            if model_keys(root / directory / "keys-before.txt") != seed:
                raise ValueError(f"Starting Store contents differ for {directory}")
        if (
            arm == "single"
            and model_keys(root / "repeat-single/keys-before.txt") != seed
        ):
            raise ValueError(
                "Starting Store contents differ for the async single rerun"
            )
        for label in ("mid", "high", "pressure", "trace"):
            run = runs[summary["primary"][label][arm]]
            hardware = run["hardware"]
            if (
                run["errors"]
                != run["timeout_requests"]
                + run["empty_stream_requests"]
                + run["partial_stream_requests"]
                or run["client"] != "aiohttp"
                or hardware["unknown_pids"]
                or hardware["gpus_seen"] != 4
            ):
                raise ValueError(f"Incomplete or contaminated {arm}/{label}")
            if any(
                hardware[field]
                for field in (
                    "donor_running_max",
                    "donor_waiting_max",
                    "donor_completed_delta",
                )
            ):
                raise ValueError(f"A served inference during {arm}/{label}")
            if not all(
                run["rank_bytes"][str(rank)]["remote_bytes"] > 0 for rank in (0, 1)
            ):
                raise ValueError(f"Missing cross-node store reads in {arm}/{label}")
        for rank in (0, 1):
            check = json.loads((root / arm / f"check-{rank}.json").read_text())
            if int(check["destination_gpu"]) != rank + 2:
                raise ValueError(f"Unexpected destination in byte check {arm}/{rank}")
            if pages is None:
                pages = check["page_sha256"]
            if pages != check["page_sha256"]:
                raise ValueError("Sampled key or page content differs between routes")
            matches = re.findall(
                r"GPU read relay: RDMA -> cuda:(\d+) -> NVLink -> cuda:(\d+), bytes=(\d+)",
                (root / arm / f"check-{rank}.log").read_text(),
            )
            if bool(matches) != (arm == "relay") or any(
                (int(via), int(dest)) != (rank + 2, rank) for via, dest, _ in matches
            ):
                raise ValueError(f"Unexpected route in byte check {arm}/{rank}")
            checks[f"{arm}/{rank}"] = dict(
                checked_bytes=check["checked_bytes"],
                relay_admitted_bytes=sum(int(size) for _, _, size in matches),
            )
    return dict(
        warmed_model_pages=len(seed),
        binding_sha256=bindings.pop(),
        route_diagnostic=routes,
        byte_checks=checks,
        sampled_page_sha256=pages,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.bundle), indent=2))
