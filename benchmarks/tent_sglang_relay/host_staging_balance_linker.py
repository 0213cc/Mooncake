"""Opt-in SGLang 1.0.1 research linker for the calibrated TP2 experiment.

Only install this backend on both workers of the same host. All timestamps
come from that host's monotonic clock. Only the online policy times a normal
single-request Pdyn load, around the unchanged upstream call.
"""

from copy import copy
from pathlib import Path
from time import perf_counter_ns as now

import torch
from sglang.srt.runtime_context import get_parallel

from mooncake.store.sglang_staging import (
    GROUPS,
    _ClaimedLoad,
    _MultipathH2D,
    StagingMooncakeLinker,
)
from host_staging_online import OnlineController
from host_staging_balance import (
    Budget,
    Controller,
    ProfileController,
    RateController,
    ReadyBudget,
    Split,
    TrackingController,
)


PROFILE = (
    Path(__file__).parent / "results" / "host-staging-balance-2026-12-29" / "fit.csv"
)


ONLINE_PROFILE = (
    Path(__file__).parent / "results" / "host-staging-online-2026-12-30" / "anchors.csv"
)


class _MeasuredRelay(_MultipathH2D):
    """Time both legs on the target GPU. The normal copy fences drain all events."""

    def __init__(self, device, via):
        super().__init__(device, via)
        self.start, self.direct, *self.ends = [
            torch.cuda.Event(enable_timing=True) for _ in range(4)
        ]
        self.used = 0
        self.measure = False

    def _hop(self, lane, *args):
        super()._hop(lane, *args)
        if self.measure:
            self.ends[lane].record(self.lanes[lane][1])
            self.used = max(self.used, lane + 1)

    def times(self):
        return (
            self.start.elapsed_time(self.direct),
            max(
                (self.start.elapsed_time(e) for e in self.ends[: self.used]),
                default=0.0,
            ),
        )


class _Flight:
    """The single load thread publishes a complete immutable sample after join."""

    def __init__(self, epoch, split, controller):
        self.epoch = epoch
        self.initial = self.split = split
        self.controller = controller
        self.local = []
        self.remote = []
        self.groups = []

    def finish_group(self, begin, end, d, r):
        self.local.append((begin, end))
        self.groups.append((self.split.via, d, r))
        if len(self.groups) in (2, 6):
            done = sum(t[2] for t in self.remote)
            self.split = self.controller.correct(
                self.split, self.groups, remote_done=done
            )

    def sample(self):
        a = self.initial
        if (
            len(self.groups) != GROUPS
            or sum(t[2] for t in self.remote) != a.remote * GROUPS
        ):
            return None
        origin = min(t[0] for t in self.local + self.remote)
        return (
            self.epoch,
            a.host,
            a.via,
            origin,
            max(t[1] for t in self.local),
            max((t[1] for t in self.remote), default=0),
            *(
                n
                for v, d, r in self.groups
                for n in (v, round(d * 1e6), round(r * 1e6))
            ),
        )


class BalancedStagingMooncakeLinker(StagingMooncakeLinker):
    """One TP vote on first eligible offer, never on the ordinary Pdyn path."""

    _relay_type = _MeasuredRelay

    def __init__(self, *args, extra_config=None, **kwargs):
        cfg = dict(extra_config or {})
        method = cfg.pop("balance_method", "online")
        methods = {
            "tracking": TrackingController,
            "joint": Controller,
            "online": OnlineController,
            "rates": RateController,
            "profiles": ProfileController,
        }
        if method not in methods:
            raise ValueError("Expected online, joint, rates, tracking or profiles")
        max_pool = 288 if method == "online" else 128
        if (
            cfg.get("host_staging_layers") != 48
            or cfg.get("host_staging_batch_pages") != 16
            or not cfg.get("host_staging_multipath")
            or not 0 < cfg.get("host_staging_pages", 0) <= max_pool
        ):
            raise ValueError(
                f"Expected a pool of up to {max_pool} pages, 48 layers, batches of 16 and multipath"
            )
        self._limit = cfg["host_staging_pages"]
        budget = cfg.pop("balance_budget", None)
        history = cfg.pop("balance_ready_pages", None)
        if history is not None and (
            budget is not None or cfg.get("host_staging_batch_order") != "page"
        ):
            raise ValueError(
                "Use page order and a single budget for ready-page calibration"
            )
        self._budget = (
            Budget(**budget, batch_pages=16, groups=GROUPS)
            if budget is not None
            else None
        )
        if history is not None:
            if not isinstance(history, list) or not all(
                type(x) is int and x <= self._limit for x in history
            ):
                raise ValueError(
                    "Expected a list of observed ready page counts in this pool"
                )
            self._budget = ReadyBudget.from_history(history)
        cls = methods[method]
        profile = cfg.pop(
            "balance_profile", ONLINE_PROFILE if method == "online" else PROFILE
        )
        alternatives = cfg.pop("balance_alternatives", None)
        if cls is ProfileController:
            if not isinstance(alternatives, list) or not alternatives:
                raise ValueError("Expected one or more alternative calibration paths")
            self.policy = cls.load(profile, alternatives=alternatives)
        else:
            if alternatives is not None:
                raise ValueError("balance_alternatives requires the profiles method")
            self.policy = cls.load(profile)
        self._rank = get_parallel().attn_tp_rank
        self._latest = None
        self._applied = self._epoch = 0
        self._ordinary = (0,) * 4
        self._read = (0,) * 5
        self._ordinary_seen = self._read_seen = 0
        self._candidate = None
        self._flight = self._split = None
        super().__init__(*args, extra_config=cfg, **kwargs)

    def _offer(self, request, keys, wrapper):
        # Only the scheduler mutates ticket ownership. Even if one rank has
        # no usable peer, it must enter the same vote as its partner.
        online = isinstance(self.policy, OnlineController)
        n = len(keys)
        if (
            not n
            or (n != 128 and not online)
            or self.host.has_ticket
            or (self._candidate is not None and self._candidate[0] == request)
        ):
            return
        latest = self._latest
        usable = self._relay is not None and len(set(keys)) == n
        width = 6 + 3 * GROUPS + int(online)
        token = n if online else 1
        payload = [token if usable else 0, *(latest or (0,) * width)]
        if online:
            payload.extend(self._ordinary)
            payload.extend(self._read)
        vote = torch.zeros((2, len(payload)), dtype=torch.int64, device="cpu")
        vote[self._rank] = torch.tensor(payload, dtype=torch.int64, device="cpu")
        wrapper.cache._all_reduce_attn_groups(vote, torch.distributed.ReduceOp.SUM)
        data = vote.tolist()
        possible = all(row[0] == token for row in data)
        self._applied = observe_pair(
            self.policy, self._applied, [row[1 : 1 + width] for row in data]
        )
        if online:
            # The same TP collective carries previous, nonblocking observations.
            self._ordinary_seen, self._read_seen = observe_background(
                self.policy,
                self._ordinary_seen,
                self._read_seen,
                [row[1 + width :] for row in data],
            )
        plan = self.policy.choose(
            n, pool=self._limit, budget=self._budget, hit=possible
        )
        self._epoch += 1
        # Only this request sees this plan. The next offer can update policy
        # while the load thread is still executing an older decision.
        frozen = self.policy.snapshot() if online else copy(self.policy)
        if isinstance(frozen, Controller):
            frozen.log_cost = self.policy.log_cost.copy()
        self._candidate = (request, self._epoch, plan, frozen)
        if plan.host:
            self.host.offer(request, keys[: plan.host])
        elif possible and isinstance(self.policy, (Controller, OnlineController)):
            self.policy.on_bypass(plan.pages)

    def _admit(self, request, cache):
        previous = self.host.last_read
        super()._admit(request, cache)
        if self._candidate is None or self._candidate[0] != request:
            return
        _, epoch, plan, frozen = self._candidate
        if (
            isinstance(frozen, OnlineController)
            and plan.host
            and self.host.last_read is not previous
        ):
            self._read = (epoch, *self.host.last_read)
        transfers = self.pending_loads.get(request.rid)
        if isinstance(transfers, _ClaimedLoad):
            transfers.balance = self._candidate[1:]
        self._candidate = None

    def reset(self):
        self._candidate = None
        super().reset()

    def _direct_copy(self, *args):
        if self._flight is None:
            return super()._direct_copy(*args)
        relay = self._relay
        relay.used = 0
        relay.start.record(self._stream)
        super()._direct_copy(*args)
        relay.direct.record(self._stream)

    def _mixed_read(self, name, keys, *args):
        f = self._flight
        if f is None:
            return super()._mixed_read(name, keys, *args)
        start = now()
        super()._mixed_read(name, keys, *args)
        f.remote.append((start, now(), len(keys)))

    def _relay_pages(self, pages):
        if self._split is None:
            return super()._relay_pages(pages)
        return self._split.relayed(pages)

    def _copy_group(self, start, copies):
        f = self._flight
        if f is None:
            return super()._copy_group(start, copies)
        begin = now()
        super()._copy_group(start, copies)
        f.finish_group(begin, now(), *self._relay.times())
        self._split = f.split

    def load_layer_wise(self, counter_index, request_transfers, ready_event=None):
        item = request_transfers[0] if len(request_transfers) == 1 else None
        pending = getattr(item, "balance", None)
        if pending is None:
            if (
                item
                and len(item) == 1
                and not isinstance(item, _ClaimedLoad)
                and isinstance(self.policy, OnlineController)
            ):
                start = now()
                result = super().load_layer_wise(
                    counter_index, request_transfers, ready_event
                )
                end = now()
                self._ordinary = (self._ordinary[0] + 1, len(item[0].keys), start, end)
                return result
            return super().load_layer_wise(
                counter_index, request_transfers, ready_event
            )
        epoch, plan, frozen = pending
        # A partial TP intersection can still be served. Never train a full
        # request model on it or on a rematched/co-batched transfer.
        self._split = plan
        try:
            if (
                len(item) == 1
                and len(item[0].keys) == plan.pages
                and len(item.slots) == plan.host * GROUPS
                and ((plan.via and plan.remote) or isinstance(frozen, OnlineController))
            ):
                self._flight = _Flight(epoch, plan, frozen)
                self._relay.measure = True
            result = super().load_layer_wise(
                counter_index, request_transfers, ready_event
            )
            if self._flight is not None:
                sample = self._flight.sample()
                if sample is not None:
                    self._latest = (
                        (*sample, plan.pages)
                        if isinstance(frozen, OnlineController)
                        else sample
                    )
            return result
        finally:
            self._split = self._flight = None
            if self._relay is not None:
                self._relay.measure = False


def observe_pair(policy, applied, rows):
    """Ranks can finish asynchronously. Skip mismatched epochs, never wait for I/O."""
    left, right = rows
    if tuple(left[:3]) != tuple(right[:3]) or left[0] <= applied:
        return applied
    epoch, k, v = left[:3]
    if len(left) != len(right):
        return applied
    n = 128
    if len(left) == 7 + 3 * GROUPS:
        if left[-1] != right[-1]:
            return applied
        n = left[-1]
        rows = [row[:-1] for row in rows]
    begin = min(row[3] for row in rows)
    h, p = ((max(row[i] for row in rows) - begin) / 1e6 for i in (4, 5))
    groups = [
        (row[i], row[i + 1] / 1e6, row[i + 2] / 1e6)
        for row in rows
        for i in range(6, len(row), 3)
    ]
    policy.observe_groups(Split(n, k, v), h, p if k < n else 0.0, groups)
    return epoch


def observe_background(policy, ordinary_seen, read_seen, rows):
    """Use only newly matched, overlapping TP intervals; never assume an absent rate."""
    left, right = rows
    if (
        left[:2] == right[:2]
        and left[0] > ordinary_seen
        and left[1] > 0
        and max(r[2] for r in rows) < min(r[3] for r in rows)
    ):
        duration = max(r[3] for r in rows) - min(r[2] for r in rows)
        policy.observe_pdyn(left[1], duration / 1e6)
        ordinary_seen = left[0]
    if left[4] == right[4] and left[4] > read_seen:
        read_seen = left[4]
        start = min(r[6] for r in rows)
        duration = max(r[7] for r in rows) - start
        window = min(r[8] for r in rows) - max(r[6] for r in rows)
        if min(r[5] for r in rows) > 0 and duration > 0 and window > 0:
            policy.observe_read(sum(r[5] for r in rows), duration / 1e6, window / 1e6)
    return ordinary_seen, read_seen
