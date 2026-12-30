"""Research controller for host-prefetch volume and the local relay share.

Use one controller per matched workload/topology and feed back only completed
observations from BOTH TP ranks. Only the orchestrator owns this state. This
module has no SGLang, CUDA or Store imports and never initiates a transfer.
"""

import csv
from collections import defaultdict
from dataclasses import dataclass
from math import exp, floor, isfinite, log
from statistics import median


@dataclass(frozen=True, order=True)
class Split:
    pages: int
    host: int
    via: int

    def __post_init__(self):
        if (
            any(type(n) is not int for n in (self.pages, self.host, self.via))
            or not 0 <= self.host <= self.pages
            or self.pages <= 0
            or not 0 <= self.via <= max(0, self.host - 1)
            or (self.host < 3 and self.via)
        ):
            raise ValueError("Invalid page split")

    @property
    def remote(self):
        return self.pages - self.host

    def relayed(self, claimed):
        """Round on the *actual* common ready set. Never change page ownership."""
        if type(claimed) is not int or not 0 <= claimed <= self.host:
            raise ValueError("Claimed pages exceed the host budget")
        if claimed < 3:
            return 0
        return min(
            claimed - 1, (2 * self.via * claimed + self.host - 1) // (2 * self.host)
        )


@dataclass(frozen=True)
class Sample:
    """H and P share one clock origin. D and R are per-group GPU times, in ms."""

    split: Split
    h: float
    p: float
    d: float
    r: float
    fixed: float

    def __post_init__(self):
        a = self.split
        if not all(
            isfinite(v) and v >= 0 for v in (self.h, self.p, self.d, self.r, self.fixed)
        ):
            raise ValueError("Invalid timing")
        if any(
            bool(t) != bool(size)
            for t, size in (
                (self.h, a.host),
                (self.p, a.remote),
                (self.d, a.host - a.via),
                (self.r, a.via),
            )
        ):
            raise ValueError("Timing must cover exactly the nonempty paths")

    @property
    def finish(self):
        return self.fixed + max(self.h, self.p)

    @property
    def gap(self):
        return abs(self.h - self.p) if self.h and self.p else 0.0

    @classmethod
    def from_row(cls, row):
        return cls(
            Split(*(int(row[k]) for k in ("pages", "host", "via"))),
            *(float(row[k]) for k in ("H", "P", "hd", "hr")),
            float(row["pre"]) + float(row["post"]),
        )


@dataclass(frozen=True)
class Budget:
    """Lower bound on available time and upper bound per sequential read batch."""

    wait_ms: float
    batch_ms: float
    batch_pages: int
    groups: int

    def __post_init__(self):
        if (
            not isfinite(self.wait_ms)
            or self.wait_ms < 0
            or not isfinite(self.batch_ms)
            or self.batch_ms <= 0
            or type(self.batch_pages) is not int
            or not 1 <= self.batch_pages <= 32
            or type(self.groups) is not int
            or self.groups <= 0
        ):
            raise ValueError("Invalid prefetch envelope")

    def limit(self):
        return floor(self.wait_ms / (self.batch_ms * self.groups)) * self.batch_pages

    @classmethod
    def from_history(cls, history, *, batch_pages=16, groups=12, risk=0.1):
        """Completed calibration windows (wait, worst batch charge) in ms.

        The batch charge must include queueing and gaps. Use a matched, fixed
        calibration protocol, not a sample censored by the actual admission.
        """
        if not 0 < risk < 1:
            raise ValueError("Expected a probability in (0,1)")
        data = list(history)
        for w, b in data:
            if not (isfinite(w) and w >= 0 and isfinite(b) and b > 0):
                raise ValueError("Invalid historical observation")
        k = floor((len(data) + 1) * risk / 2)
        if k == 0:
            return cls(0, 1, batch_pages, groups)
        waits, batches = zip(*data)
        return cls(sorted(waits)[k - 1], sorted(batches)[-k], batch_pages, groups)


@dataclass(frozen=True)
class ReadyBudget:
    """One-sided order statistic for *nested*, page-outer probe schedules.

    ready_pages counts consecutive whole page batches complete at all ranks
    and layers, including misses as zeros. Use a fixed maximum probe volume.
    """

    pages: int
    batch_pages: int = 16

    def __post_init__(self):
        if (
            type(self.pages) is not int
            or self.pages < 0
            or type(self.batch_pages) is not int
            or not 1 <= self.batch_pages <= 32
            or self.pages % self.batch_pages
        ):
            raise ValueError("A ready budget must cover whole batches")

    def limit(self):
        return self.pages

    @classmethod
    def from_history(cls, ready_pages, *, batch_pages=16, risk=0.1):
        if not 0 < risk < 1:
            raise ValueError("Expected a probability in (0,1)")
        values = sorted(cls(k, batch_pages).pages for k in ready_pages)
        j = floor((len(values) + 1) * risk)
        return cls(values[j - 1] if j else 0, batch_pages)


class Controller:
    """One-step prediction using a frozen joint profile and past rate changes."""

    def __init__(self, samples, *, gain=0.5):
        if not 0 <= gain <= 1:
            raise ValueError("Invalid feedback gain")
        self.gain = gain
        cells = defaultdict(list)
        for m in samples:
            cells[m.split].append(m)
        self.base = {}
        errors = defaultdict(list)
        for split, values in cells.items():
            if len(values) < 2:
                raise ValueError("Require repeated measurements per split")
            self.base[split] = Sample(
                split,
                *(
                    median(getattr(v, k) for v in values)
                    for k in ("h", "p", "d", "r", "fixed")
                ),
            )
            center = median(v.finish for v in values)
            errors[split.pages].append(median(abs(v.finish - center) for v in values))
        if not cells or any(Split(n, 0, 0) not in cells for n in errors):
            raise ValueError("Require a Pdyn control for each calibrated shape")
        self.tolerance = {n: median(vs) for n, vs in errors.items()}
        self.log_cost = dict.fromkeys(("d", "r", "p", "h"), 0.0)

    @classmethod
    def load(cls, path, **kwargs):
        with open(path, newline="") as src:
            return cls((Sample.from_row(row) for row in csv.DictReader(src)), **kwargs)

    def observe(self, sample):
        """Consume a successful full-plan run *after* the decision it evaluated."""
        ref = self.base[sample.split]
        ratios = {}
        for name in ("p", "d", "r"):
            x = getattr(ref, name)
            if x:
                ratios[name] = getattr(sample, name) / x
        if ref.h:
            # Separate changes in copy service from CPU/group scheduling delay.
            ratios["h"] = (
                (sample.h / ref.h) * max(ref.d, ref.r) / max(sample.d, sample.r)
            )
        self._update(ratios)

    def _update(self, ratios):
        for k, ratio in ratios.items():
            # A single GC pause cannot imply an unbounded bandwidth change.
            y = log(min(2.0, max(0.5, ratio)))
            self.log_cost[k] += self.gain * (y - self.log_cost[k])

    def on_bypass(self, pages):
        """Age stale costs once per eligible request that chooses Pdyn alone.

        A Pdyn-only decision cannot yield new mixed timings. Otherwise even
        a transient host slowdown could make the fallback permanent. This
        never changes the current plan or overrides capacity constraints.
        """
        for name in self.log_cost:
            self.log_cost[name] *= 1 - self.gain

    def predict(self, split):
        ref = self.base[split]
        md, mr, mp, mh = (exp(self.log_cost[k]) for k in ("d", "r", "p", "h"))
        d, r = md * ref.d, mr * ref.r
        h = ref.h * mh * max(d, r) / max(ref.d, ref.r) if ref.h else 0
        return Sample(split, h, ref.p * mp, d, r, ref.fixed)

    def choose(self, pages, *, pool, budget=None, blocked=True, hit=True, half=False):
        """Plan before admission. Caller owns the capacity and remote-hit checks."""
        fallback = Split(pages, 0, 0)
        if type(pool) is not int or pool < 0:
            raise ValueError("Invalid pinned pool size in full-depth pages")
        if not blocked or not hit or fallback not in self.base:
            return fallback
        cap = min(pool, budget.limit()) if budget is not None else pool
        choices = [
            self.predict(a)
            for a in self.base
            if a.pages == pages
            and a.host <= cap
            and (not half or a.via == a.host // 2)
            and (
                not isinstance(budget, ReadyBudget) or a.host % budget.batch_pages == 0
            )
        ]
        limit = min(v.finish for v in choices) + self.tolerance[pages]
        # Break near-ties inside a calibration MAD by reducing path skew.
        return min(
            (v for v in choices if v.finish <= limit),
            key=lambda v: (v.gap, v.finish, v.split.host, v.split.via),
        ).split

    def correct(self, initial, groups, *, remote_done, total_groups=12):
        """One rank can redirect *unsent local copies* without another TP vote.

        groups contains only completed (via pages, direct ms, peer ms) triples.
        remote_done counts completed pages across all layer groups, including
        the overlapping Pdyn workers. In-flight fragments receive no credit.
        """
        done = len(groups)
        if (
            type(total_groups) is not int
            or not 0 < done < total_groups
            or type(remote_done) is not int
            or not 0 <= remote_done <= initial.remote * total_groups
        ):
            raise ValueError("Invalid progress")
        if not initial.host or not initial.remote or not initial.via:
            return initial
        d_ratios, r_ratios = [], []
        for via, d, r in groups:
            base = self.base[Split(initial.pages, initial.host, via)]
            if not via or not (isfinite(d) and d > 0 and isfinite(r) and r > 0):
                raise ValueError("Missing group endpoint")
            d_ratios.append(d / base.d)
            r_ratios.append(r / base.r)
        md, mr = (min(2.0, max(0.5, median(series))) for series in (d_ratios, r_ratios))
        mh, mp = (exp(self.log_cost[k]) for k in ("h", "p"))
        left_h = 1 - done / total_groups
        left_p = 1 - remote_done / (total_groups * initial.remote)
        costs = []
        for action, ref in self.base.items():
            if (
                action.pages != initial.pages
                or action.host != initial.host
                or not action.via
            ):
                continue
            h = left_h * mh * ref.h * max(md * ref.d, mr * ref.r) / max(ref.d, ref.r)
            p = left_p * mp * ref.p
            costs.append((max(h, p), abs(h - p), action))
        best = min(costs)[0]
        margin = self.tolerance[initial.pages] * left_h
        return min((gap, t, a) for t, gap, a in costs if t <= best + margin)[2]

    def observe_groups(self, initial, h, p, groups):
        """Update once per admitted request, with a full TP2 group trace.

        Each group's own action is its denominator. Never blame the first
        split for the timing of a different local split used after correction.
        """
        if not (len(groups) == 24 and initial.host and initial.via and initial.remote):
            raise ValueError("Need a complete 12-group TP2 mixed request")
        if not all(isfinite(t) and t > 0 for t in (h, p)):
            raise ValueError("Missing completion")
        refs, ds, rs = [], [], []
        for via, d, r in groups:
            ref = self.base[Split(initial.pages, initial.host, via)]
            if not via or not all(isfinite(x) and x > 0 for x in (d, r)):
                raise ValueError("Missing CUDA timing")
            refs.append(ref)
            ds.append(d / ref.d)
            rs.append(r / ref.r)
        md, mr = median(ds), median(rs)
        cost_h = sum(q.h * max(q.d * md, q.r * mr) / max(q.d, q.r) for q in refs) / len(
            refs
        )
        cost_p = sum(q.p for q in refs) / len(refs)
        self._update(dict(d=md, r=mr, h=h / cost_h, p=p / cost_p))


class ProfileController(Controller):
    """Detect a change in the joint surface using past, executed actions.

    Compare only actions present in every profile. Two of the latest three
    complete requests must prefer the same surface. Neither the number of
    active NICs nor the background label is an input to this controller.
    """

    def __init__(self, models, *, gain=0.5):
        if len(models) < 2 or not 0 <= gain <= 1:
            raise ValueError("Need two or more calibrated surfaces and a valid gain")
        common = set.intersection(*(set(m.base) for m in models))
        shapes = {s.pages for s in common if s.host and s.remote and s.via}
        if not shapes or any(Split(n, 0, 0) not in common for n in shapes):
            raise ValueError("No common mixed actions and Pdyn baseline")
        self.profiles = tuple(
            (
                {a: b for a, b in m.base.items() if a in common and a.pages in shapes},
                m.tolerance,
            )
            for m in models
        )
        self.gain = gain
        self.recent = ()
        self._activate(0)

    @classmethod
    def load(cls, path, *, alternatives, gain=0.5):
        return cls([Controller.load(p) for p in [path, *alternatives]], gain=gain)

    def _activate(self, index):
        self.active = index
        self.base, self.tolerance = self.profiles[index]
        self.log_cost = dict.fromkeys(("d", "r", "p", "h"), 0.0)

    def observe_groups(self, initial, h, p, groups):
        if len(groups) != 24 or not all(isfinite(x) and x > 0 for x in (h, p)):
            raise ValueError("Need a complete TP2 request")
        actions = [Split(initial.pages, initial.host, v) for v, _, _ in groups]
        if (
            not initial.remote
            or not initial.via
            or any(
                not v or not all(isfinite(t) and t > 0 for t in (d, r))
                for v, d, r in groups
            )
        ):
            raise ValueError("Need a mixed action with valid CUDA timing")
        distances = []
        for base, _ in self.profiles:
            # Absolute log errors assign equal cost to a factor and its inverse.
            h0 = sum(base[a].h for a in actions) / len(actions)
            p0 = sum(base[a].p for a in actions) / len(actions)
            distances.append(abs(log(h / h0)) + abs(log(p / p0)))
        winner = min(
            range(len(distances)), key=lambda j: (distances[j], j != self.active)
        )
        self.recent = (*self.recent[-2:], winner)
        if winner != self.active and self.recent.count(winner) >= 2:
            self._activate(winner)
        super().observe_groups(initial, h, p, groups)


class TrackingController(Controller):
    """Feedback on measured completion skew, not on the nominal link rates.

    State is continuous in log(host/remote). Quantization, the per-request
    wait cap and the integer decision are kept outside the integrator.
    """

    def __init__(self, samples, *, gain=0.5):
        super().__init__(samples, gain=gain)
        self._odds = {}

    def on_bypass(self, pages):
        super().on_bypass(pages)
        self._odds.pop(pages, None)

    def choose(self, pages, *, pool, budget=None, blocked=True, hit=True, half=False):
        prior = super().choose(
            pages, pool=pool, budget=budget, blocked=blocked, hit=hit, half=half
        )
        if not prior.host or not prior.remote or pages not in self._odds:
            return prior
        cap = min(pool, budget.limit()) if budget is not None else pool
        candidates = [
            a
            for a in self.base
            if a.pages == pages
            and 0 < a.host <= cap
            and (
                not isinstance(budget, ReadyBudget) or a.host % budget.batch_pages == 0
            )
            and a.remote
            and (not half or a.via == a.host // 2)
        ]
        target = pages / (1 + exp(-self._odds[pages]))
        k = min((a.host for a in candidates), key=lambda h: (abs(h - target), h))
        costs = [self.predict(a) for a in candidates if a.host == k]
        limit = min(c.finish for c in costs) + self.tolerance[pages]
        choice = min(
            (c for c in costs if c.finish <= limit),
            key=lambda c: (c.gap, c.finish, c.split.via),
        )
        off = self.predict(Split(pages, 0, 0))
        return choice.split if choice.finish < off.finish else off.split

    def observe_groups(self, initial, h, p, groups):
        super().observe_groups(initial, h, p, groups)
        n = initial.pages
        start = log(initial.host / initial.remote)
        current = self._odds.get(n, start)
        if abs(h - p) <= self.tolerance[n]:
            return
        # Avoid integrating a constraint-induced error if the chosen amount
        # is capped below the previous target. Re-anchor to the actual split.
        odds = [
            log(a.host / a.remote)
            for a in self.base
            if a.pages == n and a.host and a.remote
        ]
        if start < current and any(start < v <= current for v in odds):
            current = start
        step = self.gain * log(max(0.5, min(2.0, p / h)))
        self._odds[n] = min(max(odds), max(min(odds), current + step))


class RateController:
    """Two-rate ablation. Only the two standalone endpoints are used for startup.

    Damping applies across requests. Within a request the estimated ratio of
    peer/direct bandwidths is the median over observed group ratios. This
    ignores shared resources and provides a baseline for the joint surface.
    """

    def __init__(self, pages, full_host_ms, full_remote_ms, *, gain=0.5):
        if (
            type(pages) is not int
            or pages < 4
            or not all(isfinite(x) and x > 0 for x in (full_host_ms, full_remote_ms))
            or not 0 <= gain <= 1
        ):
            raise ValueError("Invalid rate calibration")
        self.pages = pages
        self.gain = gain
        self._odds = log(full_remote_ms / full_host_ms)

    @classmethod
    def load(cls, path, *, pages=128, gain=0.5):
        host = Split(pages, pages, pages // 2)
        remote = Split(pages, 0, 0)
        with open(path, newline="") as src:
            samples = [Sample.from_row(row) for row in csv.DictReader(src)]
        endpoints = [
            median(s.finish for s in samples if s.split == a) for a in (host, remote)
        ]
        return cls(pages, *endpoints, gain=gain)

    def choose(self, pages, *, pool, budget=None, blocked=True, hit=True):
        if type(pool) is not int or pool < 0:
            raise ValueError("Invalid pinned pool size")
        cap = min(pages - 1, pool, budget.limit() if budget is not None else pool)
        if not blocked or not hit or pages != self.pages or cap < 3:
            return Split(pages, 0, 0)
        k = min(cap, max(3, round(pages / (1 + exp(-self._odds)))))
        if isinstance(budget, ReadyBudget):
            b = budget.batch_pages
            k = min(cap // b, max(1, round(k / b))) * b
            if k < 3:
                return Split(pages, 0, 0)
        return Split(pages, k, k // 2)

    def observe_groups(self, initial, h, p, groups):
        if (
            initial.pages != self.pages
            or not initial.host
            or not initial.remote
            or len(groups) != 24
            or not all(isfinite(t) and t > 0 for t in (h, p))
        ):
            raise ValueError("Need a complete mixed sample")
        # Anchor to the realized amount, so a cap does not cause windup.
        ratio = max(0.5, min(2.0, p / h))
        self._odds = log(initial.host / initial.remote) + self.gain * log(ratio)

    def correct(self, initial, groups, *, remote_done, total_groups=12):
        if (
            not 0 < len(groups) < total_groups
            or not 0 <= remote_done <= total_groups * initial.remote
        ):
            raise ValueError("Invalid progress")
        estimates = []
        for via, d, r in groups:
            if not 0 < via < initial.host or not all(
                isfinite(x) and x > 0 for x in (d, r)
            ):
                raise ValueError("Missing local measurement")
            estimates.append(log(via / (initial.host - via)) + log(d / r))
        k = initial.host
        target = round(k / (1 + exp(-median(estimates))))
        return Split(initial.pages, k, min(k - 1, max(1, target)))
