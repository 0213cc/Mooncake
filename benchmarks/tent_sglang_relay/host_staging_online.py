"""Variable-length TP2 staging on one explicitly configured topology."""

from bisect import bisect_left
from copy import copy
from functools import lru_cache
from math import exp, isfinite, log
from statistics import median

from host_staging_balance import Controller, ReadyBudget, Sample, Split


def relay_choices(host):
    """The relay double buffer moves two pages per lane submission."""
    if host < 3:
        return (0,)
    return tuple(
        sorted(
            {min(host - 1, max(2, 2 * ((host * j + 16) // 32))) for j in range(6, 12)}
        )
    )


def calibration_grid(pages):
    yield Split(pages, 0, 0)
    if pages >= 3:
        yield Split(pages, pages, 0)
    for host in sorted({pages, *(max(1, (pages * i + 8) // 16) for i in range(4, 13))}):
        for via in relay_choices(host):
            yield Split(pages, host, via)


# A page contains 48 MiB/rank, 12 groups of 4 MiB/rank.
GROUPS = 12
PAGE_GIB = 96 / 1024
LOG_LIMIT = log(2)


def _neighbors(values, key):
    j = bisect_left(values, key)
    if j == 0:
        return values[0], values[0], 0.0
    if j == len(values):
        return values[-1], values[-1], 0.0
    lo, hi = values[j - 1], values[j]
    return lo, hi, (key - lo) / (hi - lo)


def _mix(x, y, w):
    return x + w * (y - x)


def _kind(a):
    return bool(a.host), bool(a.remote), bool(a.via)


class _Prior:
    """Interpolate only among actions using the same set of paths.

    Share coordinates are normalized by *actual* integer page counts. A
    one-page action must not inherit a two-lane rate or pay its launch cost.
    """

    def __init__(self, table):
        self.base = table.base
        self.noise = table.tolerance
        self.index = {}
        for a in sorted(self.base):
            shape = self.index.setdefault(_kind(a), {})
            shape.setdefault(a.pages, {}).setdefault(a.host, []).append(a.via)
        if not all(
            key in self.index for key in ((True, True, True), (True, False, True))
        ):
            raise ValueError(
                "Need mixed and full multipath calibration on this topology"
            )
        self.lengths = {key: tuple(rows) for key, rows in self.index.items()}
        self.lookup = lru_cache(maxsize=8192)(self._interpolate)

    def tolerance(self, n):
        lo, hi, w = _neighbors(self.lengths[False, True, False], n)
        return _mix(self.noise[lo], self.noise[hi], w)

    def _interpolate(self, a):
        if a in self.base:
            return self.base[a]
        n = a.pages
        kind = _kind(a)
        if kind not in self.index:
            return None
        rows = self.index[kind]
        lo, hi, w = _neighbors(self.lengths[kind], n)

        def anchor(m):
            # Nearest observed ratios at this length. Adjust component times
            # for integer rounding and pool caps using their own byte counts.
            grid = rows[m]
            k = min(grid, key=lambda k: abs(k * n - a.host * m))
            v = min(grid[k], key=lambda v: abs(v * a.host - a.via * k))
            ref = self.base[Split(m, k, v)]
            factor = m / n if lo != hi else 1
            return (
                ref.h * factor * a.host / k if k else 0,
                ref.p * factor * a.remote / (m - k) if k < m else 0,
                ref.d * factor * (a.host - a.via) / (k - v) if k else 0,
                ref.r * factor * a.via / v if v else 0,
                ref.fixed,
            )

        left = anchor(lo)
        if lo == hi:
            return Sample(a, *left)
        return Sample(a, *(_mix(x, y, w) for x, y in zip(left, anchor(hi))))

    def options(self, pages, pool, budget):
        cap = min(pages, pool)
        if budget is not None:
            cap = min(cap, budget.limit())
        step = budget.batch_pages if isinstance(budget, ReadyBudget) else 1
        cap = cap // step * step
        yield self.base_pdyn(pages)
        if not cap:
            return
        counts = {cap}
        for i in range(4, 13):
            k = ((pages * i + 8 * step) // (16 * step)) * step
            if 0 < k <= cap:
                counts.add(k)
        for k in sorted(counts):
            for via in relay_choices(k):
                ref = self.lookup(Split(pages, k, via))
                if ref is not None:
                    yield ref

    def base_pdyn(self, n):
        return self.lookup(Split(n, 0, 0))


def _features(a):
    # Smooth bounded size, overlap, volume imbalance and local relay skew.
    # The interaction terms are zero if either competing path is absent.
    x = a.host / a.pages
    overlap = 4 * x * (1 - x)
    skew = 2 * a.via / a.host - 1 if a.via else 0
    return (
        1.0,
        (a.pages - 32) / (a.pages + 32),
        overlap,
        overlap * (2 * x - 1) * 2,
        overlap * skew * 2,
    )


def _dot(w, x):
    return w[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3] + w[4] * x[4]


def _bound(v):
    return min(2.0, max(0.5, v))


def _gain(v):
    return exp(min(LOG_LIMIT, max(-LOG_LIMIT, v)))


class OnlineController:
    """One causal, size-conditioned residual model for a fixed NIC policy.

    No network state label or trace from another policy is an input. The
    scheduler alone updates the weights. A load gets an immutable snapshot.
    """

    def __init__(self, table, *, gain=0.5):
        if not 0 < gain <= 1:
            raise ValueError("Expected feedback gain in (0,1]")
        self.prior = _Prior(table)
        self.gain = gain
        self.weights = dict.fromkeys(("d", "r", "h", "p"), (0.0,) * 5)
        # A one-page standalone load includes the fixed costs of issuing
        # all layer groups. Do not propagate that latency as a byte rate.
        unit = self.prior.base_pdyn(1)
        self.page_ms = unit.finish
        self.startup = unit.p
        self.pdyn = 0.0
        self.rates = {}
        self.window_ms = None

    @classmethod
    def load(cls, path, **kwargs):
        return cls(Controller.load(path), **kwargs)

    def snapshot(self):
        other = copy(self)
        other.weights = self.weights.copy()
        other.rates = self.rates.copy()
        return other

    def _learn(self, name, features, ratio):
        # Normalized LMS in log time. For one repeated action this is an
        # EWMA, but a new action receives a feature-dependent correction.
        w = self.weights[name]
        error = log(_bound(ratio)) - _dot(w, features)
        step = self.gain * error / _dot(features, features)
        self.weights[name] = tuple(v + step * x for v, x in zip(w, features))

    def on_bypass(self, pages):
        # An abandoned mixed mode can otherwise retain a transient stall
        # forever. Keep the passive Pdyn measurement; age only residuals.
        self.weights = {
            name: tuple(v * (1 - self.gain) for v in w)
            for name, w in self.weights.items()
        }

    def observe_pdyn(self, n, elapsed_ms):
        if not (n > 0 and isfinite(elapsed_ms) and elapsed_ms > 0):
            raise ValueError("Invalid standalone Pdyn timing")
        self.rates["standalone"] = n * PAGE_GIB * 1e3 / elapsed_ms
        ref = self.prior.base_pdyn(n)
        if ref.p > self.startup:
            ratio = (elapsed_ms - ref.fixed - self.startup) / (ref.p - self.startup)
            self.pdyn = _mix(self.pdyn, log(_bound(ratio)), self.gain)

    def _remote(self, p):
        return p + max(0.0, p - self.startup) * (exp(self.pdyn) - 1.0)

    def _joint_remote(self, ref):
        """Do not multiply a shared-resource bottleneck by a NIC slowdown.

        P0 already includes the effect of the competing H2D copy. Let
        standalone timing on the *remaining* bytes become the new constraint
        only when it exceeds that cost. Clip the cold standalone reference to
        P0 so measurement noise cannot change a calibrated cold decision.
        """
        if not ref.p or self.pdyn <= 0:
            return ref.p
        standalone = self.prior.base_pdyn(ref.split.remote)
        return max(ref.p, self._remote(min(standalone.p, ref.p)))

    def _times(self, ref, local=None):
        if not ref.h:
            return 0.0, self._remote(ref.p)
        x = _features(ref.split)
        w = self.weights
        md, mr = local or (_gain(_dot(w["d"], x)), _gain(_dot(w["r"], x)))
        h = (
            ref.h
            * _gain(_dot(w["h"], x))
            * max(md * ref.d, mr * ref.r)
            / max(ref.d, ref.r)
        )
        p = self._joint_remote(ref) * _gain(_dot(w["p"], x))
        return h, p

    def predict(self, action):
        ref = self.prior.lookup(action)
        if ref is None:
            raise ValueError("Uncalibrated path combination")
        h, p = self._times(ref)
        return ref.fixed + max(h, p)

    @staticmethod
    def _best(costs, margin):
        best = min(t for t, _, _ in costs)
        return min((gap, t, a) for t, gap, a in costs if t <= best + margin)[2]

    def choose(self, pages, *, pool, budget=None, blocked=True, hit=True):
        fallback = Split(pages, 0, 0)
        if type(pool) is not int or pool < 0:
            raise ValueError("Invalid host pool")
        if not (hit and blocked and pool):
            return fallback
        costs = []
        for ref in self.prior.options(pages, pool, budget):
            h, p = self._times(ref)
            costs.append(
                (ref.fixed + max(h, p), abs(h - p) if h and p else 0.0, ref.split)
            )
        # Do not spend bandwidth on a marginal win: one empirical noise
        # allowance for each side of the comparison with standalone Pdyn,
        # and at least one complete request page of headroom for setup.
        margin = self.prior.tolerance(pages)
        winner = self._best(costs, margin)
        if costs[0][0] - self.predict(winner) <= max(2 * margin, self.page_ms):
            return fallback
        return winner

    def _local(self, a, groups):
        refs, direct, relay = [], [], []
        for v, d, r in groups:
            ref = self.prior.lookup(Split(a.pages, a.host, v))
            if (
                bool(v) != bool(a.via)
                or ref is None
                or not (
                    isfinite(d) and d > 0 and isfinite(r) and (r > 0 if v else r == 0)
                )
            ):
                raise ValueError("Missing H2D endpoint")
            refs.append(ref)
            direct.append(d / ref.d)
            if v:
                relay.append(r / ref.r)
        return refs, median(direct), median(relay) if relay else 1.0

    def correct(self, initial, groups, *, remote_done, total_groups=GROUPS):
        if (
            not 0 < len(groups) < total_groups
            or not 0 <= remote_done <= initial.remote * total_groups
        ):
            raise ValueError("Invalid group progress")
        if not initial.via:
            return initial
        _, md, mr = self._local(initial, groups)
        left_h = 1 - len(groups) / total_groups
        left_p = (
            1 - remote_done / (initial.remote * total_groups) if initial.remote else 0.0
        )
        costs = []
        for v in relay_choices(initial.host):
            a = Split(initial.pages, initial.host, v)
            h, p = self._times(self.prior.lookup(a), (_bound(md), _bound(mr)))
            h, p = h * left_h, p * left_p
            costs.append((max(h, p), abs(h - p), a))
        return self._best(costs, self.prior.tolerance(initial.pages) * left_h)

    def observe_groups(self, initial, h, p, groups):
        if not (
            len(groups) == 2 * GROUPS
            and initial.host
            and isfinite(h)
            and h > 0
            and isfinite(p)
            and (p > 0 if initial.remote else p == 0)
        ):
            raise ValueError("Expected a complete matched TP2 sample")
        refs, md, mr = self._local(initial, groups)
        # After group corrections the effective action is an average of
        # executed features, not the split chosen at admission.
        count = len(refs)
        x = tuple(sum(c) / count for c in zip(*(_features(r.split) for r in refs)))
        self._learn("d", x, md)
        if initial.via:
            self._learn("r", x, mr)
        baseline = (
            sum(r.h * max(md * r.d, mr * r.r) / max(r.d, r.r) for r in refs) / count
        )
        self._learn("h", x, h / baseline)
        self.rates["h2d"] = initial.host * PAGE_GIB * 1e3 / h
        self.rates["direct"] = median(
            (initial.host - v) * PAGE_GIB * 1e3 / (2 * GROUPS * d) for v, d, _ in groups
        )
        if initial.via:
            self.rates["relay"] = median(
                v * PAGE_GIB * 1e3 / (2 * GROUPS * r) for v, _, r in groups if v
            )
        if not initial.remote:
            # Do not mistake a missing Pdyn leg for an infinite service rate.
            self.weights["p"] = tuple((1 - self.gain) * x for x in self.weights["p"])
        else:
            self.rates["pdyn"] = initial.remote * PAGE_GIB * 1e3 / p
            self._learn("p", x, p / (sum(self._joint_remote(r) for r in refs) / count))

    def observe_read(self, slots, elapsed_ms, window_ms):
        """Completed RDMA bytes across both ranks, including queueing costs."""
        if (
            type(slots) is not int
            or slots <= 0
            or not all(isfinite(t) and t > 0 for t in (elapsed_ms, window_ms))
        ):
            raise ValueError("Invalid prefetch sample")
        self.rates["prefetch"] = slots * PAGE_GIB * 1e3 / (2 * GROUPS * elapsed_ms)
        self.window_ms = window_ms
