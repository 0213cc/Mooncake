"""Bounded, request-private CPU prefetch for the four-layer Pdyn reader.

The scheduler owns admission. The worker only sees immutable Store keys and
writes registered CPU slots. A slot holds four K layers and four V layers of
one page, in separate planes. It has no GPU destination until admission.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from time import perf_counter_ns

logger = logging.getLogger(__name__)

PAGE = 512
LAYERS = 48
GROUP = 4
GROUPS = LAYERS // GROUP
PLANE_BYTES = GROUP * PAGE * 4 * 128 * 2
SLOT_BYTES = 2 * PLANE_BYTES
OBJECT_BYTES = GROUPS * SLOT_BYTES


@dataclass(frozen=True)
class StagingConfig:
    pages: int = 128
    layers: int = GROUP
    batch_pages: int = 8
    first_layer: int | None = None
    batch_order: str = "layer"

    def __post_init__(self):
        if (
            any(type(n) is not int for n in (self.pages, self.layers, self.batch_pages))
            or not 1 <= self.pages <= 288
            or not GROUP <= self.layers <= LAYERS
            or self.layers % GROUP
            or not 1 <= self.batch_pages <= 32
        ):
            raise ValueError(
                "Expected 1..288 pages, 4..48 layers in fours, 1..32 pages per read"
            )
        if self.first_layer is not None and (
            type(self.first_layer) is not int
            or not 0 <= self.first_layer <= LAYERS - self.layers
            or self.first_layer % GROUP
        ):
            raise ValueError("Expected an aligned staging window within the KV layers")
        if self.batch_order not in ("layer", "page"):
            raise ValueError("Expected layer or page as the outer prefetch loop")

    def read_order(self, pages):
        starts = range(0, pages, self.batch_pages)
        if self.batch_order == "page":
            # A shorter whole-batch plan is a prefix of a longer plan. Every
            # complete pass over the groups produces fully usable KV pages.
            for start in starts:
                for group in self.group_ids:
                    yield group, start
        else:
            for group in self.group_ids:
                for start in starts:
                    yield group, start

    @property
    def group_ids(self):
        # Leave early groups on Pdyn so the first attention layer need not
        # wait for H2D. A full-depth window necessarily starts at layer zero.
        start = self.first_layer
        if start is None:
            start = min(2 * GROUP, LAYERS - self.layers)
        return range(start // GROUP, (start + self.layers) // GROUP)

    @property
    def slots(self):
        return self.pages * (self.layers // GROUP)


@dataclass
class _Ticket:
    request: object
    keys: tuple[str, ...]
    stop: Event = field(default_factory=Event)
    ready: dict[tuple[str, int], int] = field(default_factory=dict)
    offered: int = field(default_factory=perf_counter_ns)
    last_ready: int = 0


class HostStaging:
    """At most one waiting candidate, one in-flight read and a fixed slot pool.

    Only the scheduler can create or retire a ticket. In particular a slow or
    failing TP peer must still participate in the same admission collective.
    The worker retains *in-flight* slots after cancellation until Store returns.
    """

    def __init__(self, store, base, config: StagingConfig, foreground_busy):
        self._store = store
        self._base = base
        self._config = config
        self.group_ids = config.group_ids
        self._busy = foreground_busy
        self._free = deque(range(self._config.slots))
        self._cv = Condition()
        self._current = self._pending = None
        self._reading = self._closed = False
        self.last_read = None
        self.stats = Counter()
        self._worker = Thread(target=self._run, name="mooncake-host-read", daemon=True)
        self._worker.start()

    @property
    def has_ticket(self):
        """Scheduler-only check. The worker never changes ticket ownership."""
        return self._current is not None

    def offer(self, request, keys):
        """Start at most once, even if the same admission is retried."""
        with self._cv:
            if self._closed or self._current is not None or not keys:
                return
            selected = tuple(dict.fromkeys(keys))[: self._config.pages]
            self._current = self._pending = _Ticket(request, selected)
            self.stats["tickets"] += 1
            self._cv.notify()

    def take(self, request):
        """Snapshot completed slots without waiting for RPC or RDMA."""
        # Only the scheduler changes _current. Ordinary admissions and
        # releases can therefore skip the worker lock entirely.
        ticket = self._current
        if ticket is None or ticket.request != request:
            return None
        with self._cv:
            ticket.stop.set()
            # Snapshot only completed slots. Wall time includes foreground
            # deferrals, but not the idle gap between completion and admission.
            self.last_read = (
                len(ticket.ready),
                ticket.offered,
                ticket.last_ready,
                perf_counter_ns(),
            )
            self._current = self._pending = None
            return ticket.ready

    def release(self, slots):
        with self._cv:
            self._free.extend(slots)

    def cancel(self, request):
        ready = self.take(request)
        if ready:
            self.release(ready.values())

    def reset(self):
        with self._cv:
            if self._current is not None:
                self.cancel(self._current.request)
            self._cv.wait_for(lambda: not self._reading)

    def close(self):
        self.reset()
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._worker.join()
        # The callback closes over the linker and all its device buffers.
        self._busy = None
        self._store = None

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                ticket, self._pending = self._pending, None
                self._reading = True
            try:
                self._prefetch(ticket)
            except Exception:
                # Admission can still take earlier completions. The remainder
                # follows the normal Store load when GPU pages become available.
                self.stats["errors"] += 1
                logger.exception("Mooncake host prefetch stopped")
            finally:
                with self._cv:
                    self._reading = False
                    self._cv.notify_all()

    def _prefetch(self, ticket):
        batch = self._config.batch_pages
        for group, start in self._config.read_order(len(ticket.keys)):
            keys = ticket.keys[start : start + batch]
            # The previous load can still own slots in the gap between
            # pending_loads and load_queue. Only this worker takes slots,
            # so available capacity cannot shrink while it waits. Taking
            # the ticket for admission interrupts either wait immediately.
            while self._busy() or len(self._free) < len(keys):
                if ticket.stop.wait(0.001):
                    return
            if not self._read(ticket, keys, group):
                return

    def _read(self, ticket, keys, group):
        with self._cv:
            if ticket.stop.is_set():
                return False
            slots = [self._free.popleft() for _ in keys]
            self.stats["submitted"] += len(slots)
        completed = ()
        try:
            # Store object = K[48] followed by V[48]. The two local planes
            # compact each four-layer group for page_first_direct H2D.
            offsets = [
                [slot * PLANE_BYTES, (self._config.slots + slot) * PLANE_BYTES]
                for slot in slots
            ]
            result = self._store.batch_get_into_host_ranges(
                list(keys),
                self._base,
                offsets,
                [group * PLANE_BYTES, (GROUPS + group) * PLANE_BYTES],
                [PLANE_BYTES, PLANE_BYTES],
                OBJECT_BYTES,
            )
            if len(result) == len(slots):
                completed = tuple(result)
        finally:
            with self._cv:
                before = len(ticket.ready)
                for i, (key, slot) in enumerate(zip(keys, slots)):
                    if not completed or completed[i] != SLOT_BYTES:
                        self.stats["failed"] += 1
                    elif ticket.stop.is_set():
                        self.stats["late"] += 1
                    else:
                        ticket.ready[key, group] = slot
                        self.stats["ready"] += 1
                        continue
                    self._free.append(slot)
                if len(ticket.ready) > before:
                    ticket.last_ready = perf_counter_ns()
        return not ticket.stop.is_set() and SLOT_BYTES in completed
