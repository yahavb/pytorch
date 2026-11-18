"""ramjet test: run the tests under the paths you name on Modal containers, or list
the shards. Containers use Modal's native input concurrency (@modal.concurrent) so
each call runs one pytest process and idle slots immediately pull the next shard,
while @serialTest and alone files run isolated on single-input containers."""

import contextlib
import gzip
import itertools
import json
import queue as stdlib_queue
import shlex
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import modal

from tools.ramjet import progress, sync, times, worker
from tools.ramjet.common import count, INTERRUPTED, repo_root
from tools.ramjet.lineage import Build, is_secret_env
from tools.ramjet.logger import bold, CONTINUED, dim, log, magenta, red, RING
from tools.ramjet.run import CPU_CHOICES, gpu_name, GPUS, MEMORY_CHOICES, Resources
from tools.testing.discover_tests import TESTS


# A container's resources unless --cpu and --memory say otherwise: 8 cores and 32 GiB
# per GPU (or without one), giving ~35% lower $/test-hour on L4 than 4 cores / 16 GiB
CORES_PER_GPU = 8
MIB_PER_CORE = 4096
# What a container gives each concurrent test process: 5 processes fit comfortably in
# an L4's 23 GiB VRAM (~2.8 GiB/proc measured on test_ops) and 6 in 8 cores / 32 GiB.
# A process has THREADS threads at least, as in CI: with fewer, some tests' sums round
# differently
PROCESSES_PER_CORE = Fraction(3, 4)
PROCESS_MIB = 5 * 1024
PROCESS_GPU_GIB = 4
THREADS = 4
# Default safety ceilings on concurrent containers; shards are sized from the work
# (1 wave) and only grow/queue when a suite exceeds the ceiling
DEFAULT_GPU_CONTAINERS = 64
DEFAULT_CPU_CONTAINERS = 100
# The variables of yours that go to the containers, by how their names start:
# those that torch and its tests read, such as PYTORCH_TEST_WITH_SLOW and TORCH_LOGS
PASSED = ("PYTORCH_", "TORCH")
# The test files a call names at most, which one container collects
CALL_FILES = 32
# Wait for the warm collector to receive the first shards before scaling down
SCALEDOWN_SECONDS = 2
HANDOVER_SECONDS = 15
# Single-process shard sizing: size shards from the work (1 wave) keeping test body
# at least max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * startup). When max_containers
# binds, let shards grow up to MAX_BOUND_SHARD_SECONDS in 1 wave before adding waves
SHARD_SECONDS = 150
MIN_SHARD_SECONDS = 90.0
MAX_BOUND_SHARD_SECONDS = 600.0
START_OVERHEAD_RATIO = 3.0
# Per-process startup inside run_test.py is ~half of --collect-only (which also runs
# the tci plugin and prints every nodeid)
COLLECT_STARTUP_RATIO = 0.5
PREFETCH_TESTS_PER_FILE = 2_000  # ~50 files per ClickHouse query during prefetch
GPU_MEMORY_WARN_RATIO = 0.9
QUEUE_ITEMS = 5000  # what a Modal Queue holds at most: all there is, in one call
# A container's seconds per second of CI, and default startup cost when unmeasured
SLOWDOWN = 2.28
START_SECONDS = 5.4
# CI's mean for a test, for the tests of a file it has timed none of
GUESS_SECONDS = 0.3
# A test's outcomes, as torchci's reports name them, with ramjet's own flaky: those
# that need no look, and those that fail a run, as does a test that did not run. The
# summary counts each, in this order
FINE = ("passed", "flaky", "xfailed", "skipped")
FAILED = ("failed", "error", "crashed", "timed_out", "xpassed")

Tests = list[tuple[str, float]]  # node ids, each with the seconds it should take


@dataclass
class Prefetched:
    """Background ClickHouse query result started in parallel with container boot
    on a daemon thread so early exit never blocks."""

    device: str
    gpus: int
    done: threading.Event = field(default_factory=threading.Event)
    data: dict[str, times.Seconds] = field(default_factory=dict)

    def wait(self) -> dict[str, times.Seconds]:
        self.done.wait()
        return self.data


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str


@dataclass
class Shard:
    """One single-process test shard assigned to a Modal pool."""

    seconds: float = 0.0  # estimated wall seconds (startup + test body)
    tests: dict[str, list[str]] = field(default_factory=dict)  # node ids, by file
    times: dict[str, float] = field(default_factory=dict)  # unused when procs=1
    where: dict[str, worker.Process] = field(default_factory=dict)
    pool: str = "pool"  # "pool" or "solo"


@dataclass
class Found:
    """What the containers made of the files asked for."""

    # The tests asked for that the containers can run, by file
    kept: dict[str, list[str]] = field(default_factory=dict)
    # Each file's tests marked @serialTest, kept or not
    serial: dict[str, set[str]] = field(default_factory=dict)
    # Measured collection time per file, used as real per-process startup cost
    starts: dict[str, float] = field(default_factory=dict)
    alone: set[str] = field(default_factory=set)  # the files run_test.py runs alone
    # The containers, counted by what they read of themselves
    machines: Counter[str] = field(default_factory=Counter)
    # The files that couldn't be collected, as test/<name>.py
    failed: list[str] = field(default_factory=list)


def names(paths: list[str]) -> dict[str, list[str]]:
    """run_test.py's name for each test file the paths cover, with what the paths
    ask of it: the file, for all its tests, or node ids in it. A path is a test
    file, a directory of them or a node id, from the directory you are in."""
    test_dir = repo_root() / "test"
    asked: dict[str, list[str]] = {}
    for path in paths:
        file, _, node = path.partition("::")
        target = Path(file).resolve()
        found: list[str] = []
        if target.is_dir() and not node and target.is_relative_to(test_dir):
            under = "" if target == test_dir else f"{target.relative_to(test_dir)}/"
            # TESTS also names C++ binaries and tests that have no file of their own
            found = [name for name in TESTS if name.startswith(under)]
            found = [name for name in found if (test_dir / f"{name}.py").is_file()]
        elif target.is_file() and target.is_relative_to(test_dir):
            name = target.relative_to(test_dir).with_suffix("").as_posix()
            found = [name] if name in TESTS else []
        if not found:
            log.error("%s is not a test file or directory that run_test.py runs", path)
            log.error("with pytest instead: python -m tools.ramjet run pytest %s", path)
            sys.exit(1)
        for name in found:
            file_id = f"test/{name}.py"
            asked.setdefault(name, []).append(f"{file_id}::{node}" if node else file_id)
    return asked


def gpu_count(gpu: str | None) -> int:
    """How many GPUs a --gpu spec asks for."""
    if gpu is None:
        return 0
    _, _, count_str = gpu.partition(":")
    return int(count_str) if count_str else 1


def default_max_containers(gpu: str | None) -> int:
    return DEFAULT_GPU_CONTAINERS if gpu is not None else DEFAULT_CPU_CONTAINERS


@contextlib.contextmanager
def fleet(
    image: Build,
    commit: str,
    resources: Resources,
    ramjet_dir: Path,
    idle: int,
    env: dict[str, str],
    procs: int = 1,
    max_containers: int | None = None,
    collect_calls: int = 1,
) -> Iterator[Fleet]:
    """For the block, the Modal worker classes booting from the build image with
    bounded concurrency: a single-input collector/solo pool and a concurrent
    primary pool (@modal.concurrent(max_inputs=procs))."""
    changes = sync.diff(image.commit, commit)
    changed = [path for path, status in changes.items() if status != "D"]
    deleted = [path for path, status in changes.items() if status == "D"]
    cap = max_containers or default_max_containers(resources.gpu)
    # Default ceiling never throttles multi-batch collection; an explicit cap still applies
    solo_cap = cap if max_containers is not None else max(cap, collect_calls)
    with (
        tempfile.NamedTemporaryFile(dir=ramjet_dir, suffix=".tar") as tar,
        tempfile.NamedTemporaryFile("w", dir=ramjet_dir) as gone,
    ):
        if changed:  # given no paths, git archives the whole tree
            sync.archive(commit, changed, Path(tar.name))
        gone.write("\0".join(deleted))
        gone.flush()
        files = (
            modal.Image.from_id(image.image_id)
            # The layer Modal's builder adds: on the build image alone, which is a
            # sandbox's snapshot, a Function's container can't start
            .run_commands("true")
            # Mount only tools/ramjet's Python files, not all of tools/;
            # tools/__init__.py makes /root/tools a regular package so it beats
            # /pytorch/tools on sys.path (worker.environ strips PYTHONPATH for tests)
            .add_local_python_source("tools.ramjet")
            .add_local_file(
                str(repo_root() / "tools/__init__.py"), "/root/tools/__init__.py"
            )
            # Mounted as each container starts, so runs share the image
            .add_local_file(tar.name, worker.CHANGES)
            .add_local_file(gone.name, worker.DELETED)
        )
        app = modal.App("ramjet-test", include_source=False)
        common_opts = {
            "image": files,
            "scaledown_window": idle,
            "timeout": worker.CALL_SECONDS,
            "env": env,
        }
        collector = app.cls(
            **common_opts, max_containers=solo_cap, **resources._asdict()
        )(worker.SoloWorker)
        if procs > 1:
            pool_cls = modal.concurrent(max_inputs=procs)(worker.PoolWorker)
            pool = app.cls(**common_opts, max_containers=cap, **resources._asdict())(
                pool_cls
            )
        else:
            pool = collector
        stopped: KeyboardInterrupt | None = None
        with app.run():  # its containers stop when ramjet does, Ctrl-C included
            try:
                yield Fleet(collector, pool, app.get_dashboard_url())
            except KeyboardInterrupt as stop:
                stopped = stop
                raise
        if stopped:  # Modal ends its app on Ctrl-C, and then swallows it
            raise stopped


def collect(
    workers: modal.Cls, names: list[str], pytest_args: list[str], meter: progress.Meter
) -> list[worker.Collected]:
    """Each test file's tests, in the order of names, but for the files of a call
    that Modal loses. A call names CALL_FILES files at most, for one container to
    collect, and the calls go out at once. Each gets files that follow each other
    in names: those of a directory import much the same, which their container
    then imports once. Meanwhile, show how far the files are: each container says
    on a queue which it has collected."""
    method = workers().collect
    calls = -(-len(names) // CALL_FILES)
    cuts = [len(names) * call // calls for call in range(calls + 1)]
    shares = [names[start:end] for start, end in itertools.pairwise(cuts)]
    found: dict[str, worker.Collected] = {}
    state = progress.Collecting(meter, len(names), calls)
    with modal.Queue.ephemeral() as said:

        def ask() -> None:
            meter.told(method.get_current_stats().num_total_runners, "collecting")
            state.back.update(said.get_many(QUEUE_ITEMS, block=False))

        with progress.shown(state, ask):
            given = [(share, pytest_args, said.object_id) for share in shares]
            options = {"order_outputs": False, "return_exceptions": True}
            try:
                for files in method.starmap(given, **options):
                    state.calls -= 1
                    if isinstance(files, Exception):
                        log.error("collecting failed:\n%r", files)
                        continue
                    for file in files:  # which the queue may not have said
                        found[file["name"]] = file
                        state.back.add(file["name"])
            except Exception as lost:
                log.error("collecting failed:\n%r", lost)
    return [found[name] for name in names if name in found]


def timed(
    kept: dict[str, list[str]],
    machine: dict[str, Any],
    prefetched: Prefetched | None = None,
) -> dict[str, Tests]:
    """Each test with the seconds it should take in a container: SLOWDOWN times CI's
    time for it on machines with the same GPUs, else on any machine, else the median
    of its file's tests."""
    files = {f"test/{name}.py": len(ids) for name, ids in kept.items()}
    device, gpus = machine["device"], machine["gpus"]
    if prefetched is not None and (prefetched.device, prefetched.gpus) == (
        device,
        gpus,
    ):
        ci = prefetched.wait()
        if not ci and len(files) > 1:
            # Prefetch guessed test counts per file; retry with exact counts
            ci = times.fetch(files, device, gpus)
    else:
        if prefetched is not None:
            log.debug(
                "prefetch was for %dx %s; re-fetching CI times for %dx %s",
                prefetched.gpus,
                prefetched.device or "CPU",
                gpus,
                device or "CPU",
            )
        ci = times.fetch(files, device, gpus)
    same = guessed = 0
    estimates = {}
    for name, ids in kept.items():
        seconds = []  # CI's for each test, or None for one it has never run
        for nodeid in ids:
            here, anywhere = ci.get(nodeid, (None, None))
            seconds.append(anywhere if here is None else here)
            same += here is not None
        known = [s for s in seconds if s is not None]
        typical = statistics.median(known) if known else GUESS_SECONDS
        guessed += len(ids) - len(known)
        scaled = [SLOWDOWN * (typical if s is None else s) for s in seconds]
        estimates[name] = list(zip(ids, scaled))
    others = sum(files.values()) - same - guessed
    on = f"{gpus} x {device}" if gpus else "no GPU"
    sources = count(same, "test"), on, others, guessed
    log.debug("CI's times: %s with %s, %d on other machines, %d guessed", *sources)
    return estimates


def _pack_file(
    name: str, tests: Tests, start: float, n: int
) -> list[tuple[str, float, list[str]]]:
    """Split a file's tests into `n` single-process runs using Longest-Processing-
    Time-First bin packing so slow tests spread across separate shards."""
    if not tests:
        return []
    n = max(1, min(n, len(tests)))
    if n == 1:
        return [(name, start + sum(s for _, s in tests), [nid for nid, _ in tests])]
    loads = [0.0] * n
    buckets: list[list[str]] = [[] for _ in range(n)]
    for nid, seconds in sorted(tests, key=lambda pair: -pair[1]):
        idx = loads.index(min(loads))
        loads[idx] += seconds
        buckets[idx].append(nid)
    return [(name, start + load, ids) for load, ids in zip(loads, buckets) if ids]


def _pack_pool(
    pool: str,
    items: dict[str, Tests],
    starts: Mapping[str, float],
    slots: int,
    max_bound_body: float = MAX_BOUND_SHARD_SECONDS,
) -> list[Shard]:
    """Pack one pool's tests into single-process shards sized from the work (one
    shard per slot in one wave). Only when the container ceiling (`slots`) binds do
    shards grow up to `max_bound_body` in 1 wave before splitting into extra waves."""
    if not items:
        return []
    slots = max(slots, 1)
    file_starts = {
        name: max(START_SECONDS, starts.get(name, START_SECONDS)) for name in items
    }
    file_bodies = {name: sum(s for _, s in tests) for name, tests in items.items()}
    # Work-sized natural shard count per file: body >= max(MIN, RATIO * startup)
    goals = {
        name: max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * file_starts[name])
        for name in items
    }
    natural = {
        name: max(1, min(len(items[name]), round(file_bodies[name] / goals[name])))
        for name in items
    }
    big_files = [name for name in items if natural[name] > 1]
    small_wall = sum(file_starts[n] + file_bodies[n] for n in items if natural[n] == 1)
    small_est = (
        -int(-small_wall // (MIN_SHARD_SECONDS + START_SECONDS)) if small_wall else 0
    )
    counts = dict.fromkeys(items, 1)
    if sum(natural[n] for n in big_files) + small_est <= slots:
        # Under ceiling: run every natural shard in 1 wave
        for name in big_files:
            counts[name] = natural[name]
        budget = slots
        pack_cap = MIN_SHARD_SECONDS + START_SECONDS
    else:
        # Ceiling binds: stay in 1 wave up to max_bound_body before adding waves,
        # sizing every file directly from the target so small files never starve big
        # files and no splittable file exceeds max_bound_body
        total_work = sum(file_bodies[n] for n in big_files) + small_wall
        waves = max(1, -int(-total_work // (slots * max_bound_body)))
        budget = waves * slots
        target = min(max(total_work / budget, MIN_SHARD_SECONDS), max_bound_body)
        pack_cap = target + START_SECONDS
        small_bound = -int(-small_wall // pack_cap) if small_wall else 0
        min_n = {
            name: max(
                1, min(len(items[name]), -int(-file_bodies[name] // max_bound_body))
            )
            for name in big_files
        }
        raw = {name: file_bodies[name] / target for name in big_files}
        for name in big_files:
            counts[name] = max(min_n[name], min(natural[name], round(raw[name])))
        # Trim rounding excess past the wave boundary without exceeding max_bound_body
        excess = sum(counts[n] for n in big_files) + small_bound - budget
        if excess > 0:
            trimmable = sorted(
                (n for n in big_files if counts[n] > min_n[n]),
                key=lambda n: raw[n] - int(raw[n]),
            )
            for name in trimmable[:excess]:
                counts[name] -= 1
    big_runs: list[tuple[str, float, list[str]]] = []
    small_runs: list[tuple[str, float, list[str]]] = []
    for name, tests in items.items():
        packed = _pack_file(name, tests, file_starts[name], counts[name])
        if name in big_files:
            big_runs.extend(packed)
        else:
            small_runs.extend(packed)
    grouped: list[list[tuple[str, float, list[str]]]] = [[run] for run in big_runs]
    if small_runs:
        # Pack small files first-fit under pack_cap; if fragmentation overshoots the
        # remaining wave budget, pack them with LPT into that many bins (still capped
        # so no bin exceeds max_bound_body + START_SECONDS)
        small_groups: list[list[tuple[str, float, list[str]]]] = []
        for run in sorted(small_runs, key=lambda r: -r[1]):
            name, seconds, _ = run
            fit = next(
                (
                    group
                    for group in small_groups
                    if all(other[0] != name for other in group)
                    and sum(other[1] for other in group) + seconds <= pack_cap
                ),
                None,
            )
            if fit is None:
                small_groups.append([run])
            else:
                fit.append(run)
        small_budget = max(
            1,
            budget - len(big_runs),
            -int(-small_wall // (max_bound_body + START_SECONDS)),
        )
        if len(small_groups) > small_budget:
            loads = [0.0] * small_budget
            bins: list[list[tuple[str, float, list[str]]]] = [
                [] for _ in range(small_budget)
            ]
            for run in sorted(small_runs, key=lambda r: -r[1]):
                idx = loads.index(min(loads))
                loads[idx] += run[1]
                bins[idx].append(run)
            small_groups = [b for b in bins if b]
        grouped.extend(small_groups)
    shards: list[Shard] = []
    for group in grouped:
        tests = {name: ids for name, _, ids in group}
        where = {nid: (name, 0, False) for name, _, ids in group for nid in ids}
        shards.append(Shard(sum(s for _, s, _ in group), tests, {}, where, pool))
    return sorted(shards, key=lambda shard: -shard.seconds)


def sharded(
    timed: dict[str, Tests],
    alone: Collection[str],
    serial: Mapping[str, set[str]],
    slots: int,
    *,
    starts: Mapping[str, float] | None = None,
    solo_slots: int = 1,
) -> list[Shard]:
    """Cut tests into single-process shards across pools:
    - 'solo': files in `alone` and tests marked @serialTest (isolated, max_inputs=1)
    - 'pool': everything else (primary concurrent pool, @modal.concurrent)
    """
    starts_map = starts or {}
    alone_set = set(alone)
    solo_items: dict[str, Tests] = {}
    pool_items: dict[str, Tests] = {}
    for name, tests in timed.items():
        if name in alone_set:
            solo_items[name] = tests
            continue
        ser = serial.get(name, set())
        for nid, seconds in tests:
            if nid in ser:
                solo_items.setdefault(name, []).append((nid, seconds))
            else:
                pool_items.setdefault(name, []).append((nid, seconds))
    planned = [
        *_pack_pool("pool", pool_items, starts_map, slots),
        *_pack_pool("solo", solo_items, starts_map, solo_slots),
    ]
    return sorted(planned, key=lambda shard: -shard.seconds)


def gather(
    workers: modal.Cls,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    meter: progress.Meter,
) -> Found:
    """What these containers make of the files asked for: the tests of each that
    they can run, and how run_test.py runs them there."""
    on = resources.gpu or "a CPU container"
    log.debug("collecting %s on %s", count(len(names), "file"), on)
    files = collect(workers, list(names), pytest_args, meter)
    back = {result["name"] for result in files}
    # Those of the calls Modal lost
    found = Found(failed=[f"test/{name}.py" for name in names if name not in back])
    left_out: Counter[str] = Counter()  # tests, by the tci constraint that fails
    skipped = 0  # files that run_test.py doesn't run in these containers
    for result in files:
        name, asked = result["name"], names[result["name"]]
        if not result["runs"]:
            log.debug("left out test/%s.py: run_test.py doesn't run it", name)
            skipped += 1
            continue
        took = result["seconds"], result["container"]
        log.debug("test/%s.py took %.1f s on container %s", name, *took)
        found.machines[json.dumps(result["machine"])] += 1
        found.serial[name] = set(result["serial"])
        found.starts[name] = max(
            START_SECONDS, COLLECT_STARTUP_RATIO * float(result["seconds"])
        )
        if result["alone"]:
            found.alone.add(name)
        # A node id also asks for the tests under it and for its parametrizations
        under = tuple(f"{a}{mark}" for a in asked for mark in ("::", "["))
        # A test that can run here has None; one left out, its constraint
        verdicts = {**dict.fromkeys(result["ids"]), **result["left_out"]}
        for nodeid, unmet in verdicts.items():
            if nodeid not in asked and not nodeid.startswith(under):
                continue
            if unmet:
                log.debug("left out %s: %s", nodeid, unmet)
                left_out[unmet] += 1
            else:
                found.kept.setdefault(name, []).append(nodeid)
        if error := result["error"].rstrip():
            log.error("collecting test/%s.py failed:\n%s", name, error)
            found.failed.append(f"test/{name}.py")
    if not found.kept:  # otherwise plan says how many, with what it makes of them
        collected = len(names) - len(found.failed)
        log.info("found 0 tests in %s", count(collected, "file"))
    if skipped:
        some = count(skipped, "file")
        log.info("left out %s that run_test.py doesn't run on %s", some, on)
    if left_out:
        tests = count(left_out.total(), "test")
        log.info("left out %s that %s can't run:", tests, on)
        for unmet, n in left_out.most_common():
            log.info("  %d with %s", n, unmet)
    return found


def roomier(resources: Resources, room: int) -> tuple[str, int]:
    """The --cpu and --memory to ask for, so that a container runs more of the test
    processes its GPU has room for, and how many it then runs: the cores that fit
    the nearest to as many and, if the memory is short of them, the least that fits
    them. Memory that came with the cores, as it does by default, follows them."""
    fits = {cpu: int(cpu * PROCESSES_PER_CORE) for cpu in CPU_CHOICES}
    cpu = max(min(fits, key=lambda cpu: abs(fits[cpu] - room)), resources.cpu)
    procs = min(fits[cpu], room)
    flags = [f"--cpu {cpu}"] if cpu > resources.cpu else []
    memory = resources.memory
    if memory == MIB_PER_CORE * resources.cpu:
        memory = MIB_PER_CORE * cpu
    if memory // PROCESS_MIB < procs:
        memory = next(m for m in MEMORY_CHOICES if m // PROCESS_MIB >= procs)
        flags.append(f"--memory {memory}")
    return " ".join(flags), procs


def at_once(
    resources: Resources, machine: dict[str, Any], *, quiet: bool = False
) -> int:
    """How many test processes a container runs at once: those that fit in its
    cores, in its memory and, with GPUs, in the memory of the first, which they all
    use. When that GPU has room for more of them, say what to ask for."""
    fit = {
        count(resources.cpu, "core"): int(resources.cpu * PROCESSES_PER_CORE),
        f"{resources.memory // 1024} GiB": resources.memory // PROCESS_MIB,
    }
    least = min(fit, key=fit.__getitem__)
    procs = max(fit[least], 1)
    said = [f"{n} in {what}" for what, n in fit.items()]
    if machine["gpus"] and machine["gpu_memory"]:
        room = int(machine["gpu_memory"] // PROCESS_GPU_GIB)
        said.append(f"{room} in a GPU's {machine['gpu_memory']:.0f} GiB")
        flags, more = roomier(resources, room)
        if more > procs and not quiet:
            processes = f"{procs} test process{'' if procs == 1 else 'es'}"
            verb = "fits" if least == "1 core" else "fit"
            log.info("running %s at once: %s %s no more", processes, least, verb)
            gpu = gpu_name(resources.gpu or "")
            log.info("%s fits %d with %s", gpu, more, flags, extra=CONTINUED)
        procs = max(min(procs, room), 1)
    if not quiet:
        log.debug("test processes that fit: %s", ", ".join(said))
    return procs


def priced(shards: list[Shard], rate: Decimal, procs: int = 1) -> Decimal:
    """About what the shards cost in dollars, accounting for concurrent slots per
    container."""
    pool_s = sum(s.seconds for s in shards if s.pool != "solo")
    solo_s = sum(s.seconds for s in shards if s.pool == "solo")
    return rate * Decimal(pool_s / max(procs, 1) + solo_s) / 3600


def wall_seconds(shards: list[Shard], cap: int, procs: int) -> int:
    """Estimated wall seconds across concurrent pool and solo slots (accounts for
    multiple waves when shards exceed cap * procs)."""
    if not shards:
        return 0

    def makespan(items: list[Shard], slots: int) -> float:
        if not items:
            return 0.0
        loads = [0.0] * max(slots, 1)
        for shard in sorted(items, key=lambda s: -s.seconds):
            idx = loads.index(min(loads))
            loads[idx] += shard.seconds
        return max(loads)

    pool_s = [s for s in shards if s.pool != "solo"]
    solo_s = [s for s in shards if s.pool == "solo"]
    return round(max(makespan(pool_s, cap * max(procs, 1)), makespan(solo_s, cap)))


def plan(
    found: Found,
    resources: Resources,
    rate: Decimal,
    *,
    procs: int | None = None,
    max_containers: int | None = None,
    prefetched: Prefetched | None = None,
) -> tuple[list[Shard], int]:
    """Plan single-process shards across the bounded concurrent and solo pools
    using CI times and each file's measured collection time."""
    if len(found.machines) > 1:  # Modal may serve an H100 with an H200
        log.warning("containers differ: %s", ", ".join(found.machines))
    machine = json.loads(found.machines.most_common(1)[0][0])
    # Always inspect the real machine so GPU headroom hints (--cpu/--memory) still log
    fit_procs = at_once(resources, machine)
    actual_procs = procs if procs is not None else fit_procs
    cap = max_containers or default_max_containers(resources.gpu)
    estimates = timed(found.kept, machine, prefetched)
    shards = sharded(
        estimates,
        found.alone,
        found.serial,
        cap * actual_procs,
        starts=found.starts,
        solo_slots=cap,
    )
    by_pool = Counter(s.pool for s in shards)
    log.debug(
        "planned %s (pool=%d, solo=%d) with up to %d containers x %d slots",
        count(len(shards), "shard"),
        by_pool["pool"],
        by_pool["solo"],
        cap,
        actual_procs,
    )
    for number, shard in enumerate(shards, 1):
        tests = count(sum(map(len, shard.tests.values())), "test")
        sizes = tests, count(len(shard.tests), "file"), shard.pool
        log.debug(
            "shard %d, about %.0f s: %s of %s [%s]", number, shard.seconds, *sizes
        )
    total = count(sum(map(len, found.kept.values())), "test")
    est = priced(shards, rate, actual_procs)
    price = f"estimate {magenta(f'${est:.2f}')}"
    log.debug("%s", dim(" • ").join((total, count(len(shards), "shard"), price)))
    return shards, actual_procs


def run(
    fleet: Fleet | modal.Cls,
    told: dict[str, Any],
    state: progress.Running,
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools (concurrent pool and solo pool),
    yielding completed shards as they finish."""
    if not isinstance(fleet, Fleet):
        fleet = Fleet(fleet, fleet, "")
    grouped: dict[str, list[tuple[Any, ...]]] = {"pool": [], "solo": []}
    with modal.Queue.ephemeral() as said:
        queue_id = said.object_id
        for number, shard in enumerate(state.shards, 1):
            pool = (
                "solo"
                if shard.pool == "solo" and fleet.pool is not fleet.collector
                else "pool"
            )
            grouped[pool].append(
                (number, shard.tests, shard.times, shard.where, queue_id)
            )

        active: list[tuple[str, Any, list[tuple[Any, ...]]]] = []
        if grouped["pool"]:
            active.append(("pool", fleet.pool().run, grouped["pool"]))
        if grouped["solo"]:
            active.append(("solo", fleet.collector().run, grouped["solo"]))

        def ask() -> None:
            total = sum(
                method.get_current_stats().num_total_runners for _, method, _ in active
            )
            state.meter.told(total, "running")
            for word in said.get_many(QUEUE_ITEMS, block=False):
                state.report(*word)

        def call_options(pool_name: str) -> dict[str, Any]:
            # Solo containers run 1 shard at a time (full GPU memory); pool
            # containers share the GPU across state.procs concurrent shards
            slots = 1 if pool_name == "solo" else state.procs
            kwargs = {**told, "slots": slots} if slots > 1 else told
            return {"kwargs": kwargs, "return_exceptions": True}

        with progress.shown(state, ask):
            if len(active) == 1:
                pool_name, method, calls = active[0]
                for item in method.starmap(
                    calls, order_outputs=False, **call_options(pool_name)
                ):
                    state.back.append(item)
                    yield item
                return
            results: stdlib_queue.Queue[worker.Ran | BaseException | None] = (
                stdlib_queue.Queue()
            )

            def pump(pool_name: str, method: Any, calls: list[tuple[Any, ...]]) -> None:
                try:
                    for item in method.starmap(
                        calls, order_outputs=False, **call_options(pool_name)
                    ):
                        results.put(item)
                except BaseException as error:
                    results.put(error)
                finally:
                    results.put(None)

            threads = [
                threading.Thread(
                    target=pump, args=(pool_name, method, calls), daemon=True
                )
                for pool_name, method, calls in active
            ]
            for thread in threads:
                thread.start()
            remaining = len(threads)
            while remaining:
                item = results.get()
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, KeyboardInterrupt):
                    raise item
                if isinstance(item, BaseException) and not isinstance(item, Exception):
                    raise item
                state.back.append(item)
                yield item
            for thread in threads:
                thread.join()


def outcomes(reports: dict[str, str], sent: list[str]) -> dict[str, tuple[str, str]]:
    """Each test sent to a shard, with its outcome and what its last failing run
    said, from torchci's reports: the outcome of its last run, flaky if that one
    passed after one that failed, and not_run without any."""
    keys = {worker.identity(nodeid): nodeid for nodeid in sent}
    runs: dict[str, list[tuple[int, int, str, str]]] = {}
    for report in reports.values():
        for line in report.split("\n"):  # splitlines also breaks inside strings
            try:
                run = json.loads(line)
            except ValueError:  # empty, or torn as its process died
                continue
            key = run.get("file"), run.get("suite"), run.get("case_name")
            if run["type"] == "run" and key in keys:
                when = run["started_at"], run["rerun_number"]
                attempt = *when, run["outcome"], run["outcome_summary"]
                runs.setdefault(keys[key], []).append(attempt)
    verdicts = {}
    for nodeid in sent:
        attempts = sorted(runs.get(nodeid, []))
        failures = [said for *_, outcome, said in attempts if outcome in FAILED]
        outcome = attempts[-1][2] if attempts else "not_run"
        if outcome == "passed" and failures:
            outcome = "flaky"
        said = failures[-1] if failures else attempts[-1][3] if attempts else ""
        verdicts[nodeid] = outcome, said
    return verdicts


def beyond(used: dict[int, float], asked: float, unit: str, option: str) -> None:
    """Warn of the shards that used more than a container asks for, which Modal
    bills, and gives only while the machine has it to spare."""
    over = {number: most for number, most in used.items() if most > asked}
    if over:
        shards, worst = count(len(over), "shard"), max(over, key=over.__getitem__)
        log.warning("%s used more than a container's %g %s", shards, asked, unit)
        most = worst, over[worst], unit.partition(" ")[0], option
        log.warning("shard %d the most, %.1f %s: see %s", *most, extra=CONTINUED)


def tallied(
    verdicts: dict[str, tuple[str, str]], logs: dict[str, str | None]
) -> dict[str, Any]:
    """How a run's tests ended, for its document: how many in each state, each that
    fails the run with the first line of what its last failing run said and the
    file that has its shard's output, and those that were flaky. logs has the
    tests that count, in the shards' order, each with that file: None for a shard
    that didn't come back."""
    states = {nodeid: verdicts[nodeid][0] for nodeid in logs}
    counts = Counter(states.values())
    failures = [
        {
            "nodeid": nodeid,
            "outcome": state,
            "message": verdicts[nodeid][1].partition("\n")[0],
            "log": logs[nodeid],
        }
        for nodeid, state in states.items()
        if state in FAILED or state == "not_run"
    ]
    return {
        "outcomes": {state: counts[state] for state in (*FINE, *FAILED, "not_run")},
        "failures": failures,
        "flaky": [nodeid for nodeid, state in states.items() if state == "flaky"],
    }


def print_result(
    meter: progress.Meter, code: int, tests: int, rest: dict[str, Any]
) -> None:
    """Write what a run of test comes to on stdout, as one JSON document: its exit
    code, how many tests it has, the seconds it took and the dollars it has billed
    so far, then the rest."""
    now = time.monotonic()
    head = {"exit_code": code, "tests": tests, "seconds": round(now - meter.began)}
    billed = float(round(meter.dollars(now), 2))
    print(json.dumps({**head, "cost_usd": billed, **rest}, indent=2), flush=True)


def execute(
    workers: Fleet | modal.Cls,
    shards: list[Shard],
    told: dict[str, Any],
    directory: Path,
    meter: progress.Meter,
    resources: Resources,
    address: str,
    uncollected: list[str],
    max_containers: int = 0,
    procs: int = 1,
) -> int:
    """Run the shards, logging each failure as its shard finishes, with every shard's
    output and reports kept in the directory. Write the run's document to stdout,
    which has each test that failed or didn't run and the files in uncollected,
    and return the exit code: 1 if there is one of either."""
    (directory / "reports").mkdir(parents=True)
    state = progress.Running(meter, shards, max_containers=max_containers, procs=procs)
    containers: set[str] = set()
    cores: dict[int, float] = {}  # per-shard CPU cores used, by shard number
    memory: dict[int, float] = {}  # peak container RAM in GiB
    gpu_memory: dict[int, float] = {}  # peak container GPU memory in GiB
    verdicts: dict[str, tuple[str, str]] = {}
    stopped: KeyboardInterrupt | None = None
    try:
        for ran in run(workers, told, state):
            if isinstance(ran, Exception):  # which doesn't say whose shard it was
                log.error("Modal lost a shard: %r", ran)
                continue
            number, code = ran["shard"], ran["code"]
            ended = number, ran["seconds"], ran["container"], code
            log.debug("shard %d took %.0f s on container %s: exit code %s", *ended)
            cores[number], memory[number] = ran["cores"], ran["memory"] / 1024
            if ran["gpu_memory"]:
                gpu_memory[number] = ran["gpu_memory"] / 1024
            used = number, ran["cores"], ran["memory"], ran["gpu_memory"]
            log.debug("shard %d used %.1f cores, %d MiB, and %d MiB of a GPU", *used)
            containers.add(ran["container"])
            output = directory / f"shard-{number}.log"
            output.write_bytes(gzip.decompress(ran["output"]))
            for name, report in ran["reports"].items():
                (directory / "reports" / name).write_text(report)
            sent = [i for ids in shards[number - 1].tests.values() for i in ids]
            found = outcomes(ran["reports"], sent)
            for nodeid, (outcome, said) in found.items():
                if outcome in FAILED:
                    # The run's first failure rings the bell: you may be elsewhere
                    ring = None if state.failed else RING
                    log.error("failed: %s", nodeid, extra=ring)
                    log.error("  %s", said.partition("\n")[0])
                    state.failed += 1
                elif outcome == "flaky":
                    log.warning("flaky: %s", nodeid)
            if missing := sum(outcome == "not_run" for outcome, _ in found.values()):
                gave_up = f"stopped after {worker.GIVE_UP_SECONDS // 60} min"
                how = gave_up if code is None else f"exited {code}"
                lost = number, how, count(missing, "test"), output
                log.error("shard %d %s: %s didn't run, see %s", *lost)
                state.failed += missing
            verdicts.update(found)  # last: a shard counts once all of this is done
    except KeyboardInterrupt as stop:  # the summary of the shards that count follows
        stopped = stop
    logs: dict[str, str | None] = {}  # each test that counts: its shard's output
    for number, shard in enumerate(shards, 1):
        output = directory / f"shard-{number}.log"
        back = str(output) if output.exists() else None
        for nodeid in (i for ids in shard.tests.values() for i in ids):
            if stopped and nodeid not in verdicts:  # its shard was still to come
                continue
            verdicts.setdefault(nodeid, ("not_run", ""))
            logs[nodeid] = back
    result = tallied(verdicts, logs)
    failed = result["failures"] or uncollected
    code = INTERRUPTED if stopped else 1 if failed else 0
    places = {"not_collected": uncollected, "logs": str(directory), "modal": address}
    # Before the summary, which is the last a run writes, wherever stdout goes
    print_result(meter, code, len(verdicts), {**result, **places})
    if stopped:
        total = sum(len(ids) for shard in shards for ids in shard.tests.values())
        left = f"{total - len(verdicts):,}", count(total, "test")
        log.warning("stopped by Ctrl-C: %s of %s did not run", *left)
    beyond(cores, resources.cpu, "cores", "--cpu")
    beyond(memory, resources.memory / 1024, "GiB of memory", "--memory")
    if resources.gpu is not None and gpu_memory:
        gpu_gib = GPUS[gpu_name(resources.gpu)].memory_gib
        beyond(
            gpu_memory,
            round(gpu_gib * GPU_MEMORY_WARN_RATIO, 1),
            "GiB of GPU memory",
            "--cpu",
        )
    now, used = time.monotonic(), containers | set(state.containers)
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    words = magenta(meter.cost(now)), dim("for"), bold(tests), dim("in"), took
    ring = None if stopped else RING  # the run's end rings the bell as well
    log.info("%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = Counter(outcome for outcome, _ in verdicts.values())
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states that need no look, then in red those that fail the run
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    for states in filter(None, (fine, bad)):
        log.info("%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", address)):
        log.info("%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    if stopped:
        raise stopped
    return code


def run_tests(
    image: Build,
    commit: str,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    ramjet_dir: Path,
    environ: Mapping[str, str],
    listing: bool,
    rate: Decimal,
    built: Decimal,
    *,
    max_containers: int | None = None,
) -> int:
    """Run the tests asked for across bounded Modal pools, or list the shards."""
    idle = SCALEDOWN_SECONDS if listing else HANDOVER_SECONDS
    env = {
        name: environ[name]
        for name in sorted(environ)
        if name.startswith(PASSED) and not is_secret_env(name)
    }
    if env:
        pairs = (f"{name}={shlex.quote(value)}" for name, value in env.items())
        log.info("passing %s", " ".join(pairs))
    gpu_info = GPUS[gpu_name(resources.gpu)] if resources.gpu is not None else None
    pred_machine = {
        "gpus": gpu_count(resources.gpu),
        "gpu_memory": gpu_info.memory_gib if gpu_info else 0,
        "device": gpu_info.device_name if gpu_info else "",
    }
    procs = at_once(resources, pred_machine, quiet=True)
    cap = max_containers or default_max_containers(resources.gpu)
    collect_calls = max(1, -(-len(names) // CALL_FILES))
    # Query ClickHouse test times on a daemon thread in parallel with container boot
    # and collection so early exit (--list, 0 tests, Ctrl-C) never blocks on it
    prefetched = Prefetched(pred_machine["device"], pred_machine["gpus"])

    def _prefetch() -> None:
        try:
            prefetch_files = {
                f"test/{name}.py": PREFETCH_TESTS_PER_FILE for name in names
            }
            prefetched.data = times.fetch(
                prefetch_files, prefetched.device, prefetched.gpus
            )
        finally:
            prefetched.done.set()

    threading.Thread(target=_prefetch, name="ramjet-prefetch", daemon=True).start()
    with fleet(
        image,
        commit,
        resources,
        ramjet_dir,
        idle,
        env,
        procs=procs,
        max_containers=max_containers,
        collect_calls=collect_calls,
    ) as active_fleet:
        meter = progress.Meter(resources.gpu, rate, built)
        # Single-batch collection runs on the main pool so the warm container
        # immediately serves the first shards with zero extra cold-start wait
        collect_workers = (
            active_fleet.pool if len(names) <= CALL_FILES else active_fleet.collector
        )
        found = gather(collect_workers, resources, names, pytest_args, meter)
        code = 1 if found.failed else 0
        shards, procs = (
            plan(
                found,
                resources,
                rate,
                procs=procs,
                max_containers=cap,
                prefetched=prefetched,
            )
            if found.kept
            else ([], procs)
        )
        if listing:
            listed = []
            for shard in shards:
                ids = list(itertools.chain.from_iterable(shard.tests.values()))
                listed.append(
                    {
                        "seconds": round(shard.seconds),
                        "pool": shard.pool,
                        "tests": ids,
                    }
                )
            longest = wall_seconds(shards, cap, procs)
            cost = float(round(priced(shards, rate, procs), 2))
            estimate = {"seconds": longest, "cost_usd": cost}
            places = {"not_collected": found.failed, "modal": active_fleet.address}
            total = sum(len(ids) for shard in shards for ids in shard.tests.values())
            rest = {"estimate": estimate, "shards": listed, **places}
            print_result(meter, code, total, rest)
            return code
        if not shards:  # a run without tests has no directory
            places = {
                "not_collected": found.failed,
                "logs": None,
                "modal": active_fleet.address,
            }
            print_result(meter, code, 0, {**tallied({}, {}), **places})
            return code
        directory = ramjet_dir / time.strftime("test-%Y%m%d-%H%M%S")
        # Single-process per Modal call; Modal handles concurrency via max_inputs
        threads = max(resources.cpu // procs, THREADS)
        told = {"args": pytest_args, "procs": 1, "threads": threads}
        return execute(
            active_fleet,
            shards,
            told,
            directory,
            meter,
            resources,
            active_fleet.address,
            found.failed,
            max_containers=cap,
            procs=procs,
        )
