"""Build a diagnostic-only shared library with restricted relay worker assignment.

This leaves the configured eight proxy threads, the benchmark driver and the
normal TENT build intact. It limits the round-robin assignment for bandwidth
READs to the first A of those threads. A must be in [1, 8]. Always benchmark
the A=8 control with this same library to include any probe overhead.
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

SHARD_SELECTOR = """    const auto id =
        next_relay_shard_.fetch_add(1, std::memory_order_relaxed) % kShards;"""

CONTROL = """    static const size_t workers = []() -> size_t {
        const char* env = std::getenv("TENT_BENCH_WORKERS");
        if (!env || !env[0] || env[1] || env[0] < '1' || env[0] > '8') {
            std::fprintf(stderr, "TENT_BENCH_WORKERS must be in [1,8]\\n");
            std::abort();
        }
        std::fprintf(stderr, "TENT benchmark relay workers %s\\n", env);
        return static_cast<size_t>(env[0] - '0');
    }();
    const auto id =
        next_relay_shard_.fetch_add(1, std::memory_order_relaxed) % workers;"""


def build(project, cmake_build, output):
    project = project.resolve()
    cmake_build = cmake_build.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    src = project / "mooncake-transfer-engine/tent/src/runtime"
    lib = cmake_build / "mooncake-transfer-engine/tent/src"
    data = lib / "runtime/CMakeFiles/tent_runtime.dir"
    source = (src / "proxy_manager.cpp").read_text()
    if source.count(SHARD_SELECTOR) != 1:
        raise ValueError("unexpected relay worker assignment")
    target = output / "libtent_shared.so"
    if target.exists():
        raise FileExistsError("choose a new private diagnostic output directory")
    tmp = output / "proxy_manager.cpp"
    tmp.write_text(
        "#include <cstdio>\n#include <cstdlib>\n"
        + source.replace(SHARD_SELECTOR, CONTROL)
    )
    flags = {}
    for line in (data / "flags.make").read_text().splitlines():
        if line.startswith("CXX_") and " = " in line:
            name, value = line.split(" = ", 1)
            flags[name] = shlex.split(value)
    obj = output / "proxy_manager.cpp.o"
    link = shlex.split((lib / "CMakeFiles/tent_shared.dir/link.txt").read_text())
    old = "runtime/CMakeFiles/tent_runtime.dir/proxy_manager.cpp.o"
    if (
        link.count(old) != 1
        or link.count("-o") != 1
        or link[link.index("-o") + 1] != "libtent_shared.so"
    ):
        raise ValueError("unexpected shared-library link command")
    link[link.index(old)] = str(obj)
    link[link.index("-o") + 1] = str(target)
    subprocess.run(
        [
            os.environ.get("CXX", link[0]),
            *flags["CXX_DEFINES"],
            *flags["CXX_INCLUDES"],
            *flags["CXX_FLAGS"],
            "-I" + str(src),
            "-c",
            tmp,
            "-o",
            obj,
        ],
        cwd=lib / "runtime",
        check=True,
    )
    subprocess.run(link, cwd=lib, check=True)
    subprocess.run(["strip", "--strip-debug", target], check=True)
    subprocess.run(["sha256sum", target], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    build(opts.project, opts.build, opts.output)
