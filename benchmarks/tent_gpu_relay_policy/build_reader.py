import argparse
import shlex
import subprocess
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("build", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
build = args.build.resolve()
target = (
    build
    / "mooncake-transfer-engine/tent/tests/CMakeFiles/tent_transport_selector_test.dir"
)
flags = {}
for line in (target / "flags.make").read_text().splitlines():
    if " = " in line:
        name, value = line.split(" = ", 1)
        flags[name] = shlex.split(value)
output = args.output.resolve()
obj = output.with_suffix(".o")
subprocess.run(
    [
        "c++",
        *flags["CXX_DEFINES"],
        *flags["CXX_INCLUDES"],
        *flags["CXX_FLAGS"],
        "-c",
        str(Path(__file__).with_name("reader.cpp")),
        "-o",
        str(obj),
    ],
    check=True,
)
link = shlex.split((target / "link.txt").read_text())
link[link.index("-o") + 1] = str(output)
link = [
    str(obj) if arg.endswith("/transport_selector_test.cpp.o") else arg for arg in link
]
subprocess.run(link, cwd=target.parent.parent, check=True)
