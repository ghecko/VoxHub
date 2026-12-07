#!/usr/bin/env python3
"""Which CPU cores to give VoxHub on a machine that mixes fast and slow cores.

    python3 scripts/fast_cores.py

Lists the cores of the machine by speed and, when some are clearly slower
than the others, prints the line to put in .env (VOXHUB_CPUSET). See the
README, "Machines with fast and slow cores".

Reads /sys/devices/system/cpu, so Linux only; works on the host as well as
inside a container. Needs nothing but Python 3.
"""
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

SYSFS = "/sys/devices/system/cpu"
# A core counts as fast when it reaches this share of the fastest one. Cores
# of one kind differ by a few percent (a "preferred" core, a slightly higher
# turbo), cores of different kinds by 25 % or more.
FAST_SHARE = 0.85
# VoxHub and vLLM want a handful of cores: with fewer fast ones than this,
# the next kind is taken as well.
MIN_CORES = 4

Core = Tuple[Optional[int], Optional[int]]  # (capacity, top frequency in kHz)


def _number(path: str) -> Optional[int]:
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def read_cores(sysfs: str = SYSFS) -> Dict[int, Core]:
    """Capacity and top frequency of every core that is present."""
    cores: Dict[int, Core] = {}
    try:
        names = os.listdir(sysfs)
    except OSError:
        return cores
    for name in names:
        match = re.fullmatch(r"cpu(\d+)", name)
        if match:
            base = os.path.join(sysfs, name)
            cores[int(match.group(1))] = (
                _number(os.path.join(base, "cpu_capacity")),
                _number(os.path.join(base, "cpufreq", "cpuinfo_max_freq")),
            )
    return cores


def speeds(cores: Dict[int, Core]) -> Optional[Dict[int, int]]:
    """One number per core to compare them by: the capacity the kernel gives
    them where it does (ARM), their top frequency otherwise. None when
    neither is known for every core (a virtual machine, typically)."""
    for index in (0, 1):
        values = {core: info[index] for core, info in cores.items()}
        if values and all(values.values()):
            return values  # type: ignore[return-value]
    return None


def fast_cores(speed: Dict[int, int]) -> List[int]:
    """The cores worth keeping, in order. All of them when they are alike."""
    kinds = sorted(set(speed.values()), reverse=True)
    wanted = {kind for kind in kinds if kind >= FAST_SHARE * kinds[0]}
    for kind in kinds:
        if sum(1 for value in speed.values() if value in wanted) >= MIN_CORES:
            break
        wanted.add(kind)
    return sorted(core for core, value in speed.items() if value in wanted)


def ranges(cores: List[int]) -> str:
    """[5, 6, 7, 9] -> "5-7,9", the form docker and VOXHUB_CPUSET take."""
    parts: List[str] = []
    for core in cores:
        if parts and core == last + 1:
            parts[-1] = f"{first}-{core}"
        else:
            first = core
            parts.append(str(core))
        last = core
    return ",".join(parts)


def describe(cores: Dict[int, Core]) -> List[str]:
    """One line per run of neighbouring cores of the same kind."""
    lines: List[str] = []
    run: List[int] = []
    for core in sorted(cores) + [None]:  # type: ignore[list-item]
        if run and (core is None or cores[core] != cores[run[0]] or core != run[-1] + 1):
            capacity, khz = cores[run[0]]
            label = ("cores " if len(run) > 1 else "core  ") + ranges(run)
            mhz = f"{khz // 1000} MHz" if khz else "? MHz"
            lines.append(f"{label:<14}{mhz:>9}" + (f"  capacity {capacity}" if capacity else ""))
            run = []
        if core is not None:
            run.append(core)
    return lines


def advice(cores: Dict[int, Core]) -> List[str]:
    if not cores:
        return ["No /sys/devices/system/cpu here: this only works on Linux."]
    lines = describe(cores) + [""]
    speed = speeds(cores)
    if speed is None:
        return lines + [
            "The speed of these cores is not known (a virtual machine?): leave VOXHUB_CPUSET empty."
        ]
    fast = fast_cores(speed)
    if len(fast) == len(cores):
        return lines + [f"The {len(cores)} cores are alike: leave VOXHUB_CPUSET empty."]
    return lines + [
        f"Fast cores: {ranges(fast)} ({len(fast)} of {len(cores)}). In .env:",
        f"VOXHUB_CPUSET={ranges(fast)}",
    ]


if __name__ == "__main__":
    print("\n".join(advice(read_cores(sys.argv[1] if len(sys.argv) > 1 else SYSFS))))
