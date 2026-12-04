"""scripts/fast_cores.py: which cores to put in VOXHUB_CPUSET."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("fast_cores", os.path.join(ROOT, "scripts", "fast_cores.py"))
fast_cores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast_cores)


def _cores(*groups):
    """groups: (first, last, capacity, MHz)."""
    return {
        core: (capacity, mhz * 1000 if mhz else None)
        for first, last, capacity, mhz in groups
        for core in range(first, last + 1)
    }


# As read on a DGX Spark / GB10
GB10 = _cores((0, 4, 718, 2808), (5, 9, 997, 3900), (10, 14, 731, 2808), (15, 18, 1017, 3900), (19, 19, 1024, 3900))


def test_gb10_keeps_its_ten_fast_cores():
    lines = fast_cores.advice(GB10)

    assert lines[-1] == "VOXHUB_CPUSET=5-9,15-19"
    assert "10 of 20" in lines[-2]
    assert lines[0].split() == ["cores", "0-4", "2808", "MHz", "capacity", "718"]
    assert lines[4].split() == ["core", "19", "3900", "MHz", "capacity", "1024"]


def test_cores_that_are_alike_need_no_setting():
    lines = fast_cores.advice(_cores((0, 15, None, 4200)))

    assert lines[-1] == "The 16 cores are alike: leave VOXHUB_CPUSET empty."
    assert not any("VOXHUB_CPUSET=" in line for line in lines)


def test_a_slightly_faster_preferred_core_is_not_a_kind_of_its_own():
    # Two preferred cores at 5.8 GHz, six more at 5.6, then eight slow ones
    cores = _cores((0, 1, None, 5800), (2, 7, None, 5600), (8, 15, None, 4300))

    assert fast_cores.advice(cores)[-1] == "VOXHUB_CPUSET=0-7"


def test_too_few_fast_cores_take_the_next_kind_along():
    # One prime core, three big ones, four small ones
    cores = _cores((0, 3, 250, 1800), (4, 6, 800, 2800), (7, 7, 1024, 3300))

    assert fast_cores.advice(cores)[-1] == "VOXHUB_CPUSET=4-7"


def test_without_speed_information_nothing_is_suggested():
    lines = fast_cores.advice(_cores((0, 7, None, None)))

    assert "leave VOXHUB_CPUSET empty" in lines[-1]
    assert fast_cores.advice({}) == ["No /sys/devices/system/cpu here: this only works on Linux."]


def test_ranges():
    assert fast_cores.ranges([5, 6, 7, 9, 15, 16]) == "5-7,9,15-16"
    assert fast_cores.ranges([3]) == "3"


def test_reads_a_sysfs_tree(tmp_path):
    for core, (capacity, khz) in GB10.items():
        base = tmp_path / f"cpu{core}" / "cpufreq"
        base.mkdir(parents=True)
        (base / "cpuinfo_max_freq").write_text(f"{khz}\n")
        (tmp_path / f"cpu{core}" / "cpu_capacity").write_text(f"{capacity}\n")
    (tmp_path / "cpufreq").mkdir()  # not a core
    (tmp_path / "online").write_text("0-19\n")

    assert fast_cores.read_cores(str(tmp_path)) == GB10
