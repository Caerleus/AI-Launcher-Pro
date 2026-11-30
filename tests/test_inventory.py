from ainode import inventory


def build(tmp_path):
    proc, sys = tmp_path / "proc", tmp_path / "sys"
    (proc / "sys/net/ipv6/conf/eth0").mkdir(parents=True)
    (proc / "sys/net/ipv6/conf/eth0/disable_ipv6").write_text("0\n")
    (proc / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Test CPU\nflags\t\t: fpu avx avx2 sse4_2\n\nprocessor\t: 1\nmodel name\t: Test CPU\nflags\t\t: fpu avx avx2\n")
    (proc / "meminfo").write_text("MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n")
    (proc / "uptime").write_text("123.45 456.78\n")
    for name, mac, speed in (("eth0", "aa:bb:cc:dd:ee:ff", "1000"), ("lo", "00:00:00:00:00:00", "-1")):
        d = sys / "class/net" / name
        d.mkdir(parents=True)
        (d / "address").write_text(mac + "\n")
        (d / "operstate").write_text("up\n")
        (d / "speed").write_text(speed + "\n")
    return proc, sys


def test_collects_cpu_memory_and_interfaces(tmp_path):
    proc, sys = build(tmp_path)
    inv = inventory.collect(proc, sys)
    cpu = inv["cpu"]
    assert (cpu["model"], cpu["logical_cores"], cpu["avx_flags"]) == ("Test CPU", 2, ["avx", "avx2"])
    assert cpu["level"] == "avx" and cpu["features"]["avx2"] is True and cpu["features"]["fma"] is False   # avx2 alone is not the avx2 level (it needs fma, f16c, bmi2)
    assert inv["memory"] == {"total_mb": 16000, "available_mb": 8000}
    assert inv["uptime_seconds"] == 123
    assert inv["interfaces"] == [{"name": "eth0", "mac": "aa:bb:cc:dd:ee:ff", "state": "up", "speed_mbps": 1000, "ipv6_enabled": True}]


def test_missing_files_give_none_not_errors(tmp_path):
    inv = inventory.collect(tmp_path / "nope", tmp_path / "nope")
    assert inv["cpu"]["model"] is None and inv["interfaces"] == [] and inv["uptime_seconds"] is None
