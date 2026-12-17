"""Local telemetry. Only store non-identifying hardware attributes."""

import ctypes as C
import functools
import json
import os
import platform
import re
import subprocess
import time

from . import ROOT


def capture(*args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=20)
    if p.returncode:
        raise RuntimeError(p.stderr or str(args))
    return p.stdout


@functools.cache
def thermal_reader():
    C.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    lib = C.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = C.c_void_p
    for func in [lib.objc_getClass, lib.sel_registerName]:
        func.argtypes = [C.c_char_p]
        func.restype = ptr
    msg = C.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", lib))
    proc = msg(
        lib.objc_getClass(b"NSProcessInfo"), lib.sel_registerName(b"processInfo")
    )
    sel = lib.sel_registerName(b"thermalState")
    get = C.CFUNCTYPE(C.c_long, ptr, ptr)(("objc_msgSend", lib))
    return lambda: ["nominal", "fair", "serious", "critical"][get(proc, sel)]


def thermal():
    return thermal_reader()()


class _UsageV2(C.Structure):
    """Darwin sys/resource.h rusage_info_v2. Export only this process's counters."""

    _fields_ = [("uuid", C.c_uint8 * 16)] + [
        (k, C.c_uint64)
        for k in (
            "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size "
            "resident_size phys_footprint proc_start_abstime proc_exit_abstime "
            "child_user_time child_system_time child_pkg_idle_wkups child_interrupt_wkups "
            "child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten"
        ).split()
    ]


@functools.cache
def _rusage():
    fn = C.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    fn.argtypes = (C.c_int, C.c_int, C.POINTER(_UsageV2))
    fn.restype = C.c_int
    return fn


def process_memory():
    """Process-level context for global VM flags. Never replaces the global gate."""
    usage = _UsageV2()
    if _rusage()(os.getpid(), 2, C.byref(usage)) != 0:
        err = C.get_errno()
        raise OSError(err, os.strerror(err))
    return dict(
        pageins=usage.pageins,
        disk_read_bytes=usage.diskio_bytesread,
        footprint_bytes=usage.phys_footprint,
        resident_bytes=usage.resident_size,
    )


AC = "Now drawing from 'AC Power'"


class PowerError(RuntimeError):
    """AC was requested but the host cannot confirm external power."""


def power_source():
    """Some restricted sessions return a stale AC header above a discharging battery."""
    lines = capture("/usr/bin/pmset", "-g", "batt").splitlines()
    if not lines:
        return "Unknown power source"
    header = lines[0].strip()
    if header == AC and any("discharging" in line.lower() for line in lines[1:]):
        return "Unconfirmed AC (battery discharging)"
    return header


def check_ac(required, *samples):
    """Check outside timed regions and keep the raw power readings in trial records."""
    if not required:
        return
    sources = [r["power"] for r in samples] if samples else [power_source()]
    for source in sources:
        if source != AC:
            raise PowerError(
                f"AC power required. {source}. Stopped before the next request."
            )


def sample():
    stats = capture("/usr/bin/vm_stat")
    counts = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", stats, re.M)}
    swap = capture("/usr/sbin/sysctl", "-n", "vm.swapusage")
    n, u = re.search(r"used =\s*([0-9.]+)([KMG])", swap).groups()
    return dict(
        at=time.time(),
        monotonic=time.perf_counter(),
        thermal=thermal(),
        swap_mb=float(n) * dict(K=1 / 1024, M=1, G=1024)[u],
        swapouts=counts["Swapouts"],
        swapins=counts["Swapins"],
        pageouts=counts["Pageouts"],
        compressed_pages=counts["Pages occupied by compressor"],
        power=power_source(),
        process=process_memory(),
    )


def issues(a, b):
    flags = [k for k in ("swap_mb", "swapouts", "pageouts") if b[k] > a[k]]
    if b["swapins"] - a["swapins"] > 1024:
        flags.append("paging")
    if a["power"] != b["power"]:
        flags.append("power")
    if "critical" in (a["thermal"], b["thermal"]):
        flags.append("critical")
    if "monotonic" in a and "monotonic" in b:
        wall = b["at"] - a["at"]
        monotonic = b["monotonic"] - a["monotonic"]
        if abs(wall - monotonic) > 1:
            flags.append("clock_gap")
    return flags


@functools.cache
def identity():
    from importlib.metadata import version

    data = json.loads(
        capture(
            "/usr/sbin/system_profiler",
            "SPHardwareDataType",
            "SPDisplaysDataType",
            "-json",
        )
    )
    hw = data["SPHardwareDataType"][0]
    gpu = data["SPDisplaysDataType"][0]
    return dict(
        model=hw["machine_model"],
        chip=hw["chip_type"],
        gpu_cores=int(gpu["sppci_cores"]),
        memory=hw["physical_memory"],
        os=platform.mac_ver()[0],
        build=capture("/usr/bin/sw_vers", "-buildVersion").strip(),
        python=platform.python_version(),
        mlx=version("mlx"),
        mlx_lm=version("mlx-lm"),
        runtime=capture(
            "git", "-C", str(ROOT / ".local/upstream"), "rev-parse", "HEAD"
        ).strip(),
        revisions={
            k: v["rev"]
            for k, v in json.loads((ROOT / "artifacts.json").read_text()).items()
            if isinstance(v, dict)
        },
    )


def recover(seconds=600, *, require_ac=False):
    if require_ac:
        check_ac(True)
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            time.sleep(min(15, left))
            check_ac(True)
    else:
        time.sleep(seconds)
    while thermal() != "nominal":
        time.sleep(15)
        check_ac(require_ac)
