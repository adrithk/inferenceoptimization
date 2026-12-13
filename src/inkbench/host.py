"""Local telemetry. Only store non-identifying hardware attributes."""

import ctypes as C
import functools
import json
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


def sample():
    stats = capture("/usr/bin/vm_stat")
    counts = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.", stats, re.M)}
    swap = capture("/usr/sbin/sysctl", "-n", "vm.swapusage")
    n, u = re.search(r"used =\s*([0-9.]+)([KMG])", swap).groups()
    return dict(
        at=time.time(),
        thermal=thermal(),
        swap_mb=float(n) * dict(K=1 / 1024, M=1, G=1024)[u],
        swapouts=counts["Swapouts"],
        swapins=counts["Swapins"],
        pageouts=counts["Pageouts"],
        compressed_pages=counts["Pages occupied by compressor"],
        power=capture("/usr/bin/pmset", "-g", "batt").splitlines()[0],
    )


def issues(a, b):
    flags = [k for k in ("swap_mb", "swapouts", "pageouts") if b[k] > a[k]]
    if b["swapins"] - a["swapins"] > 1024:
        flags.append("paging")
    if a["power"] != b["power"]:
        flags.append("power")
    if "critical" in (a["thermal"], b["thermal"]):
        flags.append("critical")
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


def recover(seconds=600):
    time.sleep(seconds)
    while thermal() != "nominal":
        time.sleep(15)
