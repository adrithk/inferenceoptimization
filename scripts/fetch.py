"""Fetch pinned text artifacts. Verify LFS SHA-256 or Git blob ID before use."""

import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parents[1]
lock = json.loads((root / "artifacts.json").read_text())


def verify(f, n, h):
    if not f.exists() or f.stat().st_size != n:
        return False
    digest = hashlib.sha256() if len(h) == 64 else hashlib.sha1(f"blob {n}\0".encode())
    with f.open("rb") as fp:
        while b := fp.read(4 << 20):
            digest.update(b)
    return digest.hexdigest() == h


def fetch(task):
    key, name, n, h = task
    cfg = lock[key]
    if pathlib.Path(name).name != name or not cfg["repo"].startswith(
        "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-"
    ):
        raise ValueError(name)
    f = root / ".local" / key / name
    f.parent.mkdir(exist_ok=True, parents=True)
    if verify(f, n, h):
        return
    if "--verify" in sys.argv:
        raise ValueError(str(f))
    tmp = f.with_suffix(f.suffix + ".part")
    url = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['rev']}/{name}"
    if not verify(tmp, n, h):
        if tmp.exists() and tmp.stat().st_size >= n:
            tmp.replace(tmp.with_suffix(".bad"))
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--retry-all-errors",
                "--connect-timeout",
                "25",
                "--speed-time",
                "90",
                "--speed-limit",
                "500",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
    if not verify(tmp, n, h):
        raise ValueError("checksum failed " + name)
    tmp.replace(f)
    print(key, name, n, flush=True)


if __name__ == "__main__":
    tasks = [
        (k, name, *data)
        for k in ("weights", "drafter")
        for name, data in lock[k]["files"].items()
    ]
    tasks.sort(key=lambda task: task[2])
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = [pool.submit(fetch, t) for t in tasks]
        for r in results:
            r.result()
    print("Verified", len(tasks), "files")
