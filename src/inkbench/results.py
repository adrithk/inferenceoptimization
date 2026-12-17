"""Export aggregate and per-trial evidence without text, token IDs or absolute times."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from . import host
from .analysis import mismatch, verifier_info
from .bench import read
from .engine import digest
from .study import schedule


def subset(row, keys):
    return {k: row[k] for k in keys.split()}


def condition(row):
    a, b = row["before"], row["after"]
    measures = dict(
        issues=row["issues"],
        thermal=[a["thermal"], b["thermal"]],
        power=a["power"],
        vm_delta={
            k: round(b[k] - a[k], 2)
            for k in ("swap_mb", "swapouts", "swapins", "pageouts")
        },
    )
    if "process" in a:
        start, end = a["process"], b["process"]
        changes = {k: end[k] - start[k] for k in ("pageins", "disk_read_bytes")}
        if min(changes.values()) < 0:
            raise ValueError("process counters decreased")
        measures["process"] = dict(
            **changes,
            footprint_bytes=[start["footprint_bytes"], end["footprint_bytes"]],
            resident_bytes=[start["resident_bytes"], end["resident_bytes"]],
        )
    return measures


def rate(rows):
    return sum(r["decode_tokens"] for r in rows) / sum(r["decode_s"] for r in rows)


def trial_condition(row):
    """Reject unaccounted intervals even in older files without both host clocks."""
    info = condition(row)
    a, b = row["before"], row["after"]
    if host.issues(a, b) != row["issues"]:
        raise ValueError("host flags inconsistent with counters")
    gap = b["at"] - a["at"] - (row["ttft_s"] + row["decode_s"])
    if abs(gap) > 1:
        info["unaccounted_wall_s"] = round(gap, 3)
        if "clock_gap" not in info["issues"]:
            info["issues"] = [*info["issues"], "wall_gap"]
        info["valid"] = False
    return info


def screen(path):
    meta, *rows = read(path)
    if meta.get("diagnostic") or meta["stage"] != "load":
        raise ValueError("expected study file")
    header = subset(
        meta,
        "machine drafter device_key stock_head chunk tokens modes reps aa replay contexts seconds",
    )
    header.update(
        condition(meta),
        long_modes=meta.get("long_modes", ["linear4", "serial"]),
        **verifier_info(rows),
    )
    if "require_ac" in meta:
        header["require_ac"] = meta["require_ac"]
    if meta.get("require_ac"):
        for interval in (meta, *rows):
            host.check_ac(True, interval["before"], interval["after"])
    if "idle_seconds" in meta:
        header.update(subset(meta, "idle_seconds recommended_bytes resident_mlx_bytes"))
        header["idle"] = []
    observations = []
    groups = defaultdict(list)
    refs = {}
    for r in rows:
        if r["stage"] in ("unloaded", "resident"):
            header["idle"].append(dict(**subset(r, "stage seconds"), **condition(r)))
            continue
        if (
            r["device_key"] != meta["device_key"]
            or r["prefill_chunk"] != meta["chunk"]
            or r["diagnostic"]
            or digest(r["ids"]) != r["ids_hash"]
            or r["decode_tokens"] != len(r["ids"]) - 1
            or r["decode_s"] <= 0
            or r["ttft_s"] <= 0
        ):
            raise ValueError("incompatible study row")
        key = (r["prompt_hash"], r["max_tokens"])
        if r["mode"] == "serial":
            refs.setdefault(key, r["ids"])
        err = mismatch(refs[key], r["ids"]) if key in refs else None
        if r["difference"] != err:
            raise ValueError("corrupt reference")
        record = subset(
            r,
            "stage rep prompt_id mode context max_tokens ids_hash prompt_hash ttft_s decode_tokens decode_s peak_mb valid",
        )
        record.update(
            trial_condition(r),
            reference=key in refs,
            first_difference=err["index"] if err else None,
        )
        observations.append(record)
        if r["stage"] in ("aa", "repeat", "screen"):
            if (
                key not in refs
                or r["max_tokens"]
                != (256 if r["stage"] == "repeat" else meta["tokens"])
                or r["valid"]
                != bool(not r["issues"] and err is None and r["decode_tokens"] > 0)
            ):
                raise ValueError("study eligibility mismatch")
        if r["stage"] == "screen":
            groups[r["mode"]].append(record)
    if meta.get("idle_seconds") and [r["stage"] for r in header["idle"]] != [
        "unloaded",
        "resident",
    ]:
        raise ValueError("missing idle controls")
    planned = [(i, t[0], m) for i, t, m in schedule(meta["reps"], meta["modes"])]
    actual = [
        (r["rep"], r["prompt_id"], r["mode"])
        for r in observations
        if r["stage"] == "screen"
    ]
    if planned != actual:
        raise ValueError("incomplete or reordered screen")
    expected_aa = [(i, "serial") for i in range(2 * meta["aa"])]
    if [
        (r["rep"], r["mode"]) for r in observations if r["stage"] == "aa"
    ] != expected_aa:
        raise ValueError("incomplete A/A controls")
    expected_long = [
        (rep, mode)
        for rep in range(meta["replay"])
        for mode in (
            header["long_modes"] if rep % 2 == 0 else reversed(header["long_modes"])
        )
    ]
    if [
        (r["rep"], r["mode"]) for r in observations if r["stage"] == "repeat"
    ] != expected_long:
        raise ValueError("incomplete long replays")
    rates = {}
    for mode, trials in groups.items():
        eligible = [r for r in trials if r["valid"]]
        rates[mode] = dict(
            trials=len(trials),
            clean_exact=len(eligible),
            exact=sum(r["first_difference"] is None for r in trials),
            diagnostic_all_tps=rate(trials),
            matched_tps=rate(eligible) if len(eligible) == len(trials) else None,
            median_ttft_s=statistics.median(x["ttft_s"] for x in trials),
        )
    return dict(setup=header, screen=rates, observations=observations)


def stability(path):
    """Describe serial A/A variation in an exported screen, preserving pair exclusions."""
    data = json.loads(Path(path).read_text())
    planned = data["setup"]["aa"]
    rows = [r for r in data["observations"] if r["stage"] == "aa"]
    if not planned or [r["rep"] for r in rows] != list(range(2 * planned)):
        raise ValueError("expected a complete nonempty A/A schedule")
    pairs = []
    clean = []
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        if any(
            a[k] != b[k] for k in ("context", "prompt_id", "prompt_hash", "max_tokens")
        ):
            raise ValueError("inconsistent prompt within A/A pair")
        if any(
            x["mode"] != "serial"
            or not x["reference"]
            or not (0 < x["decode_s"] < math.inf)
            or x["decode_tokens"] <= 0
            or x["max_tokens"] != data["setup"]["tokens"]
            or x["valid"] != (not x["issues"] and x["first_difference"] is None)
            for x in (a, b)
        ):
            raise ValueError("invalid A/A row")
        ok = a["valid"] and b["valid"]
        gap = None
        if ok:
            if (
                a["ids_hash"] != b["ids_hash"]
                or a["decode_tokens"] != b["decode_tokens"]
            ):
                raise ValueError("unmatched A/A outputs")
            # Equal token counts. Use a symmetric ratio so arm order cannot change the gap.
            gap = (
                max(a["decode_s"], b["decode_s"]) / min(a["decode_s"], b["decode_s"])
                - 1
            )
            clean.extend((a, b))
        pairs.append(
            dict(pair=i // 2, prompt=a["prompt_id"], eligible=ok, gap_fraction=gap)
        )
    gaps = [p["gap_fraction"] for p in pairs if p["eligible"]]
    return dict(
        scheduled=planned,
        eligible=len(gaps),
        clean_pairs_by_prompt=Counter(p["prompt"] for p in pairs if p["eligible"]),
        median_gap_fraction=statistics.median(gaps) if gaps else None,
        max_gap_fraction=max(gaps, default=None),
        clean_pairs_tps=rate(clean) if clean else None,
        pairs=pairs,
    )


def windows(rounds):
    """Keep rounds intact. Assign by the position of the first committed token."""
    groups = defaultdict(list)
    current = 1
    prev = 0
    for n, end in rounds:
        groups["first_32" if current < 32 else "later"].append((n, end - prev))
        prev = end
        current += n
    return {
        name: dict(
            rounds=len(group),
            tokens=sum(x for x, _ in group),
            commits_per_round=statistics.mean(x for x, _ in group),
            mean_round_ms=1000 * statistics.mean(t for _, t in group),
            committed_histogram=Counter(x for x, _ in group),
        )
        for name, group in groups.items()
    }


def timeline(path):
    meta, *rows = read(path)
    result = []
    if not meta.get("diagnostic"):
        raise ValueError("expected timeline file")
    for r in rows:
        if not r["diagnostic"] or digest(r["ids"]) != r["output_hash"]:
            raise ValueError("corrupt timeline")
        rec = subset(
            r,
            "mode split rep prompt_hash context max_tokens tokens output_hash prefill decode thread_s host device_pct attribution peak_mb",
        )
        rec.update(condition(r), windows=windows(r["rounds"]), rounds=r["rounds"])
        result.append(rec)
    return dict(setup=meta, passes=result)


def traffic(path):
    meta, *rows = read(path)
    result = []
    if not meta.get("diagnostic") or not rows or rows[0]["mode"] != "serial":
        raise ValueError("expected diagnostic routing file starting with serial")
    reference = rows[0]
    for row in rows:
        diff = mismatch(reference["ids"], row["ids"])
        if (
            not row["diagnostic"]
            or digest(row["ids"]) != row["ids_hash"]
            or row["first_difference"] != (diff["index"] if diff else None)
            or row["decode_tokens"] != len(row["ids"]) - 1
            or any(
                row[k] != reference[k]
                for k in ("prompt_hash", "context", "max_tokens", "device_key")
            )
        ):
            raise ValueError("corrupt routing pass")
        record = subset(
            row,
            "mode ids_hash prompt_hash context max_tokens decode_tokens first_difference",
        )
        record["serial_gap"] = (
            row["serial_gap"] if row["first_difference"] is not None else None
        )
        record.update(condition(row))
        parts = defaultdict(list)
        ctx = row["context"]
        for block in row["traffic"]:
            data = block["expert_bytes"]
            if (
                block["ctx"] != ctx
                or not 0 < block["commits"] <= block["positions"]
                or not 0 < data["unique"] <= data["grouped"] <= data["naive"]
            ):
                raise ValueError("inconsistent block or expert accounting")
            ctx += block["commits"]
            key = "first_32" if block["ctx"] - row["context"] + 1 < 32 else "later"
            parts[key].append(block)
            parts["all"].append(block)
        if sum(b["commits"] for b in parts["all"]) != row["decode_tokens"]:
            raise ValueError("missing commits")
        record["windows"] = {}
        for name, blocks in parts.items():
            count = sum(b["commits"] for b in blocks)
            experts = {
                k: sum(b["expert_bytes"][k] for b in blocks)
                for k in ("unique", "grouped", "naive")
            }
            common = sum(b["linear_and_head"] for b in blocks)
            kv = sum(b["kv"] for b in blocks)
            total = experts["grouped"] + common + kv
            record["windows"][name] = dict(
                rounds=len(blocks),
                tokens=count,
                positions=sum(b["positions"] for b in blocks),
                expert_bytes=experts,
                dense_and_head=common,
                kv=kv,
                bytes_per_token=total / count,
                copy_proxy_tps=112.8e9 * count / total,
                ideal_reuse_byte_saving=(experts["grouped"] - experts["unique"])
                / total,
            )
        result.append(record)
    return dict(setup=meta, passes=result)


def main():
    p = argparse.ArgumentParser()
    commands = {
        "screen": screen,
        "timeline": timeline,
        "traffic": traffic,
        "stability": stability,
    }
    p.add_argument("kind", choices=commands)
    p.add_argument("input", type=Path)
    args = p.parse_args()
    fn = commands[args.kind]
    print(json.dumps(fn(args.input), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
