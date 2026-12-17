"""Fast exact-decoder regression against frozen serial scores on this M5."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import ROOT
from .bench import read
from .engine import Engine, digest, write
from .exact import revision
from .prompts import prompt_ids, suite
from .stream_probe import observe

SOURCE = ROOT / "evidence/m5/parity-engine.jsonl"


def references(path):
    meta, *rows = read(path)
    if meta["suite"] != "dev" or meta["requested_context"] != 0 or meta["limit"] != 3:
        raise ValueError("expected three unpadded development references")
    refs = [r for r in rows if r["kind"] == "reference"]
    prompts = suite("dev")[:3]
    if [r["prompt_id"] for r in refs] != [pid for pid, _, _ in prompts]:
        raise ValueError("missing or reordered references")
    if any(r["tokens"] != meta["tokens"] or r["tokens"] < 2 for r in refs):
        raise ValueError("incomplete serial reference")
    return meta, list(zip(refs, prompts, strict=True))


def matches(reference, result, rows):
    return (
        result["tokens"] == reference["tokens"] == rows + 1
        and result["ids_hash"] == reference["reference_hash"]
        and result["scores_hash"] == reference["scores_hash"]
    )


def run(target):
    from runtime_mlx.inkling.generate import _unwrap_model

    if target.exists():
        raise FileExistsError(target)
    meta, prompts = references(SOURCE)
    setup = meta["setup"]
    engine = Engine(setup["drafter"], setup["chunk"])
    if engine.token != setup["device_key"]:
        raise ValueError("device or runtime changed, collect fresh parity instead")
    order = np.asarray(_unwrap_model(engine.rt.model).lm_head.order_mx).reshape(-1)
    if len(order) != meta["vocabulary"]:
        raise ValueError("vocabulary changed")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as out:
        write(
            out,
            dict(
                diagnostic=True,
                reference_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                verifier_revision=revision(),
                device_key=engine.token,
                modes=meta["modes"],
            ),
        )
        high_swap = False
        for ref, (pid, _, text) in prompts:
            prompt = prompt_ids(engine.rt, text, 0)
            if digest(prompt) != ref["prompt_hash"] or len(prompt) != ref["context"]:
                raise ValueError("development prompt changed")
            for mode in meta["modes"]:
                model = _unwrap_model(engine.target(mode))
                config = dict(mode=mode, max_tokens=meta["tokens"])
                result, _, scores = observe(engine, model, prompt, order, config)
                equal = matches(ref, result, len(scores))
                write(
                    out,
                    dict(prompt_id=pid, equal=equal, score_rows=len(scores), **result),
                )
                print(
                    pid,
                    mode,
                    "match" if equal else "mismatch",
                    len(scores),
                    result["issues"],
                    flush=True,
                )
                if not equal:
                    raise RuntimeError(
                        "run fresh parity to locate the first difference"
                    )
                pressure = result["vm_delta"]["swapouts"] > 16384
                if high_swap and pressure:
                    raise RuntimeError("consecutive high swapout counts")
                high_swap = pressure
                engine.mx.clear_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
