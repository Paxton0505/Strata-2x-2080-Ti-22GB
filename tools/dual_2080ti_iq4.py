#!/usr/bin/env python3
"""Make an experimental IQ4 profile from an existing Linux profile."""

import argparse
import copy
import json
from pathlib import Path


PEER_ENV = {
    "STRATA_ADAPT_PREFILL": "1",
    "STRATA_ADAPT_CONT_KEEP": "1",
    "STRATA_ADAPT_OVERLAP": "1",
    "STRATA_PEER_ASYNC": "1",
    "STRATA_Q8_LOADX": "1",
}


def profile(base, engine, peer=False, tune=False):
    cfg = copy.deepcopy(base)
    if "iq4_xs" not in cfg.get("model_name", "").lower():
        raise ValueError("the input profile must select an IQ4_XS model")
    if tune and not peer:
        raise ValueError("the experimental tuning requires peer mode")
    if any(flag in cfg.get("args", []) + cfg.get("user_args", [])
           for flag in ("--peer-device", "--peer-reserve-mib", "--layer-split", "--batch", "--slots")):
        raise ValueError("the input profile must not explicitly select a GPU layout or batch size")
    cfg["exe"] = str(engine)
    if peer:
        cfg["gpu"] = [0, 1]
        cfg["gpu_order"] = "as_given"
        cfg.pop("gpu_roles", None)
        cfg.pop("layer_split", None)
        cfg["parallel"] = 1
        peer_args = ["--peer-device", "1", "--peer-reserve-mib", "1200"]
        cfg["args"] = list(cfg["args"]) + peer_args
        if "args_written" in cfg:
            cfg["args_written"] = list(cfg["args_written"]) + peer_args
        if tune:
            cfg["env"] = {**cfg.get("env", {}), **PEER_ENV}
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--peer", action="store_true", help="try a single-request peer-cache layout")
    parser.add_argument("--tune", action="store_true", help="enable experimental peer-mode tuning")
    args = parser.parse_args()
    if args.base.resolve() == args.output.resolve():
        parser.error("output must not overwrite the input profile")
    if not args.engine.is_file():
        parser.error("engine binary does not exist")
    log = args.output.resolve().with_name(args.output.name + ".log")
    if log.exists():
        parser.error("the output profile's log already exists")
    try:
        cfg = profile(json.loads(args.base.read_text(encoding="utf-8")), args.engine.resolve(), args.peer, args.tune)
        cfg["log"] = str(log)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(cfg, out, indent=2)
            out.write("\n")
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
