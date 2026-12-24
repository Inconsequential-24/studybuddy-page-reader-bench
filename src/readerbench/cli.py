"""Command line: readerbench check-schemas | build | read | answer | direct | score | budget."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .backends import make_backend
from .datasets import build_manifest, check_schemas, load_yaml, read_manifest
from .runner import run_answer, run_direct, run_read

ROOT = Path(__file__).resolve().parents[2]


def _spec(models_cfg, group, name):
    """Resolve a name from configs/models.yaml, or accept a raw spec like hf:Org/Model."""
    entry = models_cfg[group].get(name)
    if entry is None:
        return {"spec": name}
    return entry


def _backend(entry, args):
    opts = {"load_4bit": entry.get("load_4bit", False) or getattr(args, "load_4bit", False),
            "thinking_level": getattr(args, "thinking_level", None),
            "max_pixels": getattr(args, "max_pixels", 1003520)}
    spec = entry["spec"]
    if spec.startswith("hf:") and entry.get("text_only"):
        spec = "hftext:" + spec[3:]
    return make_backend(spec, **opts)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="readerbench")
    ap.add_argument("--datasets-config", default=str(ROOT / "configs/datasets.yaml"))
    ap.add_argument("--models-config", default=str(ROOT / "configs/models.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-schemas", help="print dataset columns before a long build")

    b = sub.add_parser("build", help="build the manifest and images from public datasets")
    b.add_argument("--size", default="small", help="smoke|small|medium|large or a page count")
    b.add_argument("--sources", default=None, help="comma list, default all")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--no-ocr", action="store_true")
    b.add_argument("--out", default="data/bench")

    def common(p):
        p.add_argument("--data", default="data/bench")
        p.add_argument("--limit", type=int, default=None, help="use only the first N pages (stratified prefix)")
        p.add_argument("--results", default="results")
        p.add_argument("--load-4bit", action="store_true")
        p.add_argument("--max-pixels", type=int, default=1003520)
        p.add_argument("--thinking-level", default=None)

    r = sub.add_parser("read", help="stage 1: reader model writes structured notes")
    common(r)
    r.add_argument("--model", required=True)
    r.add_argument("--conditions", default="image,both")
    r.add_argument("--max-new-tokens", type=int, default=1536)

    a = sub.add_parser("answer", help="stage 2: fixed text model answers from the notes")
    common(a)
    a.add_argument("--model", required=True, help="reader whose notes to use")
    a.add_argument("--answerer", required=True)

    d = sub.add_parser("direct", help="baseline: reader answers straight from the image")
    common(d)
    d.add_argument("--model", required=True)

    s = sub.add_parser("score", help="write summary tables and figures")
    s.add_argument("--data", default="data/bench")
    s.add_argument("--results", default="results")
    s.add_argument("--limit", type=int, default=None)

    bu = sub.add_parser("budget", help="estimate hours before running")
    bu.add_argument("--pages", type=int, required=True)
    bu.add_argument("--conditions", type=int, default=2)

    args = ap.parse_args(argv)
    dcfg = load_yaml(args.datasets_config)
    mcfg = load_yaml(args.models_config)

    if args.cmd == "check-schemas":
        check_schemas(dcfg)
    elif args.cmd == "build":
        srcs = args.sources.split(",") if args.sources else None
        card = build_manifest(dcfg, args.size, args.out, srcs, args.seed, not args.no_ocr)
        print(json.dumps(card, indent=2))
    elif args.cmd == "read":
        manifest = read_manifest(Path(args.data) / "manifest.jsonl", args.limit)
        out = Path(args.results) / args.model
        out.mkdir(parents=True, exist_ok=True)
        run_read(_backend(_spec(mcfg, "readers", args.model), args), manifest, Path(args.data),
                 out / "notes.jsonl", args.conditions.split(","), args.model, args.max_new_tokens)
    elif args.cmd == "answer":
        manifest = read_manifest(Path(args.data) / "manifest.jsonl", args.limit)
        out = Path(args.results) / args.model
        ans_entry = dict(_spec(mcfg, "answerers", args.answerer))
        if ans_entry["spec"].startswith("hf:"):
            ans_entry["text_only"] = True
        run_answer(_backend(ans_entry, args), manifest, out / "notes.jsonl", out / "answers.jsonl", args.answerer)
    elif args.cmd == "direct":
        manifest = read_manifest(Path(args.data) / "manifest.jsonl", args.limit)
        out = Path(args.results) / args.model
        out.mkdir(parents=True, exist_ok=True)
        run_direct(_backend(_spec(mcfg, "readers", args.model), args), manifest, Path(args.data),
                   out / "direct.jsonl", args.model)
    elif args.cmd == "score":
        from .figures import make_figures
        from .score import collect, write_reports

        manifest = read_manifest(Path(args.data) / "manifest.jsonl", args.limit)
        res = Path(args.results)
        out = collect(res, manifest, mcfg)
        write_reports(out, res)
        make_figures(out, res)
        print((res / "summary.md").read_text())
    elif args.cmd == "budget":
        from .budget import estimate

        for row in estimate(mcfg["pilot_latency_s"], args.pages, args.conditions):
            print(row)

    # pyarrow (27.0.0 on macOS) can deadlock at interpreter shutdown after a streamed dataset is left
    # part-read. The output is already written, so leave without running that teardown.
    if argv is None and args.cmd in ("check-schemas", "build"):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
