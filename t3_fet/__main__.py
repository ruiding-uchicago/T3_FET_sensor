"""Command line: python -m t3_fet <command> [options]   (one JSON object or one CSV table on stdout)

  info                                                              data, tasks and template overview (JSON)
  augment  --discrete/--numeric                                     physics-aware variants of the records (JSON)
  train    --model KIND [KIND ...] --task --profile --params --tune --groups --out
           cross-validation of one or more models (JSON); --out refits on all records and saves the model
  tune     --model --task --method --trials --folds --profile       BALLET or random search (JSON)
  ablation --task --variant NAME [NAME ...] --profile               architecture variants (JSON)
  screen   --task-model PATH --candidates FILE --names --top        rank probe molecules (CSV)
  dft      --host --guest --out --ring-atoms                        host-guest configurations (JSON)
  text     --papers DIR --prompt-group --prompt --mode --rounds     prompt optimisation (JSON, needs a model)
  describe --name --type                                            one material descriptor entry (JSON)

Every command accepts --data DIR: read records/original (and records/augmented_physics) from DIR.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _params(text: str | None):
    """--params: a JSON object or a JSON file (the "best" entry of a tune output is used)."""
    if not text:
        return None
    obj = json.loads(Path(text).read_text()) if os.path.isfile(text) else json.loads(text)
    return obj.get("best", obj) if isinstance(obj, dict) else obj


def _dump(obj):
    print(json.dumps(obj, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def main(argv=None):
    from . import config
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", metavar="DIR", help="directory with records/ (default: bundled data)")
    p = argparse.ArgumentParser(prog="t3_fet", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    tasks = list(config.TASKS)

    sub.add_parser("info", parents=[common])

    a = sub.add_parser("augment", parents=[common])
    a.add_argument("--no-discrete", action="store_true", help="numeric perturbations only")
    a.add_argument("--no-numeric", action="store_true", help="discrete transformations only")
    a.add_argument("--out", metavar="DIR", help="write every variant as a JSON file into DIR")

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--model", nargs="+", default=["dte_gnn"], choices=config.MODELS, metavar="KIND",
                   help=f"one or more of {' '.join(config.MODELS)}")
    t.add_argument("--task", default="ldl", choices=tasks)
    t.add_argument("--profile", default="quick", choices=list(config.PROFILES))
    t.add_argument("--folds", type=int, help="cross-validation folds (default: profile)")
    t.add_argument("--no-augment", action="store_true", help="use the original records only")
    t.add_argument("--params", metavar="JSON", help="hyper-parameters: JSON object or file; one model")
    t.add_argument("--tune", type=int, default=0, metavar="TRIALS", help="search TRIALS candidates per fold")
    t.add_argument("--groups", metavar="COLUMN", help="record field used to group the split")
    t.add_argument("--out", help="refit on all records and save the model here (.pkl; one file per model)")

    u = sub.add_parser("tune", parents=[common])
    u.add_argument("--model", default="dte_gnn", choices=config.MODELS)
    u.add_argument("--task", default="ldl", choices=tasks)
    u.add_argument("--method", default=config.TUNE["method"], choices=["ballet", "random"])
    u.add_argument("--trials", type=int, default=config.TUNE["trials"])
    u.add_argument("--folds", type=int)
    u.add_argument("--profile", default="quick", choices=list(config.PROFILES))
    u.add_argument("--groups", metavar="COLUMN")

    b = sub.add_parser("ablation", parents=[common])
    b.add_argument("--variant", nargs="+", default=["anchor"], choices=list(config.ABLATIONS), metavar="NAME",
                   help=f"one or more of {' '.join(config.ABLATIONS)}")
    b.add_argument("--task", default="ldl", choices=tasks)
    b.add_argument("--profile", default="quick", choices=list(config.PROFILES))
    b.add_argument("--folds", type=int)

    s = sub.add_parser("screen", parents=[common])
    s.add_argument("--task-model", nargs="+", metavar="TASK=PATH",
                   help="trained models, e.g. ldl=ldl.pkl udl=udl.pkl sensitivity=sens.pkl")
    s.add_argument("--profile", default="quick", choices=list(config.PROFILES),
                   help="profile used when no model file is given (models are fitted first)")
    s.add_argument("--candidates", help="JSON or JSONL file of candidate material entries")
    s.add_argument("--names", nargs="+", help="candidate molecule names (PubChem lookup)")
    s.add_argument("--targets", action="store_true", help="also score the interferents and rank by selectivity")
    s.add_argument("--top", type=int, default=config.SCREEN["top"], help="rows to print; 0 = all")

    d = sub.add_parser("dft")
    d.add_argument("--host", required=True, help="probe structure (.pdb or .vasp)")
    d.add_argument("--guest", required=True, help="target structure (.vasp)")
    d.add_argument("--out", required=True, help="directory for the generated POSCAR files")
    d.add_argument("--ring-atoms", help="comma-separated PDB atom names of the macrocycle ring")

    x = sub.add_parser("text", parents=[common])
    x.add_argument("--papers", help="directory of paper JSON files (DOI, Original_Text, records)")
    x.add_argument("--prompt-group", default="core", choices=config.PROMPT_GROUPS)
    x.add_argument("--prompt", default="human_init_prompt", help="prompt file name without .md")
    x.add_argument("--mode", default="M8", choices=list(config.MODES))
    x.add_argument("--rounds", type=int, default=1)
    x.add_argument("--minibatch", type=int, default=config.TEXT["minibatch"])
    x.add_argument("--learning-rate", type=float, default=config.TEXT["learning_rate"])
    x.add_argument("--inference-model", default=config.TEXT["inference_model"])
    x.add_argument("--critic-model", default=config.TEXT["critic_model"])
    x.add_argument("--evaluate", action="store_true", help="score the prompt instead of optimising it")
    x.add_argument("--show-prompt", action="store_true", help="print the prompt and the assembled templates")

    e = sub.add_parser("describe")
    e.add_argument("--name", required=True)
    e.add_argument("--type", required=True, choices=list(config.MACRO_KEYS))
    e.add_argument("--smiles", help="repeat unit (polymers) or structure (molecules)")
    e.add_argument("--sequence", help="protein or nucleic-acid sequence")
    e.add_argument("--no-embedding", action="store_true", help="sequence properties without the language model")

    args = p.parse_args(argv)
    if getattr(args, "data", None):
        from .data import use
        use(args.data)

    if args.cmd == "info":
        from .data import summary
        _dump(summary())

    elif args.cmd == "augment":
        from . import augment as aug
        from .data import load_records
        records = load_records(augment=False)
        variants = aug.augment(records, discrete=not args.no_discrete, numeric=not args.no_numeric)
        out = {"records": len(records), "variants": len(variants), "per_kind": aug.counts(variants)}
        if args.out:
            directory = Path(args.out).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            for v in variants:
                payload = {k: val for k, val in v.items() if k not in ("file",)}
                (directory / f"{v['record']}_{v['variant']}.json").write_text(
                    json.dumps({"records": [payload], "_augmentation": v["variant"],
                                "_original_doi": v["record"]}, indent=2))
            out["written"] = str(directory)
        _dump(out)

    elif args.cmd == "train":
        from .data import load_records, originals
        from .train import compare, fit
        if args.params and len(args.model) > 1:
            p.error("--params takes one --model")
        records = load_records(not args.no_augment)
        params = _params(args.params)
        result = compare(args.model, args.task, args.profile, records=records, folds=args.folds,
                         params=params, tune_trials=args.tune, groups=args.groups, augment=not args.no_augment)
        if args.out:
            out, saved = Path(args.out), {}
            fit_records = records if not args.no_augment else originals(records)
            for kind in result["models"]:
                path = out if len(result["models"]) == 1 else out.with_name(f"{out.stem}_{kind}{out.suffix}")
                fit(kind, fit_records, params, args.profile, args.task, args.groups).save(str(path))
                saved[kind] = str(path)
            result["saved"] = saved
        _dump(result)

    elif args.cmd == "tune":
        from .data import load_records
        from .tune import search
        best, rows = search(args.model, load_records(), args.trials, args.folds, args.profile, args.task,
                            args.groups, args.method)
        _dump({"model": args.model, "task": args.task, "method": args.method, "profile": args.profile,
               "objective": config.TUNE["objective"], "best": best, "candidates": rows})

    elif args.cmd == "ablation":
        from .train import ablation
        _dump(ablation(args.variant, args.task, args.profile, folds=args.folds))

    elif args.cmd == "screen":
        from . import screen as sc
        from .data import load_records, template
        from .train import Trained, fit
        models = {}
        if args.task_model:
            for item in args.task_model:
                task, _, path = item.partition("=")
                models[task] = Trained.load(path)
        else:
            records = load_records()
            for task in ("ldl", "udl", "sensitivity"):
                models[task] = fit("dte_gnn", records, None, args.profile, task)
        if args.candidates:
            candidates = sc.candidates_from_file(args.candidates)
        elif args.names:
            candidates = sc.candidates_from_names(args.names)
        else:
            candidates = sc.probe_candidates()
        targets = sc.target_entries() if args.targets else None
        rows = sc.screen(models, candidates, template(), targets, args.top)
        sc.to_frame(rows).to_csv(sys.stdout, index=False)

    elif args.cmd == "dft":
        from . import dft
        host = dft.read_pdb(args.host) if args.host.lower().endswith(".pdb") else dft.read_poscar(args.host)
        guest = dft.read_poscar(args.guest)
        ring = [a.strip() for a in args.ring_atoms.split(",")] if args.ring_atoms else None
        written = dft.write_configurations(args.out, host, guest, ring_atoms=ring)
        _dump({"host_atoms": len(host["elements"]), "guest_atoms": len(guest["elements"]),
               "configurations": len(written), "directory": args.out, "files": written,
               "protocol": dft.protocol()})

    elif args.cmd == "text":
        from . import text
        from .data import prompt as load_prompt
        prompt_text = load_prompt(args.prompt_group, args.prompt)
        if args.show_prompt or not args.papers:
            lr = args.learning_rate
            _dump({"group": args.prompt_group, "name": args.prompt, "mode": args.mode,
                   "mode_settings": config.MODES[args.mode],
                   "issues_per_step": config.issue_count(lr), "change_percentage": config.change_percentage(lr),
                   "extraction_prompt_head": text.build_extraction_prompt("<paper text>", prompt_text)[:400],
                   "prompt": prompt_text})
        elif args.evaluate:
            _dump(text.evaluate(text.load_papers(args.papers), prompt_text, args.inference_model))
        else:
            _dump(text.optimise(text.load_papers(args.papers), prompt_text, args.mode, args.rounds,
                                args.minibatch, learning_rate=args.learning_rate,
                                inference_model=args.inference_model, critic_model=args.critic_model))

    elif args.cmd == "describe":
        from . import descriptors
        if args.type == "nucleic_acids":
            if not args.sequence:
                p.error("--sequence is required for nucleic_acids")
            _dump(descriptors.nucleic_acid(args.sequence, args.name, embedding=not args.no_embedding))
            return
        kw = {}
        if args.smiles:
            kw["smiles" if args.type == "molecules" else "repeat_unit_smiles"] = args.smiles
        if args.type == "biomolecules":
            kw["sequence"] = args.sequence
            kw["embedding"] = not args.no_embedding
        _dump(descriptors.describe(args.name, args.type, **kw))


if __name__ == "__main__":
    main()
