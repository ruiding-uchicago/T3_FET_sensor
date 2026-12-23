"""Load the sensor records, the extraction prompts and the screening template.

data/records/original/            5 record files, one JSON per publication
data/records/augmented_physics/   the same files plus their physics-aware variants
data/prompts/<group>/             human-written and optimised extraction prompts (markdown)
data/screening/                   the template sensor used by the probe screening

`use(directory)` (CLI `--data DIR`) reads records from another directory with the same layout.
Field meanings and units: references/twin.md.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config

_PKG = Path(__file__).resolve().parent
DATA_DIR = _PKG / "data" if (_PKG / "data").is_dir() else _PKG.parent / "data"   # installed | source tree
SETS = ("original", "augmented_physics")


def use(directory) -> Path:
    """Use `directory` for all later loads; it holds records/original/*.json (and records/augmented_physics/)."""
    global DATA_DIR
    DATA_DIR = Path(directory).expanduser().resolve()
    if not records_dir("original").is_dir() and not (DATA_DIR / "original").is_dir():
        raise FileNotFoundError(f"no records/original directory under {DATA_DIR}")
    return DATA_DIR


def records_dir(name: str = "original") -> Path:
    """Directory of a record set; a plain directory of JSON files also works as `--data`."""
    direct = DATA_DIR / "records" / name
    if direct.is_dir():
        return direct
    flat = DATA_DIR / name
    return flat if flat.is_dir() else DATA_DIR


def prompts_dir() -> Path:
    return DATA_DIR / "prompts"


def load_set(name: str = "original") -> list[dict]:
    """Every record of one set as a flat list.

    Each entry carries the fields of the publication record plus:
      file     source file name
      record   the original record file stem; a variant shares it with its source
      variant  "original" or the augmentation suffix (e.g. "carrier_argon", "num_s0")
    """
    if name not in SETS:
        raise ValueError(f"unknown record set {name!r}; choose from {SETS}")
    out = []
    for path in sorted(records_dir(name).glob("*.json")):
        doc = json.loads(path.read_text())
        variant = doc.get("_augmentation", "original")
        source = doc.get("_original_doi") or path.stem
        for rec in doc.get("records", []):
            out.append({**rec, "file": path.name, "record": source, "variant": variant})
    if not out:
        raise FileNotFoundError(f"no records found in {records_dir(name)}")
    return out


def load_records(augment: bool = True) -> list[dict]:
    """The augmented set when available, else the original records."""
    if augment and records_dir("augmented_physics").is_dir():
        try:
            return load_set("augmented_physics")
        except FileNotFoundError:
            pass
    return load_set("original")


def originals(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("variant", "original") == "original"]


def template() -> dict:
    """The sensor record that the screening starts from (`config.SCREEN["template"]`)."""
    path = DATA_DIR / "screening" / config.SCREEN["template"]
    if not path.is_file():
        matches = sorted((DATA_DIR / "screening").glob("*.json")) if (DATA_DIR / "screening").is_dir() else []
        if not matches:
            raise FileNotFoundError(f"screening template not found: {path}")
        path = matches[0]
    doc = json.loads(path.read_text())
    return doc["records"][0] if "records" in doc else doc


def prompt(group: str = "core", name: str = "human_init_prompt") -> str:
    """One extraction prompt, e.g. prompt("core", "M8_textgrad_40minibatch_ds_70b_fold3")."""
    path = prompts_dir() / group / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"prompt not found: {path}; available: {sorted(p.stem for p in (prompts_dir() / group).glob('*.md'))}")
    return path.read_text()


def prompt_names(group: str = "core") -> list[str]:
    return sorted(p.stem for p in (prompts_dir() / group).glob("*.md"))


def materials(record: dict, field: str) -> list[dict]:
    """The material entries of one field: a dict, a list of dicts or nothing."""
    value = record.get(field)
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [m for m in value if isinstance(m, dict)]
    return []


def summary() -> dict:
    """Counts of the bundled records, variants, substances and labels."""
    from .graph import label
    out = {"data_dir": str(DATA_DIR), "sets": {}}
    for name in SETS:
        if not records_dir(name).is_dir():
            continue
        recs = load_set(name)
        orig = originals(recs)
        variants, types, substances = {}, {}, {}
        for r in recs:
            key = r["variant"]
            key = key.split("_")[0] + "_*" if key != "original" else key
            variants[key] = variants.get(key, 0) + 1
        for r in orig:
            types[r.get("sensor_type", "")] = types.get(r.get("sensor_type", ""), 0) + 1
            for field in config.MATERIAL_FIELDS:
                for m in materials(r, field):
                    substances.setdefault(m.get("substance_type", "other"), set()).add(m.get("name"))
        labels = {task: {} for task in config.TASKS}
        for task in config.TASKS:
            for r in orig:
                y = label(r, task)
                if y is not None:
                    labels[task][y] = labels[task].get(y, 0) + 1
            labels[task] = dict(sorted(labels[task].items()))
        out["sets"][name] = {
            "files": len(list(records_dir(name).glob("*.json"))),
            "records": len(recs), "original_records": len(orig),
            "variants": dict(sorted(variants.items())),
            "sensor_type": types,
            "substances": {k: len(v) for k, v in sorted(substances.items())},
            "labels (originals)": labels,
        }
    out["prompts"] = {g: prompt_names(g) for g in config.PROMPT_GROUPS if (prompts_dir() / g).is_dir()}
    tmpl = template()
    out["screening_template"] = {
        "detect_target": (tmpl.get("detect_target") or {}).get("name"),
        "probe_material": (tmpl.get("probe_material") or {}).get("name"),
        "channel": (tmpl.get("channel") or {}).get("name"),
        "structure_design_type": tmpl.get("structure_design_type"),
    }
    out["tasks"] = {t: {"field": c["field"], "bins": list(c["bins"]), "good_class": c["good"]}
                    for t, c in config.TASKS.items()}
    return out
