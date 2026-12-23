"""Part III: rank probe molecules for a sensing task with the trained classifiers (`config.SCREEN`).

The template sensor (`data.template`) keeps every node of the published device; only the probe node and its
fingerprint are replaced by the candidate molecule. Each candidate is scored by

    S_target = P(LDL = 0) * P(UDL = 2) * max(P(sensitivity_% = 2), P(sensitivity_mV = 2), floor)

and, when the interferent targets are available, by the selectivity ratio

    S_selectivity = S_PFOS * S_PFOA / (S_DDS * S_TCAA).

    models = {"ldl": Trained, "udl": Trained, "sensitivity": Trained}
    rows = screen.screen(models, candidates)            # candidates: material entries (data/records layout)
    screen.candidates_from_file("molecules.jsonl")      # {"name", "substance_type", "macroproperties", ...}
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from . import config, data

S = config.SCREEN


# ---------------------------------------------------------------- candidates
def candidates_from_file(path) -> list[dict]:
    """Candidate molecules from a JSON list or a JSONL file of material entries."""
    path = Path(path).expanduser()
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    doc = json.loads(text)
    return doc if isinstance(doc, list) else doc.get("molecules", doc.get("records", []))


def candidates_from_names(names: list[str]) -> list[dict]:
    """Candidate molecules looked up in PubChem and ChEMBL (needs a network connection)."""
    from .descriptors import molecule
    return [molecule(name) for name in names]


def probe_candidates(records: list[dict] | None = None) -> list[dict]:
    """Probe materials that appear in the records, as candidates."""
    records = data.load_records(augment=False) if records is None else records
    out, seen = [], set()
    for record in data.originals(records):
        for entry in data.materials(record, "probe_material"):
            name = str(entry.get("name", "")).lower()
            if name and name not in seen:
                seen.add(name)
                out.append(entry)
    return out


# ---------------------------------------------------------------- record construction
def swap_probe(template: dict, candidate: dict, task: str = "ldl", target: dict | None = None,
               numerator_unit: str = "%") -> dict:
    """Template record with the probe (and optionally the detection target) replaced."""
    record = copy.deepcopy(template)
    record[S["swap"]] = copy.deepcopy(candidate)
    if target is not None:
        record["detect_target"] = copy.deepcopy(target)
    if task == "sensitivity":
        value, unit = S["sensitivity_denominator"]
        record["sensitivity_numerator"] = f"1 {numerator_unit}"
        record["sensitivity_denominator"] = f"{value:g} {unit}"
    record.setdefault("record", "template")
    record["variant"] = "screening"
    return record


def target_entries(names: list[str] | None = None) -> dict[str, dict]:
    """Descriptors of the screening targets (`config.SCREEN["targets"]`); needs a network connection."""
    from .descriptors import molecule
    chosen = names or list(S["targets"])
    out = {}
    for key in chosen:
        spec = S["targets"].get(key, {"name": key})
        out[key] = molecule(spec["name"])
    return out


# ---------------------------------------------------------------- scoring
def _probabilities(models: dict, records: list[dict], task: str) -> np.ndarray:
    model = models[task]
    return model.predict_proba(records)


def target_score(models: dict, template: dict, candidates: list[dict], target: dict | None = None,
                 batch: int | None = None) -> dict[str, np.ndarray]:
    """P(LDL = 0), P(UDL = 2), the two sensitivity probabilities and S_target for every candidate."""
    batch = S["batch"] if batch is None else batch
    good = {task: config.TASKS[task]["good"] for task in ("ldl", "udl", "sensitivity")}
    out = {"p_ldl_good": [], "p_udl_good": [], "p_sens_pct": [], "p_sens_mV": []}
    for start in range(0, len(candidates), batch):
        chunk = candidates[start:start + batch]
        ldl = _probabilities(models, [swap_probe(template, c, "ldl", target) for c in chunk], "ldl")
        udl = _probabilities(models, [swap_probe(template, c, "udl", target) for c in chunk], "udl")
        pct = _probabilities(models, [swap_probe(template, c, "sensitivity", target, "%") for c in chunk],
                             "sensitivity")
        mv = _probabilities(models, [swap_probe(template, c, "sensitivity", target, "mV") for c in chunk],
                            "sensitivity")
        out["p_ldl_good"].append(ldl[:, good["ldl"]])
        out["p_udl_good"].append(udl[:, good["udl"]])
        out["p_sens_pct"].append(pct[:, good["sensitivity"]])
        out["p_sens_mV"].append(mv[:, good["sensitivity"]])
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    sens = np.maximum(np.maximum(out["p_sens_pct"], out["p_sens_mV"]), S["sens_floor"])
    out["score"] = out["p_ldl_good"] * out["p_udl_good"] * sens
    return out


def screen(models: dict, candidates: list[dict], template: dict | None = None,
           targets: dict[str, dict] | None = None, top: int | None = None,
           min_score: float | None = None, min_selectivity: float | None = None) -> list[dict]:
    """Rank candidates by S_target, or by selectivity when the four screening targets are supplied."""
    for task in ("ldl", "udl", "sensitivity"):
        if task not in models:
            raise KeyError(f"a trained model for task {task!r} is required; got {sorted(models)}")
    template = data.template() if template is None else template
    top = S["top"] if top is None else top
    min_score = S["min_target_score"] if min_score is None else min_score
    min_selectivity = S["min_selectivity"] if min_selectivity is None else min_selectivity

    base = target_score(models, template, candidates)
    rows = []
    for i, candidate in enumerate(candidates):
        rows.append({"name": candidate.get("name"), "cid": candidate.get("cid", ""),
                     "p_ldl_good": float(base["p_ldl_good"][i]), "p_udl_good": float(base["p_udl_good"][i]),
                     "p_sens_pct": float(base["p_sens_pct"][i]), "p_sens_mV": float(base["p_sens_mV"][i]),
                     "score": float(base["score"][i])})
    if targets:
        per_target = {key: target_score(models, template, candidates, entry)["score"]
                      for key, entry in targets.items()}
        numerator = [k for k, v in S["targets"].items() if v["role"] == "target" and k in per_target]
        denominator = [k for k, v in S["targets"].items() if v["role"] == "interferent" and k in per_target]
        for i, row in enumerate(rows):
            for key, scores in per_target.items():
                row[f"score_{key}"] = float(scores[i])
            if numerator and denominator:
                above = float(np.prod([per_target[k][i] for k in numerator]))
                below = float(np.prod([max(per_target[k][i], S["sens_floor"]) for k in denominator]))
                row["selectivity"] = above / below
        rows = [r for r in rows if r.get("selectivity", 0.0) > min_selectivity]
    rows = [r for r in rows if r["score"] >= min_score]
    key = "selectivity" if targets else "score"
    rows.sort(key=lambda r: r.get(key, 0.0), reverse=True)
    rows = rows[:top] if top else rows
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def to_frame(rows: list[dict]):
    """Screening rows as a pandas DataFrame, rank first."""
    import pandas as pd
    frame = pd.DataFrame(rows)
    if "rank" in frame.columns:
        frame = frame[["rank"] + [c for c in frame.columns if c != "rank"]]
    return frame
