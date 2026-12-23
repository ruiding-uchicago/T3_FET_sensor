"""Turn a sensor record into the heterogeneous device graph and its label.

A record becomes 16 typed nodes (one each) holding macroproperty descriptors, masks and conditions, the
fingerprint of every material field, and typed edges that follow the device physics (`config.NODE_TYPES`,
`references/twin.md`). Labels come from the three tasks in `config.TASKS`.

    g = graph.build(record, task="ldl")      # {"nodes": {...}, "relations": [...], "fp": {...}, "y": int}
    graph.label(record, "ldl")               # class index or None
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import config
from .data import materials

MACRO = config.MACRO_DIM
TYPES = len(config.SUBSTANCE_ONEHOT)
DESC = MACRO + TYPES                 # descriptor block of a material node
MATERIAL_DIM = 2 * DESC + 1          # descriptor + mask + number of components
EXTRA_DIM = MATERIAL_DIM + 4         # test_medium / electrolyte (pH) and process_annealing (anneal T, t)
_NUM = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(.*)$")
_RANGE = re.compile(r"^\s*([-+]?\d*\.?\d+)\s*[-–]\s*([-+]?\d*\.?\d+)\s*(.*)$")


# ---------------------------------------------------------------- value parsing
def parse_value(text) -> tuple[float | None, str]:
    """"300 nm" -> (300.0, "nm"); a range returns its midpoint; anything unparsable -> (None, "")."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text), ""
    if not isinstance(text, str) or not text.strip():
        return None, ""
    m = _RANGE.match(text)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2, m.group(3).strip()
    m = _NUM.match(text)
    if m:
        return float(m.group(1)), m.group(2).strip()
    return None, ""


def _convert(value: float, unit: str, table: str, default: float = 1.0) -> float:
    return value * config.UNITS[table].get(unit.strip().lower(), default)


def scalar(record: dict, field: str) -> float | None:
    """One condition scalar in its canonical unit: thickness in nm, time in h, temperature in C."""
    value, unit = parse_value(record.get(field))
    if value is None:
        return None
    low = unit.lower()
    if "thickness" in field:
        return _convert(value, low.replace("m", "m"), "length_nm") if low else value
    if field.endswith("_time"):
        return _convert(value, low, "time_h")
    if "temperature" in field:
        if low.startswith("k"):
            return value - 273.15
        if low.startswith("f") or "°f" in low:
            return (value - 32) / 1.8
        return value
    return value


def parse_ph(record: dict) -> tuple[float | None, float | None]:
    """(pH_min, pH_max); gas sensing carries the sentinel -1 and gives (None, None)."""
    raw = record.get("pH_value")
    if isinstance(raw, dict):
        raw = raw.get("value")
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    if raw.strip() == "-1":
        return None, None
    m = _RANGE.match(raw)
    if m:
        return float(m.group(1)), float(m.group(2))
    value, _ = parse_value(raw)
    return (value, value) if value is not None else (None, None)


def sensitivity(record: dict) -> dict:
    """Numerator value and unit family, denominator value in ppm when the unit is a concentration."""
    num, num_unit = parse_value(record.get("sensitivity_numerator"))
    den, den_unit = parse_value(record.get("sensitivity_denominator"))
    unit = num_unit.strip()
    numerator_unit = unit if unit in config.NUMERATOR_UNITS else "other"
    low = den_unit.strip().lower()
    denominator_unit = "ppm" if low in config.UNITS["conc_ppm"] else ("decade" if low.startswith("decade") else "other")
    if den is not None and denominator_unit == "ppm":
        den = _convert(den, low, "conc_ppm")
    return {"numerator": num, "numerator_unit": numerator_unit, "denominator": den,
            "denominator_unit": denominator_unit}


def _one_hot(value, choices: list[str]) -> list[float]:
    out = [0.0] * len(choices)
    if isinstance(value, str):
        low = value.strip().lower()
        for i, c in enumerate(choices):
            if low == c.lower():
                out[i] = 1.0
                break
    return out


# ---------------------------------------------------------------- labels
def label(record: dict, task: str = "ldl") -> int | None:
    """Class index of one task, or None when the record does not report the quantity."""
    cfg = config.TASKS[task]
    if cfg["abs_log"]:
        value = sensitivity(record)["numerator"]
        if value in (None, 0):
            return None
        value = math.log10(abs(value))
    else:
        value, _ = parse_value(record.get(cfg["field"]))
        if value is None:
            return None
    return int(np.digitize([value], list(cfg["bins"]))[0])


# ---------------------------------------------------------------- node features
def macro_vector(material: dict) -> tuple[np.ndarray, np.ndarray]:
    """(25 macroproperties, availability mask) in the order of `config.MACRO_KEYS` for the substance type."""
    props = material.get("macroproperties") or {}
    keys = config.MACRO_KEYS.get(str(material.get("substance_type", "")).lower())
    if keys and sum(k in props for k in keys) >= len(keys) // 2:
        values = [props.get(k) for k in keys]
    else:
        values = list(props.values())[:MACRO]
    values = values + [None] * (MACRO - len(values))
    vec = np.array([float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0 for v in values])
    mask = np.array([1.0 if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0 for v in values])
    return vec, mask


def fingerprint(material: dict) -> np.ndarray:
    """The 320-slot fingerprint / embedding of one material; absent slots count as zero."""
    fp = material.get("fingerprint") or []
    out = np.zeros(config.FP_DIM)
    for i, v in enumerate(fp[:config.FP_DIM]):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[i] = float(v)
    return out


def material_node(entries: list[dict]) -> np.ndarray:
    """Mean descriptor of the field's materials, the mask of any available value and the component count."""
    if not entries:
        return np.zeros(MATERIAL_DIM)
    descs, masks = [], []
    for m in entries:
        vec, mask = macro_vector(m)
        onehot = np.array(_one_hot(m.get("substance_type"), config.SUBSTANCE_ONEHOT))
        if onehot.sum() == 0:
            onehot[-1] = 1.0
        descs.append(np.concatenate([vec, onehot]))
        masks.append(np.concatenate([mask, np.ones(TYPES)]))
    return np.concatenate([np.mean(descs, axis=0), (np.sum(masks, axis=0) > 0).astype(float), [float(len(entries))]])


def field_fingerprint(entries: list[dict]) -> np.ndarray:
    """Mean of the field's non-empty fingerprints."""
    fps = [fingerprint(m) for m in entries]
    fps = [f for f in fps if np.any(f != 0)]
    return np.mean(fps, axis=0) if fps else np.zeros(config.FP_DIM)


def _with_extras(base: np.ndarray, values: list[float | None]) -> np.ndarray:
    filled = [0.0 if v is None else float(v) for v in values]
    mask = [0.0 if v is None else 1.0 for v in values]
    return np.concatenate([base, filled, mask])


def condition_node(record: dict, task: str) -> np.ndarray:
    """Operating conditions: scalars (+ sensitivity denominator), design one-hots and availability masks."""
    ph_min, ph_max = parse_ph(record)
    values = []
    for field in config.CONDITION_SCALARS:
        values.append(ph_min if field == "pH_min" else ph_max if field == "pH_max" else scalar(record, field))
    onehots = [_one_hot(record.get("sensor_type"), config.SENSOR_TYPES),
               _one_hot(record.get("structure_dimensionality"), config.DIMENSIONALITY),
               _one_hot(record.get("structure_design_type"), config.DESIGN_TYPES)]
    if task == "sensitivity":
        sens = sensitivity(record)
        values.append(sens["denominator"])
        onehots.append(_one_hot(sens["numerator_unit"], config.NUMERATOR_UNITS))
        onehots.append(_one_hot(sens["denominator_unit"], config.DENOMINATOR_UNITS))
    filled = [0.0 if v is None else float(v) for v in values]
    mask = [0.0 if v is None else 1.0 for v in values]
    flat = [x for group in onehots for x in group]
    return np.concatenate([filled, flat, mask])


def condition_dim(task: str) -> int:
    n_scalar = len(config.CONDITION_SCALARS) + (1 if task == "sensitivity" else 0)
    n_onehot = len(config.SENSOR_TYPES) + len(config.DIMENSIONALITY) + len(config.DESIGN_TYPES)
    if task == "sensitivity":
        n_onehot += len(config.NUMERATOR_UNITS) + len(config.DENOMINATOR_UNITS)
    return 2 * n_scalar + n_onehot


def node_dims(task: str) -> dict[str, int]:
    dims = {t: MATERIAL_DIM for t in config.NODE_TYPES}
    for t in ("test_medium", "electrolyte", "process_annealing"):
        dims[t] = EXTRA_DIM
    dims["condition"] = condition_dim(task)
    return dims


# ---------------------------------------------------------------- edges
def design_of(record: dict) -> str:
    value = record.get("structure_design_type")
    return value if value in config.DESIGN_TYPES else "standard"


def relations(design: str) -> list[tuple[str, str, str]]:
    """Typed edges of one device design; every relation holds a single edge between its two nodes."""
    rels: list[tuple[str, str, str]] = []

    def link(src, rel, dst, both=True):
        rels.append((src, rel, dst))
        if both:
            rels.append((dst, rel, src))

    for electrode in ("source", "drain", "substrate"):          # carrier transport
        link(electrode, "electrical", "channel")
    if design == "remote":                                      # capacitive gating
        link("gate_top", "capacitive", "electrolyte")
        link("electrolyte", "capacitive", "channel")
    elif design == "floating_gate":
        link("gate_top", "capacitive", "dielectric_top")
        link("dielectric_top", "capacitive", "floating_gate")
        link("floating_gate", "capacitive", "dielectric_bottom")
        link("dielectric_bottom", "capacitive", "channel")
    elif design == "dual_gate":
        link("gate_top", "capacitive", "dielectric_top")
        link("dielectric_top", "capacitive", "channel")
        link("gate_bottom", "capacitive", "dielectric_bottom")
        link("dielectric_bottom", "capacitive", "channel")
    else:
        link("gate_top", "capacitive", "dielectric_top")
        link("dielectric_top", "capacitive", "channel")
    link("channel", "capacitive", "dielectric_top")             # interface traps
    link("channel", "chemical", "surface_functionalization")    # sensing chain
    link("surface_functionalization", "chemical", "probe_material")
    link("probe_material", "chemical", "detect_target")
    link("test_medium", "chemical", "detect_target")
    link("test_medium", "chemical", "channel")
    link("probe_material", "chemical", "test_medium")
    link("detect_target", "chemical", "channel")
    link("probe_material", "chemical", "channel")
    link("process_annealing", "process", "channel", both=False)
    for dst in ("channel", "gate_top", "test_medium"):
        link("condition", "condition", dst, both=False)
    if design == "dual_gate":
        link("condition", "condition", "gate_bottom", both=False)
    if design == "remote":
        link("electrolyte", "environment", "test_medium")
    out, seen = [], set()
    for r in rels:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def all_relations(self_loops: bool = True) -> list[tuple[str, str, str]]:
    """Every relation that can occur, so that graphs of different designs share one parameter set."""
    rels: list[tuple[str, str, str]] = []
    for design in config.DESIGN_TYPES:
        for r in relations(design):
            if r not in rels:
                rels.append(r)
    if self_loops:
        rels += [(t, "self", t) for t in config.NODE_TYPES]
    return rels


# ---------------------------------------------------------------- graph
def build(record: dict, task: str = "ldl", self_loops: bool | None = None) -> dict:
    """Record -> {"nodes", "relations", "fp", "y", "record", "variant"}; y is None without a label."""
    self_loops = config.DTE_GNN["self_loops"] if self_loops is None else self_loops
    ph_min, ph_max = parse_ph(record)
    nodes = {}
    for ntype in config.NODE_TYPES:
        if ntype == "condition":
            nodes[ntype] = condition_node(record, task)
            continue
        base = material_node(materials(record, config.NODE_FIELD[ntype]))
        if ntype in ("test_medium", "electrolyte"):
            base = _with_extras(base, [ph_min, ph_max])
        elif ntype == "process_annealing":
            base = _with_extras(base, [scalar(record, "annealing_temperature"), scalar(record, "annealing_time")])
        nodes[ntype] = base
    design = design_of(record)
    rels = relations(design)
    if self_loops:
        rels = rels + [(t, "self", t) for t in config.NODE_TYPES]
    fp = {field: field_fingerprint(materials(record, field)) for field in config.MATERIAL_FIELDS}
    return {"nodes": nodes, "relations": rels, "fp": fp, "y": label(record, task), "design": design,
            "record": record.get("record"), "variant": record.get("variant", "original")}


def build_all(records: list[dict], task: str = "ldl", self_loops: bool | None = None) -> list[dict]:
    """Graphs of every record that carries a label for the task."""
    graphs = [build(r, task, self_loops) for r in records]
    return [g for g in graphs if g["y"] is not None]


def flatten(graph: dict, fingerprints: bool | None = None) -> np.ndarray:
    """Tabular view of a graph: every node feature vector, optionally followed by the 11 fingerprints."""
    use_fp = config.BASELINE_FEATURES["fingerprints"] if fingerprints is None else fingerprints
    parts = [np.nan_to_num(graph["nodes"][t]) for t in config.NODE_TYPES]
    if use_fp:
        parts += [graph["fp"][f] for f in config.MATERIAL_FIELDS]
    return np.concatenate(parts)


def fp_sequence(graph: dict, fields: str | list[str] = "key") -> np.ndarray:
    """(len(fields), 320) fingerprint block handed to the residual branch."""
    names = config.FP_FIELDS[fields] if isinstance(fields, str) else fields
    return np.stack([graph["fp"][f] for f in names])
