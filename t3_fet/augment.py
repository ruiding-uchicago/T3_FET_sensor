"""Physics-aware augmentation of sensor records (`config.AUGMENT`, references/twin.md).

Discrete transformations use device symmetries and chemical equivalences: source/drain interchange, gate-stack
flips for dual- and floating-gate designs, and substitution of inert carrier gases and annealing atmospheres.
Numeric perturbations draw a factor from a truncated Gaussian inside the bounds of each parameter, keep pH in
[0, 14] and leave pH sensors untouched. Every saved variant also carries mild material-descriptor noise.

    variants = augment.augment(records)          # [{..record.., "variant": "carrier_argon"}, ...]
    augment.augment_record(record)               # variants of one record
"""
from __future__ import annotations

import contextlib
import copy
import re
import warnings

import numpy as np

from . import config
from .data import materials
from .graph import _RANGE, parse_value

A = config.AUGMENT


# ---------------------------------------------------------------- helpers
def _name(material: dict) -> str:
    return str(material.get("name") or "").strip().lower()


def gas_library(records: list[dict] | None = None) -> dict[str, dict]:
    """Material entries of the inert gases found in the records, by lower-case name."""
    if records is None:
        from .data import load_records, load_set, records_dir
        records = list(load_records(augment=False))
        if records_dir("augmented_physics").is_dir():
            records += load_set("augmented_physics")
    library = {}
    for r in records:
        for f in config.MATERIAL_FIELDS:
            for m in materials(r, f):
                if _name(m) in A["inert_gases"] or _name(m) in A["carrier_replacements"]:
                    library.setdefault(_name(m), m)
    return library


def gas_descriptor(name: str, library: dict[str, dict] | None = None) -> dict:
    """Descriptor of one inert gas: from the records when present, else from PubChem and ChEMBL."""
    if library and name.lower() in library:
        return copy.deepcopy(library[name.lower()])
    from .descriptors import molecule
    return molecule(name)


@contextlib.contextmanager
def _available(gas: str):
    """Skip a substitution whose replacement gas has no descriptor at hand."""
    try:
        yield
    except (RuntimeError, LookupError, ValueError) as exc:
        warnings.warn(f"skipping the {gas} substitution: {exc}")


def _format(value: float, unit: str) -> str:
    return f"{value:.4g} {unit}".strip()


def _perturb_text(text: str, amount: float, mode: str, clip: tuple[float, float] | None = None) -> str | None:
    """Apply a factor or an offset to a value string, keeping a range as a range."""
    if not isinstance(text, str) or not text.strip():
        return None

    def shift(x: float) -> float:
        out = x * amount if mode == "mul" else x + amount
        return float(np.clip(out, *clip)) if clip else out

    m = _RANGE.match(text)
    if m:
        low, high, unit = shift(float(m.group(1))), shift(float(m.group(2))), m.group(3).strip()
        return f"{low:.4g}-{high:.4g} {unit}".strip()
    value, unit = parse_value(text)
    return None if value is None else _format(shift(value), unit)


def is_ph_sensor(record: dict) -> bool:
    target = " ".join(_name(m) for m in materials(record, "detect_target")) or str(record.get("detect_target", ""))
    low = target.lower()
    return any(term in low for term in A["pH_sensor_terms"])


def material_noise(record: dict, macro_std: float | None = None, flip: float | None = None) -> dict:
    """Mild noise on every material of a record: Gaussian on the macroproperties, bit flips on fingerprints."""
    macro_std = A["macro_noise"] if macro_std is None else macro_std
    flip = A["fingerprint_flip"] if flip is None else flip
    out = copy.deepcopy(record)
    for f in config.MATERIAL_FIELDS:
        for m in materials(out, f):
            props = m.get("macroproperties")
            if isinstance(props, dict):
                for key, value in props.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        scale = macro_std * abs(value) if value else macro_std
                        props[key] = value + float(np.random.normal(0, scale))
            fp = m.get("fingerprint")
            if isinstance(fp, list) and fp:
                binary = all(v in (0, 1, None) for v in fp[:16])
                new = []
                for v in fp:
                    if v is None:
                        new.append(v)
                    elif binary:
                        new.append(1 - v if np.random.rand() < flip else v)
                    else:
                        scale = macro_std * abs(v) if v else macro_std * 0.1
                        new.append(v + float(np.random.normal(0, scale)))
                m["fingerprint"] = new
    return out


# ---------------------------------------------------------------- discrete transformations
def swap_source_drain(record: dict) -> dict | None:
    """Source and drain are interchangeable unless the record reports different materials."""
    if record.get("source") == record.get("drain"):
        return None
    out = copy.deepcopy(record)
    out["source"], out["drain"] = out.get("drain"), out.get("source")
    return out


def flip_gate_stack(record: dict) -> dict | None:
    """Reverse multi-layer gate and dielectric stacks of dual-gate and floating-gate devices."""
    design = str(record.get("structure_design_type", "")).lower()
    if "dual" not in design and "floating" not in design:
        return None
    out, flipped = copy.deepcopy(record), False
    for field in ("gate", "dielectric_layer"):
        value = out.get(field)
        if isinstance(value, list) and len(value) >= 2:
            out[field] = value[::-1]
            flipped = True
    return out if flipped else None


def replace_carrier_gas(record: dict, gas: str, library: dict | None = None) -> dict | None:
    """Swap the inert carrier gas of a gas sensor for another inert gas."""
    if record.get("sensor_type") != "gas":
        return None
    entries = materials(record, "test_medium")
    if not any(_name(m) in A["carrier_names"] for m in entries):
        return None
    out = copy.deepcopy(record)
    descriptor = gas_descriptor(gas, library)
    value = out.get("test_medium")
    if isinstance(value, dict):
        out["test_medium"] = copy.deepcopy(descriptor)
    else:
        out["test_medium"] = [copy.deepcopy(descriptor) if _name(m) in A["carrier_names"] else m for m in value]
    return out


def replace_annealing_atmosphere(record: dict, gas: str, library: dict | None = None) -> dict | None:
    """Swap one inert annealing atmosphere for another."""
    entries = materials(record, "annealing_atmosphere")
    current = {A["inert_names"].get(_name(m)) for m in entries if _name(m) in A["inert_names"]}
    if not current or gas in current:
        return None
    out = copy.deepcopy(record)
    descriptor = gas_descriptor(gas, library)
    value = out.get("annealing_atmosphere")
    if isinstance(value, dict):
        out["annealing_atmosphere"] = copy.deepcopy(descriptor)
    else:
        out["annealing_atmosphere"] = [copy.deepcopy(descriptor) if _name(m) in A["inert_names"] else m
                                       for m in value]
    return out


def alternatives(record: dict) -> list[str]:
    """Inert gases that can replace the annealing atmosphere of a record."""
    entries = materials(record, "annealing_atmosphere")
    current = [A["inert_names"].get(_name(m)) for m in entries if _name(m) in A["inert_names"]]
    if not current:
        return []
    if current[0] in ("vacuum", "air"):
        return list(A["carrier_replacements"])
    return [g for g in A["inert_gases"] if g != current[0]]


# ---------------------------------------------------------------- numeric perturbation
def _bounds(key: str, sensor_type: str):
    spec = A["bounds"][key]
    if isinstance(spec, dict):
        return spec.get(sensor_type)
    return spec


def perturbable(record: dict) -> list[str]:
    """Numeric parameters of the record that the physics rules may perturb."""
    out = []
    sensor_type = record.get("sensor_type", "gas")
    for key, field in A["record_field"].items():
        if _bounds(key, sensor_type) is None:
            continue
        if key == "pH":
            if sensor_type == "gas" or is_ph_sensor(record):
                continue
            raw = record.get("pH_value")
            if not isinstance(raw, str) or not raw.strip() or raw.strip() == "-1":
                continue
            out.append(key)
            continue
        value, _ = parse_value(record.get(field))
        if value is not None and value > 0:
            out.append(key)
    return out


def _draw(mode: str, lower: float, upper: float) -> float:
    centre = 1.0 if mode == "mul" else 0.0
    return float(np.clip(np.random.normal(centre, (upper - lower) / 4.0), lower, upper))


def perturb(record: dict, keys: list[str]) -> dict:
    """Perturb the named parameters of one record within their physical bounds."""
    out = copy.deepcopy(record)
    sensor_type = record.get("sensor_type", "gas")
    for key in keys:
        mode, lower, upper = _bounds(key, sensor_type)
        amount = _draw(mode, lower, upper)
        field = A["record_field"][key]
        clip = A["pH_range"] if key == "pH" else None
        new = _perturb_text(out.get(field), amount, mode, clip)
        if new is not None:
            out[field] = new
    return out


# ---------------------------------------------------------------- pipeline
def augment_record(record: dict, library: dict | None = None, discrete: bool = True, numeric: bool = True
                   ) -> list[dict]:
    """Physics-aware variants of one record, each tagged with its `variant` suffix."""
    out = []

    def keep(variant: str, candidate: dict | None):
        if candidate is not None:
            noisy = material_noise(candidate)
            noisy["variant"] = variant
            noisy["record"] = record.get("record")
            out.append(noisy)

    if discrete:
        keep("sd_swap", swap_source_drain(record))
        keep("gate_flip", flip_gate_stack(record))
        for gas in A["carrier_replacements"]:
            with _available(gas):
                keep(f"carrier_{gas}", replace_carrier_gas(record, gas, library))
        for gas in alternatives(record):
            with _available(gas):
                keep(f"anneal_{gas}", replace_annealing_atmosphere(record, gas, library))
    if numeric:
        keys = [k for k in perturbable(record) if np.random.rand() < A["field_prob"]]
        if keys:
            suffix = "_".join(A["suffix"][k] for k in keys)
            for i in range(A["variants"]):
                keep(f"num_{suffix}{i}", perturb(record, keys))
    return out


def augment(records: list[dict], discrete: bool = True, numeric: bool = True) -> list[dict]:
    """Variants of every original record; the originals themselves are not returned."""
    from .data import originals
    library = gas_library()
    out = []
    for record in originals(records):
        out.extend(augment_record(record, library, discrete, numeric))
    return out


def counts(variants: list[dict]) -> dict:
    """How many variants of each kind were produced."""
    out: dict[str, int] = {}
    for v in variants:
        key = re.sub(r"\d+$", "", v["variant"])
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))
