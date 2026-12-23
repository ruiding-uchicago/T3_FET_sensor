"""Material descriptors: 25 macroproperties and a 320-slot fingerprint per substance (`config.MACRO_KEYS`).

    molecule("ethanol")            PubChem + ChEMBL properties, Morgan fingerprint      [descriptors] + network
    inorganic("ZnO")               Materials Project through OPTIMADE, MAGPIE features  [materials] + network
    polymer("polyimide", smiles)   bulk values given by the caller + monomer descriptors [descriptors]
    protein("influenza A hemagglutinin")   UniProt sequence, ProteinAnalysis, ESM-2      [bio] + network
    nucleic_acid("5'-ATCG-3'")     sequence statistics offline, DNABERT-S embedding      [bio]

Every entry has the shape stored in the records: {"name", "substance_type", "macroproperties", "fingerprint"}.
Network lookups raise a RuntimeError that names the service when it cannot be reached; the sequence
statistics, the melting temperature and the Morgan fingerprint run without a network.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
from collections import Counter

from . import config

D = config.DESCRIPTORS


def _entry(name: str, substance_type: str, props: dict, fingerprint: list) -> dict:
    keys = config.MACRO_KEYS[substance_type]
    macro = {k: props.get(k) for k in keys}
    fp = list(fingerprint)[:config.FP_DIM]
    fp += [None] * (config.FP_DIM - len(fp))
    return {"name": name, "substance_type": substance_type, "macroproperties": macro, "fingerprint": fp}


def _get(url: str, params: dict | None = None, service: str = "the service", headers: dict | None = None):
    try:
        import requests
    except ImportError as exc:                     # pragma: no cover - depends on the environment
        raise RuntimeError("requests is needed for database lookups: pip install 't3-fet[descriptors]'") from exc
    try:
        response = requests.get(url, params=params, timeout=D["timeout_s"], headers=headers)
    except Exception as exc:
        raise RuntimeError(f"{service} could not be reached ({exc}); this lookup needs a network connection") from exc
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def _require(package: str, extra: str):
    if importlib.util.find_spec(package) is None:
        raise RuntimeError(f"{package} is not installed: pip install 't3-fet[{extra}]'")


# ---------------------------------------------------------------- molecules
def morgan_fingerprint(smiles: str) -> list[int]:
    """Morgan fingerprint (radius 2, 256 bits) of a SMILES string, padded to the 320-slot layout."""
    _require("rdkit", "descriptors")
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES could not be parsed: {smiles!r}")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=D["morgan_radius"], fpSize=D["morgan_bits"])
    return list(generator.GetFingerprint(mol))


def pubchem(name: str) -> dict:
    """PubChem compound properties by name."""
    props = ",".join(D["pubchem_properties"])
    url = f"{D['pubchem_url']}/compound/name/{name}/property/{props}/JSON"
    payload = _get(url, service="PubChem")
    table = (payload or {}).get("PropertyTable", {}).get("Properties", [])
    if not table:
        raise LookupError(f"PubChem has no compound named {name!r}")
    return table[0]


def chembl(name: str) -> dict:
    """ChEMBL molecule properties (aromatic rings, QED, natural-product likeness) by preferred name."""
    payload = _get(f"{D['chembl_url']}/molecule.json", {"pref_name__icontains": name, "limit": 1},
                   service="ChEMBL")
    molecules = (payload or {}).get("molecules", [])
    if not molecules:
        return {}
    props = molecules[0].get("molecule_properties") or {}
    out = {k: props.get(k) for k in D["chembl_properties"] if props.get(k) is not None}
    return {k: float(v) for k, v in out.items()}


def molecule(name: str, smiles: str | None = None) -> dict:
    """Molecule entry: PubChem and ChEMBL properties plus the Morgan fingerprint of the structure."""
    props = pubchem(name)
    props = {**props, **chembl(name)}
    smiles = smiles or props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
    fingerprint = morgan_fingerprint(smiles) if smiles else []
    return _entry(name, "molecules", props, fingerprint)


# ---------------------------------------------------------------- inorganic solids
def magpie(formula: str) -> list[float]:
    """MAGPIE composition features of a formula (matminer), used as the inorganic fingerprint."""
    _require("matminer", "materials")
    from matminer.featurizers.composition import ElementProperty
    from pymatgen.core import Composition
    featurizer = ElementProperty.from_preset("magpie")
    return [float(v) for v in featurizer.featurize(Composition(formula))]


def inorganic(formula: str) -> dict:
    """Inorganic entry: Materials Project properties through OPTIMADE plus MAGPIE features.

    MP_API_KEY is read from the environment when set and sent as the request key.
    """
    headers = {"X-API-KEY": os.environ["MP_API_KEY"]} if os.environ.get("MP_API_KEY") else None
    payload = _get("https://optimade.materialsproject.org/v1/structures",
                   {"filter": f'chemical_formula_reduced="{formula}"', "page_limit": 1},
                   service="Materials Project (OPTIMADE)", headers=headers)
    entries = (payload or {}).get("data", [])
    if not entries:
        raise LookupError(f"Materials Project has no structure with the reduced formula {formula!r}")
    attrs = entries[0].get("attributes", {})

    def pick(*names):
        for n in names:
            if attrs.get(n) is not None:
                return float(attrs[n])
        return None

    gap = pick("_mp_band_gap", "band_gap")
    props = {
        "formation_energy_per_atom": pick("_mp_formation_energy_per_atom", "formation_energy_per_atom"),
        "energy_above_hull": pick("_mp_energy_above_hull", "energy_above_hull"),
        "band_gap": gap,
        "density": pick("_mp_density", "density"),
        "magnetization": pick("_mp_total_magnetization", "total_magnetization"),
    }
    if gap is not None:
        props["eg_metal"] = 1.0 if gap == 0 else 0.0
        props["eg_semiconductor"] = 1.0 if 0 < gap < D["band_gap_semiconductor_max"] else 0.0
        props["eg_insulator"] = 1.0 if gap >= D["band_gap_semiconductor_max"] else 0.0
        props["eg_other"] = 0.0
    try:
        fingerprint = magpie(formula)
    except RuntimeError:
        fingerprint = []
    return _entry(formula, "inorganic", props, fingerprint)


# ---------------------------------------------------------------- polymers
def monomer_descriptors(smiles: str) -> dict:
    """Monomer descriptors of a repeat unit, computed with RDKit."""
    _require("rdkit", "descriptors")
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES could not be parsed: {smiles!r}")
    return {
        "Charge": Chem.GetFormalCharge(mol), "TPSA": Descriptors.TPSA(mol),
        "HBondDonorCount": Descriptors.NumHDonors(mol), "HBondAcceptorCount": Descriptors.NumHAcceptors(mol),
        "MolecularWeight": Descriptors.MolWt(mol), "HeavyAtomCount": Descriptors.HeavyAtomCount(mol),
        "RotatableBondCount": Descriptors.NumRotatableBonds(mol), "XLogP": Descriptors.MolLogP(mol),
        "aromatic_rings": Descriptors.NumAromaticRings(mol),
    }


def polymer(name: str, repeat_unit_smiles: str, bulk: dict | None = None) -> dict:
    """Polymer entry: bulk properties supplied by the caller plus descriptors of the repeat unit.

    `bulk` holds the values read from a polymer database (molar_mass_repeat_g_mol, density_g_cm3, Tg_C, Td_C,
    Tm_C, dielectric_constant, youngs_modulus_GPa); absent values stay empty.
    """
    props = {**monomer_descriptors(repeat_unit_smiles), **(bulk or {})}
    props.setdefault("molar_mass_repeat_g_mol", props.get("MolecularWeight"))
    return _entry(name, "polymers", props, morgan_fingerprint(repeat_unit_smiles))


# ---------------------------------------------------------------- proteins
def uniprot_sequence(name: str) -> dict:
    """Reviewed UniProt entry for a protein name, falling back to unreviewed entries."""
    for query in (f"{name} AND reviewed:true", name):
        payload = _get(D["uniprot_url"], {"query": query, "format": "json", "size": 1}, service="UniProt")
        results = (payload or {}).get("results", [])
        if results:
            hit = results[0]
            return {"accession": hit["primaryAccession"], "sequence": hit["sequence"]["value"],
                    "organism": hit.get("organism", {}).get("scientificName")}
    raise LookupError(f"UniProt has no entry for {name!r}")


def protein_properties(sequence: str) -> dict:
    """The 25 sequence-derived protein properties (Biopython ProteinAnalysis)."""
    _require("Bio", "bio")
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    cleaned = "".join(D["amino_acid_map"].get(aa, aa) for aa in sequence)
    analysis = ProteinAnalysis(cleaned)
    comp = analysis.amino_acids_percent
    share = lambda group: round(sum(comp.get(aa, 0) for aa in group), 4)   # noqa: E731
    helix, turn, sheet = analysis.secondary_structure_fraction()
    reduced, oxidised = analysis.molar_extinction_coefficient()
    flexibility = analysis.flexibility()
    return {
        "sequence_length": len(sequence), "molecular_weight_kDa": round(analysis.molecular_weight() / 1000, 2),
        "isoelectric_point": round(analysis.isoelectric_point(), 2), "aromaticity": round(analysis.aromaticity(), 4),
        "instability_index": round(analysis.instability_index(), 2), "gravy": round(analysis.gravy(), 4),
        "charge_at_pH7": round(analysis.charge_at_pH(7.0), 2), "charge_at_pH5": round(analysis.charge_at_pH(5.0), 2),
        "aromatic_fraction": share("FWY"), "aliphatic_fraction": share("AVLI"), "polar_fraction": share("STNQ"),
        "charged_fraction": share("KRDE"), "positive_fraction": share("KRH"), "negative_fraction": share("DE"),
        "helix_fraction": round(helix, 4), "turn_fraction": round(turn, 4), "sheet_fraction": round(sheet, 4),
        "cysteine_count": sequence.count("C"), "proline_count": sequence.count("P"),
        "glycine_fraction": round(comp.get("G", 0), 4),
        "extinction_coefficient_reduced": reduced, "extinction_coefficient_oxidized": oxidised,
        "average_flexibility": round(sum(flexibility) / len(flexibility), 4) if flexibility else 0.0,
        "tiny_fraction": share("ACGST"), "large_fraction": share("FIKLMRWY"),
    }


def esm_embedding(sequence: str) -> list[float]:
    """Mean-pooled ESM-2 embedding (320 dimensions) of a protein sequence."""
    _require("transformers", "bio")
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(D["esm_model"])
    model = AutoModel.from_pretrained(D["esm_model"]).eval()
    inputs = tokenizer(sequence, return_tensors="pt", truncation=True, max_length=D["esm_max_length"])
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
    return [float(v) for v in hidden.mean(dim=1).squeeze()]


def protein(name: str, sequence: str | None = None, embedding: bool = True) -> dict:
    """Protein entry: UniProt sequence (unless given), ProteinAnalysis properties and the ESM-2 embedding."""
    sequence = sequence or uniprot_sequence(name)["sequence"]
    fingerprint = esm_embedding(sequence) if embedding else []
    return _entry(name, "biomolecules", protein_properties(sequence), fingerprint)


# ---------------------------------------------------------------- nucleic acids
def parse_sequence(text: str) -> str:
    """Strip the 5'/3' markers and chemical modifications from a sequence string."""
    match = re.search(r"[53]['\u2032]-?(.+?)-?[53]['\u2032]", text)
    seq = match.group(1) if match else (text.split()[-1] if text.split() else text)
    seq = re.sub(r"NH2?-?|\(CH2\)\d+-?|SH-?|HS-?|HSC\d+-?|C\d+-?|AC\d+-?|-C\d+NH2|\u2082", "", seq)
    seq = seq.replace(" ", "").replace("-", "")
    return "".join(c for c in seq.upper() if c in "ATCGUN")


def melting_temperature(sequence: str) -> float:
    """Wallace rule below 14 bases, the GC formula above."""
    counts = Counter(sequence)
    a, t, c, g, u = (counts.get(x, 0) for x in "ATCGU")
    if len(sequence) < D["wallace_max_length"]:
        return 2 * (a + t + u) + 4 * (g + c)
    total = a + t + u + g + c
    return 64.9 + 41 * ((g + c) - 16.4) / total if total else 0.0


def free_energy(sequence: str) -> float:
    """Nearest-neighbour stacking free energy with the initiation term (kcal/mol)."""
    if len(sequence) < 2:
        return 0.0
    total = D["dg_initiation"]
    for i in range(len(sequence) - 1):
        dinuc = sequence[i:i + 2]
        for key, value in D["nn_params"].items():
            if dinuc in key or dinuc[::-1] in key:
                total += value
                break
    return total


def nucleic_properties(sequence: str) -> dict:
    """The 25 sequence statistics of a DNA or RNA strand."""
    seq = parse_sequence(sequence)
    counts = Counter(seq)
    a, c, g, t, u = (counts.get(x, 0) for x in "ACGTU")
    length = len(seq) or 1
    pyrimidines = c + t + u
    dinuc = Counter(seq[i:i + 2] for i in range(len(seq) - 1) if "N" not in seq[i:i + 2])
    total_dinuc = sum(dinuc.values()) or 1
    entropy = -sum((n / length) * math.log2(n / length) for n in counts.values() if n)
    runs, longest = 1, 1
    for i in range(1, len(seq)):
        runs = runs + 1 if seq[i] == seq[i - 1] else 1
        longest = max(longest, runs)
    props = {
        "length": len(seq), "gc_content": (g + c) / length, "at_content": (a + t + u) / length,
        "a_count": a, "c_count": c, "g_count": g, "t_count": t, "u_count": u,
        "purine_pyrimidine_ratio": (a + g) / pyrimidines if pyrimidines else 0.0,
        "tm_celsius": melting_temperature(seq), "delta_g_kcal_mol": free_energy(seq),
        "complexity": entropy / math.log2(4), "longest_homopolymer": longest if seq else 0,
        "cpg_count": seq.count("CG"),
        "gc_skew": (g - c) / (g + c + 1e-10), "at_skew": (a - t - u) / (a + t + u + 1e-10),
        "is_rna": 1 if u else 0,
    }
    for pair in ("CG", "GC", "AT", "TA", "GG", "CC", "AA", "TT"):
        props[f"dinuc_{pair}"] = dinuc.get(pair, 0) / total_dinuc
    return props


def dnabert_embedding(sequence: str) -> list[float]:
    """Mean-pooled DNABERT-S embedding reduced to 256 block means."""
    _require("transformers", "bio")
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    seq = parse_sequence(sequence).replace("U", "T")
    tokenizer = AutoTokenizer.from_pretrained(D["dnabert_model"], trust_remote_code=True)
    model = AutoModel.from_pretrained(D["dnabert_model"], trust_remote_code=True).eval()
    inputs = tokenizer(seq, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs)
    hidden = output[0] if isinstance(output, tuple) else output.last_hidden_state
    vector = hidden.mean(dim=1).squeeze().numpy()
    target = D["dnabert_dim"]
    if len(vector) >= target:
        step = len(vector) // target
        vector = np.array([vector[i * step:(i + 1) * step].mean() for i in range(target)])
    else:
        vector = np.pad(vector, (0, target - len(vector)))
    return [float(v) for v in vector[:target]]


def nucleic_acid(sequence: str, name: str | None = None, embedding: bool = True) -> dict:
    """DNA or RNA entry: sequence statistics plus the DNABERT-S embedding."""
    fingerprint = dnabert_embedding(sequence) if embedding else []
    return _entry(name or parse_sequence(sequence), "nucleic_acids", nucleic_properties(sequence), fingerprint)


def describe(name: str, substance_type: str, **kw) -> dict:
    """Dispatch to the lookup of one substance type."""
    if substance_type in ("molecules", "molecule"):
        return molecule(name, **kw)
    if substance_type == "inorganic":
        return inorganic(name)
    if substance_type in ("polymers", "polymer"):
        return polymer(name, **kw)
    if substance_type in ("biomolecules", "protein"):
        return protein(name, **kw)
    if substance_type in ("nucleic_acids", "dna", "rna"):
        return nucleic_acid(name, **kw)
    raise ValueError(f"unknown substance type {substance_type!r}; choose from {tuple(config.MACRO_KEYS)}")
