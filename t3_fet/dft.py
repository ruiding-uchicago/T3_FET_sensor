"""Host-guest configurations for the DFT check of screened probes (`config.DFT`, references/translation.md).

For one probe (host) and one target (guest) the generator builds three families of starting structures:
vertical insertion along the host cavity axis at nine depths in two orientations, surface-lying structures on
both faces at four rotations, and six side-binding azimuths - 32 structures per pair. The cavity axis is the
smallest principal axis of the host ring atoms; the guest axis is its largest principal axis.

    host = dft.read_pdb("probe.pdb"); guest = dft.read_poscar("PFOS.vasp")
    configs = dft.configurations(host, guest)             # {"insert_d+0_mA": (elements, coords), ...}
    dft.write_poscar("insert_d+0_mA.vasp", *configs["insert_d+0_mA"])
    dft.binding_energy(e_complex, e_host, e_guest)        # kcal/mol
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config

D = config.DFT


# ---------------------------------------------------------------- structure files
def _element(symbol: str) -> str:
    symbol = symbol.strip()
    return symbol.upper() if len(symbol) == 1 else symbol[0].upper() + symbol[1:].lower()


def read_pdb(path) -> dict:
    """{"elements", "coords", "names"} from the ATOM / HETATM lines of a PDB file."""
    elements, coords, names = [], [], []
    for line in Path(path).expanduser().read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            parts = line.split()
            coords.append([float(parts[5]), float(parts[6]), float(parts[7])])
            elements.append(_element(parts[-1]))
            names.append(parts[2])
    if not coords:
        raise ValueError(f"no atoms found in {path}")
    return {"elements": elements, "coords": np.array(coords), "names": names}


def read_poscar(path) -> dict:
    """{"elements", "coords"} from a VASP POSCAR with Cartesian coordinates."""
    lines = Path(path).expanduser().read_text().splitlines()
    symbols = lines[5].split()
    counts = [int(c) for c in lines[6].split()]
    elements, coords, idx = [], [], 8
    for symbol, count in zip(symbols, counts):
        for _ in range(count):
            coords.append([float(v) for v in lines[idx].split()[:3]])
            elements.append(_element(symbol))
            idx += 1
    return {"elements": elements, "coords": np.array(coords), "names": list(elements)}


def write_poscar(path, elements: list[str], coords: np.ndarray, box: float | None = None):
    """Write one structure as a POSCAR in a cubic box, atoms grouped by element."""
    box = D["box"] if box is None else box
    unique = sorted(set(elements))
    ordered = [c for symbol in unique for c, e in zip(coords, elements) if e == symbol]
    counts = [sum(1 for e in elements if e == symbol) for symbol in unique]
    lines = [" ".join(unique), " 1.0000000000000000"]
    for axis in range(3):
        row = [0.0, 0.0, 0.0]
        row[axis] = box
        lines.append("   " + "   ".join(f"{v:.16f}" for v in row))
    lines += [" " + "  ".join(unique), " " + "  ".join(str(c) for c in counts), "Cartesian"]
    lines += [" " + " ".join(f"{v:.16f}" for v in point) for point in ordered]
    Path(path).expanduser().write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- geometry
def principal_axes(points: np.ndarray) -> np.ndarray:
    """Eigenvectors of the coordinate covariance, ascending in variance."""
    centred = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(centred.T))
    return vectors


def cavity_frame(host: dict, ring_atoms: list[str] | None = None) -> dict:
    """Cavity centre, normal (smallest principal axis of the ring) and two perpendicular directions."""
    coords = host["coords"]
    if ring_atoms:
        selected = np.array([c for c, n in zip(coords, host["names"]) if n in ring_atoms])
        if len(selected) < 3:
            raise ValueError("fewer than three ring atoms matched the given names")
    else:
        selected = coords
    centre = selected.mean(axis=0)
    normal = principal_axes(selected)[:, 0]
    if normal[2] < 0:
        normal = -normal
    perp1 = np.cross(normal, [0, 0, 1])
    if np.linalg.norm(perp1) < 0.1:
        perp1 = np.cross(normal, [0, 1, 0])
    perp1 = perp1 / np.linalg.norm(perp1)
    return {"centre": centre, "normal": normal, "perp1": perp1, "perp2": np.cross(normal, perp1)}


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix about `axis` by `angle` radians."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    cross = np.cross(source, target)
    if np.linalg.norm(cross) <= 1e-3:
        return np.eye(3)
    return rotation(cross, float(np.arccos(np.clip(np.dot(source, target), -1, 1))))


def configurations(host: dict, guest: dict, ring_atoms: list[str] | None = None, depths: list[int] | None = None,
                   rotations: list[int] | None = None, angles: list[int] | None = None,
                   box: float | None = None) -> dict[str, tuple[list[str], np.ndarray]]:
    """Every starting structure of one host-guest pair, keyed by its configuration name."""
    box = D["box"] if box is None else box
    depths = D["insert_depths"] if depths is None else depths
    rotations = D["lying_rotations"] if rotations is None else rotations
    angles = D["side_angles"] if angles is None else angles
    frame = cavity_frame(host, ring_atoms)
    centre = np.full(3, box / 2)
    host_coords = host["coords"] - frame["centre"]
    host_final = host_coords + centre
    normal, perp1, perp2 = frame["normal"], frame["perp1"], frame["perp2"]
    along = host_coords @ normal
    top, bottom = along.max(), along.min()

    guest_coords = guest["coords"] - guest["coords"].mean(axis=0)
    guest_axis = principal_axes(guest_coords)[:, 2]
    elements = host["elements"] + guest["elements"]
    out = {}

    aligned = (_align(guest_axis, normal) @ guest_coords.T).T
    for mode in ("mA", "mB"):
        placed = aligned if mode == "mA" else (rotation(perp1, np.pi) @ aligned.T).T
        for depth in depths:
            name = f"insert_d{depth:+d}_{mode}" if depth else f"insert_d0_{mode}"
            coords = np.vstack([host_final, placed + centre + normal * depth])
            out[name] = (elements, coords)

    flat = (_align(guest_axis, perp1) @ guest_coords.T).T
    for face in ("upper", "lower"):
        for angle in rotations:
            placed = (rotation(normal, np.radians(angle)) @ flat.T).T
            reach = placed @ normal
            offset = (top - reach.min() + D["gap"]) if face == "upper" else (bottom - reach.max() - D["gap"])
            out[f"lying_{face}_r{angle}"] = (elements, np.vstack([host_final, placed + centre + normal * offset]))

    for angle in angles:
        radians = np.radians(angle)
        direction = np.cos(radians) * perp1 + np.sin(radians) * perp2
        placed = (_align(guest_axis, -direction) @ guest_coords.T).T
        offset = (host_coords @ direction).max() - (placed @ direction).min() + D["gap"]
        out[f"side_a{angle}"] = (elements, np.vstack([host_final, placed + centre + direction * offset]))
    return out


def write_configurations(directory, host: dict, guest: dict, **kw) -> list[str]:
    """Write every configuration of a pair as a POSCAR; returns the file names."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (elements, coords) in configurations(host, guest, **kw).items():
        path = directory / f"{name}.vasp"
        write_poscar(path, elements, coords, kw.get("box"))
        written.append(path.name)
    return written


# ---------------------------------------------------------------- energetics
def binding_energy(complex_hartree: float, host_hartree: float, guest_hartree: float) -> float:
    """dE_bind = E(complex) - E(host) - E(guest), converted to kcal/mol."""
    return (complex_hartree - host_hartree - guest_hartree) * D["hartree_kcal"]


def lowest(energies: dict[str, float]) -> tuple[str, float]:
    """Configuration with the lowest single-point energy."""
    name = min(energies, key=energies.get)
    return name, energies[name]


def selectivity(target_energy: float, interferent_energy: float) -> float:
    """ddE = dE(target) - dE(interferent); a negative value favours the target."""
    return target_energy - interferent_energy


def protocol() -> dict:
    """The levels of theory used for the published calculations."""
    return {"pre_optimisation": D["pre_opt"], "optimisation": D["opt"], "single_point": D["single_point"],
            "esp_and_cdd": D["esp_cdd"], "anion_charge": D["anion_charge"],
            "configurations_per_pair": len(D["insert_depths"]) * 2 + len(D["lying_rotations"]) * 2
            + len(D["side_angles"])}
