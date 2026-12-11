"""Benchmark orb-v3 (with/without O-O correction) on CCSD(T)/CBS water clusters.

38 water clusters from (H2O)2 to (H2O)10, reference binding energies from
Smith et al. (BEGDB database).

Usage:
    python examples/water_cluster_benchmark.py --structures-dir structures/
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.io import read

from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.calculator import ORBCalculator

EV_TO_KCAL = 23.0605

# CCSD(T)/CBS binding energies in kcal/mol
REFERENCE = {
    "4179_water2Cs": -5.03,
    "4180_water3UUD": -15.70,
    "4181_water3UUU": -15.09,
    "4182_water4S4": -27.43,
    "4183_water4Ci": -26.58,
    "4184_water4Py": -23.88,
    "4185_water5CYC": -36.31,
    "4186_water5CAA": -33.95,
    "4187_water5CAB": -34.47,
    "4188_water5CAC": -34.45,
    "4189_water5FRA": -30.43,
    "4190_water5FRB": -30.36,
    "4191_water5FRC": -28.74,
    "4192_water6BAG": -44.28,
    "4193_water6BK1": -44.85,
    "4194_water6BK2": -44.78,
    "4195_water6CA": -45.81,
    "4196_water6CB1": -44.80,
    "4197_water6CB2": -44.59,
    "4198_water6CC": -43.56,
    "4199_water6PR": -46.16,
    "4200_water7PR3": -56.82,
    "4201_water7BI2": -56.92,
    "4202_water7BI1": -56.89,
    "4203_water7PR1": -57.52,
    "4204_water7CH3": -52.96,
    "4205_water7CH2": -53.22,
    "4206_water7CA2": -57.44,
    "4207_water7HM1": -55.31,
    "4208_water7CA1": -57.37,
    "4209_water7PR2": -56.87,
    "4210_water7CH1": -53.25,
    "4211_water8D2d": -72.55,
    "4212_water8S4": -72.56,
    "4213_water9D2dDD": -81.70,
    "4214_water9S4DA": -81.46,
    "4215_water10PP1": -92.89,
    "4216_water10PP2": -92.89,
}


def make_monomer():
    """Create a single gas-phase water molecule (TIP3P-like geometry)."""
    r_OH = 0.9572
    theta = np.radians(104.52)
    pos = [
        [0, 0, 0],
        [r_OH * np.sin(theta / 2), r_OH * np.cos(theta / 2), 0],
        [-r_OH * np.sin(theta / 2), r_OH * np.cos(theta / 2), 0],
    ]
    atoms = Atoms("OHH", positions=pos, pbc=False)
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    return atoms


def oo_correction_energy(atoms: Atoms, C6: float, r_inner: float, r_outer: float) -> float:
    """Compute O-O C6/r^6 repulsive correction energy for a cluster (no PBC).

    Returns energy in eV.
    """
    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    o_indices = [i for i, s in enumerate(symbols) if s == "O"]
    n_O = len(o_indices)

    if n_O < 2:
        return 0.0

    energy = 0.0
    for i in range(n_O):
        for j in range(i + 1, n_O):
            r_vec = positions[o_indices[j]] - positions[o_indices[i]]
            r = np.linalg.norm(r_vec)
            if r <= r_inner or r >= r_outer:
                # Zero correction below r_inner and above r_outer
                continue
            # Smooth switch-on from r_inner, switch-off at r_outer
            raw = C6 / r**6
            t = (r - r_inner) / (r_outer - r_inner)
            switch = 1.0 - 3 * t**2 + 2 * t**3
            energy += raw * switch

    return energy


def run_benchmark(
    structures_dir: str,
    device: str = "cuda",
    C6: float = 35.0,
    r_inner: float = 5.0,
    r_outer: float = 12.0,
):
    """Run water cluster benchmark with and without O-O correction."""
    structs_path = Path(structures_dir)
    xyz_files = sorted(structs_path.glob("*.xyz"))
    assert len(xyz_files) == 38, f"Expected 38 XYZ files, found {len(xyz_files)}"

    # Load model
    print(f"Loading orb-v3-conservative-omol on {device}...")
    orbff, adapter = pretrained.orb_v3_conservative_omol(device=device, compile=False)
    calc = ORBCalculator(orbff, adapter, device=device)

    # Monomer energy
    mono = make_monomer()
    mono.calc = calc
    e_mono = mono.get_potential_energy()
    print(f"Monomer energy: {e_mono:.6f} eV")

    # O-O correction on monomer (should be 0 — only 1 oxygen)
    e_mono_oo = oo_correction_energy(mono, C6, r_inner, r_outer)
    print(f"Monomer O-O correction: {e_mono_oo:.6f} eV")

    # Benchmark
    results_plain = []
    results_corrected = []
    n_waters_list = []

    print(f"\n{'Name':25s} {'n':>2s} {'BE_orb':>8s} {'BE_corr':>8s} {'Ref':>8s} {'Err_orb':>8s} {'Err_corr':>8s}")
    print("-" * 85)

    for xyz in xyz_files:
        name = xyz.stem
        ref = REFERENCE.get(name)
        if ref is None:
            print(f"WARNING: no reference for {name}, skipping")
            continue

        atoms = read(str(xyz))
        atoms.info["charge"] = 0
        atoms.info["spin"] = 1
        atoms.pbc = False
        atoms.calc = calc

        n_waters = sum(1 for s in atoms.symbols if s == "O")
        e_cluster = atoms.get_potential_energy()

        # Plain binding energy
        be_plain = (e_cluster - n_waters * e_mono) * EV_TO_KCAL

        # O-O correction
        e_oo = oo_correction_energy(atoms, C6, r_inner, r_outer)
        be_corrected = ((e_cluster + e_oo) - n_waters * (e_mono + e_mono_oo)) * EV_TO_KCAL

        err_plain = be_plain - ref
        err_corrected = be_corrected - ref

        results_plain.append(err_plain)
        results_corrected.append(err_corrected)
        n_waters_list.append(n_waters)

        print(f"{name:25s} n={n_waters:2d} {be_plain:8.2f} {be_corrected:8.2f} {ref:8.2f} {err_plain:+8.2f} {err_corrected:+8.2f}")

    # Summary stats
    results_plain = np.array(results_plain)
    results_corrected = np.array(results_corrected)

    print("\n" + "=" * 85)
    print(f"{'Metric':20s} {'Plain ORB':>12s} {'ORB + O-O corr':>14s}")
    print("-" * 50)
    print(f"{'MAE (kcal/mol)':20s} {np.mean(np.abs(results_plain)):12.2f} {np.mean(np.abs(results_corrected)):14.2f}")
    print(f"{'RMSE (kcal/mol)':20s} {np.sqrt(np.mean(results_plain**2)):12.2f} {np.sqrt(np.mean(results_corrected**2)):14.2f}")
    print(f"{'ME (kcal/mol)':20s} {np.mean(results_plain):12.2f} {np.mean(results_corrected):14.2f}")
    print(f"{'Max error':20s} {np.max(np.abs(results_plain)):12.2f} {np.max(np.abs(results_corrected)):14.2f}")
    print(f"{'Max err/water':20s} {'':12s} {'':14s}")

    # Per-water errors — track n_waters alongside results
    print(f"\nPer-cluster-size breakdown:")
    for n in sorted(set(range(2, 11))):
        mask = [i for i, nw in enumerate(n_waters_list) if nw == n]
        if mask:
            errs_p = results_plain[mask]
            errs_c = results_corrected[mask]
            print(f"  (H2O){n:2d}: MAE plain={np.mean(np.abs(errs_p)):.2f}, MAE corr={np.mean(np.abs(errs_c)):.2f} kcal/mol ({len(mask)} clusters)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--structures-dir", type=str, default="structures/")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--C6", type=float, default=35.0, help="C6 coefficient in eV*A^6")
    parser.add_argument("--r-inner", type=float, default=5.0, help="Inner cutoff in A")
    parser.add_argument("--r-outer", type=float, default=12.0, help="Outer cutoff in A")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_benchmark(args.structures_dir, device=device, C6=args.C6, r_inner=args.r_inner, r_outer=args.r_outer)
