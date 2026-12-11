"""MD simulation of superconducting palladium hydride (PdH) with an OMat ORB model.

Background
----------
PdH_x is a conventional (phonon-mediated) superconductor. The superconducting
beta-phase appears at high hydrogen loading (x close to 1), with Tc up to ~9 K.
It famously shows an *inverse* isotope effect (PdD has a higher Tc than PdH).

Structure: rock-salt / B1 type, space group Fm-3m (#225).
    - Pd occupies an FCC sublattice
    - H fills the octahedral interstitial sites
The cubic conventional cell holds 4 formula units (Pd4H4). The lattice constant
of the fully loaded beta-phase is a ~= 4.02-4.09 A (it expands with H content;
pure Pd metal is a ~= 3.89 A). We use a = 4.09 A here for stoichiometric PdH.

Caveat
------
Superconductivity is an electronic phenomenon. A classical MD run with an ORB
forcefield does NOT capture the superconducting state. What this script *does*
give you is the lattice dynamics / thermal stability / phonon-scale behaviour of
the hydride structure, which is the part an interatomic potential can describe.

Run on GPU for anything beyond a quick demo. On CPU keep the supercell and step
count small.
"""

import argparse
import torch
from ase.build import bulk
from ase.io import write
from ase import units
from ase.md import MDLogger
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.calculator import ORBCalculator


def setup_device(device_id=None):
    if device_id is not None:
        device = torch.device(device_id)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device


def build_pdh(a=4.09, supercell=(2, 2, 2)):
    """Build a PdH rock-salt supercell (superconducting beta-phase composition)."""
    conv = bulk("PdH", "rocksalt", a=a, cubic=True)  # cubic conventional cell, Pd4H4
    atoms = conv * supercell
    atoms.set_pbc(True)
    print(
        f"Built PdH rock-salt: a={a} A, supercell={supercell}, "
        f"{len(atoms)} atoms ({atoms.get_chemical_formula()})"
    )
    return atoms


def run_md(
    a=4.09,
    supercell=(2, 2, 2),
    temperature_K=300.0,
    timestep_fs=1.0,
    friction_per_fs=0.01,
    total_steps=200,
    traj_interval=10,
    log_interval=1,
    model_name="orb_v3_conservative_inf_omat",
    output_traj="pdh_md.xyz",
    output_log="pdh_md.log",
    device_id=None,
    compile=False,
):
    device = setup_device(device_id)

    atoms = build_pdh(a=a, supercell=supercell)

    # Conservative (energy-conserving) OMat model -> good for dynamics.
    orbff, atoms_adapter = getattr(pretrained, model_name)(
        device=device, compile=compile
    )
    atoms.calc = ORBCalculator(orbff, atoms_adapter=atoms_adapter, device=device)

    # Initialise velocities and remove net drift.
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)
    Stationary(atoms)

    dyn = Langevin(
        atoms,
        timestep=timestep_fs * units.fs,
        temperature_K=temperature_K,
        friction=friction_per_fs / units.fs,
    )

    # Fresh trajectory file each run.
    open(output_traj, "w").close()
    dyn.attach(lambda: write(output_traj, atoms, append=True), interval=traj_interval)
    dyn.attach(
        MDLogger(dyn, atoms, output_log, header=True, stress=False, peratom=True),
        interval=log_interval,
    )

    print(
        f"Running {total_steps} steps at {temperature_K} K "
        f"(dt={timestep_fs} fs) with {model_name}..."
    )
    dyn.run(total_steps)
    print(f"Done. Trajectory -> {output_traj}, log -> {output_log}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=float, default=4.09, help="lattice constant (A)")
    p.add_argument(
        "--supercell", type=int, nargs=3, default=[2, 2, 2],
        help="supercell replication of the cubic conventional cell",
    )
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--timestep", type=float, default=1.0, help="fs")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--traj-interval", type=int, default=10)
    p.add_argument("--model", type=str, default="orb_v3_conservative_inf_omat")
    p.add_argument("--device", type=str, default=None, help="e.g. cuda, cpu")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    run_md(
        a=args.a,
        supercell=tuple(args.supercell),
        temperature_K=args.temperature,
        timestep_fs=args.timestep,
        total_steps=args.steps,
        traj_interval=args.traj_interval,
        model_name=args.model,
        device_id=args.device,
        compile=args.compile,
    )


if __name__ == "__main__":
    main()
