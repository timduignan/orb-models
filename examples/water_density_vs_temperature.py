"""Water density vs temperature using TorchSim NPT + O-O repulsive correction.

Runs parallel NPT simulations of 96-water boxes at 8 temperatures
(-20, -10, 0, 4, 10, 20, 50, 100 °C) using the orb-v3-conservative-omol model.
An O-O repulsive pair correction prevents unphysical water clustering.

Usage:
    python examples/water_density_vs_temperature.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch_sim as ts
from torch_sim.models.interface import ModelInterface
from torch_sim.units import MetalUnits

from ase import Atoms
from ase.data import atomic_masses, atomic_numbers

from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel


# ---------------------------------------------------------------------------
# O-O repulsive pair correction
# ---------------------------------------------------------------------------

class OOPairCorrection(torch.nn.Module):
    """Repulsive C6/r^6 correction between oxygen atoms, active between r_inner and r_outer.

    Uses TorchSim's neighbor list (alchemiops/vesin) for robust PBC handling.
    """

    def __init__(self, C6: float = 35.0, r_inner: float = 5.0, r_outer: float = 12.0):
        super().__init__()
        self.C6 = C6
        self.r_inner = r_inner
        self.r_outer = r_outer

    def forward(self, state: ts.SimState) -> dict[str, torch.Tensor]:
        """Compute O-O correction energy, forces, and stress (virial)."""
        from torch_sim.neighbors import torchsim_nl

        device = state.positions.device
        dtype = state.positions.dtype
        n_systems = state.n_systems

        # Build neighbor list with r_outer cutoff over ALL atoms
        cutoff = torch.tensor(self.r_outer, dtype=dtype, device=device)
        pbc = state.pbc if state.pbc.dim() > 1 else state.pbc.unsqueeze(0).expand(n_systems, -1)
        mapping, sys_mapping, shifts_idx = torchsim_nl(
            positions=state.positions,
            cell=state.cell,
            pbc=pbc,
            cutoff=cutoff,
            system_idx=state.system_idx,
        )
        # mapping: [2, n_pairs], includes both (i,j) and (j,i)
        idx_i, idx_j = mapping[0], mapping[1]

        # Filter to O-O pairs only, and keep only i < j to avoid double counting
        is_O_i = state.atomic_numbers[idx_i] == 8
        is_O_j = state.atomic_numbers[idx_j] == 8
        is_oo = is_O_i & is_O_j
        unique_pair = idx_i < idx_j  # avoid double counting
        pair_mask = is_oo & unique_pair

        idx_i = idx_i[pair_mask]
        idx_j = idx_j[pair_mask]
        pair_sys = sys_mapping[pair_mask]
        pair_shifts = shifts_idx[pair_mask]  # (n_pairs, 3) integer shifts

        # Compute displacement vectors with PBC shifts
        # TorchSim cell is column-vector convention: real_shift = cell @ shift_vec
        r_vec = state.positions[idx_j] - state.positions[idx_i]
        for s in range(n_systems):
            s_mask = pair_sys == s
            if s_mask.any():
                # cell[s] has columns as lattice vectors, shift is integer
                r_vec[s_mask] += (pair_shifts[s_mask].to(dtype) @ state.cell[s].T)

        r = torch.linalg.norm(r_vec, dim=-1)

        # Hard window: only active between r_inner and r_outer
        active = (r >= self.r_inner) & (r < self.r_outer)

        # V(r) = C6 / r^6 within the window
        r_safe = torch.clamp(r, min=0.5)
        V = torch.where(active, self.C6 / r_safe**6, torch.zeros_like(r))
        dVdr = torch.where(active, -6.0 * self.C6 / r_safe**7, torch.zeros_like(r))

        # Energy per system
        total_energy = torch.zeros(n_systems, dtype=dtype, device=device)
        total_energy.scatter_add_(0, pair_sys, V)

        # Forces: f_ij = dV/dr * r_hat (force on i from j)
        r_hat = r_vec / r_safe.unsqueeze(-1)
        f_ij = dVdr.unsqueeze(-1) * r_hat

        total_forces = torch.zeros_like(state.positions)
        total_forces.index_add_(0, idx_i, f_ij)
        total_forces.index_add_(0, idx_j, -f_ij)

        # Virial stress per system: sigma = (1/V) * sum f_ij ⊗ r_ij
        total_stress = torch.zeros(n_systems, 3, 3, dtype=dtype, device=device)
        virial_per_pair = torch.einsum("pa,pb->pab", f_ij, r_vec)  # (n_pairs, 3, 3)
        for s in range(n_systems):
            s_mask = pair_sys == s
            if s_mask.any():
                vol = torch.abs(torch.linalg.det(state.cell[s]))
                total_stress[s] = virial_per_pair[s_mask].sum(dim=0) / vol

        return {
            "energy": total_energy,
            "forces": total_forces,
            "stress": total_stress,
        }


# ---------------------------------------------------------------------------
# Composite model: Orb + O-O correction
# ---------------------------------------------------------------------------

class NegateStressWrapper(ModelInterface):
    """Wraps any model and negates its stress output.

    Orb computes stress = dE/d(displacement)/V (compressive = negative),
    but TorchSim NPT expects the virial convention (compressive = positive).
    """

    def __init__(self, model: ModelInterface):
        super().__init__()
        self.model = model
        self._device = model._device
        self._dtype = model._dtype
        self._compute_stress = True
        self._compute_forces = True

    def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
        results = self.model(state, **kwargs)
        if "stress" in results:
            results["stress"] = -results["stress"]
        return results


class OrbWithOOModel(ModelInterface):
    """Wraps OrbTorchSimModel and adds the O-O repulsive pair correction."""

    def __init__(
        self,
        orb_model: OrbTorchSimModel,
        oo_correction: OOPairCorrection,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.orb_model = orb_model
        self.oo_correction = oo_correction
        self._device = device
        self._dtype = dtype
        self._compute_stress = True
        self._compute_forces = True

    def forward(self, state: ts.SimState, **kwargs) -> dict[str, torch.Tensor]:
        orb_results = self.orb_model(state, **kwargs)
        oo_results = self.oo_correction(state)

        results = {
            "energy": orb_results["energy"] + oo_results["energy"],
            "forces": orb_results["forces"] + oo_results["forces"],
        }
        if "stress" in orb_results:
            # Negate Orb stress: Orb computes stress = dE/d(displacement)/V
            # but TorchSim NPT expects stress = -dE/d(strain)/V (virial convention)
            results["stress"] = -orb_results["stress"] + oo_results["stress"]

        return results


# ---------------------------------------------------------------------------
# Water box creation
# ---------------------------------------------------------------------------

def create_water_box(n_waters: int = 64, target_density: float = 1.0) -> Atoms:
    """Create a cubic box of water molecules.

    Args:
        n_waters: Number of water molecules.
        target_density: Target density in g/cm^3.

    Returns:
        ASE Atoms object with PBC.
    """
    # Water geometry (TIP3P-like)
    oh_dist = 0.9572  # Angstrom
    hoh_angle = 104.52  # degrees
    angle_rad = np.radians(hoh_angle / 2)

    # Compute box size from target density
    mass_per_water = 2 * atomic_masses[1] + atomic_masses[8]  # amu
    total_mass_amu = n_waters * mass_per_water
    total_mass_g = total_mass_amu * 1.66054e-24  # grams
    volume_cm3 = total_mass_g / target_density
    volume_A3 = volume_cm3 * 1e24
    box_length = volume_A3 ** (1.0 / 3.0)

    # Place waters on a grid
    n_per_side = int(np.ceil(n_waters ** (1.0 / 3.0)))
    spacing = box_length / n_per_side

    positions = []
    symbols = []
    count = 0

    rng = np.random.default_rng(42)

    for ix in range(n_per_side):
        for iy in range(n_per_side):
            for iz in range(n_per_side):
                if count >= n_waters:
                    break
                # Oxygen position at grid point (with small random displacement)
                center = np.array([ix, iy, iz]) * spacing + spacing / 2
                center += rng.uniform(-0.3, 0.3, size=3)

                # Random rotation for the water molecule
                theta = rng.uniform(0, 2 * np.pi)
                phi = rng.uniform(0, np.pi)
                psi = rng.uniform(0, 2 * np.pi)

                # Rotation matrix (ZYZ Euler angles)
                c1, s1 = np.cos(theta), np.sin(theta)
                c2, s2 = np.cos(phi), np.sin(phi)
                c3, s3 = np.cos(psi), np.sin(psi)
                R = np.array([
                    [c1*c2*c3 - s1*s3, -c1*c2*s3 - s1*c3, c1*s2],
                    [s1*c2*c3 + c1*s3, -s1*c2*s3 + c1*c3, s1*s2],
                    [-s2*c3, s2*s3, c2],
                ])

                # Water in local frame: O at origin, H's symmetric
                h1_local = np.array([oh_dist * np.sin(angle_rad), oh_dist * np.cos(angle_rad), 0.0])
                h2_local = np.array([-oh_dist * np.sin(angle_rad), oh_dist * np.cos(angle_rad), 0.0])

                h1 = center + R @ h1_local
                h2 = center + R @ h2_local

                positions.extend([center, h1, h2])
                symbols.extend(["O", "H", "H"])
                count += 1
            if count >= n_waters:
                break
        if count >= n_waters:
            break

    atoms = Atoms(
        symbols=symbols,
        positions=positions,
        cell=[box_length, box_length, box_length],
        pbc=True,
    )

    # Wrap positions into the box
    atoms.wrap()

    # Set charge and spin for OrbMol
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1

    return atoms


# ---------------------------------------------------------------------------
# NPT simulation with batched per-system temperatures
# ---------------------------------------------------------------------------

def run_npt_batch(
    model: ModelInterface,
    atoms_list: list[Atoms],
    temperatures_K: list[float],
    n_waters: int,
    timestep_fs: float = 0.5,
    n_steps: int = 600_000,
    save_every: int = 1000,
    print_every: int = 1000,
    pressure_bar: float = 1.01325,
    barostat_tau_fs: float = 1000.0,
    output_dir: str = "water_npt_output",
    device: torch.device = torch.device("cpu"),
) -> list[Path]:
    """Run batched NPT simulation. Saves full trajectory — decide equilibration cutoff later.

    Returns list of trajectory file paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    dtype = torch.float32

    # Convert units
    unit_time = MetalUnits.time.value
    unit_temp = MetalUnits.temperature.value
    unit_pressure = MetalUnits.pressure.value

    dt = torch.tensor(timestep_fs * unit_time, dtype=dtype, device=device)
    kT = torch.tensor(
        [T * unit_temp for T in temperatures_K], dtype=dtype, device=device
    )
    ext_pressure = torch.tensor(pressure_bar * unit_pressure, dtype=dtype, device=device)

    # Barostat time constant — the default in TorchSim (1/(1000*dt)) is far too small
    # when dt is in internal units, causing cell mass ~ 1e-10 and explosive instability.
    # A 1 ps barostat period is standard for water NPT.
    b_tau = torch.tensor(barostat_tau_fs * unit_time, dtype=dtype, device=device)

    # Create batched SimState
    state = ts.io.atoms_to_state(atoms_list, device=device, dtype=dtype)

    n_systems = state.n_systems
    print(f"Batched {n_systems} systems, {state.n_atoms} total atoms")

    # Precompute mass for density reporting
    mass_per_water = 2 * atomic_masses[1] + atomic_masses[8]
    total_mass_g = n_waters * mass_per_water * 1.66054e-24

    # --- Single NPT run, save everything ---
    print(f"NPT: {n_steps} steps ({n_steps * timestep_fs / 1000:.1f} ps)")
    npt_state = ts.npt_langevin_init(
        state, model, kT=kT, dt=dt, b_tau=b_tau, seed=42,
    )

    traj_files = [output_path / f"water_T{T:.0f}K.h5" for T in temperatures_K]
    reporter = ts.TrajectoryReporter(
        filenames=[str(f) for f in traj_files],
        state_frequency=save_every,
    )

    for step in range(1, n_steps + 1):
        npt_state = ts.npt_langevin_step(
            npt_state, model, dt=dt, kT=kT, external_pressure=ext_pressure,
        )
        reporter.report(npt_state, step, model=model)
        if step % print_every == 0:
            volumes = torch.abs(torch.linalg.det(npt_state.cell))
            densities = total_mass_g / (volumes.cpu().numpy() * 1e-24)
            t_ps = step * timestep_fs / 1000
            vol_str = " ".join(f"{v:.1f}" for v in volumes.cpu().numpy())
            rho_str = " ".join(f"{d:.3f}" for d in densities)
            print(f"  {t_ps:>7.1f} ps | V: [{vol_str}] | rho: [{rho_str}]")

    reporter.finish()
    print(f"Trajectories saved to {output_path}/")

    return traj_files


# ---------------------------------------------------------------------------
# Density analysis
# ---------------------------------------------------------------------------

def analyze_density(
    traj_files: list[Path],
    temperatures_K: list[float],
    n_waters: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read trajectory files and compute density at each temperature.

    Returns:
        temperatures_C, densities (g/cm^3), density_std
    """
    mass_per_water = 2 * atomic_masses[1] + atomic_masses[8]  # amu
    total_mass_amu = n_waters * mass_per_water
    total_mass_g = total_mass_amu * 1.66054e-24  # grams

    temperatures_C = np.array(temperatures_K) - 273.15
    densities = []
    density_stds = []

    for i, traj_file in enumerate(traj_files):
        with ts.TorchSimTrajectory(str(traj_file), mode="r") as traj:
            n_frames = len(traj)
            volumes = []
            for frame_idx in range(n_frames):
                frame_state = traj.get_state(frame=frame_idx)
                # Cell is column vector convention: volume = |det(cell)|
                vol = abs(torch.linalg.det(frame_state.cell[0]).item())
                volumes.append(vol)

            volumes = np.array(volumes)  # in Å³
            volumes_cm3 = volumes * 1e-24
            frame_densities = total_mass_g / volumes_cm3

            densities.append(np.mean(frame_densities))
            density_stds.append(np.std(frame_densities) / np.sqrt(len(frame_densities)))

        print(f"  T={temperatures_C[i]:>6.1f} °C: "
              f"density={densities[-1]:.4f} ± {density_stds[-1]:.4f} g/cm³ "
              f"({n_frames} frames)")

    return temperatures_C, np.array(densities), np.array(density_stds)


def plot_density(
    temperatures_C: np.ndarray,
    densities: np.ndarray,
    density_stds: np.ndarray,
    output_file: str = "water_density_vs_temperature.png",
):
    """Plot density vs temperature with error bars."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        temperatures_C, densities, yerr=density_stds,
        fmt="o-", capsize=4, markersize=8, linewidth=2, color="#2563EB",
        label="Orb-v3 + O-O correction (NPT)",
    )

    # Experimental reference: approximate water density curve
    T_exp = np.array([-20, -10, 0, 4, 10, 20, 50, 100])
    rho_exp = np.array([0.9935, 0.9982, 0.9998, 1.0000, 0.9997, 0.9982, 0.9881, 0.9584])
    ax.plot(T_exp, rho_exp, "s--", color="#DC2626", markersize=6, linewidth=1.5,
            label="Experiment (approx.)")

    ax.set_xlabel("Temperature (°C)", fontsize=13)
    ax.set_ylabel("Density (g/cm³)", fontsize=13)
    ax.set_title("Water Density vs Temperature — Orb-v3 NPT Simulation", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-30, 110)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved to {output_file}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Water density vs temperature with TorchSim NPT")
    parser.add_argument("--n-waters", type=int, default=96, help="Number of water molecules per box")
    parser.add_argument("--n-steps", type=int, default=600_000, help="Total NPT steps")
    parser.add_argument("--timestep", type=float, default=0.5, help="Timestep in fs")
    parser.add_argument("--save-every", type=int, default=1000, help="Save trajectory every N steps")
    parser.add_argument("--print-every", type=int, default=1000, help="Print density every N steps")
    parser.add_argument("--output-dir", type=str, default="water_npt_output", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--compile", action="store_true", default=False, help="Compile the model")
    parser.add_argument("--barostat-tau", type=float, default=1000.0,
                        help="Barostat time constant in fs (default: 1000 = 1 ps)")
    parser.add_argument("--no-oo-correction", action="store_true", help="Disable O-O correction")
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Temperatures: -20, -10, 0, 4, 10, 20, 50, 100 °C
    temperatures_C = [-20, -10, 0, 4, 10, 20, 50, 100]
    temperatures_K = [T + 273.15 for T in temperatures_C]

    # Load model
    print("Loading orb-v3-conservative-omol model...")
    orbff, atoms_adapter = pretrained.orb_v3_conservative_omol(
        device=device, compile=args.compile
    )
    orb_ts_model = OrbTorchSimModel(
        model=orbff,
        atoms_adapter=atoms_adapter,
        device=device,
    )

    if args.no_oo_correction:
        model = NegateStressWrapper(orb_ts_model)
    else:
        oo_correction = OOPairCorrection(C6=35.0, r_inner=5.0, r_outer=12.0).to(device)
        model = OrbWithOOModel(orb_ts_model, oo_correction, device=device)

    # Create water boxes (one per temperature)
    print(f"Creating {len(temperatures_K)} water boxes with {args.n_waters} waters each...")
    atoms_list = [create_water_box(n_waters=args.n_waters) for _ in temperatures_K]

    # Run NPT simulation
    traj_files = run_npt_batch(
        model=model,
        atoms_list=atoms_list,
        temperatures_K=temperatures_K,
        n_waters=args.n_waters,
        timestep_fs=args.timestep,
        n_steps=args.n_steps,
        save_every=args.save_every,
        print_every=args.print_every,
        barostat_tau_fs=args.barostat_tau,
        output_dir=args.output_dir,
        device=device,
    )

    # Analyze and plot
    print("\nAnalyzing density from trajectories...")
    temps_C, densities, density_stds = analyze_density(
        traj_files, temperatures_K, n_waters=args.n_waters
    )
    plot_density(
        temps_C, densities, density_stds,
        output_file=str(Path(args.output_dir) / "water_density_vs_temperature.png"),
    )


if __name__ == "__main__":
    main()
