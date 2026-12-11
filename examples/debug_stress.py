"""Diagnostic script to check stress convention between Orb and TorchSim NPT."""

import torch
import torch_sim as ts
from torch_sim.units import MetalUnits

from ase import Atoms
from ase.data import atomic_masses
import numpy as np

from orb_models.forcefield import pretrained
from orb_models.forcefield.inference.orb_torchsim import OrbTorchSimModel


def create_small_water_box(n_waters=8):
    """Create a small cubic box of water molecules."""
    oh_dist = 0.9572
    hoh_angle = 104.52
    angle_rad = np.radians(hoh_angle / 2)

    mass_per_water = 2 * atomic_masses[1] + atomic_masses[8]
    total_mass_amu = n_waters * mass_per_water
    total_mass_g = total_mass_amu * 1.66054e-24
    volume_cm3 = total_mass_g / 1.0
    volume_A3 = volume_cm3 * 1e24
    box_length = volume_A3 ** (1.0 / 3.0)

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
                center = np.array([ix, iy, iz]) * spacing + spacing / 2
                center += rng.uniform(-0.3, 0.3, size=3)
                theta = rng.uniform(0, 2 * np.pi)
                phi = rng.uniform(0, np.pi)
                psi = rng.uniform(0, 2 * np.pi)
                c1, s1 = np.cos(theta), np.sin(theta)
                c2, s2 = np.cos(phi), np.sin(phi)
                c3, s3 = np.cos(psi), np.sin(psi)
                R = np.array([
                    [c1*c2*c3 - s1*s3, -c1*c2*s3 - s1*c3, c1*s2],
                    [s1*c2*c3 + c1*s3, -s1*c2*s3 + c1*c3, s1*s2],
                    [-s2*c3, s2*s3, c2],
                ])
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
    atoms.wrap()
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    return atoms


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print("Loading model...")
    orbff, atoms_adapter = pretrained.orb_v3_conservative_omol(
        device=device, compile=False
    )
    orb_ts_model = OrbTorchSimModel(
        model=orbff,
        atoms_adapter=atoms_adapter,
        device=device,
    )

    # Create water box
    atoms = create_small_water_box(n_waters=8)
    n_atoms = len(atoms)
    print(f"Water box: {n_atoms} atoms, cell={atoms.cell.diagonal()}")

    # Convert to SimState
    state = ts.io.atoms_to_state([atoms], device=device, dtype=torch.float32)

    # Get model output (no torch.no_grad - conservative model needs autograd for stress)
    print("\n--- Model output ---")
    results = orb_ts_model(state)

    print(f"Energy: {results['energy'].item():.4f} eV")
    print(f"Forces range: [{results['forces'].min().item():.4f}, {results['forces'].max().item():.4f}] eV/A")

    if "stress" in results:
        stress = results["stress"]
        print(f"Stress shape: {stress.shape}")
        print(f"Stress tensor (eV/A^3):\n{stress[0].cpu().numpy()}")
        print(f"Stress diagonal: {stress[0].diagonal().cpu().numpy()}")
        trace = stress[0].diagonal().sum().item()
        print(f"Stress trace: {trace:.6f} eV/A^3")
        print(f"Pressure (from stress trace/3): {trace/3:.6f} eV/A^3")
        print(f"Pressure in GPa: {trace/3 * 160.218:.2f} GPa")
        print(f"Pressure in bar: {trace/3 * 160.218 * 1e4:.0f} bar")
    else:
        print("NO STRESS OUTPUT from model!")

    # Check what TorchSim NPT expects
    print("\n--- TorchSim NPT diagnostics ---")
    unit_time = MetalUnits.time.value
    unit_temp = MetalUnits.temperature.value
    unit_pressure = MetalUnits.pressure.value
    print(f"MetalUnits.time = {unit_time}")
    print(f"MetalUnits.temperature = {unit_temp}")
    print(f"MetalUnits.pressure = {unit_pressure}")

    T = 300.0
    kT = T * unit_temp
    print(f"\nkT at {T}K = {kT:.6f} eV")

    vol = abs(torch.linalg.det(state.cell[0]).item())
    print(f"Volume = {vol:.2f} A^3")
    print(f"N*kT/V = {n_atoms * kT / vol:.6f} eV/A^3")
    print(f"N*kT/V in GPa = {n_atoms * kT / vol * 160.218:.2f} GPa")

    P_ext = 1.01325 * unit_pressure
    print(f"P_ext = {P_ext:.2e} eV/A^3")
    print(f"P_ext in GPa = {P_ext * 160.218:.6f} GPa")

    if "stress" in results:
        # Simulate what _compute_cell_force does
        stress_val = results["stress"][0]
        volumes_tensor = torch.linalg.det(state.cell)
        pressure_tensor = P_ext * torch.eye(3, device=device, dtype=torch.float32)
        virial = -volumes_tensor.view(-1, 1, 1) * (stress_val.unsqueeze(0) + pressure_tensor.unsqueeze(0))
        e_kin = kT * torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        F_cell = virial + e_kin * n_atoms

        print(f"\n--- Cell force diagnostic ---")
        print(f"virial diagonal: {virial[0].diagonal().cpu().numpy()}")
        print(f"kinetic term diagonal: {(e_kin * n_atoms)[0].diagonal().cpu().numpy()}")
        print(f"F_cell diagonal: {F_cell[0].diagonal().cpu().numpy()}")
        print(f"F_cell trace: {F_cell[0].diagonal().sum().item():.4f}")
        if F_cell[0].diagonal().sum().item() > 0:
            print("=> F_cell > 0: cell would EXPAND")
        else:
            print("=> F_cell < 0: cell would COLLAPSE")

    # Test NPT with reasonable b_tau
    print("\n--- NPT test: 500 steps NVT + 2000 steps NPT ---")
    dt = torch.tensor(0.5 * unit_time, dtype=torch.float32, device=device)
    kT_tensor = torch.tensor([kT], dtype=torch.float32, device=device)
    ext_p = torch.tensor(P_ext, dtype=torch.float32, device=device)

    b_tau_fs = 1000.0  # 1 ps barostat time constant
    b_tau = torch.tensor(b_tau_fs * unit_time, dtype=torch.float32, device=device)
    expected_cell_mass = (n_atoms + 1) * kT * b_tau.item()**2
    print(f"b_tau = {b_tau_fs} fs, cell_masses ~ {expected_cell_mass:.2f}")

    # NVT pre-equilibration
    print("NVT pre-equilibration (500 steps)...")
    nvt_state = ts.nvt_langevin_init(state, orb_ts_model, kT=kT_tensor, dt=dt, seed=42)
    for step in range(1, 501):
        nvt_state = ts.nvt_langevin_step(nvt_state, orb_ts_model, dt=dt, kT=kT_tensor)

    # NPT
    npt_state = ts.npt_langevin_init(nvt_state, orb_ts_model, kT=kT_tensor, dt=dt, b_tau=b_tau, seed=42)

    vol_initial = abs(torch.linalg.det(npt_state.cell[0]).item())
    print(f"Initial volume after NVT: {vol_initial:.2f} A^3")

    mass_g = 8 * (2 * 1.008 + 15.999) * 1.66054e-24
    for step in range(1, 2001):
        npt_state = ts.npt_langevin_step(
            npt_state, orb_ts_model, dt=dt, kT=kT_tensor, external_pressure=ext_p,
        )
        if step % 200 == 0:
            vol = abs(torch.linalg.det(npt_state.cell[0]).item())
            density = mass_g / (vol * 1e-24)
            stress_diag = npt_state.stress[0].diagonal().detach().cpu().numpy()
            print(f"  Step {step:4d}: V={vol:.2f} A^3, density={density:.4f} g/cm^3, stress_diag={stress_diag}")


if __name__ == "__main__":
    main()
