"""Run MD simulation with a finetuned ORB model."""

import argparse
import os
import torch
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase import units
from ase.md import MDLogger

from orb_models.forcefield import pretrained
from orb_models.forcefield.calculator import ORBCalculator


def setup_device(device_id=None):
    """Set up and return the appropriate compute device."""
    if device_id is not None:
        device = torch.device(device_id)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device


def load_finetuned_model(checkpoint_path, base_model="orb_v3_conservative_inf_omat",
                         device=None, compile=False):
    """Load a finetuned model from checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file saved during finetuning
        base_model: The base model architecture to use
        device: Device to load model on
        compile: Whether to compile the model with torch.compile

    Returns:
        The loaded model
    """
    if device is None:
        device = setup_device()

    # Load the base model architecture
    model = getattr(pretrained, base_model)(
        device=device,
        precision="float32-high",
        train=False,  # Set to inference mode
        compile=compile
    )

    # Load the checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Extract the model state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        if 'epoch' in checkpoint:
            print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    else:
        # Assume the checkpoint is just the state dict
        state_dict = checkpoint

    # Load the state dict into the model
    model.load_state_dict(state_dict)
    model.eval()  # Set to evaluation mode

    print(f"Successfully loaded finetuned model")
    return model


def run_md_simulation(
    checkpoint_path: str,
    input_file: str = "input.xyz",
    output_traj: str = "md_trajectory.xyz",
    output_log: str = "md.log",
    base_model: str = "orb_v3_conservative_inf_omat",
    cell_size: float = None,
    temperature_K: float = 300,
    timestep: float = 0.5,  # in fs
    friction: float = 0.01,  # in 1/fs
    total_steps: int = 1000,
    traj_interval: int = 10,
    log_interval: int = 1,
    device_id: str = None,
    compile: bool = False,
    charge: float = 0.0,
    spin: float = 1.0,
):
    """Run molecular dynamics simulation with a finetuned model.

    Args:
        checkpoint_path: Path to the finetuned model checkpoint
        input_file: Path to input structure file (XYZ, CIF, etc.)
        output_traj: Path for output trajectory file
        output_log: Path for MD log file
        base_model: Base model architecture name
        cell_size: Size of cubic simulation cell (if None, uses cell from input file)
        temperature_K: Temperature in Kelvin
        timestep: MD timestep in femtoseconds
        friction: Langevin friction coefficient in 1/fs
        total_steps: Total number of MD steps
        traj_interval: Interval for trajectory writing
        log_interval: Interval for log writing
        device_id: Device to run on (e.g., 'cuda', 'cpu', 'cuda:0')
        compile: Whether to compile the model
        charge: Total charge of the system (for OrbMol models)
        spin: Spin multiplicity (2S+1) of the system (for OrbMol models)
    """
    # Set up device
    device = setup_device(device_id)

    # Read in the system from file
    atoms = read(input_file)

    # Set the cell size and pbc if specified
    if cell_size is not None:
        atoms.set_cell([cell_size] * 3)
        atoms.set_pbc([True] * 3)

    # Set charge and spin for OrbMol models (ignored by other models)
    atoms.info["charge"] = charge
    atoms.info["spin"] = spin

    # Load the finetuned model
    model = load_finetuned_model(
        checkpoint_path=checkpoint_path,
        base_model=base_model,
        device=device,
        compile=compile
    )

    # Set the calculator
    atoms.calc = ORBCalculator(model, device=device)

    # Set the initial velocities
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K)

    # Convert timestep and friction to ASE units
    timestep_ase = timestep * units.fs
    friction_ase = friction / units.fs

    # Set the dynamics
    dyn = Langevin(
        atoms,
        timestep_ase,
        temperature_K=temperature_K,
        friction=friction_ase
    )

    # Define output functions and attach to dynamics
    dyn.attach(
        lambda: write(output_traj, atoms, append=True),
        interval=traj_interval
    )
    dyn.attach(
        MDLogger(dyn, atoms, output_log),
        interval=log_interval
    )

    # Run the dynamics
    print(f"Starting MD simulation for {total_steps} steps...")
    print(f"Temperature: {temperature_K} K")
    print(f"Timestep: {timestep} fs")
    print(f"Trajectory output: {output_traj} (every {traj_interval} steps)")
    print(f"Log output: {output_log} (every {log_interval} steps)")

    dyn.run(steps=total_steps)

    print(f"MD simulation complete!")
    print(f"Trajectory saved to: {output_traj}")
    print(f"Log saved to: {output_log}")


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Run MD simulation with a finetuned ORB model"
    )

    # Model arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the finetuned model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="orb_v3_conservative_inf_omat",
        help="Base model architecture (default: orb_v3_conservative_inf_omat)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (e.g., 'cuda', 'cpu', 'cuda:0'). Default: auto-detect"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for the model"
    )

    # Input/output arguments
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input structure file (XYZ, CIF, etc.)"
    )
    parser.add_argument(
        "--output-traj",
        type=str,
        default="md_trajectory.xyz",
        help="Output trajectory file (default: md_trajectory.xyz)"
    )
    parser.add_argument(
        "--output-log",
        type=str,
        default="md.log",
        help="Output MD log file (default: md.log)"
    )

    # System setup arguments
    parser.add_argument(
        "--cell-size",
        type=float,
        default=None,
        help="Cubic cell size in Angstroms (if not set, uses cell from input file)"
    )
    parser.add_argument(
        "--charge",
        type=float,
        default=0.0,
        help="Total charge of the system (for OrbMol models, default: 0.0)"
    )
    parser.add_argument(
        "--spin",
        type=float,
        default=1.0,
        help="Spin multiplicity 2S+1 (for OrbMol models, default: 1.0)"
    )

    # MD parameters
    parser.add_argument(
        "--temperature",
        type=float,
        default=300.0,
        help="Temperature in Kelvin (default: 300.0)"
    )
    parser.add_argument(
        "--timestep",
        type=float,
        default=0.5,
        help="Timestep in femtoseconds (default: 0.5)"
    )
    parser.add_argument(
        "--friction",
        type=float,
        default=0.01,
        help="Langevin friction coefficient in 1/fs (default: 0.01)"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Total number of MD steps (default: 1000)"
    )
    parser.add_argument(
        "--traj-interval",
        type=int,
        default=10,
        help="Interval for writing trajectory frames (default: 10)"
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=1,
        help="Interval for writing log entries (default: 1)"
    )

    args = parser.parse_args()

    # Check that checkpoint exists
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")

    # Check that input file exists
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    run_md_simulation(
        checkpoint_path=args.checkpoint,
        input_file=args.input,
        output_traj=args.output_traj,
        output_log=args.output_log,
        base_model=args.base_model,
        cell_size=args.cell_size,
        temperature_K=args.temperature,
        timestep=args.timestep,
        friction=args.friction,
        total_steps=args.steps,
        traj_interval=args.traj_interval,
        log_interval=args.log_interval,
        device_id=args.device,
        compile=args.compile,
        charge=args.charge,
        spin=args.spin,
    )


if __name__ == "__main__":
    main()
