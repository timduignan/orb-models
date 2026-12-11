"""Finetuning loop for forces-only data."""

# Add these lines at the beginning to disable PyTorch compilation
import os
# Disable PyTorch's functorch features that can cause backward() errors
os.environ["PYTORCH_DISABLE_FUNCTORCH"] = "1"

import argparse
import logging
from typing import Dict, Optional, Union

import torch
# Explicitly disable donated buffers in case the environment variable doesn't work
if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
    torch._functorch.config.donated_buffer = False

import tqdm
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

try:
    import wandb
except ImportError:
    raise ImportError(
        "wandb is not installed. Please install it with `pip install wandb`."
    )
from wandb import wandb_run

from orb_models import utils
from orb_models.dataset.ase_sqlite_dataset import AseSqliteDataset
from orb_models.forcefield import base, pretrained, atomic_system, property_definitions
from orb_models.dataset import augmentations


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Default path to our noised dataset
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                               "noised_every10th_frames.db")

def init_wandb_from_config(dataset: str, job_type: str, entity: str) -> wandb_run.Run:
    """Initialise wandb."""
    wandb.init(  # type: ignore
        job_type=job_type,
        dir=os.path.join(os.getcwd(), "wandb"),
        name=f"{dataset}-{job_type}",
        project="orb-experiment",
        entity=entity,
        mode="online",
        sync_tensorboard=False,
    )
    assert wandb.run is not None
    return wandb.run


def finetune(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    lr_scheduler: Optional[_LRScheduler] = None,
    num_steps: Optional[int] = None,
    clip_grad: Optional[float] = None,
    log_freq: float = 10,
    device: torch.device = torch.device("cpu"),
    epoch: int = 0,
):
    """Train for a fixed number of steps.

    Args:
        model: The model to optimize.
        optimizer: The optimizer for the model.
        dataloader: A Pytorch Dataloader, which may be infinite if num_steps is passed.
        lr_scheduler: Optional, a Learning rate scheduler for modifying the learning rate.
        num_steps: The number of training steps to take. This is required for distributed training,
            because controlling parallism is easier if all processes take exactly the same number of steps (
            this particularly applies when using dynamic batching).
        clip_grad: Optional, the gradient clipping threshold.
        log_freq: The logging frequency for step metrics.
        device: The device to use for training.
        epoch: The number of epochs the model has been fintuned.

    Returns
        A dictionary of metrics.
    """
    run: Optional[wandb_run.Run] = wandb.run

    if clip_grad is not None:
        hook_handles = utils.gradient_clipping(model, clip_grad)

    metrics = utils.ScalarMetricTracker()

    # Set the model to "train" mode.
    model.train()

    # Get tqdm for the training batches
    batch_generator = iter(dataloader)
    num_training_batches: Union[int, float]
    if num_steps is not None:
        num_training_batches = num_steps
    else:
        try:
            num_training_batches = len(dataloader)
        except TypeError:
            raise ValueError("Dataloader has no length, you must specify num_steps.")

    batch_generator_tqdm = tqdm.tqdm(batch_generator, total=num_training_batches)

    i = 0
    batch_iterator = iter(batch_generator_tqdm)
    while True:
        if num_steps and i == num_steps:
            break

        optimizer.zero_grad(set_to_none=True)

        step_metrics = {
            "batch_size": 0.0,
            "batch_num_edges": 0.0,
            "batch_num_nodes": 0.0,
        }

        # Reset metrics so that it reports raw values for each step but still do averages on
        # the gradient accumulation.
        if i % log_freq == 0:
            metrics.reset()

        batch = next(batch_iterator)
        batch = batch.to(device)
        step_metrics["batch_size"] += len(batch.n_node)
        step_metrics["batch_num_edges"] += batch.n_edge.sum()
        step_metrics["batch_num_nodes"] += batch.n_node.sum()

        with torch.autocast("cuda", enabled=False):
            batch_outputs = model.loss(batch)  # Use model's built-in loss method
            loss = batch_outputs.loss
            metrics.update(batch_outputs.log)
        if torch.isnan(loss):
            raise ValueError("nan loss encountered")
        loss.backward()

        optimizer.step()

        if lr_scheduler is not None:
            lr_scheduler.step()

        metrics.update(step_metrics)

        if i != 0 and i % log_freq == 0:
            metrics_dict = metrics.get_metrics()
            if run is not None:
                step = (epoch * num_training_batches) + i
                if run.sweep_id is not None:
                    run.log(
                        {"loss": metrics_dict["loss"]},
                        commit=False,
                    )
                run.log(
                    {"step": step},
                    commit=False,
                )
                run.log(utils.prefix_keys(metrics_dict, "finetune_step"), commit=True)

        # Finished a single full step!
        i += 1

    if clip_grad is not None:
        for h in hook_handles:
            h.remove()

    return metrics.get_metrics()


def build_train_loader(
    dataset_name: str,
    dataset_path: str,
    num_workers: int,
    batch_size: int,
    system_config: atomic_system.SystemConfig,
    augmentation: Optional[bool] = True,
    target_config: Optional[Dict] = None,
    **kwargs,
) -> DataLoader:
    """Builds the train dataloader from a config file.

    Args:
        dataset_name: The name of the dataset.
        dataset_path: Dataset path.
        num_workers: The number of workers for each dataset.
        batch_size: The batch_size config for each dataset.
        augmentation: If rotation augmentation is used.
        target_config: The target config.
        system_config: The system config.

    Returns:
        The train Dataloader.
    """
    log_train = "Loading train datasets:\n"
    aug = []
    if augmentation:
        aug = [augmentations.rotate_randomly]

    target_config = property_definitions.instantiate_property_config(target_config)
    dataset = AseSqliteDataset(
        dataset_name,
        dataset_path,
        system_config=system_config,
        target_config=target_config,
        augmentations=aug,
        **kwargs,
    )

    log_train += f"Total train dataset size: {len(dataset)} samples"
    logging.info(log_train)

    sampler = RandomSampler(dataset)

    batch_sampler = BatchSampler(
        sampler,
        batch_size=batch_size,
        drop_last=False,
    )

    train_loader: DataLoader = DataLoader(
        dataset,
        num_workers=num_workers,
        worker_init_fn=utils.worker_init_fn,
        collate_fn=base.batch_graphs,
        batch_sampler=batch_sampler,
        timeout=10 * 60 if num_workers > 0 else 0,
    )
    return train_loader


def run(args):
    """Training Loop.

    Args:
        args: Arguments from command line.
    """
    device = utils.init_device(device_id=args.device_id)
    utils.seed_everything(args.random_seed)

    # Setting this is 2x faster on A100 and H100
    # GPUs and does not appear to hurt training
    precision = "float32-high"

    # Disable compilation if requested
    if args.disable_compilation:
        # Safely disable torch._dynamo if it exists
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            torch._dynamo.config.disable = True
        
        # More carefully check for inductor config
        try:
            if hasattr(torch, "_inductor"):
                if hasattr(torch._inductor, "config") and hasattr(torch._inductor.config, "disable"):
                    torch._inductor.config.disable = True
        except AttributeError:
            pass  # Ignore if the attribute doesn't exist
            
        logging.info("PyTorch compilation disabled")

    # Instantiate model
    base_model = args.base_model
    model_kwargs = {"device": device, "precision": precision, "train": True, "compile": False}
    if args.weights_path is not None:
        model_kwargs["weights_path"] = args.weights_path
    model = getattr(pretrained, base_model)(**model_kwargs)

    for param in model.parameters():
        param.requires_grad = True

    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model has {model_params} trainable parameters.")

    # Move model to correct device.
    model.to(device=device)
    total_steps = args.max_epochs * args.num_steps
    
    # Choose optimizer
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Create or retrieve scheduler
    if args.lr_scheduler == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=args.lr_min
        )
    elif args.lr_scheduler == "constant":
        lr_scheduler = None
    else:
        raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler}")
    
    # Create validation loader - Load all targets but set loss weights to focus only on forces
    logging.info(f"Using database at: {args.dataset_path}")
    
    # Only load energy targets (not stress) since the database may not have stress data
    #graph_targets = ["forces"]

    graph_targets = ["energy"]
    node_targets = ["forces"] 
    
    train_loader = build_train_loader(
        dataset_name=args.dataset_name,
        dataset_path=args.dataset_path,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        system_config=model.system_config,
        augmentation=args.use_augmentation,
        target_config={"graph": graph_targets, "node": node_targets})
    
    # Disable stress computation entirely to avoid KeyError when stress data is missing
    model.has_stress = False
    
    # Set loss weights to train only on forces (zero out energy and stress)
    model.loss_weights = {
        "energy": 0.0,           # Zero weight for energy loss
        "stress": 0.0,           # Zero weight for stress loss  
        "grad_forces": 1.0,      # Full weight for forces loss
        "grad_stress": 0.0,      # Zero weight for stress gradient loss
        "forces": 0.0,           # Zero weight for direct forces (if any)
    }
    
    logging.info(f"Disabled stress computation: model.has_stress = {model.has_stress}")
    logging.info(f"Set loss weights to focus only on forces: {model.loss_weights}")

    # Initializing wandb for tracking experiments
    if args.use_wandb:
        wandb_run = init_wandb_from_config(
            dataset=args.dataset_name,
            job_type="finetuning",
            entity=args.wandb_entity,
        )
        wandb.config.update(args)

    # Finetuning loop
    for epoch in range(args.max_epochs):
        logging.info(f"Starting epoch {epoch+1}/{args.max_epochs}")

        # Train for a single epoch
        metrics_dict = finetune(
            model=model,
            optimizer=optimizer,
            dataloader=train_loader,
            lr_scheduler=lr_scheduler,
            num_steps=args.num_steps,
            clip_grad=args.clip_grad,
            log_freq=args.log_freq,
            device=device,
            epoch=epoch,
        )

        # Log epoch metrics
        logging.info(f"Epoch {epoch+1} metrics: {metrics_dict}")
        if args.use_wandb:
            wandb.log(utils.prefix_keys(metrics_dict, "finetune_epoch"))

        # Save model checkpoint
        if args.checkpoint_dir:
            checkpoint_path = os.path.join(
                args.checkpoint_dir, f"{args.run_name}_epoch_{epoch+1}.pt"
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics_dict,
            }, checkpoint_path)
            logging.info(f"Saved checkpoint to {checkpoint_path}")

            # Save latest model
            latest_path = os.path.join(
                args.checkpoint_dir, f"{args.run_name}_latest.pt"
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics_dict,
            }, latest_path)
            logging.info(f"Saved latest model to {latest_path}")

    # Final model save
    if args.checkpoint_dir:
        final_path = os.path.join(
            args.checkpoint_dir, f"{args.run_name}_final.pt"
        )
        torch.save({
            'model_state_dict': model.state_dict(),
            'metrics': metrics_dict,
        }, final_path)
        logging.info(f"Saved final model to {final_path}")

    # Finish wandb run
    if args.use_wandb:
        wandb.finish()
        
def main():
    """Entry point for the script."""
    parser = argparse.ArgumentParser(description="Finetune model with forces-only data")
    
    # Dataset arguments
    parser.add_argument("--dataset-name", type=str, default="finetune.db", 
                        help="Name of the dataset for logging purposes")
    parser.add_argument("--dataset-path", type=str, default="finetune.db",
                        help="Path to the ASE database file")
    parser.add_argument("--base-model", type=str, default="orb_v3_conservative_inf_omat",
                        help="Base ORB model to use for finetuning (default: orb_v3_conservative_inf_omat)")
    parser.add_argument("--weights-path", type=str, default=None,
                        help="Path to model checkpoint file (local path or URL). If not specified, pretrained weights will be downloaded automatically.")
    parser.add_argument("--use-augmentation", action="store_true", default=True,
                        help="Use rotation augmentation on input data (default: True)")
    
    # Training parameters
    parser.add_argument("--max-epochs", type=int, default=5,
                        help="Maximum number of epochs to train (default: 5)")
    parser.add_argument("--num-steps", type=int, default=100,
                        help="Number of steps per epoch (default: 100)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size for training (default: 1)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of data loading workers (default: 4)")
    parser.add_argument("--log-freq", type=int, default=10,
                        help="Logging frequency (default: every 10 steps)")
    parser.add_argument("--random-seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    
    # Optimizer settings
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "sgd"],
                        help="Optimizer to use (default: adamw)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (default: 1e-4)")
    parser.add_argument("--lr-min", type=float, default=1e-6,
                        help="Minimum learning rate for scheduler (default: 1e-6)")
    parser.add_argument("--weight-decay", type=float, default=1e-8,
                        help="Weight decay (default: 1e-8)")
    parser.add_argument("--clip-grad", type=float, default=None,
                        help="Gradient clipping threshold (default: None)")
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["cosine", "constant"],
                        help="Learning rate scheduler (default: cosine)")
    
    # Device settings
    parser.add_argument("--device-id", type=str, default=None,
                        help="Device ID to use (default: None for automatic selection)")
    parser.add_argument("--disable-compilation", action="store_true", default=True,
                        help="Disable PyTorch compilation (default: True - enabled to avoid backward errors)")
    
    # Checkpoint settings
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints (default: 'checkpoints')")
    parser.add_argument("--run-name", type=str, default="forces_finetune",
                        help="Name of the run for checkpoint filenames (default: 'forces_finetune')")
    
    # WandB settings
    parser.add_argument("--use-wandb", action="store_true",
                        help="Whether to use Weights & Biases for logging")
    parser.add_argument("--wandb-entity", type=str, default="your-entity",
                        help="WandB entity name")
    
    args = parser.parse_args()
    
    # Create checkpoint directory if it doesn't exist
    if args.checkpoint_dir:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    run(args)


if __name__ == "__main__":
    main() 
