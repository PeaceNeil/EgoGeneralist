import argparse,os,yaml
import builtins
import random
import warnings
from datetime import datetime
from pathlib import Path
import re
import time
import numpy as np
import torch
from torch.utils.data import DataLoader 
from registry import (
    DATASET_REGISTRY, MODEL_REGISTRY, OPTIMIZER_REGISTRY, 
    SCHEDULER_REGISTRY, CALLBACK_REGISTRY,TRAINER_REGISTRY
)
from src.dataset.util import collate_fn
from src.decoder_input import (
    SUPPORTED_DECODER_INPUT_REPRESENTATIONS,
    configure_decoder_input,
)


def get_shared_run_id(config_path: str) -> str:
    """Create one output suffix shared by all local distributed ranks.

    Callback paths are built before Accelerator initializes torch.distributed,
    so this uses a tiny filesystem rendezvous instead of dist.broadcast.
    """
    explicit_run_id = os.environ.get("EGOGENERALIST_RUN_ID", "").strip()
    if explicit_run_id:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", explicit_run_id)

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    master_port = os.environ.get("MASTER_PORT", "single")
    key = f"{Path(config_path).resolve()}_{master_port}"
    key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)[-180:]
    sync_dir = Path(os.environ.get("EGOGENERALIST_RUN_ID_DIR", "/tmp/egogeneralist_run_ids"))
    sync_path = sync_dir / f"{key}.txt"

    if rank == 0:
        sync_dir.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        sync_path.write_text(run_id, encoding="utf-8")
        return run_id

    deadline = time.time() + 120
    while time.time() < deadline:
        if sync_path.exists():
            run_id = sync_path.read_text(encoding="utf-8").strip()
            if run_id:
                return run_id
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for shared run id: {sync_path}")


def setup_rank0_print():
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    if rank == 0:
        return

    original_print = builtins.print

    def rank0_print(*args, force=False, **kwargs):
        if force:
            original_print(*args, **kwargs)

    builtins.print = rank0_print


def setup_seed(config: dict) -> None:
    """Optionally make independent training launches directly comparable."""
    seed = config.get("seed")
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[Reproducibility] Global seed: {seed}")


def resolve_trainable_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return the optimizer parameters for both pipeline and plain modules.

    Diffusion pipelines expose ``trainable_modules()`` for historical
    compatibility, while standalone models such as the action decoder are
    ordinary ``nn.Module`` instances. In both cases frozen parameters must stay
    out of the optimizer.
    """

    selector = getattr(model, "trainable_modules", None)
    parameters = (
        selector()
        if callable(selector)
        else (parameter for parameter in model.parameters() if parameter.requires_grad)
    )
    parameters = list(parameters)
    if not parameters:
        raise ValueError("Cannot create an optimizer without trainable parameters")
    return parameters


def apply_learning_rate_override(config: dict, learning_rate: float | None) -> None:
    if learning_rate is None:
        return
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    config["optimizer"]["params"]["lr"] = float(learning_rate)


def main():
    setup_rank0_print()
    warnings.filterwarnings(
        "ignore",
        message="The video decoding and encoding capabilities of torchvision are deprecated.*",
        category=UserWarning,
    )
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default="configs/egogeneralist_wan22_i2v_train.yaml", help="Path to the main training config file.")
    parser.add_argument(
        "--decoder_input_representation",
        choices=SUPPORTED_DECODER_INPUT_REPRESENTATIONS,
        default=None,
        help="Override the action-video renderer for decoder training.",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Optionally override trainer_config.num_epochs.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Optionally override optimizer.params.lr without editing YAML.",
    )
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    apply_learning_rate_override(config, args.learning_rate)
    if args.learning_rate is not None:
        print(f"[RuntimeOverride] learning_rate={args.learning_rate:g}")
    if args.num_epochs is not None:
        if args.num_epochs <= 0:
            parser.error("--num_epochs must be positive")
        config["trainer_config"]["num_epochs"] = args.num_epochs
    setup_seed(config)
    decoder_representation = configure_decoder_input(
        config, args.decoder_input_representation
    )
    if decoder_representation is not None:
        print(f"[Decoder] Input representation: {decoder_representation}")
    now = get_shared_run_id(args.config)
    if 'environment_variables' in config and config['environment_variables']:
        print("--- Setting environment variables according to config ---")
        for key, value in config['environment_variables'].items():
            str_value = str(value)
            os.environ[key] = str_value
            print(f"✅ Set: {key} = {str_value}")
        print("------------------------------------")
    print("--- Building training components according to config ---")

    dataset_class = DATASET_REGISTRY[config["dataset"]["name"]]
    dataset = dataset_class(**config["dataset"]["params"])
    dataloader = DataLoader(dataset, collate_fn=collate_fn, **config["dataloader"])

    val_dataset_class = DATASET_REGISTRY[config['val_dataset']['name']]
    val_dataset = val_dataset_class(**config['val_dataset']['params'])
    print(f"✅ Validation dataset '{config['val_dataset']['name']}' has been created")
    print(f"Validation dataset size: {len(val_dataset)}")
    val_dataloader = DataLoader(val_dataset, collate_fn=collate_fn, **config['val_dataloader'])
    model_class = MODEL_REGISTRY[config['model']['name']]
    model = model_class(**config['model']['params'])
    print(f"✅ Model '{config['model']['name']}' has been created")

    optimizer_class = OPTIMIZER_REGISTRY[config['optimizer']['name']]
    
    optimizer_params = dict(config['optimizer']['params'])
    lr_value = optimizer_params['lr']
    if isinstance(lr_value, str):
        lr_value = float(lr_value)
        optimizer_params['lr'] = lr_value
    optimizer = optimizer_class(
        resolve_trainable_parameters(model),
        **optimizer_params,
    )
    print(f"✅ Optimizer '{config['optimizer']['name']}' has been created")

    scheduler_class = SCHEDULER_REGISTRY[config['scheduler']['name']]
    eta_min_value = config['scheduler']['params']['eta_min']
    if isinstance(eta_min_value, str):
        config['scheduler']['params']['eta_min'] = float(eta_min_value)
    scheduler_params = config['scheduler']['params']
    scheduler_params['T_max'] = config['trainer_config']['num_epochs'] * len(dataloader)
    scheduler = scheduler_class(optimizer, **scheduler_params)
    print(f"✅ Scheduler '{config['scheduler']['name']}' has been created")

    callbacks = []
    if 'callbacks' in config:
        for cb_config in config['callbacks']:
            params = cb_config.get('params', {})
            if 'logging_dir' in params and isinstance(params['logging_dir'], str):
                if "{run_id}" in params['logging_dir']:
                    params['logging_dir'] = params['logging_dir'].replace("{run_id}", now)
                else:
                    params['logging_dir'] = params['logging_dir'] + f"_{now}"
            if 'output_path' in params and isinstance(params['output_path'], str):
                if "{run_id}" in params['output_path']:
                    params['output_path'] = params['output_path'].replace("{run_id}", now)
                else:
                    params['output_path'] = params['output_path'] + f"_{now}"

        checkpoint_output_path = next(
            (
                cb.get("params", {}).get("output_path")
                for cb in config["callbacks"]
                if cb.get("name") == "ModelCheckpointCallback"
            ),
            None,
        )
        for cb_config in config['callbacks']:
            params = cb_config.get('params', {})
            if checkpoint_output_path is not None:
                if cb_config['name'] == 'InferencePreviewCallback':
                    params.setdefault('output_path', checkpoint_output_path)
                elif (
                    cb_config['name'] == 'TensorboardLoggingCallback'
                    and params.get('logging_dir') == checkpoint_output_path
                ):
                    params['logging_dir'] = str(
                        Path(checkpoint_output_path) / 'tensorboard'
                    )
            cb_class = CALLBACK_REGISTRY[cb_config['name']]
            callbacks.append(cb_class(**cb_config.get('params', {})))
    print(f"✅ Callbacks created: {[type(cb).__name__ for cb in callbacks]}")

    print("\n--- Components built, initializing Trainer ---")
    trainer_class = TRAINER_REGISTRY[config['trainer_name']]  
    trainer = trainer_class(
        model=model,
        optimizer=optimizer,
        dataloader=dataloader,
        scheduler=scheduler,
        callbacks=callbacks,
        val_dataloader=val_dataloader,
        **config['trainer_config']
    )

    print("\n--- Start training! ---")
    trainer.train()

if __name__ == "__main__":
    main()
