import argparse
import gc
from pathlib import Path
from src.trainer_ma import clear_device_cache, run_training

CONFIGURATIONS = [
    ("vanilla", "skip_reject"),
    ("vanilla", "entire_dataset"),
    ("ma", "skip_reject"),
    ("ma", "entire_dataset"),
]

def derive_model_short(model_id: str) -> str:
    tail = model_id.split("/")[-1].lower()
    tail = tail.replace("-instruct", "").replace("-it", "")
    tail = tail.replace("llama-", "llama").replace("qwen-", "qwen")
    return tail.replace("-", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase1_hotpot.yaml",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
    )
    parser.add_argument(
        "--model_short",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--skip_completed",
        action="store_true",
    )
    args = parser.parse_args()

    model_short = args.model_short or derive_model_short(args.model_id)

    for mode, data_regime in CONFIGURATIONS:
        ckpt_dir = Path("outputs/checkpoints") / f"{model_short}_{mode}_{data_regime}"
        if args.skip_completed and (ckpt_dir / "adapter_model.safetensors").exists():
            print(f"Skipping completed run: {ckpt_dir}")
            continue
        run_training(
            config_path=args.config,
            mode_override=mode,
            data_regime_override=data_regime,
            max_steps_override=args.max_steps,
            eval_interval_override=args.eval_interval,
            max_val_samples_override=args.max_val_samples,
            model_name_override=args.model_id,
            model_short_override=model_short,
        )
        gc.collect()
        clear_device_cache("mps")


if __name__ == "__main__":
    main()

