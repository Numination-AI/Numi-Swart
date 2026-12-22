"""Command-line interface."""
import argparse
import math
import torch

from numi_swart.checkpoint import load_checkpoint
from numi_swart.config import PRESETS, get_config
from numi_swart.data import load_text_files, split_tokens
from numi_swart.model import NumiSwartLM
from numi_swart.tokenizer import ByteTokenizer
from numi_swart.training import train_model


def _parameter_count(model: NumiSwartLM) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="numi-swart")
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("model-info")
    info.add_argument("--size", choices=PRESETS, default="medium")

    train = commands.add_parser("train")
    train.add_argument("--data", required=True)
    train.add_argument("--output", default="checkpoints/run")
    train.add_argument("--size", choices=PRESETS, default="medium")
    train.add_argument("--steps", type=int, default=10000)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--eval-interval", type=int, default=100)

    generate = commands.add_parser("generate")
    generate.add_argument("--checkpoint", required=True)
    generate.add_argument("--prompt", default="")
    generate.add_argument("--max-new-tokens", type=int, default=100)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int, default=50)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--batches", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = ByteTokenizer()
    if args.command == "model-info":
        model = NumiSwartLM(get_config(args.size))
        config = model.config
        print(f"preset={args.size} parameters={_parameter_count(model):,}")
        print(f"layers={config.n_layer} width={config.n_embd} heads={config.n_head} context={config.block_size}")
    elif args.command == "train":
        text = load_text_files(args.data)
        train, val = split_tokens(tokenizer.encode(text))
        train_model(train, val, get_config(args.size), args.output, args.steps,
                    args.batch_size, args.learning_rate, args.seed, args.eval_interval)
    elif args.command == "generate":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_checkpoint(args.checkpoint, device)
        prompt = tokenizer.encode(args.prompt) or [ord(" ")]
        input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
        result = model.generate(input_ids, args.max_new_tokens, args.temperature, args.top_k)
        print(tokenizer.decode(result[0].tolist()))
    elif args.command == "evaluate":
        if args.batches <= 0:
            raise ValueError("--batches must be positive")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_checkpoint(args.checkpoint, device)
        _, val = split_tokens(tokenizer.encode(load_text_files(args.data)))
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(args.batches):
                x, y = __import__("numi_swart.data", fromlist=["get_batch"]).get_batch(
                    val, args.batch_size, model.config.block_size, torch.device(device))
                _, loss = model(x, y)
                losses.append(loss.item())
        mean_loss = sum(losses) / len(losses)
        print(f"validation_loss={mean_loss:.4f} perplexity={math.exp(min(mean_loss, 20)):.2f}")


if __name__ == "__main__":
    main()
