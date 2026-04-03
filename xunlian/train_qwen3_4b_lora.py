from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU LoRA SFT for Qwen3-4B on H100 using chat-style JSONL data."
    )
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--train_file",
        default="profile_generation_2026-03-26.sft.train.messages.jsonl",
    )
    parser.add_argument(
        "--eval_file",
        default="profile_generation_2026-03-26.sft.val.messages.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/qwen3-4b-lora-profile-sft",
    )
    parser.add_argument("--max_length", type=int, default=12288)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        default="all-linear",
        help='PEFT target_modules, e.g. "all-linear" or "q_proj,k_proj,v_proj,o_proj".',
    )
    parser.add_argument(
        "--attn_implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--save_only_model", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return records


def has_enable_thinking(tokenizer: Any) -> bool:
    try:
        return "enable_thinking" in inspect.signature(tokenizer.apply_chat_template).parameters
    except (TypeError, ValueError):
        return False


def render_chat(
    tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool
) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if has_enable_thinking(tokenizer):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def split_prompt_and_response_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    prompt_messages = messages[:-1]
    full_text = render_chat(tokenizer, messages, add_generation_prompt=False)
    prompt_text = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)

    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    if len(full_ids) < len(prompt_ids):
        raise ValueError("full conversation is shorter than prompt prefix")
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template prefix mismatch")

    response_ids = full_ids[len(prompt_ids) :]
    if not response_ids:
        raise ValueError("empty assistant response after chat templating")
    return prompt_ids, response_ids


def build_supervised_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_length: int,
) -> dict[str, Any]:
    prompt_ids, response_ids = split_prompt_and_response_ids(tokenizer, messages)

    if len(response_ids) >= max_length:
        # Keep the assistant completion intact first. In practice your completions are short,
        # so this branch is unlikely, but it prevents samples from becoming unsupervised.
        response_ids = response_ids[:max_length]
        prompt_ids = []
    else:
        keep_prompt = max_length - len(response_ids)
        prompt_ids = prompt_ids[-keep_prompt:]

    input_ids = prompt_ids + response_ids
    labels = ([-100] * len(prompt_ids)) + response_ids.copy()
    attention_mask = [1] * len(input_ids)
    if all(label == -100 for label in labels):
        raise ValueError("all labels are masked")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "length": len(input_ids),
        "target_length": len(response_ids),
    }


def preprocess_records(
    tokenizer: Any,
    raw_records: list[dict[str, Any]],
    max_length: int,
    split_name: str,
) -> Dataset:
    processed: list[dict[str, Any]] = []
    dropped = Counter()

    for idx, record in enumerate(raw_records, 1):
        messages = record.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            dropped["invalid_messages"] += 1
            continue
        if messages[-1].get("role") != "assistant":
            dropped["last_role_not_assistant"] += 1
            continue

        try:
            example = build_supervised_example(
                tokenizer=tokenizer,
                messages=messages,
                max_length=max_length,
            )
        except Exception as exc:
            dropped[str(exc)] += 1
            continue

        processed.append(example)

    if not processed:
        raise RuntimeError(f"No usable samples left in {split_name} after preprocessing.")

    lengths = sorted(item["length"] for item in processed)
    p50 = lengths[len(lengths) // 2]
    p95 = lengths[min(len(lengths) - 1, math.floor(len(lengths) * 0.95))]
    print(f"[{split_name}] kept={len(processed)} dropped={sum(dropped.values())}")
    print(f"[{split_name}] seq_len p50={p50} p95={p95} max={lengths[-1]}")
    if dropped:
        print(f"[{split_name}] drop reasons: {dict(dropped)}")

    return Dataset.from_list(processed)


def resolve_target_modules(raw: str) -> str | list[str]:
    if raw == "all-linear":
        return raw
    return [part.strip() for part in raw.split(",") if part.strip()]


def choose_attention_impl(raw: str) -> str:
    if raw != "auto":
        return raw
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def build_training_arguments(
    args: argparse.Namespace,
    output_dir: Path,
) -> TrainingArguments:
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "bf16": True,
        "tf32": True,
        "fp16": False,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": "cosine",
        "logging_steps": args.logging_steps,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "optim": "adamw_torch_fused",
        "max_grad_norm": 1.0,
        "dataloader_num_workers": args.dataloader_num_workers,
        "report_to": "none",
        "remove_unused_columns": False,
        "save_safetensors": True,
        "save_only_model": args.save_only_model,
        "gradient_checkpointing": True,
        "seed": args.seed,
    }

    signature = inspect.signature(TrainingArguments.__init__).parameters
    if "group_by_length" in signature:
        kwargs["group_by_length"] = True
    elif "train_sampling_strategy" in signature:
        kwargs["train_sampling_strategy"] = "group_by_length"

    if "length_column_name" in signature:
        kwargs["length_column_name"] = "length"

    supported_kwargs = {key: value for key, value in kwargs.items() if key in signature}
    skipped_kwargs = sorted(set(kwargs) - set(supported_kwargs))
    if skipped_kwargs:
        print(f"Skipping unsupported TrainingArguments kwargs: {', '.join(skipped_kwargs)}")

    return TrainingArguments(**supported_kwargs)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_path = Path(args.train_file).resolve()
    eval_path = Path(args.eval_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_raw = read_jsonl(train_path)
    eval_raw = read_jsonl(eval_path)

    train_dataset = preprocess_records(
        tokenizer=tokenizer,
        raw_records=train_raw,
        max_length=args.max_length,
        split_name="train",
    )
    eval_dataset = preprocess_records(
        tokenizer=tokenizer,
        raw_records=eval_raw,
        max_length=args.max_length,
        split_name="eval",
    )

    attn_impl = choose_attention_impl(args.attn_implementation)
    print(f"Using attention implementation: {attn_impl}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    peft_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=resolve_target_modules(args.target_modules),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    training_args = build_training_arguments(args=args, output_dir=output_dir)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    metrics = trainer.evaluate()
    metrics_path = output_dir / "final_eval_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    print("Training complete.")
    print(f"Artifacts saved to: {output_dir}")
    print(f"Final eval metrics: {metrics_path}")


if __name__ == "__main__":
    main()
