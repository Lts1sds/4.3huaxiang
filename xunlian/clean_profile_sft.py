from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REQUIRED_KEYS = [
    "功能偏好画像",
    "股票_板块_行业偏好",
    "交易心理_操作风格",
    "核心痛点与未满足需求",
    "市场敏感度",
    "价值贡献潜力",
    "用户画像总结",
]

PARSE_METHOD_RANK = {
    "direct_json_load": 3,
    "raw_decode_trimmed_tail": 2,
    "drop_trailing_brace": 1,
}


@dataclass
class CleanedSample:
    prompt: str
    response_text: str
    source_line: int
    parse_method: str

    @property
    def prompt_sha1(self) -> str:
        return hashlib.sha1(self.prompt.encode("utf-8")).hexdigest()

    @property
    def priority(self) -> tuple[int, int, int]:
        return (
            PARSE_METHOD_RANK.get(self.parse_method, 0),
            -len(self.response_text),
            -self.source_line,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean profile-generation JSONL into SFT-ready datasets."
    )
    parser.add_argument(
        "--input",
        default="profile_generation_2026-03-26.jsonl",
        help="Source JSONL file.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output prefix without extension. Defaults to input stem.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Validation split ratio after deduplication.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for the train/val split.",
    )
    return parser.parse_args()


def strip_code_fence(text: str) -> str:
    text = text.strip().lstrip("\ufeff")
    if text.startswith("```json"):
        text = text[len("```json") :].lstrip()
    elif text.startswith("```"):
        text = text[len("```") :].lstrip()
    if text.endswith("```"):
        text = text[: -len("```")].rstrip()
    return text.strip()


def extract_answer_text(content: str) -> str:
    text = content.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    return strip_code_fence(text)


def try_parse_output_json(text: str) -> tuple[dict[str, Any], str]:
    text = text.strip()
    try:
        return json.loads(text), "direct_json_load"
    except json.JSONDecodeError:
        pass

    if text.startswith("{"):
        try:
            decoder = json.JSONDecoder()
            obj, end = decoder.raw_decode(text)
            remainder = text[end:].strip()
            if remainder and set(remainder) <= {"}"}:
                return obj, "raw_decode_trimmed_tail"
        except json.JSONDecodeError:
            pass

    trimmed = text
    while trimmed.endswith("}"):
        trimmed = trimmed[:-1].rstrip()
        try:
            return json.loads(trimmed), "drop_trailing_brace"
        except json.JSONDecodeError:
            continue

    raise json.JSONDecodeError("Unable to recover JSON payload", text, 0)


def normalize_output_obj(obj: dict[str, Any]) -> dict[str, str]:
    if not isinstance(obj, dict):
        raise ValueError("assistant output is not a JSON object")
    if set(obj.keys()) != set(REQUIRED_KEYS):
        raise ValueError("assistant output keys do not match required schema")

    normalized: dict[str, str] = {}
    for key in REQUIRED_KEYS:
        value = obj.get(key)
        if not isinstance(value, str):
            raise ValueError(f"value for {key} is not a string")
        value = value.strip()
        if not value:
            raise ValueError(f"value for {key} is empty")
        normalized[key] = value
    return normalized


def normalize_response_text(obj: dict[str, str]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def build_messages_record(prompt: str, response_text: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response_text},
        ]
    }


def build_pair_record(prompt: str, response_text: str) -> dict[str, str]:
    return {
        "prompt": prompt,
        "response": response_text,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False))
            fh.write("\n")


def split_records(
    records: list[CleanedSample], val_ratio: float, seed: int
) -> tuple[list[CleanedSample], list[CleanedSample]]:
    if not records:
        return [], []
    shuffled = records[:]
    random.Random(seed).shuffle(shuffled)
    val_size = int(round(len(shuffled) * val_ratio))
    if len(shuffled) > 1:
        val_size = max(1, min(val_size, len(shuffled) - 1))
    train = shuffled[val_size:]
    val = shuffled[:val_size]
    return train, val


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_prefix = args.output_prefix or input_path.stem
    output_base = input_path.with_name(output_prefix)

    stats = Counter()
    dropped_examples: list[dict[str, Any]] = []
    parse_methods = Counter()
    cleaned_all: list[CleanedSample] = []
    best_by_prompt: dict[str, CleanedSample] = {}
    prompt_occurrences = Counter()

    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            stats["total_records"] += 1
            try:
                outer = json.loads(line)
            except json.JSONDecodeError as exc:
                stats["dropped_outer_json_invalid"] += 1
                if len(dropped_examples) < 20:
                    dropped_examples.append(
                        {
                            "source_line": line_no,
                            "reason": "outer_json_invalid",
                            "detail": str(exc),
                        }
                    )
                continue

            prompt = outer.get("input")
            content = (
                outer.get("output", {})
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if not isinstance(prompt, str) or not isinstance(content, str):
                stats["dropped_missing_prompt_or_output"] += 1
                if len(dropped_examples) < 20:
                    dropped_examples.append(
                        {
                            "source_line": line_no,
                            "reason": "missing_prompt_or_output",
                        }
                    )
                continue

            prompt_occurrences[prompt] += 1
            answer_text = extract_answer_text(content)
            if not answer_text:
                stats["dropped_empty_answer"] += 1
                if len(dropped_examples) < 20:
                    dropped_examples.append(
                        {
                            "source_line": line_no,
                            "reason": "empty_answer_after_strip",
                        }
                    )
                continue

            try:
                parsed_obj, parse_method = try_parse_output_json(answer_text)
                normalized_obj = normalize_output_obj(parsed_obj)
            except (json.JSONDecodeError, ValueError) as exc:
                stats["dropped_unusable_output"] += 1
                if len(dropped_examples) < 20:
                    dropped_examples.append(
                        {
                            "source_line": line_no,
                            "reason": "unusable_output",
                            "detail": str(exc),
                        }
                    )
                continue

            response_text = normalize_response_text(normalized_obj)
            sample = CleanedSample(
                prompt=prompt,
                response_text=response_text,
                source_line=line_no,
                parse_method=parse_method,
            )
            cleaned_all.append(sample)
            parse_methods[parse_method] += 1
            stats["usable_before_dedup"] += 1

            existing = best_by_prompt.get(prompt)
            if existing is None or sample.priority > existing.priority:
                best_by_prompt[prompt] = sample

    deduped = list(best_by_prompt.values())
    train_samples, val_samples = split_records(deduped, args.val_ratio, args.seed)

    messages_all = [
        build_messages_record(sample.prompt, sample.response_text) for sample in deduped
    ]
    messages_train = [
        build_messages_record(sample.prompt, sample.response_text)
        for sample in train_samples
    ]
    messages_val = [
        build_messages_record(sample.prompt, sample.response_text) for sample in val_samples
    ]
    pairs_all = [
        build_pair_record(sample.prompt, sample.response_text) for sample in deduped
    ]

    messages_all_path = output_base.with_suffix(".sft.messages.jsonl")
    messages_train_path = output_base.with_suffix(".sft.train.messages.jsonl")
    messages_val_path = output_base.with_suffix(".sft.val.messages.jsonl")
    pairs_all_path = output_base.with_suffix(".sft.prompt_response.jsonl")
    report_path = output_base.with_suffix(".sft.report.json")

    write_jsonl(messages_all_path, messages_all)
    write_jsonl(messages_train_path, messages_train)
    write_jsonl(messages_val_path, messages_val)
    write_jsonl(pairs_all_path, pairs_all)

    duplicate_groups = sum(1 for count in prompt_occurrences.values() if count > 1)
    duplicate_extra_records = sum(count - 1 for count in prompt_occurrences.values() if count > 1)

    report = {
        "input_file": str(input_path),
        "required_keys": REQUIRED_KEYS,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "counts": {
            "total_records": stats["total_records"],
            "usable_before_dedup": stats["usable_before_dedup"],
            "dropped_records": stats["total_records"] - stats["usable_before_dedup"],
            "deduped_records": len(deduped),
            "train_records": len(train_samples),
            "val_records": len(val_samples),
            "duplicate_prompt_groups": duplicate_groups,
            "duplicate_prompt_extra_records": duplicate_extra_records,
        },
        "parse_methods": dict(parse_methods),
        "drop_reasons": {
            key: value
            for key, value in stats.items()
            if key.startswith("dropped_") and value
        },
        "dropped_examples": dropped_examples,
        "dedup_rule": "Prefer higher parse quality, then shorter assistant JSON, then earlier source line.",
        "cleaning_rules": [
            "Drop <think> reasoning blocks and keep only the final assistant answer.",
            "Remove Markdown code fences around JSON if present.",
            "Recover outputs with harmless trailing braces when possible.",
            "Keep only records whose final answer is a valid JSON object with the required 7 keys.",
            "Normalize assistant outputs into compact JSON strings.",
            "Deduplicate by prompt before splitting train/val.",
        ],
        "output_files": {
            "messages_all": str(messages_all_path),
            "messages_train": str(messages_train_path),
            "messages_val": str(messages_val_path),
            "prompt_response_all": str(pairs_all_path),
        },
    }

    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"Source: {input_path}")
    print(f"Usable before dedup: {stats['usable_before_dedup']}")
    print(f"Deduped usable: {len(deduped)}")
    print(f"Train: {len(train_samples)}")
    print(f"Val: {len(val_samples)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
