"""Validate the JSONL conversation files before training."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = (ROOT / "data" / "train.jsonl", ROOT / "data" / "eval.jsonl", ROOT / "data" / "test.jsonl")


def validate_file(path: Path) -> set[str]:
    prompts = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {exc}") from exc
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{path.name}:{line_number}: expected exactly two messages")
        if [message.get("role") for message in messages] != ["user", "assistant"]:
            raise ValueError(f"{path.name}:{line_number}: expected user then assistant roles")
        if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages):
            raise ValueError(f"{path.name}:{line_number}: message content must be non-empty text")
        prompts.add(messages[0]["content"].strip())
    if not prompts:
        raise ValueError(f"{path.name}: no conversations found")
    return prompts


def main() -> None:
    prompt_sets = {path: validate_file(path) for path in FILES}
    for left, right in ((FILES[0], FILES[1]), (FILES[0], FILES[2]), (FILES[1], FILES[2])):
        overlap = prompt_sets[left] & prompt_sets[right]
        if overlap:
            raise ValueError(f"duplicate prompts in {left.name} and {right.name}: {sorted(overlap)!r}")
    print("Training, validation, and test JSONL files look structurally valid and have no repeated prompts.")


if __name__ == "__main__":
    main()
