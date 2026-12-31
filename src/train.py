"""Fine-tune a small instruction model with supervised LoRA adapters."""

import os
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OUTPUT_DIR = ROOT / "models" / "general_chatbot_lora"
SEED = 42
SYSTEM_PROMPT = (
    "You are a helpful general-purpose chatbot. Respond naturally to questions "
    "and everyday tasks using clear, concise language. Ask a focused follow-up "
    "when important details are missing, and be honest when you are unsure. "
    "Do not invent facts."
)


def to_prompt_completion(example: dict) -> dict:
    """Keep the user prompt as context and train only on the assistant reply."""
    messages = example.get("messages", [])
    if (
        len(messages) != 2
        or messages[0].get("role") != "user"
        or messages[1].get("role") != "assistant"
    ):
        raise ValueError("Each training row must contain one user message and one assistant reply.")
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            messages[0],
        ],
        "completion": [messages[1]],
    }


def main() -> None:
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(ROOT / "data" / "train.jsonl"),
            "validation": str(ROOT / "data" / "eval.jsonl"),
        },
    )
    dataset = dataset.map(to_prompt_completion, remove_columns=["messages"])
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        seed=SEED,
        data_seed=SEED,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=1024,
        completion_only_loss=True,
        report_to="none",
        fp16=False,
        bf16=False,
    )
    trainer = SFTTrainer(
        model=BASE_MODEL,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR))
    print(f"Saved LoRA adapter to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
