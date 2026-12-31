"""Generate comparable base-model and adapter answers for the held-out prompts."""

import csv
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = ROOT / "models" / "general_chatbot_lora"
TEST_FILE = ROOT / "data" / "test.jsonl"
OUTPUT_DIR = ROOT / "outputs"
SYSTEM_PROMPT = (
    "You are a helpful general-purpose chatbot. Respond naturally to questions "
    "and everyday tasks using clear, concise language. Ask a focused follow-up "
    "when important details are missing, and be honest when you are unsure. "
    "Do not invent facts."
)


def answer(tokenizer, model, prompt: str) -> str:
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    ).strip()


def main() -> None:
    rows = [json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype="auto",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.eval()

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "test_comparison.jsonl"
    score_path = OUTPUT_DIR / "test_score_sheet.csv"
    with output_path.open("w", encoding="utf-8") as results, score_path.open(
        "w", encoding="utf-8", newline=""
    ) as scores:
        writer = csv.DictWriter(
            scores,
            fieldnames=[
                "case_id",
                "prompt",
                "reference_answer",
                "base_answer",
                "adapter_answer",
                "base_correctness_1_5",
                "adapter_correctness_1_5",
                "base_usefulness_1_5",
                "adapter_usefulness_1_5",
                "base_instruction_following_1_5",
                "adapter_instruction_following_1_5",
                "notes",
            ],
        )
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            messages = row["messages"]
            prompt, reference = messages[0]["content"], messages[1]["content"]
            with model.disable_adapter():
                base_answer = answer(tokenizer, model, prompt)
            adapter_answer = answer(tokenizer, model, prompt)

            result = {
                "case_id": index,
                "prompt": prompt,
                "reference_answer": reference,
                "base_answer": base_answer,
                "adapter_answer": adapter_answer,
            }
            results.write(json.dumps(result, ensure_ascii=False) + "\n")
            writer.writerow(
                {
                    **result,
                    "base_correctness_1_5": "",
                    "adapter_correctness_1_5": "",
                    "base_usefulness_1_5": "",
                    "adapter_usefulness_1_5": "",
                    "base_instruction_following_1_5": "",
                    "adapter_instruction_following_1_5": "",
                    "notes": "",
                }
            )
            print(f"Evaluated {index}/{len(rows)}", flush=True)

    print(f"Saved paired answers to {output_path}")
    print(f"Saved blank manual score sheet to {score_path}")


if __name__ == "__main__":
    main()
