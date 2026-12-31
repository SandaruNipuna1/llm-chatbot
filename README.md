# LLM Chatbot

A small, end-to-end project for fine-tuning an open language model and running it as a general-purpose chatbot.

## What this demonstrates

- **Problem framing:** a focused use case with a defined user and useful behavior.
- **Data:** editable conversational examples in `data/train.jsonl` and a small validation set in `data/eval.jsonl`.
- **Model adaptation:** supervised fine-tuning with a LoRA adapter using Hugging Face TRL and PEFT. The base model stays frozen; this is not training a foundation model from scratch.
- **Inference:** a Streamlit chat app that loads the fine-tuned adapter.
- **Evaluation:** a small validation set used during training for model selection. It is not an untouched final test set.

## Run locally

Requires Python 3.10+ and a machine with enough memory for the selected base model. A GPU is recommended for training; CPU training can be very slow. The app downloads the base model the first time it starts. Python 3.12 is the version used for this project.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.validate_data
python -m src.train
python -m streamlit run app.py
```

On Windows PowerShell, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same three install/train/run commands above.

The training script saves adapter weights under `models/general_chatbot_lora/`. The app loads them from there. The included adapter requires the exact base model shown below. To use another model, set `BASE_MODEL` before both training and running the app, then retrain the adapter.

Training uses seed 42 and the same system prompt as the app. The adapter currently checked into this repository predates that prompt alignment; retrain it with the current script before treating it as the output of the documented training recipe. The app keeps up to five complete turns, rejects messages over 8,000 characters, and has a Clear chat button.

```bash
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct python -m src.train
```

In Windows PowerShell, set it with `$env:BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"` before training and starting the app.

## Improve the model responsibly

1. Add varied, high-quality examples to `data/train.jsonl`, one JSON object per line. Each object has a `messages` array with `user` and `assistant` turns.
2. Keep validation examples separate in `data/eval.jsonl`; they are used for model selection, so do not treat them as a final unbiased test. Three examples are far too few for reliable selection.
3. Run `python -m src.validate_data` to check JSONL structure and duplicate prompts. `data/test.jsonl` contains 100 starter holdout prompts for manual review. It is not used by training or model selection. The examples are a hand-built project check, not a representative benchmark.
4. Compare base and adapter answers on these same prompts. Record factual accuracy, usefulness, instruction following, and hallucinations. Use a broader, independently reviewed set before making general quality claims.
5. Add examples for failure cases rather than just increasing the number of near-duplicates.

## Training run in this project

The included adapter was trained from `Qwen/Qwen2.5-0.5B-Instruct` on 38 general-purpose conversations for 3 epochs with seed 42. Training applies loss to assistant replies, while user messages provide context. In this run, validation loss decreased from 2.43 after epoch 1 to 2.29 after epoch 3. The three validation examples are too few to establish general chatbot quality. No base-versus-adapter test comparison is included, so the project makes no claim that fine-tuning improved answers. These loss values describe the checked-in adapter and don’t apply to future retraining runs.

The starter dataset is intentionally small and is for demonstrating the workflow, not for claiming a production-quality model. Model quality depends on the data, base model, hardware, and evaluation. Review the model card and license for any base model before distributing an adapter.

## Licensing

The project code is licensed under MIT; see `LICENSE`. The base model and its weights are separately licensed by their publisher. Check the Qwen model card and license before redistributing model-derived files or using this project commercially. The app downloads the base tokenizer, so tokenizer copies emitted during training are not needed in this repository.

## Project layout

```text
app.py                 Streamlit chatbot UI
src/train.py           LoRA supervised fine-tuning entry point
data/train.jsonl       Training conversations
data/eval.jsonl        Small validation set used during training
models/general_chatbot_lora/ Fine-tuned LoRA adapter used by the app
```

## Example questions

- “I have a support-ticket dataset. How would you build a useful classifier?”
- “Why can accuracy be misleading for fraud detection?”
- “How would you tell whether a RAG system is actually improving answers?”

## Next steps

- Add an untouched test set and a scoring sheet to compare base vs. fine-tuned outputs.
- Add data validation and a train/validation split for larger datasets.
- Add retrieval over project-specific notes if the assistant needs frequently changing factual material; fine-tuning is better suited to response behavior than storing a changing knowledge base.
- Deploy only after reviewing privacy, latency, model licensing, and failure handling.

## Compare base and adapter

Run `python -m src.evaluate` to generate both models’ answers for every prompt in `data/test.jsonl` using deterministic decoding. It writes `outputs/test_comparison.jsonl` and a blank manual rubric at `outputs/test_score_sheet.csv`. Score correctness, usefulness, and instruction following from 1 to 5; higher is better. The generated outputs and scores are local artifacts and are ignored by Git.
