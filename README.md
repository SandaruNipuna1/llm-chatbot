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
python -m src.train
python -m streamlit run app.py
```

On Windows PowerShell, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then run the same three install/train/run commands above.

The training script saves adapter weights under `models/general_chatbot_lora/`. The app loads them from there. The included adapter requires the exact base model shown below. To use another model, set `BASE_MODEL` before both training and running the app, then retrain the adapter.

```bash
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct python -m src.train
```

In Windows PowerShell, set it with `$env:BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"` before training and starting the app.

## Improve the model responsibly

1. Add varied, high-quality examples to `data/train.jsonl`, one JSON object per line. Each object has a `messages` array with `user` and `assistant` turns.
2. Keep validation examples separate in `data/eval.jsonl`; they are used for model selection, so do not treat them as a final unbiased test.
3. Run training again, then inspect the validation prompts in the app.
4. For a quality claim, create a separate, untouched test set and compare the base model and adapter on the same prompts. Record factual accuracy, usefulness, and hallucinations.
5. Add examples for failure cases rather than just increasing the number of near-duplicates.

## Training run in this project

The included adapter was trained from `Qwen/Qwen2.5-0.5B-Instruct` on 38 general-purpose conversations for 3 epochs. Training applies loss to assistant replies, while user messages provide context. In the latest run, validation loss decreased from 2.50 after epoch 1 to 2.42 after epoch 3. The three examples in `data/eval.jsonl` are validation data used for model selection; they are too few to establish general chatbot quality. No independent test-set comparison is included, so the project makes no claim that fine-tuning improved answers. These loss values use assistant-reply tokens and should not be compared with earlier runs that trained on whole conversations.

The starter dataset is intentionally small and is for demonstrating the workflow, not for claiming a production-quality model. Model quality depends on the data, base model, hardware, and evaluation. Review the model card and license for any base model before distributing an adapter.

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
