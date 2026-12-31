"""Streamlit chat UI for the fine-tuned LLM chatbot."""

import json
import os
from pathlib import Path

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = Path(__file__).parent / "models" / "general_chatbot_lora"
SYSTEM_PROMPT = (
    "You are a helpful general-purpose chatbot. Respond naturally to questions "
    "and everyday tasks using clear, concise language. Ask a focused follow-up "
    "when important details are missing, and be honest when you are unsure. "
    "Do not invent facts."
)


@st.cache_resource(show_spinner="Loading the language model…")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype="auto",
        device_map="auto",
    )
    if ADAPTER_DIR.exists():
        with (ADAPTER_DIR / "adapter_config.json").open(encoding="utf-8") as config_file:
            adapter_base = json.load(config_file).get("base_model_name_or_path")
        if adapter_base and adapter_base != BASE_MODEL:
            raise ValueError(
                f"This adapter was trained for {adapter_base}, but BASE_MODEL is {BASE_MODEL}. "
                "Use the matching base model or retrain the adapter."
            )
        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    return tokenizer, model


st.set_page_config(page_title="LLM Chatbot", page_icon="💬")
st.title("💬 LLM Chatbot")
st.caption("A simple, general-purpose conversational assistant.")

if not ADAPTER_DIR.exists():
    st.info("No trained adapter found yet. Run `python -m src.train` to fine-tune the starter model.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Type a message…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        tokenizer, model = load_model()
        conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
        conversation.extend(st.session_state.messages[-10:])
        inputs = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                output = model.generate(
                    **inputs,
                    max_new_tokens=280,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                answer = tokenizer.decode(
                    output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
                ).strip()
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    except Exception as exc:
        st.error(f"Could not load or run the model: {exc}")
