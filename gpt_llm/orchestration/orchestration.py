from pathlib import Path
from typing import Dict, List, Optional

import torch

from gpt_llm.config import (
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    SFT_FINAL_CHECKPOINT_FILE,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.model.gpt_model import GPTModel
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def format_chat_history(
    history: List[Dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """
    Formats conversation turns into the model's special-token dialogue template
    ending with `<|assistant|>\n` so the model generates the assistant's reply.
    """
    parts: List[str] = [f"<|system|>\n{system_prompt.strip()}\n<|endoftext|>"]

    for turn in history:
        role = turn["role"]
        content = turn["content"].strip()
        if role == "user":
            parts.append(f"<|user|>\n{content}\n<|endoftext|>")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}\n<|endoftext|>")

    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def extract_assistant_reply(decoded_text: str) -> str:
    """
    Extracts only the newly generated assistant reply after the final `<|assistant|>`
    tag and strips trailing `<|endoftext|>` or `<|pad|>` tokens.
    """
    if "<|assistant|>" in decoded_text:
        reply = decoded_text.rsplit("<|assistant|>", 1)[-1]
    else:
        reply = decoded_text

    for stop_tok in ("<|endoftext|>", "<|pad|>", "<|user|>", "<|system|>"):
        if stop_tok in reply:
            reply = reply.split(stop_tok, 1)[0]

    return reply.strip()


def orchestration(
    turns: Optional[int] = None,
    checkpoint_path: Optional[str | Path] = None,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    max_new_tokens: int = 120,
    temperature: float = 0.6,
    top_k: int = 30,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> None:
    """
    Interactive multi-turn chat loop:
    - If `turns` is an integer (e.g., 3), runs for 3 user turns.
    - If `turns` is None, runs infinitely until the user types `exit` or `quit`.
    """
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load trained BPRT tokenizer
        tokenizer = BPRT()
        tokenizer.load(vocab_file=vocab_file, merges_file=merges_file)
        stop_id: int = tokenizer.token_to_id("<|endoftext|>")

        # 2. Load SFT chat checkpoint if available, otherwise pre-trained checkpoint
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
        elif Path(SFT_FINAL_CHECKPOINT_FILE).exists():
            ckpt = Path(SFT_FINAL_CHECKPOINT_FILE)
        else:
            ckpt = Path(FINAL_CHECKPOINT_FILE)

        model, _ = GPTModel.load(ckpt, device=device)
        model.eval()

        history: List[Dict[str, str]] = []
        turn_count: int = 0

        print(f"Loaded model from: {ckpt} (Device: {device})")
        print("Type 'exit' or 'quit' to end the conversation.\n")

        while turns is None or turn_count < turns:
            user_msg = input("user : ").strip()
            if not user_msg:
                continue
            if user_msg.lower() in ("exit", "quit"):
                break

            history.append({"role": "user", "content": user_msg})
            formatted_prompt = format_chat_history(history, system_prompt=system_prompt)

            prompt_ids = tokenizer.encode(user_msg)
            # Keep most recent tokens within context_size so generation has room
            max_prompt_len = max(1, model.context_size - 32)
            prompt_ids = prompt_ids[-max_prompt_len:]

            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            output_tensor = model.generate(
                prompt_ids=input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                stop_token_id=stop_id,
            )

            full_decoded = tokenizer.decode(output_tensor[0].tolist())
            assistant_reply = extract_assistant_reply(full_decoded)

            print(f"LLM : {assistant_reply}\n")

            history.append({"role": "assistant", "content": assistant_reply})
            turn_count += 1

    except (TypeError, ValueError, FileNotFoundError, KeyError) as error:
        print(f"\n[Pipeline Error] {error}")


if __name__ == "__main__":
    orchestration()