from pathlib import Path
from typing import Optional

import torch

from gpt_llm.config import (
    BEST_CHECKPOINT_FILE,
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    SFT_BEST_CHECKPOINT_FILE,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.model.gpt_model import GPTModel
from gpt_llm.parameters import (
    ASSISTANT_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
)
from gpt_llm.tokenization.tokenizer.byte_pair_regex_tokenizer import BPRT

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def format_single_turn_prompt(
    user_message: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """
    Formats a single standalone user message into the model's special-token chat
    template ending with `<|assistant|>\n` (no prior conversation history).
    """
    return (
        f"{SYSTEM_TOKEN}\n{system_prompt.strip()}\n{EOS_TOKEN}\n"
        f"{USER_TOKEN}\n{user_message.strip()}\n{EOS_TOKEN}\n"
        f"{ASSISTANT_TOKEN}\n"
    )


def extract_assistant_reply(decoded_text: str) -> str:
    """
    Extracts only the newly generated assistant reply and strips any trailing
    special tokens (`<|endoftext|>`, `<|pad|>`, `<|user|>`, `<|system|>`).
    """
    if ASSISTANT_TOKEN in decoded_text:
        reply = decoded_text.rsplit(ASSISTANT_TOKEN, 1)[-1]
    else:
        reply = decoded_text

    for stop_tok in (EOS_TOKEN, PAD_TOKEN, USER_TOKEN, SYSTEM_TOKEN):
        if stop_tok in reply:
            reply = reply.split(stop_tok, 1)[0]

    return reply.strip()


def orchestration(
    turns: Optional[int] = None,
    checkpoint_path: Optional[str | Path] = None,
    vocab_file: str | Path = VOCAB_PATH,
    merges_file: str | Path = MERGES_PATH,
    max_new_tokens: int = 80,
    temperature: float = 0.55,
    top_k: int = 30,
    top_p: float = 0.9,
    repetition_penalty: float = 1.22,
    penalty_window: int = 64,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    device: Optional[str] = None,
) -> None:
    """
    Stateless interactive prompt loop (every message is completely fresh):
    - If `turns` is an integer (e.g., 3), runs for 3 independent prompts.
    - If `turns` is None, runs infinitely until the user types `exit` or `quit`.
    """
    try:
        if device is None or device == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)

        # 1. Load trained BPRT tokenizer
        tokenizer = BPRT()
        tokenizer.load(vocab_file=vocab_file, merges_file=merges_file)
        stop_id: int = tokenizer.token_to_id(EOS_TOKEN)

        # 2. Load SFT chat checkpoint if available, otherwise best/final pre-trained checkpoint
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
        elif Path(SFT_BEST_CHECKPOINT_FILE).exists():
            ckpt = Path(SFT_BEST_CHECKPOINT_FILE)
        elif Path(BEST_CHECKPOINT_FILE).exists():
            ckpt = Path(BEST_CHECKPOINT_FILE)
        else:
            ckpt = Path(FINAL_CHECKPOINT_FILE)

        model, _ = GPTModel.load(ckpt, device=resolved_device)
        model.eval()

        turn_count: int = 0
        max_prompt_tokens: int = max(32, model.context_size - max_new_tokens)

        print(f"Loaded model from: {ckpt} (Device: {resolved_device})")
        print("Type 'exit' or 'quit' to end the session.\n")

        while turns is None or turn_count < turns:
            user_msg = input("user : ").strip()
            if not user_msg:
                continue
            if user_msg.lower() in ("exit", "quit"):
                break

            formatted_prompt = format_single_turn_prompt(
                user_message=user_msg,
                system_prompt=system_prompt,
            )
            prompt_ids = tokenizer.encode(formatted_prompt)[-max_prompt_tokens:]
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)

            output_tensor = model.generate(
                prompt_ids=input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                penalty_window=penalty_window,
                stop_token_id=stop_id,
            )

            new_token_ids = output_tensor[0, len(prompt_ids) :].tolist()
            assistant_reply = extract_assistant_reply(tokenizer.decode(new_token_ids))

            print(f"LLM : {assistant_reply}\n")
            turn_count += 1

    except (TypeError, ValueError, FileNotFoundError, KeyError) as error:
        print(f"\n[Pipeline Error] {error}")


if __name__ == "__main__":
    orchestration()