from typing import List
import torch

from gpt_llm.config import (
    FINAL_CHECKPOINT_FILE,
    MERGES_PATH,
    VOCAB_PATH,
)
from gpt_llm.gpt_model.model.gpt_model import GPTModel
from gpt_llm.tokenization.tokenizer.byte_pair_level_regex_tokenizer import (
    BytePairLevelRegexTokenizer,
)
from gpt_llm.user_input.user_input import get_user_input


def main() -> None:
    """
    End-to-end LLM inference orchestration pipeline:
        1. Capture user prompt
        2. Encode prompt into token IDs via BytePairLevelRegexTokenizer
        3. Load pre-trained GPTModel checkpoint and generate new tokens
        4. Decode generated token IDs back into readable text
    """
    try:
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ------ Step 01: Load Tokenizer & Pre-Trained GPT Model ------
        tokenizer = BytePairLevelRegexTokenizer()
        tokenizer.load(vocab_file=VOCAB_PATH, merges_file=MERGES_PATH)

        model, _ = GPTModel.load(FINAL_CHECKPOINT_FILE, device=device)

        # ------ Step 02: Capture Raw User Prompt ------
        prompt: str = get_user_input()

        # ------ Step 03: Encode Prompt -> Token IDs ------
        prompt_ids: List[int] = tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("Encoded prompt produced zero tokens. Please enter valid text.")

        input_tensor: torch.Tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        # ------ Step 04: Autoregressive Text Generation ------
        output_tensor: torch.Tensor = model.generate(
            prompt_ids=input_tensor,
            max_new_tokens=100,
            temperature=0.45,
            top_k=20,
        )

        # ------ Step 05: Decode Output Tokens -> Text ------
        generated_text: str = tokenizer.decode(output_tensor[0].tolist())

        # ------ Step 06: Display Clean Terminal Output ------
        print("\n----------------------Input-----------------------")
        print(prompt)
        print("----------------------- Output -------------------------------")
        print(generated_text)

    except (TypeError, ValueError, FileNotFoundError, KeyError) as error:
        print(f"\n[Pipeline Error] {error}")


if __name__ == "__main__":
    main()

# to run this script use python -m gpt_llm.orchestration.main
