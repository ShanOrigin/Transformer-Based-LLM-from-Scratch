import json
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from gpt_llm.config import (
    FINEWEB_TEXT_PATH,
    SMOLTALK_JSONL_PATH,
    SMOLTALK_TEXT_PATH,
)


def download_fineweb_edu(
    output_path: Path = FINEWEB_TEXT_PATH,
    target_mb: float = 200.0,
) -> None:
    """
    Streams English educational articles from `HuggingFaceFW/fineweb-edu`
    (`sample-10BT` subset) and saves them offline to `data_sets/` separated by
    `<|endoftext|>` until `target_mb` megabytes are written.
    """
    target_bytes: int = int(target_mb * 1024 * 1024)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/2] Streaming FineWeb-Edu (target: {target_mb:.0f} MB) -> {output_path}")
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    bytes_written: int = 0
    doc_count: int = 0
    next_log_mb: int = 25

    with output_path.open("w", encoding="utf-8") as f:
        for sample in dataset:
            text: str = sample.get("text", "").strip()
            if not text:
                continue

            formatted_doc: str = f"{text}\n<|endoftext|>\n"
            encoded_len: int = len(formatted_doc.encode("utf-8"))

            f.write(formatted_doc)
            bytes_written += encoded_len
            doc_count += 1

            current_mb: float = bytes_written / (1024 * 1024)
            if current_mb >= next_log_mb:
                print(
                    f"  Saved {current_mb:6.1f} MB / {target_mb:.0f} MB "
                    f"({doc_count:,} articles)..."
                )
                next_log_mb += 25

            if bytes_written >= target_bytes:
                break

    print(
        f"  [Done] FineWeb-Edu saved: {bytes_written / (1024 * 1024):.2f} MB "
        f"({doc_count:,} articles) -> {output_path}"
    )

def _format_chat_messages(messages: List[Dict[str, str]]) -> str:
    """
    Converts a list of Hugging Face chat dicts (`role`, `content`) into your
    model's special-token dialogue format:
        <|system|> ... <|user|> ... <|assistant|> ... <|endoftext|>
    """
    parts: List[str] = []
    for msg in messages:
        role: str = msg.get("role", "").strip().lower()
        content: str = msg.get("content", "").strip()
        if not content:
            continue

        if role == "system":
            parts.append(f"<|system|>\n{content}")
        elif role == "user":
            parts.append(f"<|user|>\n{content}")
        elif role == "assistant":
            parts.append(f"<|assistant|>\n{content}")

    if not parts:
        return ""

    return "\n".join(parts) + "\n<|endoftext|>\n"



def download_smoltalk_chat(
    text_output_path: Path = SMOLTALK_TEXT_PATH,
    jsonl_output_path: Path = SMOLTALK_JSONL_PATH,
    target_mb: float = 15.0,
    max_chars_per_dialogue: int = 900,
) -> None:
    """
    Streams English multi-turn conversations from `HuggingFaceTB/smoltalk`
    (prioritizing `everyday-conversations` first, then `all` filtered to concise
    dialogues that fit comfortably inside `CONTEXT_SIZE = 256`).
    Saves both `.txt` and `.jsonl` files offline into `data_sets/`.
    """
    target_bytes: int = int(target_mb * 1024 * 1024)
    text_output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[2/2] Streaming SmolTalk Conversations (target: {target_mb:.0f} MB)")

    subsets_to_stream = ["everyday-conversations", "all"]
    bytes_written: int = 0
    convo_count: int = 0

    with (
        text_output_path.open("w", encoding="utf-8") as txt_f,
        jsonl_output_path.open("w", encoding="utf-8") as jsonl_f,
    ):
        for subset in subsets_to_stream:
            if bytes_written >= target_bytes:
                break

            print(f"  -> Streaming subset: '{subset}'...")
            dataset = load_dataset(
                "HuggingFaceTB/smoltalk",
                name=subset,
                split="train",
                streaming=True,
            )

            for sample in dataset:
                messages: List[Dict[str, str]] = sample.get("messages", [])
                if not messages or len(messages) < 2:
                    continue

                formatted: str = _format_chat_messages(messages)
                if not formatted or len(formatted) > max_chars_per_dialogue:
                    continue

                encoded_len: int = len(formatted.encode("utf-8"))
                txt_f.write(formatted)
                jsonl_f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")

                bytes_written += encoded_len
                convo_count += 1

                if convo_count % 2500 == 0:
                    print(
                        f"     Saved {bytes_written / (1024 * 1024):5.2f} MB / {target_mb:.0f} MB "
                        f"({convo_count:,} dialogues)..."
                    )

                if bytes_written >= target_bytes:
                    break

    print(
        f"  [Done] SmolTalk saved: {bytes_written / (1024 * 1024):.2f} MB "
        f"({convo_count:,} dialogues)"
    )
    print(f"         Text : {text_output_path}")
    print(f"         JSONL: {jsonl_output_path}")


if __name__ == "__main__":
    download_fineweb_edu(target_mb=200.0)
    download_smoltalk_chat(target_mb=15.0)
    print("\nAll offline datasets downloaded and saved inside data_sets/!")


# to run this file use below command
# python -m gpt_llm.tokenization.corpus.download_datasets