
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from gpt_llm.config import (
    FINEWEB_TEXT_PATH,
    SMOLTALK_JSONL_PATH,
    SMOLTALK_TEXT_PATH,
)


# ============================================================
# FINEWEB-EDU DOWNLOADER
# Original implementation preserved.
# ============================================================

def download_fineweb_edu(
    output_path: Path = FINEWEB_TEXT_PATH,
    target_mb: float = 200.0,
) -> None:
    """
    Streams English educational articles from FineWeb-Edu
    and saves them offline, separated by <|endoftext|>.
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


# ============================================================
# CONVERSATIONAL DATA FORMATTING
# ============================================================

def _format_chat_messages(messages: List[Dict[str, str]]) -> str:
    """
    Converts conversation messages into the model's
    special-token dialogue format.
    """
    parts: List[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue

        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()

        if not content:
            continue

        if role in ("system", "user", "assistant"):
            parts.append(f"<|{role}|>\n{content}")

    if not parts:
        return ""

    return "\n".join(parts) + "\n<|endoftext|>\n"


def _extract_chat_messages(sample: Dict) -> List[Dict[str, str]]:
    """
    Extracts conversations from supported dataset formats.

    Supported:
    - SmolTalk: messages
    - UltraChat: messages
    - Dolly: instruction, context, response
    """
    messages = sample.get("messages")

    if isinstance(messages, list):
        return messages

    instruction = str(sample.get("instruction", "")).strip()
    context = str(sample.get("context", "")).strip()
    response = str(sample.get("response", "")).strip()

    if instruction and response:
        user_content = instruction

        if context:
            user_content += "\n\nContext:\n" + context

        return [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response},
        ]

    return []


# ============================================================
# CONVERSATIONAL DATASET DOWNLOADER
# Optimized multi-source implementation.
# ============================================================

def download_smoltalk_chat(
    text_output_path: Path = SMOLTALK_TEXT_PATH,
    jsonl_output_path: Path = SMOLTALK_JSONL_PATH,
    target_mb: float = 512.0,
    max_chars_per_dialogue: int = 900,
) -> None:
    """
    Downloads conversational data from multiple Hugging Face datasets.

    Source priority:
    1. SmolTalk everyday-conversations
    2. SmolTalk all
    3. UltraChat 200K
    4. Databricks Dolly 15K

    Features:
    - Automatic source switching.
    - Duplicate detection using BLAKE2.
    - Buffered file writing.
    - Efficient UTF-8 encoding.
    - Record-based progress reporting.
    - TXT and JSONL output.
    """

    target_bytes = int(target_mb * 1024 * 1024)

    text_output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_output_path.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Dataset configuration
    # --------------------------------------------------------

    sources = [
        {
            "name": "SmolTalk - Everyday",
            "repo": "HuggingFaceTB/smoltalk",
            "config": "everyday-conversations",
            "split": "train",
        },
        {
            "name": "SmolTalk - All",
            "repo": "HuggingFaceTB/smoltalk",
            "config": "all",
            "split": "train",
        },
        {
            "name": "UltraChat 200K",
            "repo": "HuggingFaceH4/ultrachat_200k",
            "config": "default",
            "split": "train_sft",
        },
        {
            "name": "Databricks Dolly 15K",
            "repo": "databricks/databricks-dolly-15k",
            "config": None,
            "split": "train",
        },
    ]

    # --------------------------------------------------------
    # Download statistics
    # --------------------------------------------------------

    bytes_written = 0
    convo_count = 0
    processed_count = 0
    skipped_count = 0
    duplicate_count = 0
    failed_sources = 0

    seen_hashes = set()

    next_log_mb = 25
    log_every_records = 10000

    start_time = time.perf_counter()

    print(
        f"\n[2/2] Downloading conversational datasets "
        f"(target: {target_mb:.0f} MB)"
    )

    # --------------------------------------------------------
    # Buffered output files
    # --------------------------------------------------------

    with (
        text_output_path.open(
            "w",
            encoding="utf-8",
            buffering=1024 * 1024,
        ) as txt_f,

        jsonl_output_path.open(
            "w",
            encoding="utf-8",
            buffering=1024 * 1024,
        ) as jsonl_f,
    ):

        # ----------------------------------------------------
        # Process each dataset
        # ----------------------------------------------------

        for source_index, source in enumerate(sources, start=1):

            if bytes_written >= target_bytes:
                break

            print(
                f"\n  [{source_index}/{len(sources)}] "
                f"Trying: {source['name']}",
                flush=True,
            )

            source_start = time.perf_counter()

            source_count = 0
            source_processed = 0

            try:

                # Prepare Hugging Face arguments.
                load_args = {
                    "path": source["repo"],
                    "split": source["split"],
                    "streaming": True,
                }

                if source["config"] is not None:
                    load_args["name"] = source["config"]

                dataset = load_dataset(**load_args)

                # ------------------------------------------------
                # Iterate over streamed records
                # ------------------------------------------------

                for sample in dataset:

                    if bytes_written >= target_bytes:
                        break

                    processed_count += 1
                    source_processed += 1

                    # Extract conversation.
                    messages = _extract_chat_messages(sample)

                    if len(messages) < 2:
                        skipped_count += 1
                        continue

                    # Format conversation.
                    formatted = _format_chat_messages(messages)

                    if not formatted:
                        skipped_count += 1
                        continue

                    # Character-length filtering.
                    if len(formatted) > max_chars_per_dialogue:
                        skipped_count += 1
                        continue

                    # Encode only once.
                    encoded = formatted.encode("utf-8")

                    # Fast duplicate detection.
                    digest = hashlib.blake2b(
                        encoded,
                        digest_size=16,
                    ).digest()

                    if digest in seen_hashes:
                        duplicate_count += 1
                        continue

                    seen_hashes.add(digest)

                    # Write formatted text.
                    txt_f.write(formatted)

                    # Write original structured messages.
                    jsonl_f.write(
                        json.dumps(
                            {"messages": messages},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ) + "\n"
                    )

                    # Update statistics.
                    encoded_len = len(encoded)

                    bytes_written += encoded_len
                    convo_count += 1
                    source_count += 1

                    # --------------------------------------------
                    # Size-based progress logging
                    # --------------------------------------------

                    current_mb = bytes_written / (1024 * 1024)

                    if current_mb >= next_log_mb:

                        elapsed = time.perf_counter() - start_time

                        speed = (
                            bytes_written / (1024 * 1024) / elapsed
                            if elapsed > 0
                            else 0
                        )

                        print(
                            f"     Saved: {current_mb:6.2f} MB / "
                            f"{target_mb:.0f} MB | "
                            f"Dialogues: {convo_count:,} | "
                            f"Speed: {speed:.2f} MB/s",
                            flush=True,
                        )

                        next_log_mb += 25

                    # --------------------------------------------
                    # Record-based progress logging
                    # --------------------------------------------

                    if source_processed % log_every_records == 0:

                        elapsed_source = (
                            time.perf_counter() - source_start
                        )

                        records_per_second = (
                            source_processed / elapsed_source
                            if elapsed_source > 0
                            else 0
                        )

                        print(
                            f"     Processed: {source_processed:,} records | "
                            f"Accepted: {source_count:,} | "
                            f"Speed: {records_per_second:.0f} records/s",
                            flush=True,
                        )

                # ------------------------------------------------
                # Source completion
                # ------------------------------------------------

                print(
                    f"  [Source exhausted] {source['name']} | "
                    f"Processed: {source_processed:,} | "
                    f"Saved: {source_count:,} | "
                    f"Time: {time.perf_counter() - source_start:.1f}s",
                    flush=True,
                )

            except Exception as exc:

                failed_sources += 1

                print(
                    f"\n  [Source failed] {source['name']}: {exc}",
                    flush=True,
                )

                print(
                    "  Moving to the next dataset...",
                    flush=True,
                )

                continue

            # Flush after each source to preserve completed data.
            txt_f.flush()
            jsonl_f.flush()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    elapsed = time.perf_counter() - start_time
    final_mb = bytes_written / (1024 * 1024)

    average_speed = (
        final_mb / elapsed
        if elapsed > 0
        else 0
    )

    print("\n========== DOWNLOAD SUMMARY ==========")

    print(f"Target size       : {target_mb:.2f} MB")
    print(f"Downloaded        : {final_mb:.2f} MB")
    print(f"Dialogues saved   : {convo_count:,}")
    print(f"Records processed : {processed_count:,}")
    print(f"Invalid/skipped   : {skipped_count:,}")
    print(f"Duplicates        : {duplicate_count:,}")
    print(f"Failed sources    : {failed_sources}")

    print(f"Average speed     : {average_speed:.2f} MB/s")
    print(f"Total time        : {elapsed:.2f} seconds")

    if bytes_written < target_bytes:

        print(
            "\n[Warning] All available sources were exhausted "
            "or failed before reaching the requested target."
        )

    else:

        print(
            "\n[Done] Requested conversational dataset target reached."
        )

    print(f"\nText : {text_output_path}")
    print(f"JSONL: {jsonl_output_path}")


# Run:
# python -m gpt_llm.tokenization.corpus.download_datasets