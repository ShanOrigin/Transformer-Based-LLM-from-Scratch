import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from gpt_llm.config import GPT_SPLIT_PATTERN, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import SPECIAL_TOKENS, VOCAB_SIZE


class BPRT:
    """
    Byte-Pair Regex Tokenizer (BPRT).

    Fast Byte-Level BPE tokenizer using GPT-style regex pre-tokenization,
    streaming full-corpus frequency accumulation, an inverted pair-to-chunk
    index with a lazy max-heap for O(log N) merges, chunk-level caching for
    inference, and atomic special-token support.
    """

    BASE_VOCAB_SIZE: int = 256
    DEFAULT_CHUNK_BYTES: int = 25 * 1024 * 1024  # 25 MB per streaming pass

    def __init__(
        self,
        pattern: str = GPT_SPLIT_PATTERN,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        self._pattern: str = pattern
        self._compiled_pattern: re.Pattern = re.compile(self._pattern)

        self._special_tokens_list: List[str] = list(dict.fromkeys(special_tokens))
        self._special_token_to_id: Dict[str, int] = {}
        self._special_split_regex: Optional[re.Pattern] = None

        self._merges: Dict[Tuple[int, int], int] = {}
        self._vocab: Dict[int, bytes] = {}
        self._bytes_to_id: Dict[bytes, int] = {}
        self._encode_cache: Dict[bytes, List[int]] = {}

        self._reset_state()

    def _reset_state(self) -> None:
        """Resets vocabulary, reverse lookup, merges, and caches to 256 base bytes."""
        self._merges.clear()
        self._encode_cache.clear()
        self._special_token_to_id.clear()
        self._vocab = {i: bytes([i]) for i in range(self.BASE_VOCAB_SIZE)}
        self._bytes_to_id = {bytes([i]): i for i in range(self.BASE_VOCAB_SIZE)}

    def _register_special_tokens(self, start_id: int) -> None:
        """Assigns contiguous IDs to special tokens and builds splitter regex."""
        self._special_token_to_id.clear()
        for offset, token in enumerate(self._special_tokens_list):
            token_id = start_id + offset
            token_bytes = token.encode("utf-8")
            self._special_token_to_id[token] = token_id
            self._vocab[token_id] = token_bytes
            self._bytes_to_id[token_bytes] = token_id

        if self._special_tokens_list:
            escaped = "|".join(re.escape(tok) for tok in self._special_tokens_list)
            self._special_split_regex = re.compile(f"({escaped})")
        else:
            self._special_split_regex = None

    @staticmethod
    def _merge_pair(
        chunk: Tuple[int, ...], pair: Tuple[int, int], new_id: int
    ) -> Tuple[int, ...]:
        """Replaces all non-overlapping occurrences of `pair` in `chunk` with `new_id`."""
        n = len(chunk)
        if n < 2:
            return chunk

        merged: List[int] = []
        first, second = pair
        i = 0
        while i < n:
            if i < n - 1 and chunk[i] == first and chunk[i + 1] == second:
                merged.append(new_id)
                i += 2
            else:
                merged.append(chunk[i])
                i += 1
        return tuple(merged)

    def _strip_special_tokens(self, text: str) -> List[str]:
        """Splits text on special tokens and returns only normal text segments."""
        if self._special_split_regex is None:
            return [text]
        special_set = set(self._special_tokens_list)
        return [
            seg
            for seg in self._special_split_regex.split(text)
            if seg and seg not in special_set
        ]

    def _accumulate_chunk_counts(
        self,
        file_path: Path,
        max_train_bytes: int,
        show_progress: bool = True,
    ) -> Counter[Tuple[int, ...]]:
        """
        Streams the entire corpus file in `max_train_bytes` slices (from 0% to 100%)
        and accumulates unique regex-split byte-tuple frequencies without loading the
        whole file into RAM at once.
        """
        total_bytes: int = file_path.stat().st_size
        processed_bytes: int = 0
        chunk_counter: Counter[Tuple[int, ...]] = Counter()

        with file_path.open("r", encoding="utf-8") as f:
            while True:
                lines = f.readlines(max_train_bytes)
                if not lines:
                    break

                text_slice = "".join(lines)
                for segment in self._strip_special_tokens(text_slice):
                    for match in self._compiled_pattern.findall(segment):
                        chunk_counter[tuple(match.encode("utf-8"))] += 1

                processed_bytes += len(text_slice.encode("utf-8"))
                if show_progress and total_bytes > 0:
                    pct = min(100.0, (processed_bytes / total_bytes) * 100.0)
                    print(
                        f"  [BPRT] Scanning Corpus: {pct:6.2f}% "
                        f"({processed_bytes / (1024 * 1024):.1f}/{total_bytes / (1024 * 1024):.1f} MB | "
                        f"{len(chunk_counter):,} unique chunks)",
                        end="\r",
                    )

        if show_progress:
            print()
        return chunk_counter

    def _train_bpe_from_counts(
        self,
        chunk_counter: Counter[Tuple[int, ...]],
        target_vocab_size: int,
        show_progress: bool = True,
    ) -> None:
        """
        Trains BPE merges up to `target_vocab_size - len(special_tokens)` from
        accumulated chunk counts using an inverted index and lazy max-heap.
        """
        self._reset_state()

        num_special = len(self._special_tokens_list)
        bpe_target_size = target_vocab_size - num_special
        if bpe_target_size < self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size ({target_vocab_size}) must be >= {self.BASE_VOCAB_SIZE + num_special}."
            )

        chunks: List[Tuple[int, ...]] = list(chunk_counter.keys())
        freqs: List[int] = [chunk_counter[c] for c in chunks]

        pair_counts: Counter[Tuple[int, int]] = Counter()
        pair_to_chunks: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        for idx, (chunk, freq) in enumerate(zip(chunks, freqs)):
            if len(chunk) >= 2:
                for pair in zip(chunk, chunk[1:]):
                    pair_counts[pair] += freq
                    pair_to_chunks[pair].add(idx)

        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt > 0
        ]
        heapq.heapify(heap)

        num_merges = bpe_target_size - self.BASE_VOCAB_SIZE

        for step in range(num_merges):
            top_pair: Optional[Tuple[int, int]] = None
            while heap:
                neg_cnt, candidate = heapq.heappop(heap)
                actual = pair_counts.get(candidate, 0)
                if actual > 0 and -neg_cnt == actual:
                    top_pair = candidate
                    break

            if top_pair is None:
                break

            new_id = self.BASE_VOCAB_SIZE + step
            merged_bytes = self._vocab[top_pair[0]] + self._vocab[top_pair[1]]
            self._merges[top_pair] = new_id
            self._vocab[new_id] = merged_bytes
            self._bytes_to_id[merged_bytes] = new_id

            affected_ids = list(pair_to_chunks.pop(top_pair, ()))
            modified_pairs: Set[Tuple[int, int]] = set()

            for idx in affected_ids:
                old_chunk = chunks[idx]
                freq = freqs[idx]

                for p in zip(old_chunk, old_chunk[1:]):
                    pair_counts[p] -= freq
                    if p != top_pair:
                        pair_to_chunks[p].discard(idx)
                        modified_pairs.add(p)

                new_chunk = self._merge_pair(old_chunk, top_pair, new_id)
                chunks[idx] = new_chunk

                for p in zip(new_chunk, new_chunk[1:]):
                    pair_counts[p] += freq
                    pair_to_chunks[p].add(idx)
                    modified_pairs.add(p)

            pair_counts.pop(top_pair, None)

            for p in modified_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt > 0:
                    heapq.heappush(heap, (-cnt, p))

            if show_progress and ((step + 1) % 500 == 0 or (step + 1) == num_merges):
                pct = ((step + 1) / num_merges) * 100.0
                print(
                    f"  [BPRT] Training Merges: {pct:6.2f}% "
                    f"({step + 1}/{num_merges} merges | Vocab: {len(self._vocab)}/{bpe_target_size})",
                    end="\r",
                )

        if show_progress:
            print()

        # Reserve final IDs for special tokens (e.g., 8185..8191)
        self._register_special_tokens(start_id=len(self._vocab))

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        """Encodes a single UTF-8 byte chunk using learned merge priorities and caching."""
        cached = self._encode_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids: Tuple[int, ...] = tuple(chunk_bytes)
        while len(ids) >= 2:
            best_pair = min(
                set(zip(ids, ids[1:])),
                key=lambda p: self._merges.get(p, float("inf")),
            )
            if best_pair not in self._merges:
                break
            ids = self._merge_pair(ids, best_pair, self._merges[best_pair])

        result = list(ids)
        self._encode_cache[chunk_bytes] = result
        return result

    def fit(
        self,
        corpus_file: str | Path,
        vocab_size: int = VOCAB_SIZE,
        max_train_bytes: int = DEFAULT_CHUNK_BYTES,
        show_progress: bool = True,
    ) -> None:
        """
        Streams the entire `corpus_file` in `max_train_bytes` chunks (0% -> 100%)
        to accumulate global word frequencies, then trains the BPE vocabulary.
        """
        file_path = Path(corpus_file)
        if not file_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {file_path}")
        if max_train_bytes <= 0:
            raise ValueError(f"max_train_bytes must be positive, got {max_train_bytes}.")

        if show_progress:
            total_mb = file_path.stat().st_size / (1024 * 1024)
            slice_mb = max_train_bytes / (1024 * 1024)
            print(
                f"[BPRT] Fitting on '{file_path.name}' ({total_mb:.1f} MB total, "
                f"{slice_mb:.1f} MB/chunk) -> target vocab: {vocab_size}"
            )

        chunk_counter = self._accumulate_chunk_counts(
            file_path=file_path,
            max_train_bytes=max_train_bytes,
            show_progress=show_progress,
        )
        self._train_bpe_from_counts(
            chunk_counter=chunk_counter,
            target_vocab_size=vocab_size,
            show_progress=show_progress,
        )

    def fit_transform(
        self,
        corpus_file: str | Path,
        vocab_size: int = VOCAB_SIZE,
        max_train_bytes: int = DEFAULT_CHUNK_BYTES,
        show_progress: bool = True,
    ) -> List[int]:
        """Trains the tokenizer across the full corpus in chunks and returns all token IDs."""
        self.fit(
            corpus_file=corpus_file,
            vocab_size=vocab_size,
            max_train_bytes=max_train_bytes,
            show_progress=show_progress,
        )
        return self.encode_file(
            file_path=corpus_file,
            chunk_bytes=max_train_bytes,
            show_progress=show_progress,
        )

    def encode(self, text: str) -> List[int]:
        """Encodes a string into token IDs, matching special tokens atomically."""
        if not text:
            return []

        segments = (
            [text]
            if self._special_split_regex is None
            else self._special_split_regex.split(text)
        )

        token_ids: List[int] = []
        for seg in segments:
            if not seg:
                continue
            special_id = self._special_token_to_id.get(seg)
            if special_id is not None:
                token_ids.append(special_id)
            else:
                for chunk in self._compiled_pattern.findall(seg):
                    token_ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return token_ids

    def encode_file(
        self,
        file_path: str | Path,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        show_progress: bool = True,
    ) -> List[int]:
        """Streams and encodes a large text file in `chunk_bytes` slices (0% -> 100%)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        total_bytes = path.stat().st_size
        processed_bytes = 0
        all_ids: List[int] = []

        with path.open("r", encoding="utf-8") as f:
            while True:
                lines = f.readlines(chunk_bytes)
                if not lines:
                    break
                block = "".join(lines)
                all_ids.extend(self.encode(block))
                processed_bytes += len(block.encode("utf-8"))

                if show_progress and total_bytes > 0:
                    pct = min(100.0, (processed_bytes / total_bytes) * 100.0)
                    print(
                        f"  [BPRT] Encoding Corpus: {pct:6.2f}% ({len(all_ids):,} tokens)",
                        end="\r",
                    )

        if show_progress:
            print(f"\n  [BPRT] Encoding complete: {len(all_ids):,} total tokens.")
        return all_ids

    def decode(self, token_ids: List[int]) -> str:
        """Decodes a sequence of integer token IDs back into a UTF-8 string."""
        try:
            raw_bytes = b"".join(self._vocab[idx] for idx in token_ids)
        except KeyError as exc:
            raise KeyError(f"Unknown token ID: {exc.args[0]}") from exc
        return raw_bytes.decode("utf-8", errors="replace")

    def token_to_id(self, token: str) -> int:
        """
        Returns the integer ID for any token (special token, subword, word, or character)
        if it exists in the vocabulary; raises KeyError if not present.
        """
        if token in self._special_token_to_id:
            return self._special_token_to_id[token]

        token_bytes = token.encode("utf-8")
        if token_bytes in self._bytes_to_id:
            return self._bytes_to_id[token_bytes]

        raise KeyError(f"Token '{token}' does not exist in vocabulary.")

    def save(
        self,
        vocab_file: str | Path = VOCAB_PATH,
        merges_file: str | Path = MERGES_PATH,
    ) -> Tuple[Path, Path]:
        """Persists vocabulary, special tokens, regex pattern, and merge rules to disk."""
        v_path = Path(vocab_file)
        m_path = Path(merges_file)
        v_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.parent.mkdir(parents=True, exist_ok=True)

        vocab_payload = {str(tid): list(bseq) for tid, bseq in self._vocab.items()}
        merges_payload = {
            "pattern": self._pattern,
            "special_tokens": self._special_token_to_id,
            "merges": [
                [p[0], p[1], nid]
                for p, nid in sorted(self._merges.items(), key=lambda x: x[1])
            ],
        }

        v_path.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
        m_path.write_text(json.dumps(merges_payload, indent=2), encoding="utf-8")
        return v_path, m_path

    def load(
        self,
        vocab_file: str | Path = VOCAB_PATH,
        merges_file: str | Path = MERGES_PATH,
    ) -> None:
        """Restores vocabulary, special tokens, regex pattern, and merge rules from disk."""
        v_path = Path(vocab_file)
        m_path = Path(merges_file)
        if not v_path.exists():
            raise FileNotFoundError(f"Vocabulary file not found: {v_path}")
        if not m_path.exists():
            raise FileNotFoundError(f"Merges file not found: {m_path}")

        raw_vocab: Dict[str, List[int]] = json.loads(v_path.read_text(encoding="utf-8"))
        raw_merges: Dict[str, object] = json.loads(m_path.read_text(encoding="utf-8"))

        self._encode_cache.clear()
        self._vocab = {int(tid): bytes(blist) for tid, blist in raw_vocab.items()}
        self._bytes_to_id = {bseq: tid for tid, bseq in self._vocab.items()}

        self._pattern = str(raw_merges.get("pattern", GPT_SPLIT_PATTERN))
        self._compiled_pattern = re.compile(self._pattern)

        saved_specials: Dict[str, int] = raw_merges.get("special_tokens", {})  # type: ignore[assignment]
        self._special_token_to_id = {str(tok): int(tid) for tok, tid in saved_specials.items()}
        self._special_tokens_list = list(self._special_token_to_id.keys())

        if self._special_tokens_list:
            escaped = "|".join(re.escape(tok) for tok in self._special_tokens_list)
            self._special_split_regex = re.compile(f"({escaped})")
        else:
            self._special_split_regex = None

        merges_list: List[List[int]] = raw_merges["merges"]  # type: ignore[assignment]
        self._merges = {(entry[0], entry[1]): entry[2] for entry in merges_list}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def special_tokens(self) -> Dict[str, int]:
        return dict(self._special_token_to_id)