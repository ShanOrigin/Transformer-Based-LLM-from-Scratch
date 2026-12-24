
import heapq
import json
import re

from collections import Counter, defaultdict, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from gpt_llm.config import GPT_SPLIT_PATTERN, MERGES_PATH, VOCAB_PATH
from gpt_llm.parameters import SPECIAL_TOKENS, VOCAB_SIZE


class BPRT:
    """
    Byte-Pair Regex Tokenizer (BPRT).

    Features:
        - Byte-level BPE tokenization.
        - GPT-style regex pre-tokenization.
        - Streaming corpus frequency accumulation.
        - Frequency-based BPE merge training.
        - Inverted pair-to-chunk index.
        - Lazy max-heap for efficient merge selection.
        - Atomic special-token handling.
        - Bounded encoding cache.
        - Vocabulary and merge persistence.

    The tokenizer does not implement terminal progress reporting.
    Progress reporting belongs to train_tokenizer.py.
    """

    BASE_VOCAB_SIZE: int = 256
    DEFAULT_CHUNK_BYTES: int = 25 * 1024 * 1024
    MAX_CACHE_SIZE: int = 50_000

    def __init__(
        self,
        pattern: str = GPT_SPLIT_PATTERN,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:

        self._pattern = pattern
        self._compiled_pattern = re.compile(pattern)

        self._special_tokens_list = list(dict.fromkeys(special_tokens))
        self._special_token_to_id: Dict[str, int] = {}
        self._special_split_regex: Optional[re.Pattern] = None

        self._merges: Dict[Tuple[int, int], int] = {}
        self._vocab: Dict[int, bytes] = {}
        self._bytes_to_id: Dict[bytes, int] = {}

        # Bounded cache prevents memory from growing indefinitely.
        self._encode_cache: OrderedDict[bytes, List[int]] = OrderedDict()

        self._reset_state()

    # =============================================================
    # VOCABULARY INITIALIZATION
    # =============================================================

    def _reset_state(self) -> None:
        """Initialize the vocabulary with all 256 possible byte values."""

        self._merges.clear()
        self._encode_cache.clear()
        self._special_token_to_id.clear()

        self._vocab = {
            i: bytes([i])
            for i in range(self.BASE_VOCAB_SIZE)
        }

        self._bytes_to_id = {
            bytes([i]): i
            for i in range(self.BASE_VOCAB_SIZE)
        }

    def _register_special_tokens(self, start_id: int) -> None:
        """Register special tokens using contiguous vocabulary IDs."""

        self._special_token_to_id.clear()

        for offset, token in enumerate(self._special_tokens_list):
            token_id = start_id + offset
            token_bytes = token.encode("utf-8")

            self._special_token_to_id[token] = token_id
            self._vocab[token_id] = token_bytes
            self._bytes_to_id[token_bytes] = token_id

        if self._special_tokens_list:
            escaped = "|".join(
                re.escape(token)
                for token in self._special_tokens_list
            )

            self._special_split_regex = re.compile(
                f"({escaped})"
            )
        else:
            self._special_split_regex = None

    # =============================================================
    # BPE MERGE OPERATIONS
    # =============================================================

    @staticmethod
    def _merge_pair(
        chunk: Tuple[int, ...],
        pair: Tuple[int, int],
        new_id: int,
    ) -> Tuple[int, ...]:
        """Replace all non-overlapping occurrences of a pair."""

        if len(chunk) < 2:
            return chunk

        first, second = pair

        merged: List[int] = []
        i = 0
        n = len(chunk)

        while i < n:

            if (
                i < n - 1
                and chunk[i] == first
                and chunk[i + 1] == second
            ):
                merged.append(new_id)
                i += 2

            else:
                merged.append(chunk[i])
                i += 1

        return tuple(merged)

    def _strip_special_tokens(self, text: str) -> List[str]:
        """Separate special tokens from normal text."""

        if self._special_split_regex is None:
            return [text]

        special_set = set(self._special_tokens_list)

        return [
            segment
            for segment in self._special_split_regex.split(text)
            if segment and segment not in special_set
        ]

    # =============================================================
    # CORPUS FREQUENCY ACCUMULATION
    # =============================================================

    def _accumulate_chunk_counts(
        self,
        file_path: Path,
        max_train_bytes: int,
        progress_callback: Optional[Callable[[str, int, int, int], None]] = None,
    ) -> Counter[Tuple[int, ...]]:
        """
        Stream the corpus and accumulate global pre-token frequencies.

        The entire corpus is never loaded into memory.

        Each regex-matched piece is converted into its UTF-8 byte
        representation and counted.
        """

        chunk_counter: Counter[Tuple[int, ...]] = Counter()

        total_bytes = file_path.stat().st_size
        processed_bytes = 0
        if progress_callback is not None:
            progress_callback(
                "Scanning corpus",
                0,
                total_bytes,
                self.BASE_VOCAB_SIZE,
            )

        # newline="" preserves newline bytes so encoded progress matches
        # the original UTF-8 file size, including Windows CRLF files.
        with file_path.open("r", encoding="utf-8", newline="") as file:

            while True:

                lines = file.readlines(max_train_bytes)

                if not lines:
                    break

                text_slice = "".join(lines)
                processed_bytes += len(text_slice.encode("utf-8"))
                processed_bytes = min(processed_bytes, total_bytes)

                for segment in self._strip_special_tokens(text_slice):

                    # finditer avoids allocating a complete match list.
                    for match in self._compiled_pattern.finditer(segment):

                        chunk = tuple(
                            match.group().encode("utf-8")
                        )

                        chunk_counter[chunk] += 1

                if progress_callback is not None:
                    progress_callback(
                        "Scanning corpus",
                        processed_bytes,
                        total_bytes,
                        self.BASE_VOCAB_SIZE,
                    )

        if progress_callback is not None:
            progress_callback(
                "Scanning corpus",
                total_bytes,
                total_bytes,
                self.BASE_VOCAB_SIZE,
            )

        return chunk_counter

    # =============================================================
    # BPE VOCABULARY TRAINING
    # =============================================================

    def _train_bpe_from_counts(
        self,
        chunk_counter: Counter[Tuple[int, ...]],
        target_vocab_size: int,
        progress_callback: Optional[Callable[[str, int, int, int], None]] = None,
    ) -> None:
        """
        Train BPE merges using a frequency-based priority queue.

        Uses:
            - Pair frequency counter.
            - Inverted pair-to-chunk index.
            - Lazy max-heap.
            - Incremental pair-frequency updates.

        Only affected chunks are updated after each merge.
        """

        self._reset_state()

        num_special = len(self._special_tokens_list)

        bpe_target_size = target_vocab_size - num_special

        if bpe_target_size < self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least "
                f"{self.BASE_VOCAB_SIZE + num_special}."
            )

        if target_vocab_size < 1:
            raise ValueError("target_vocab_size must be positive.")

        chunks: List[Tuple[int, ...]] = list(chunk_counter.keys())

        freqs: List[int] = [
            chunk_counter[chunk]
            for chunk in chunks
        ]

        # Build initial pair frequencies and inverted index.
        pair_counts: Counter[Tuple[int, int]] = Counter()

        pair_to_chunks: Dict[
            Tuple[int, int],
            Set[int]
        ] = defaultdict(set)

        for idx, (chunk, freq) in enumerate(zip(chunks, freqs)):

            for pair in zip(chunk, chunk[1:]):

                pair_counts[pair] += freq
                pair_to_chunks[pair].add(idx)

        # Initialize max-heap using negative frequencies.
        heap: List[
            Tuple[int, Tuple[int, int]]
        ] = [
            (-count, pair)
            for pair, count in pair_counts.items()
            if count > 0
        ]

        heapq.heapify(heap)

        num_merges = bpe_target_size - self.BASE_VOCAB_SIZE

        if progress_callback is not None:
            progress_callback(
                "Training BPE merges",
                0,
                num_merges,
                self.BASE_VOCAB_SIZE + num_special,
            )

        completed_merges = 0

        for step in range(num_merges):

            top_pair: Optional[Tuple[int, int]] = None

            # Discard outdated heap entries.
            while heap:

                neg_count, candidate = heapq.heappop(heap)

                actual_count = pair_counts.get(candidate, 0)

                if actual_count > 0 and -neg_count == actual_count:
                    top_pair = candidate
                    break

            if top_pair is None:
                break

            new_id = self.BASE_VOCAB_SIZE + step

            # Construct the merged vocabulary entry.
            merged_bytes = (
                self._vocab[top_pair[0]]
                + self._vocab[top_pair[1]]
            )

            self._merges[top_pair] = new_id
            self._vocab[new_id] = merged_bytes
            self._bytes_to_id[merged_bytes] = new_id

            # Only update chunks containing the selected pair.
            affected_ids = list(
                pair_to_chunks.pop(top_pair, ())
            )

            modified_pairs: Set[Tuple[int, int]] = set()

            for idx in affected_ids:

                old_chunk = chunks[idx]
                freq = freqs[idx]

                # Remove old pair contributions.
                for pair in zip(old_chunk, old_chunk[1:]):

                    pair_counts[pair] -= freq

                    if pair != top_pair:

                        pair_to_chunks[pair].discard(idx)
                        modified_pairs.add(pair)

                # Apply the selected merge.
                new_chunk = self._merge_pair(
                    old_chunk,
                    top_pair,
                    new_id,
                )

                chunks[idx] = new_chunk

                # Add new pair contributions.
                for pair in zip(new_chunk, new_chunk[1:]):

                    pair_counts[pair] += freq
                    pair_to_chunks[pair].add(idx)

                    modified_pairs.add(pair)

            pair_counts.pop(top_pair, None)

            # Reinsert updated frequencies into the heap.
            for pair in modified_pairs:

                count = pair_counts.get(pair, 0)

                if count > 0:
                    heapq.heappush(
                        heap,
                        (-count, pair),
                    )

            completed_merges += 1

            if progress_callback is not None:
                progress_callback(
                    "Training BPE merges",
                    completed_merges,
                    num_merges,
                    len(self._vocab),
                )

        # Reserve the final vocabulary IDs for special tokens.
        self._register_special_tokens(
            start_id=len(self._vocab)
        )

        # Report the final vocabulary after special tokens are registered.
        if progress_callback is not None:
            progress_callback(
                "Training BPE merges",
                completed_merges,
                num_merges,
                len(self._vocab),
            )

    # =============================================================
    # TOKENIZER TRAINING
    # =============================================================

    def fit(
        self,
        corpus_file: str | Path,
        vocab_size: int = VOCAB_SIZE,
        max_train_bytes: int = DEFAULT_CHUNK_BYTES,
        progress_callback: Optional[Callable[[str, int, int, int], None]] = None,
    ) -> None:
        """
        Train the BPE tokenizer on a complete corpus file.

        Phase 1:
            Accumulate global pre-token frequencies.

        Phase 2:
            Train BPE merges using the frequency index.
        """

        file_path = Path(corpus_file)

        if not file_path.exists():
            raise FileNotFoundError(
                f"Corpus file not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"Corpus path is not a file: {file_path}"
            )

        if max_train_bytes <= 0:
            raise ValueError(
                "max_train_bytes must be positive."
            )

        if vocab_size < (
            self.BASE_VOCAB_SIZE + len(self._special_tokens_list)
        ):
            raise ValueError(
                "Vocabulary size is too small for base bytes "
                "and special tokens."
            )

        chunk_counter = self._accumulate_chunk_counts(
            file_path=file_path,
            max_train_bytes=max_train_bytes,
            progress_callback=progress_callback,
        )

        self._train_bpe_from_counts(
            chunk_counter=chunk_counter,
            target_vocab_size=vocab_size,
            progress_callback=progress_callback,
        )

    def fit_transform(
        self,
        corpus_file: str | Path,
        vocab_size: int = VOCAB_SIZE,
        max_train_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> List[int]:
        """Train the tokenizer and encode the complete corpus."""

        self.fit(
            corpus_file=corpus_file,
            vocab_size=vocab_size,
            max_train_bytes=max_train_bytes,
        )

        return self.encode_file(
            file_path=corpus_file,
            chunk_bytes=max_train_bytes,
        )

    # =============================================================
    # ENCODING
    # =============================================================

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        """
        Encode one pre-tokenized byte sequence using learned BPE ranks.

        The cache is bounded to prevent unbounded memory consumption.
        """

        cached = self._encode_cache.get(chunk_bytes)

        if cached is not None:

            self._encode_cache.move_to_end(chunk_bytes)

            return cached

        ids: Tuple[int, ...] = tuple(chunk_bytes)

        while len(ids) >= 2:

            # Select the pair with the highest merge priority.
            unique_pairs = set(zip(ids, ids[1:]))

            best_pair = min(
                unique_pairs,
                key=lambda pair: self._merges.get(
                    pair,
                    float("inf"),
                ),
            )

            if best_pair not in self._merges:
                break

            ids = self._merge_pair(
                ids,
                best_pair,
                self._merges[best_pair],
            )

        result = list(ids)

        self._encode_cache[chunk_bytes] = result

        if len(self._encode_cache) > self.MAX_CACHE_SIZE:
            self._encode_cache.popitem(last=False)

        return result

    def encode(self, text: str) -> List[int]:
        """
        Convert text into token IDs.

        Special tokens are matched atomically.
        Normal text is processed through regex pre-tokenization.
        """

        if not text:
            return []

        segments = (
            [text]
            if self._special_split_regex is None
            else self._special_split_regex.split(text)
        )

        token_ids: List[int] = []

        for segment in segments:

            if not segment:
                continue

            special_id = self._special_token_to_id.get(segment)

            if special_id is not None:

                token_ids.append(special_id)

            else:

                for match in self._compiled_pattern.finditer(segment):

                    token_ids.extend(
                        self._encode_chunk(
                            match.group().encode("utf-8")
                        )
                    )

        return token_ids

    def encode_file(
        self,
        file_path: str | Path,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> List[int]:
        """
        Stream and encode a complete text file.

        Note:
            The input file is streamed, but the returned token ID list
            is retained in memory.
        """

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"File not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        if chunk_bytes <= 0:
            raise ValueError(
                "chunk_bytes must be positive."
            )

        all_ids: List[int] = []

        with path.open("r", encoding="utf-8") as file:

            while True:

                lines = file.readlines(chunk_bytes)

                if not lines:
                    break

                block = "".join(lines)

                all_ids.extend(
                    self.encode(block)
                )

        return all_ids

    # =============================================================
    # DECODING
    # =============================================================

    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back into UTF-8 text."""

        try:

            raw_bytes = b"".join(
                self._vocab[token_id]
                for token_id in token_ids
            )

        except KeyError as exc:

            raise KeyError(
                f"Unknown token ID: {exc.args[0]}"
            ) from exc

        return raw_bytes.decode(
            "utf-8",
            errors="replace",
        )

    # =============================================================
    # VOCABULARY LOOKUP
    # =============================================================

    def token_to_id(self, token: str) -> int:
        """Return the ID associated with a token."""

        if token in self._special_token_to_id:
            return self._special_token_to_id[token]

        token_bytes = token.encode("utf-8")

        if token_bytes in self._bytes_to_id:
            return self._bytes_to_id[token_bytes]

        raise KeyError(
            f"Token '{token}' does not exist in vocabulary."
        )

    # =============================================================
    # SAVE
    # =============================================================

    def save(
        self,
        vocab_file: str | Path = VOCAB_PATH,
        merges_file: str | Path = MERGES_PATH,
    ) -> Tuple[Path, Path]:
        """Save vocabulary and merge rules to JSON files."""

        v_path = Path(vocab_file)
        m_path = Path(merges_file)

        v_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        m_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        vocab_payload = {
            str(token_id): list(token_bytes)
            for token_id, token_bytes in self._vocab.items()
        }

        merges_payload = {
            "pattern": self._pattern,
            "special_tokens": self._special_token_to_id,
            "merges": [
                [pair[0], pair[1], new_id]
                for pair, new_id in sorted(
                    self._merges.items(),
                    key=lambda item: item[1],
                )
            ],
        }

        v_path.write_text(
            json.dumps(vocab_payload, separators=(",", ":")),
            encoding="utf-8",
        )

        m_path.write_text(
            json.dumps(merges_payload, separators=(",", ":")),
            encoding="utf-8",
        )

        return v_path, m_path

    # =============================================================
    # LOAD
    # =============================================================

    def load(
        self,
        vocab_file: str | Path = VOCAB_PATH,
        merges_file: str | Path = MERGES_PATH,
    ) -> None:
        """Load previously trained vocabulary and merge rules."""

        v_path = Path(vocab_file)
        m_path = Path(merges_file)

        if not v_path.exists():
            raise FileNotFoundError(
                f"Vocabulary file not found: {v_path}"
            )

        if not m_path.exists():
            raise FileNotFoundError(
                f"Merges file not found: {m_path}"
            )

        raw_vocab = json.loads(
            v_path.read_text(encoding="utf-8")
        )

        raw_merges = json.loads(
            m_path.read_text(encoding="utf-8")
        )

        self._encode_cache.clear()

        self._vocab = {
            int(token_id): bytes(byte_sequence)
            for token_id, byte_sequence in raw_vocab.items()
        }

        self._bytes_to_id = {
            byte_sequence: token_id
            for token_id, byte_sequence in self._vocab.items()
        }

        self._pattern = str(
            raw_merges.get("pattern", GPT_SPLIT_PATTERN)
        )

        self._compiled_pattern = re.compile(
            self._pattern
        )

        saved_specials = raw_merges.get(
            "special_tokens",
            {},
        )

        self._special_token_to_id = {
            str(token): int(token_id)
            for token, token_id in saved_specials.items()
        }

        self._special_tokens_list = list(
            self._special_token_to_id.keys()
        )

        if self._special_tokens_list:

            escaped = "|".join(
                re.escape(token)
                for token in self._special_tokens_list
            )

            self._special_split_regex = re.compile(
                f"({escaped})"
            )

        else:

            self._special_split_regex = None

        merges_list = raw_merges["merges"]

        self._merges = {
            (entry[0], entry[1]): entry[2]
            for entry in merges_list
        }

    # =============================================================
    # PROPERTIES
    # =============================================================

    @property
    def vocab_size(self) -> int:
        """Return the current vocabulary size."""

        return len(self._vocab)

    @property
    def special_tokens(self) -> Dict[str, int]:
        """Return a copy of registered special-token IDs."""

        return dict(self._special_token_to_id)
