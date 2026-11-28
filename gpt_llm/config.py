from pathlib import Path

IS_DEBUG = True


CORPUS_PATH = Path("gpt_llm/tokenization/corpus/merged_corpus.txt")
VOCAB_PATH = Path("gpt_llm/tokenization/tokenizer/output_files/english_tokenizer_vocab.json")
MERGES_PATH = Path("gpt_llm/tokenization/tokenizer/output_files/english_tokenizer_merges.json")
CACHE_PATH = Path("gpt_llm/gpt_model/pre_training/cache/corpus_tokens.pt")

CORPUS_TOKENS_CACHED_PATH = Path("gpt_llm/gpt_model/pre_training/cache/corpus_tokens.pt")

BEST_CHECKPOINT_FILE = Path("gpt_llm/gpt_model/model/checkpoints/gpt_best.pt")
FINAL_CHECKPOINT_FILE = Path( "gpt_llm/gpt_model/model/checkpoints/gpt_final.pt")