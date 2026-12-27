from pathlib import Path


# =====================================================================
# 1. GLOBAL RUNTIME & BASE DIRECTORY PATHS
# =====================================================================
IS_DEBUG = True
GPT_SPLIT_PATTERN: str = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\s\w]+|\s+(?!\S)|\s+"""
)


PACKAGE_DIR = Path("gpt_llm")
CORPUS_DIR = PACKAGE_DIR / "tokenization" / "corpus" / "data_sets"
TOKENIZER_ARTIFACTS_DIR = PACKAGE_DIR / "tokenization" / "tokenizer" / "artifacts"
PRETRAIN_CACHE_DIR = PACKAGE_DIR / "gpt_model" / "pre_training" / "cache"
SFT_CACHE_DIR = PACKAGE_DIR / "gpt_model" / "sft" / "cache"
CHECKPOINTS_DIR = PACKAGE_DIR / "gpt_model" / "model" / "checkpoints"


# =====================================================================
# 2. OFFLINE DATASET PATHS (FINEWEB-EDU & SMOLTALK)
# =====================================================================
FINEWEB_TEXT_PATH = CORPUS_DIR / "fineweb_edu.txt"
SMOLTALK_TEXT_PATH = CORPUS_DIR / "smoltalk_chat.txt"
SMOLTALK_JSONL_PATH = CORPUS_DIR / "smoltalk_chat.jsonl"

# Default pre-training corpus alias
CORPUS_PATH = FINEWEB_TEXT_PATH


# =====================================================================
# 3. TOKENIZER VOCABULARY & MERGES ARTIFACT PATHS
# =====================================================================
TOKENIZER_SAVE_PREFIX = TOKENIZER_ARTIFACTS_DIR / "english_tokenizer"
VOCAB_PATH = TOKENIZER_ARTIFACTS_DIR / "vocab.json"
MERGES_PATH = TOKENIZER_ARTIFACTS_DIR / "merges.json"


# =====================================================================
# 4. PRE-TRAINING & SFT TOKEN CACHE PATHS
# =====================================================================
CORPUS_TOKENS_CACHED_PATH = PRETRAIN_CACHE_DIR / "fineweb_edu_tokens.pt"
SFT_TOKENS_CACHED_PATH = SFT_CACHE_DIR / "smoltalk_sft_tokens.pt"


# =====================================================================
# 5. MODEL CHECKPOINT PATHS (PRE-TRAINING & CONVERSATION SFT)
# =====================================================================
BEST_CHECKPOINT_FILE = CHECKPOINTS_DIR / "gpt_v2_pretrain_best.pt"
FINAL_CHECKPOINT_FILE = CHECKPOINTS_DIR / "gpt_v2_pretrain_final.pt"

SFT_BEST_CHECKPOINT_FILE = CHECKPOINTS_DIR / "gpt_v2_sft_chat_best.pt"
SFT_FINAL_CHECKPOINT_FILE = CHECKPOINTS_DIR / "gpt_v2_sft_chat_final.pt"

# =====================================================================
# 6. PRE-TRAINING REPORTS & TRAINING HISTORY
# =====================================================================

PRETRAIN_REPORTS_DIR = (
    PACKAGE_DIR / "reports" / "pre_training"
)

TRAINING_HISTORY_CSV = (
    PRETRAIN_REPORTS_DIR / "training_history.csv"
)

TRAINING_LOSS_PLOT = (
    PRETRAIN_REPORTS_DIR / "training_loss.png"
)

TRAINING_PERPLEXITY_PLOT = (
    PRETRAIN_REPORTS_DIR / "training_perplexity.png"
)