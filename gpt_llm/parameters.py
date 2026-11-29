# =====================================================================
# 1. TOKENIZATION & SPECIAL TOKENS CONFIGURATION
# =====================================================================
VOCAB_SIZE = 8192           # 2^13: 8,185 learned BPE tokens (0..8184) + 7 special tokens (8185..8191)

SPECIAL_TOKENS = [
    "<|endoftext|>",        # ID 8185: Document separator & assistant end-of-turn stop token
    "<|pad|>",              # ID 8186: Padding token for variable-length SFT chat batches
    "<|unk|>",              # ID 8187: Explicit fallback token if needed
    "<|system|>",           # ID 8188: System persona / behavior instruction delimiter
    "<|user|>",             # ID 8189: User message turn delimiter
    "<|assistant|>",        # ID 8190: Assistant response turn delimiter
    "<|thought|>",          # ID 8191: Optional internal reasoning / scratchpad delimiter
]

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"
UNK_TOKEN = "<|unk|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
THOUGHT_TOKEN = "<|thought|>"


# =====================================================================
# 2. MODEL ARCHITECTURE HYPERPARAMETERS
# =====================================================================
D_MODEL = 256               # 2^8: Embedding dimension per token (2x wider than v1)
CONTEXT_SIZE = 256          # 2^8: Maximum sequence length / conversation window (block_size)
NUM_HEADS = 8               # 2^3: Parallel attention heads (head_dim = 256 // 8 = 32)
NUM_LAYERS = 6              # Stacked Transformer decoder blocks (~4.72M reasoning params)
EXPANSION_FACTOR = 4        # 2^2: Feed-Forward hidden width multiplier (256 * 4 = 1024)
DROPOUT = 0.1               # Regularization dropout rate across attention & FFN layers
TIE_WEIGHTS = True          # Share token_embedding & lm_head weights (~4.79M total params)
INIT_STD = 0.02             # Standard deviation for Gaussian weight initialization


# =====================================================================
# 3. PRE-TRAINING DATA & OPTIMIZATION HYPERPARAMETERS
# =====================================================================
TRAIN_SPLIT = 0.95          # 95% training corpus (~47.5M tokens), 5% validation (~2.5M tokens)
BATCH_SIZE = 16             # 2^4: Sequences processed per step (16 * 256 = 4,096 tokens/step)

EPOCHS = 10                 # Total passes through the training schedule
STEPS_PER_EPOCH = 800       # Gradient update steps per epoch (10 * 800 = 8,000 total steps)
LEARNING_RATE = 5e-4        # Peak AdamW learning rate for pre-training (~4.8M param model)
MIN_LEARNING_RATE = 5e-5    # Cosine decay floor (10% of peak LEARNING_RATE)
WARMUP_RATIO = 0.05         # 5% linear warmup steps (400 steps)
WEIGHT_DECAY = 0.1          # L2 regularization coefficient for AdamW
MAX_GRAD_NORM = 1.0         # Gradient clipping threshold to prevent exploding gradients


# =====================================================================
# 4. PRE-TRAINING EVALUATION, LOGGING & CHECKPOINTING
# =====================================================================
EVAL_INTERVAL = 250         # Evaluate validation loss every N training steps (32 evals total)
EVAL_BATCHES = 20           # Number of random batches averaged during loss estimation
PROGRESS_INTERVAL = 50      # Print training progress bar every N steps
RANDOM_SEED = 42            # Fixed seed for reproducible data splits and batch sampling


# =====================================================================
# 5. SUPERVISED FINE-TUNING (SFT) CONVERSATION HYPERPARAMETERS
# =====================================================================
SFT_BATCH_SIZE = 8          # Focused batch size for multi-turn conversation updates
SFT_EPOCHS = 3              # Passes over formatted conversation dataset
SFT_LEARNING_RATE = 6e-5    # Lower LR to preserve pre-trained knowledge while learning chat format
SFT_WEIGHT_DECAY = 0.01     # Light regularization during fine-tuning
SFT_IGNORE_INDEX = -100     # PyTorch CrossEntropyLoss ignore_index for masking padding/prompt loss


# =====================================================================
# 6. DEFAULT INFERENCE / CHAT GENERATION HYPERPARAMETERS
# =====================================================================
MAX_NEW_TOKENS = 150        # Default maximum tokens generated per assistant turn
TEMPERATURE = 0.7           # Balanced creativity vs. coherence for conversational replies
TOP_K = 40                  # Top-K vocabulary sampling cutoff