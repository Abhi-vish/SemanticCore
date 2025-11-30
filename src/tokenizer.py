"""Tokenizer training module."""

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders
from tokenizers.normalizers import NFD, Lowercase, StripAccents, Sequence


class TokenizerTrainer:
    """
    Train a Byte-Pair Encoding (BPE) tokenizer from scratch.

    BPE works by:
    1. Starting with individual characters
    2. Iteratively merging the most frequent pairs
    3. Building a vocabulary of subword tokens
    """

    def __init__(self, vocab_size=10000, min_frequency=2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.tokenizer = None

    def create_tokenizer(self):
        """Initialize BPE tokenizer with special tokens."""
        # Initialize BPE model
        self.tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

        # Normalizer: lowercase and remove accents
        self.tokenizer.normalizer = Sequence([
            NFD(),
            Lowercase(),
            StripAccents()
        ])

        # Pre-tokenizer: split on whitespace and punctuation
        self.tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="_",
        )

        # Post-processor: add special tokens
        self.tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[
                ("[CLS]", 1),
                ("[SEP]", 2),
            ],
        )

        # Decoder
        self.tokenizer.decoder = decoders.Metaspace(
            replacement="_",
        )

        return self.tokenizer

    def train(self, texts, save_path="tokenizer.json"):
        """
        Train the tokenizer on a list of texts.

        Args:
            texts: List of strings to train on
            save_path: Where to save the trained tokenizer
        """
        if self.tokenizer is None:
            self.create_tokenizer()

        # Create trainer with special tokens
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"],
            show_progress=True
        )

        # Train from iterator
        self.tokenizer.train_from_iterator(texts, trainer=trainer)

        # Enable padding
        self.tokenizer.enable_padding(
            pad_id=0,
            pad_token="[PAD]",
            length=None,  # Dynamic padding
        )

        # Enable truncation
        self.tokenizer.enable_truncation(max_length=512)

        # Save tokenizer
        self.tokenizer.save(save_path)
        
        return self.tokenizer

    def load(self, path="tokenizer.json"):
        """Load a pre-trained tokenizer."""
        self.tokenizer = Tokenizer.from_file(path)
        return self.tokenizer

    def encode(self, text):
        """Encode a single text."""
        return self.tokenizer.encode(text)

    def decode(self, ids):
        """Decode token IDs back to text."""
        return self.tokenizer.decode(ids)

    def batch_encode(self, texts, max_length=128):
        """Encode a batch of texts with padding."""
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=max_length)
        self.tokenizer.enable_truncation(max_length=max_length)
        return self.tokenizer.encode_batch(texts)
