"""Dataset module for text embedding training."""

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    Dataset for text embedding training.

    For contrastive learning, we create positive pairs by:
    1. Using dropout as augmentation (SimCSE approach)
    2. Same text passed twice creates different representations
    """

    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Enable padding and truncation
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=max_length)
        self.tokenizer.enable_truncation(max_length=max_length)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        # Encode text
        encoded = self.tokenizer.encode(text)

        input_ids = torch.tensor(encoded.ids, dtype=torch.long)
        attention_mask = torch.tensor(encoded.attention_mask, dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'text': text
        }
