"""Utility functions for visualization and evaluation."""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os


@torch.no_grad()
def visualize_embeddings(model, tokenizer, texts, labels, device='cpu', save_path='outputs/embeddings_tsne.png'):
    """
    Visualize embeddings using t-SNE.

    Args:
        model: Trained embedding model
        tokenizer: Trained tokenizer
        texts: List of texts to embed
        labels: Labels for coloring
        device: Device to use
        save_path: Where to save the plot
    """
    model.eval()
    model.to(device)

    # Encode texts
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=128)
    tokenizer.enable_truncation(max_length=128)

    all_embeddings = []
    batch_size = 32

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        encoded = tokenizer.encode_batch(batch_texts)

        input_ids = torch.tensor([e.ids for e in encoded], device=device)
        attention_mask = torch.tensor([e.attention_mask for e in encoded], device=device)

        embeddings = model(input_ids, attention_mask)
        all_embeddings.append(embeddings.cpu().numpy())

    embeddings = np.vstack(all_embeddings)

    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(texts)-1))
    embeddings_2d = tsne.fit_transform(embeddings)

    # Plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=labels,
        cmap='tab10',
        alpha=0.6,
        s=30
    )
    plt.colorbar(scatter, label='Category')
    plt.title('t-SNE Visualization of Text Embeddings', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.grid(alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    return embeddings_2d


def plot_training_history(history, save_path='outputs/training_history.png'):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if history['val_loss']:
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Learning rate plot
    axes[1].plot(history['learning_rates'], linewidth=2, color='orange')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Learning Rate', fontsize=12)
    axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


@torch.no_grad()
def test_inference(model, tokenizer, device='cpu'):
    """Test the model with example sentences."""
    model.eval()
    model.to(device)

    # Example sentences
    sentences = [
        "The stock market rallied sharply today.",
        "Markets showed strong gains in trading.",
        "Scientists discovered a new species of butterfly.",
        "Researchers found a previously unknown insect.",
        "The football team won the championship.",
        "The basketball team celebrated their victory."
    ]

    # Encode all sentences
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=128)
    tokenizer.enable_truncation(max_length=128)

    encoded = tokenizer.encode_batch(sentences)
    input_ids = torch.tensor([e.ids for e in encoded], device=device)
    attention_mask = torch.tensor([e.attention_mask for e in encoded], device=device)

    # Get embeddings
    embeddings = model(input_ids, attention_mask)
    embeddings = F.normalize(embeddings, p=2, dim=1)

    # Compute similarity matrix
    similarity = torch.matmul(embeddings, embeddings.T)

    print("\n🔍 Semantic Similarity Test:")
    print("=" * 70)

    # Print sentences with numbers
    for i, sent in enumerate(sentences):
        print(f"[{i}] {sent}")

    print("\nSimilarity Matrix:")
    print("    ", end="")
    for i in range(len(sentences)):
        print(f"[{i}]   ", end="")
    print()

    for i in range(len(sentences)):
        print(f"[{i}] ", end="")
        for j in range(len(sentences)):
            sim = similarity[i, j].item()
            print(f"{sim:.2f}  ", end="")
        print()

    print("\nSimilar sentences should have higher scores (closer to 1.0)")
    print("=" * 70)


class SentenceEmbedder:
    """
    Easy-to-use wrapper for the trained embedding model.
    """

    def __init__(self, model_path, tokenizer_path, device=None):
        from tokenizers import Tokenizer
        from ..models import TransformerEmbeddingModel
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load tokenizer
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        # Get vocab size from tokenizer
        vocab_size = self.tokenizer.get_vocab_size()

        # Create model with same architecture
        self.model = TransformerEmbeddingModel(
            vocab_size=vocab_size,
            d_model=256,
            num_heads=8,
            num_layers=4,
            d_ff=1024,
            max_seq_length=128,
            dropout=0.0,  # No dropout for inference
            pooling_strategy='mean'
        )

        # Load weights
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()

        self.device = device

        # Setup tokenizer
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=128)
        self.tokenizer.enable_truncation(max_length=128)

    @torch.no_grad()
    def encode(self, texts, normalize=True):
        """
        Encode texts to embeddings.

        Args:
            texts: Single string or list of strings
            normalize: Whether to L2-normalize embeddings

        Returns:
            numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]

        encoded = self.tokenizer.encode_batch(texts)
        input_ids = torch.tensor([e.ids for e in encoded], device=self.device)
        attention_mask = torch.tensor([e.attention_mask for e in encoded], device=self.device)

        embeddings = self.model(input_ids, attention_mask)

        if normalize:
            embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()

    def similarity(self, text1, text2):
        """Compute cosine similarity between two texts."""
        emb1 = self.encode(text1)
        emb2 = self.encode(text2)
        return float(np.dot(emb1[0], emb2[0]))
