"""Loss functions for contrastive learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Self-Supervised Learning (SimCSE-style).

    Given a batch of N texts, each text is passed through the model twice
    with different dropout masks, creating 2N embeddings.

    For each text, its own augmented version is the positive,
    and all other texts in the batch are negatives.

    Loss = -log(exp(sim(z_i, z_i+) / τ) / Σ exp(sim(z_i, z_j) / τ))
    """

    def __init__(self, temperature=0.05):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings1, embeddings2):
        """
        Args:
            embeddings1: First view embeddings (batch_size, embedding_dim)
            embeddings2: Second view embeddings (batch_size, embedding_dim)
        """
        batch_size = embeddings1.size(0)

        # Normalize embeddings
        embeddings1 = F.normalize(embeddings1, p=2, dim=1)
        embeddings2 = F.normalize(embeddings2, p=2, dim=1)

        # Compute similarity matrix between all pairs
        # sim[i, j] = similarity between embeddings1[i] and embeddings2[j]
        similarity_matrix = torch.matmul(embeddings1, embeddings2.T) / self.temperature

        # Labels: positive pairs are on the diagonal
        labels = torch.arange(batch_size, device=embeddings1.device)

        # Cross-entropy loss
        loss = F.cross_entropy(similarity_matrix, labels)

        return loss


class MultipleNegativesRankingLoss(nn.Module):
    """
    Multiple Negatives Ranking Loss.

    Alternative contrastive loss that works well for sentence embeddings.
    Uses in-batch negatives for efficient training.
    """

    def __init__(self, scale=20.0):
        super().__init__()
        self.scale = scale

    def forward(self, anchor, positive):
        """
        Args:
            anchor: Anchor embeddings (batch_size, embedding_dim)
            positive: Positive embeddings (batch_size, embedding_dim)
        """
        # Normalize
        anchor = F.normalize(anchor, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)

        # Compute scores
        scores = torch.matmul(anchor, positive.T) * self.scale

        # Labels
        labels = torch.arange(len(anchor), device=anchor.device)

        # Compute loss for both directions
        loss = (F.cross_entropy(scores, labels) +
                F.cross_entropy(scores.T, labels)) / 2

        return loss
