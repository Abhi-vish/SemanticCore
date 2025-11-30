"""Training module with CUDA support."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

from .losses import ContrastiveLoss


class EmbeddingTrainer:
    """
    Trainer for the Transformer Embedding Model with CUDA support.
    """

    def __init__(
        self,
        model,
        tokenizer,
        train_dataset,
        val_dataset=None,
        batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=100,
        device=None,
        save_dir='outputs'
    ):
        # Auto-detect device if not specified
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True,  # Important for contrastive learning
            pin_memory=(device == 'cuda')
        )

        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(device == 'cuda')
            )

        # Optimizer with weight decay
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler with warmup
        total_steps = len(self.train_loader) * 10  # Assume 10 epochs
        self.scheduler = self._get_linear_schedule_with_warmup(
            self.optimizer,
            warmup_steps,
            total_steps
        )

        # Loss function
        self.criterion = ContrastiveLoss(temperature=0.05)

        # Training history
        self.history = {'train_loss': [], 'val_loss': [], 'learning_rates': []}

    def _get_linear_schedule_with_warmup(self, optimizer, num_warmup_steps, num_training_steps):
        """Create scheduler with linear warmup and decay."""
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(0.0, float(num_training_steps - current_step) /
                      float(max(1, num_training_steps - num_warmup_steps)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            # Forward pass twice with different dropout (SimCSE)
            # First pass
            embeddings1 = self.model(input_ids, attention_mask)

            # Second pass (different dropout applied automatically)
            embeddings2 = self.model(input_ids, attention_mask)

            # Compute loss
            loss = self.criterion(embeddings1, embeddings2)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })

        avg_loss = total_loss / len(self.train_loader)
        return avg_loss

    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set."""
        if self.val_loader is None:
            return None

        self.model.eval()
        total_loss = 0

        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            # For evaluation, we use the same embedding (no augmentation)
            embeddings = self.model(input_ids, attention_mask)

            # Compute pairwise similarity for loss estimation
            embeddings_norm = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            similarity = torch.matmul(embeddings_norm, embeddings_norm.T)

            # Simple loss: we want diagonal to be high, off-diagonal to be low
            labels = torch.arange(len(embeddings), device=self.device)
            loss = torch.nn.functional.cross_entropy(similarity / 0.05, labels)

            total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def train(self, num_epochs=10, save_path=None, early_stopping_patience=3):
        """Full training loop with early stopping."""
        if save_path is None:
            save_path = os.path.join(self.save_dir, "best_model.pt")
        
        print(f"\nTraining on {self.device.upper()} | {len(self.train_loader.dataset)} samples | Batch size: {self.batch_size}\n")

        best_loss = float('inf')
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['learning_rates'].append(self.scheduler.get_last_lr()[0])

            # Evaluate
            val_loss = self.evaluate()
            if val_loss is not None:
                self.history['val_loss'].append(val_loss)

            # Calculate train/val gap for overfitting detection
            gap = ""
            if val_loss is not None and train_loss < val_loss:
                ratio = val_loss / train_loss
                if ratio > 5:
                    gap = f" ⚠️ OVERFITTING (val/train: {ratio:.1f}x)"
                elif ratio > 3:
                    gap = f" ⚡ High gap (val/train: {ratio:.1f}x)"

            # Print progress
            msg = f"Epoch {epoch}/{num_epochs} | Train: {train_loss:.4f}"
            if val_loss is not None:
                msg += f" | Val: {val_loss:.4f}{gap}"
            print(msg)

            # Save best model and check early stopping
            current_loss = val_loss if val_loss is not None else train_loss
            if current_loss < best_loss:
                best_loss = current_loss
                patience_counter = 0
                self.save_model(save_path)
            else:
                patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping (no improvement for {early_stopping_patience} epochs)")
                    break

        print(f"\nTraining complete | Best loss: {best_loss:.4f}")
        return self.history

    def save_model(self, path):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, path)

    def load_model(self, path):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
