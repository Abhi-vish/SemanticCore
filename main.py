"""Main training script for Transformer Embedding Model."""

import torch
import os
from datasets import load_dataset

from src.tokenizer import TokenizerTrainer
from src.models import TransformerEmbeddingModel
from src.dataset import TextDataset
from src.train import EmbeddingTrainer
from src.utils import load_config, plot_training_history, visualize_embeddings, test_inference


def main():
    """Main function to train the embedding model with CUDA support."""
    
    print("\n" + "="*60)
    print("  SemanticCore - Transformer Embedding Model")
    print("="*60)
    
    # Load configuration
    config = load_config('configs/config.yaml')
    
    # Determine device
    if config['device']['use_cuda'] and torch.cuda.is_available():
        device = 'cuda'
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        print("Device: CPU")
    
    # Create output directories
    os.makedirs(config['paths']['output_dir'], exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # =========================================
    # Step 1: Load Dataset
    # =========================================
    print("\n[1/7] Loading dataset...")
    dataset = load_dataset(config['dataset']['name'])
    
    train_texts = dataset['train']['text'][:config['dataset']['train_size']]
    test_texts = dataset['test']['text'][:config['dataset']['test_size']]
    test_labels = dataset['test']['label'][:config['dataset']['test_size']]
    
    # =========================================
    # Step 2: Train Tokenizer
    # =========================================
    print("[2/7] Setting up tokenizer...")
    
    tokenizer_path = config['paths']['tokenizer_path']
    
    if os.path.exists(tokenizer_path):
        tokenizer_trainer = TokenizerTrainer()
        tokenizer = tokenizer_trainer.load(tokenizer_path)
    else:
        tokenizer_trainer = TokenizerTrainer(
            vocab_size=config['tokenizer']['vocab_size'],
            min_frequency=config['tokenizer']['min_frequency']
        )
        tokenizer = tokenizer_trainer.train(train_texts, save_path=tokenizer_path)
    
    # =========================================
    # Step 3: Create Model
    # =========================================
    print("[3/7] Creating model...")
    
    model = TransformerEmbeddingModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=config['model']['d_model'],
        num_heads=config['model']['num_heads'],
        num_layers=config['model']['num_layers'],
        d_ff=config['model']['d_ff'],
        max_seq_length=config['model']['max_seq_length'],
        dropout=config['model']['dropout'],
        pooling_strategy=config['model']['pooling_strategy']
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,} ({total_params * 4 / 1e6:.1f} MB)")
    
    # =========================================
    # Step 4: Create Datasets
    # =========================================
    print("[4/7] Preparing datasets...")
    
    train_dataset = TextDataset(
        train_texts,
        tokenizer,
        max_length=config['dataset']['max_length']
    )
    val_dataset = TextDataset(
        test_texts[:500],  # Small validation set
        tokenizer,
        max_length=config['dataset']['max_length']
    )
    
    # =========================================
    # Step 5: Train Model
    # =========================================
    print("[5/7] Training model...")
    
    trainer = EmbeddingTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=config['training']['batch_size'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        warmup_steps=config['training']['warmup_steps'],
        device=device,
        save_dir=config['paths']['output_dir']
    )
    
    history = trainer.train(
        num_epochs=config['training']['num_epochs'],
        save_path=config['paths']['model_save_path'],
        early_stopping_patience=config['training']['early_stopping_patience']
    )
    
    # =========================================
    # Step 6: Visualize Results
    # =========================================
    
    if config['logging']['visualize']:
        print("[6/7] Generating visualizations...")
        plot_training_history(history, save_path='outputs/training_history.png')
        visualize_embeddings(
            model,
            tokenizer,
            test_texts[:500],
            test_labels[:500],
            device=device,
            save_path='outputs/embeddings_tsne.png'
        )
    
    # =========================================
    # Step 7: Test Inference
    # =========================================
    print("[7/7] Testing inference...\n")
    test_inference(model, tokenizer, device=device)
    
    # Summary
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Model saved: {config['paths']['model_save_path']}")
    print(f"Tokenizer saved: {config['paths']['tokenizer_path']}")
    print(f"Visualizations: outputs/*.png\n")


if __name__ == "__main__":
    main()

