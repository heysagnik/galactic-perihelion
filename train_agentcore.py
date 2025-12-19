"""
AgentCore-400M Training Script

Optimized for Google Colab free tier (T4 GPU, 15GB VRAM).
Features:
- Gradient checkpointing
- Mixed precision training (FP16)
- Efficient data loading
- Logging and checkpointing
"""

import os
import math
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from agentcore_config import AgentCoreConfig, AGENTCORE_400M
from agentcore_model import AgentCoreForCausalLM, count_unique_parameters


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Model
    model_config: AgentCoreConfig = field(default_factory=lambda: AGENTCORE_400M)
    
    # Training
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    max_steps: int = 10000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    
    # Sequence
    max_seq_length: int = 2048
    
    # Optimization
    use_amp: bool = True
    gradient_checkpointing: bool = True
    
    # Logging
    log_interval: int = 10
    eval_interval: int = 500
    save_interval: int = 1000
    
    # Paths
    output_dir: str = "./agentcore_output"
    checkpoint_dir: str = "./agentcore_checkpoints"
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class DummyDataset(Dataset):
    """Dummy dataset for testing training loop."""
    
    def __init__(
        self,
        vocab_size: int,
        seq_length: int,
        num_samples: int = 10000,
    ):
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.num_samples = num_samples
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = torch.randint(0, self.vocab_size, (self.seq_length,))
        labels = input_ids.clone()
        return {"input_ids": input_ids, "labels": labels}


class TextDataset(Dataset):
    """Simple text dataset for training."""
    
    def __init__(
        self,
        file_path: str,
        tokenizer: Any,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load and tokenize data
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        # Tokenize entire text
        self.tokens = tokenizer.encode(text)
        
        # Calculate number of chunks
        self.num_chunks = len(self.tokens) // max_length
    
    def __len__(self) -> int:
        return self.num_chunks
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.max_length
        end = start + self.max_length
        
        input_ids = torch.tensor(self.tokens[start:end], dtype=torch.long)
        labels = input_ids.clone()
        
        return {"input_ids": input_ids, "labels": labels}


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine learning rate schedule with warmup."""
    
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        
        progress = float(current_step - warmup_steps) / float(
            max(1, max_steps - warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def enable_gradient_checkpointing(model: nn.Module):
    """Enable gradient checkpointing for memory efficiency."""
    if hasattr(model, "model"):
        for layer in model.model.layers:
            layer.gradient_checkpointing = True


class Trainer:
    """Training loop for AgentCore model."""
    
    def __init__(
        self,
        model: AgentCoreForCausalLM,
        train_dataset: Dataset,
        config: TrainingConfig,
        eval_dataset: Optional[Dataset] = None,
    ):
        self.model = model.to(config.device)
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
        )
        
        if eval_dataset:
            self.eval_loader = DataLoader(
                eval_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
            )
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            config.warmup_steps,
            config.max_steps,
            config.min_learning_rate / config.learning_rate,
        )
        
        # Mixed precision
        self.scaler = GradScaler() if config.use_amp else None
        
        # Gradient checkpointing
        if config.gradient_checkpointing:
            enable_gradient_checkpointing(self.model)
        
        # State
        self.global_step = 0
        self.best_eval_loss = float("inf")
        
        # Create output directories
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create AdamW optimizer with weight decay."""
        # Separate parameters with and without weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "layernorm" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        return torch.optim.AdamW(
            optimizer_groups,
            lr=self.config.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    
    def _train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Single training step."""
        input_ids = batch["input_ids"].to(self.config.device)
        labels = batch["labels"].to(self.config.device)
        
        with autocast(enabled=self.config.use_amp):
            outputs = self.model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"] / self.config.gradient_accumulation_steps
        
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        return loss.item() * self.config.gradient_accumulation_steps
    
    def _optimizer_step(self):
        """Optimizer step with gradient clipping."""
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
        
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_grad_norm,
        )
        
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        self.scheduler.step()
        self.optimizer.zero_grad()
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """Run evaluation."""
        if not self.eval_dataset:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.eval_loader:
            input_ids = batch["input_ids"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)
            
            with autocast(enabled=self.config.use_amp):
                outputs = self.model(input_ids=input_ids, labels=labels)
            
            total_loss += outputs["loss"].item()
            num_batches += 1
        
        self.model.train()
        return total_loss / max(1, num_batches)
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "config": self.config.model_config.to_dict(),
        }
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        print(f"Loaded checkpoint from {path}")
    
    def train(self):
        """Main training loop."""
        self.model.train()
        
        # Training metrics
        running_loss = 0.0
        tokens_processed = 0
        start_time = time.time()
        
        # Data iterator
        data_iter = iter(self.train_loader)
        
        print("=" * 60)
        print("Starting Training")
        print("=" * 60)
        print(f"Model parameters: {count_unique_parameters(self.model) / 1e6:.2f}M")
        print(f"Batch size: {self.config.batch_size}")
        print(f"Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"Max steps: {self.config.max_steps}")
        print(f"Device: {self.config.device}")
        print("=" * 60)
        
        accumulation_step = 0
        
        while self.global_step < self.config.max_steps:
            # Get next batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)
            
            # Training step
            loss = self._train_step(batch)
            running_loss += loss
            tokens_processed += batch["input_ids"].numel()
            accumulation_step += 1
            
            # Optimizer step after accumulation
            if accumulation_step >= self.config.gradient_accumulation_steps:
                self._optimizer_step()
                self.global_step += 1
                accumulation_step = 0
                
                # Logging
                if self.global_step % self.config.log_interval == 0:
                    elapsed = time.time() - start_time
                    avg_loss = running_loss / self.config.log_interval
                    tokens_per_sec = tokens_processed / elapsed
                    lr = self.scheduler.get_last_lr()[0]
                    
                    print(
                        f"Step {self.global_step:6d} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr:.2e} | "
                        f"Tokens/s: {tokens_per_sec:.0f}"
                    )
                    
                    running_loss = 0.0
                    tokens_processed = 0
                    start_time = time.time()
                
                # Evaluation
                if self.global_step % self.config.eval_interval == 0:
                    eval_loss = self.evaluate()
                    print(f"Eval Loss: {eval_loss:.4f}")
                    
                    if eval_loss < self.best_eval_loss:
                        self.best_eval_loss = eval_loss
                        self.save_checkpoint(
                            os.path.join(self.config.checkpoint_dir, "best_model.pt")
                        )
                
                # Save checkpoint
                if self.global_step % self.config.save_interval == 0:
                    self.save_checkpoint(
                        os.path.join(
                            self.config.checkpoint_dir,
                            f"checkpoint_{self.global_step}.pt"
                        )
                    )
        
        # Final save
        self.save_checkpoint(
            os.path.join(self.config.checkpoint_dir, "final_model.pt")
        )
        print("Training complete!")


def main():
    """Main training entry point."""
    # Configuration
    training_config = TrainingConfig()
    
    # Print GPU info
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create model
    print("Creating model...")
    model = AgentCoreForCausalLM(training_config.model_config)
    
    # Create dummy dataset for testing
    print("Creating dataset...")
    train_dataset = DummyDataset(
        vocab_size=training_config.model_config.vocab_size,
        seq_length=training_config.max_seq_length,
        num_samples=100000,
    )
    
    eval_dataset = DummyDataset(
        vocab_size=training_config.model_config.vocab_size,
        seq_length=training_config.max_seq_length,
        num_samples=1000,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        config=training_config,
        eval_dataset=eval_dataset,
    )
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
