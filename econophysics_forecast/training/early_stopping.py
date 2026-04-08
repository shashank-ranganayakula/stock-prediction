### early_stopping.py — Phase 6: EarlyStopping with best-weight restoration

import os
import torch
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUTS_MODELS


class EarlyStopping:
    """Monitor val_loss and stop training when no improvement for `patience` epochs.

    Usage:
        es = EarlyStopping(patience=20)
        for epoch in range(max_epochs):
            val_loss = ...
            es(val_loss, model, optimizer, scheduler, scaler, epoch)
            if es.should_stop:
                break
        es.load_best(model)
    """

    def __init__(
        self,
        patience: int = 20,
        delta: float = 1e-5,
        mode: str = "min",
        restore_best: bool = True,
        warmup_epochs: int = 30,
        checkpoint_path: str | None = None,
    ):
        """
        Args:
            patience: epochs without improvement before stopping
            delta: minimum improvement to reset patience counter
            mode: 'min' (lower is better) or 'max'
            restore_best: load best checkpoint when stopping
            warmup_epochs: number of epochs before early stopping activates
            checkpoint_path: path to save best model checkpoint
        """
        self.patience        = patience
        self.delta           = delta
        self.mode            = mode
        self.restore_best    = restore_best
        self.warmup_epochs   = warmup_epochs
        self.checkpoint_path = checkpoint_path or os.path.join(OUTPUTS_MODELS, "best_model.pt")

        self.best_score: float      = np.inf if mode == "min" else -np.inf
        self.best_epoch: int        = 0
        self.best_val_da: float     = 0.0
        self.counter: int           = 0
        self.should_stop: bool      = False
        self.current_epoch: int     = 0

    def _is_improvement(self, score: float) -> bool:
        """Check if score improves over best.

        Args:
            score: current metric value

        Returns:
            True if improvement
        """
        if self.mode == "min":
            return score < self.best_score - self.delta
        return score > self.best_score + self.delta

    def __call__(
        self,
        val_loss: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler,
        epoch: int,
        val_da: float = 0.0,
    ) -> None:
        """Check early stopping condition and save best checkpoint.

        Args:
            val_loss: validation loss for this epoch
            model: PyTorch model
            optimizer: optimizer
            scheduler: LR scheduler
            scaler: AMP GradScaler
            epoch: current epoch number (0-indexed)
            val_da: validation directional accuracy (tracked but not used for stopping)
        """
        self.current_epoch = epoch

        if self._is_improvement(val_loss):
            self.best_score  = val_loss
            self.best_epoch  = epoch
            self.best_val_da = val_da
            self.counter     = 0
            self._save_checkpoint(model, optimizer, scheduler, scaler, val_loss, epoch)
        else:
            if epoch >= self.warmup_epochs:
                self.counter += 1
                if self.counter >= self.patience:
                    self.should_stop = True
                    print(
                        f"  [EarlyStopping] Triggered at epoch {epoch}. "
                        f"Best epoch: {self.best_epoch}. "
                        f"Best val_loss: {self.best_score:.6f}"
                    )
                    if self.restore_best:
                        self.load_best(model)

    def _save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler,
        val_loss: float,
        epoch: int,
    ) -> None:
        """Save full training state to checkpoint.

        Args:
            model: current model
            optimizer: current optimizer state
            scheduler: current scheduler state
            scaler: current AMP scaler state
            val_loss: current val loss
            epoch: current epoch
        """
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        state = {
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict() if scheduler is not None else None,
            "scaler":     scaler.state_dict() if scaler is not None else None,
            "val_loss":   val_loss,
        }
        torch.save(state, self.checkpoint_path)

    def load_best(self, model: torch.nn.Module) -> None:
        """Load best model weights from checkpoint.

        Args:
            model: model to load weights into
        """
        if os.path.exists(self.checkpoint_path):
            state = torch.load(self.checkpoint_path, map_location="cpu")
            model.load_state_dict(state["model"])
            print(f"  [EarlyStopping] Loaded best weights from epoch {state['epoch']}")
        else:
            print("  [EarlyStopping] No checkpoint found.")

    def state_dict(self) -> dict:
        """Return serializable state.

        Returns:
            dict of early stopping state variables
        """
        return {
            "best_score":  self.best_score,
            "best_epoch":  self.best_epoch,
            "counter":     self.counter,
            "should_stop": self.should_stop,
        }
