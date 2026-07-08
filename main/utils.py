from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from functools import partial
from typing import Dict, Iterable, Iterator, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from torch.utils.data.sampler import Sampler


TensorDict = Dict[str, torch.Tensor]


@dataclass
class DampeningConfig:
    """Configuration used by importance-guided parameter dampening."""

    lower_bound: float = 1.0
    exponent: float = 1.0
    dampening_constant: float = 1.0
    selection_weighting: float = 10.0
    score_epsilon: float = 1e-8

    @classmethod
    def from_mapping(cls, values: Optional[dict]) -> "DampeningConfig":
        """Build a config from a loose dictionary while ignoring legacy keys."""
        if values is None:
            return cls()

        return cls(
            lower_bound=float(values.get("lower_bound", 1.0)),
            exponent=float(values.get("exponent", 1.0)),
            dampening_constant=float(values.get("dampening_constant", 1.0)),
            selection_weighting=float(values.get("selection_weighting", 10.0)),
            score_epsilon=float(values.get("score_epsilon", 1e-8)),
        )


class ImportanceGuidedDampener:
    """
    Estimate parameter importance and weaken parameters that are more related
    to the forget set than to the retain set.

    The class keeps the broad SSD idea but rewrites the implementation into a
    smaller set of explicit helper methods. It expects batches shaped as either
    ``(features, labels)`` or ``(features, labels, extra_info)``.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: Optional[str] = None,
        parameters: Optional[dict] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = DampeningConfig.from_mapping(parameters)

    @staticmethod
    def _blank_importance_map(model: nn.Module) -> TensorDict:
        """Create a zero tensor for every trainable parameter."""
        return {
            name: torch.zeros_like(param, device=param.device)
            for name, param in model.named_parameters()
        }

    @staticmethod
    def _split_batch(batch: Iterable[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features and labels from a dataloader batch."""
        values = tuple(batch)
        if len(values) < 2:
            raise ValueError("A batch must contain at least features and labels.")
        return values[0], values[1]

    def estimate_importance(self, loader: DataLoader) -> TensorDict:
        """
        Approximate Fisher-style importance using squared gradients.

        This method is intentionally generic and does not assume that the input
        tensor represents an image. Any tensor accepted by the model can be used.
        """
        self.model.eval()
        criterion = nn.CrossEntropyLoss()
        importance = self._blank_importance_map(self.model)

        for batch in tqdm.tqdm(loader, desc="Estimating importance"):
            features, labels = self._split_batch(batch)
            features = features.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(features)
            loss = criterion(logits, labels)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    importance[name].add_(param.grad.detach().pow(2))

        normalizer = max(len(loader), 1)
        for value in importance.values():
            value.div_(float(normalizer))

        return importance

    def _safe_ratio(self, numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        """Compute a stable elementwise ratio."""
        return numerator / (denominator + self.config.score_epsilon)

    def _dampening_factor(
        self,
        retain_importance: torch.Tensor,
        forget_importance: torch.Tensor,
    ) -> torch.Tensor:
        """Convert retain and forget importance into a multiplicative update."""
        numerator = retain_importance * self.config.dampening_constant
        raw_factor = self._safe_ratio(numerator, forget_importance).pow(self.config.exponent)
        return torch.minimum(raw_factor, torch.as_tensor(self.config.lower_bound, device=raw_factor.device))

    def _apply_masked_update(
        self,
        param: torch.Tensor,
        retain_importance: torch.Tensor,
        forget_importance: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """Dampen only the parameter entries selected by the mask."""
        if not mask.any():
            return
        factor = self._dampening_factor(retain_importance, forget_importance)
        param[mask] = param[mask] * factor[mask]

    def dampen_by_threshold(self, retain_importance: TensorDict, forget_importance: TensorDict) -> None:
        """
        Apply the original threshold-style selection rule.

        A parameter entry is selected when its forget-set importance is larger
        than the weighted retain-set importance.
        """
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                retain_score = retain_importance[name]
                forget_score = forget_importance[name]
                cutoff = retain_score * self.config.selection_weighting
                selected = forget_score > cutoff
                self._apply_masked_update(param, retain_score, forget_score, selected)

    def dampen_by_top_ratio(
        self,
        retain_importance: TensorDict,
        forget_importance: TensorDict,
        ratio: float,
    ) -> None:
        """
        Select a global top-ratio subset based on forget-vs-retain scores.

        The method uses one flattened score list to choose a threshold, then
        applies the same dampening formula only to entries above that threshold.
        """
        ratio = float(max(0.0, min(1.0, ratio)))
        all_scores = []

        for name in retain_importance:
            score = self._safe_ratio(forget_importance[name], retain_importance[name])
            all_scores.append(score.reshape(-1).detach().cpu())

        if not all_scores:
            return

        merged_scores = torch.cat(all_scores)
        selected_count = int(merged_scores.numel() * ratio)

        if selected_count <= 0:
            print("SSD top-ratio mode selected no parameters.")
            return

        boundary_index = max(merged_scores.numel() - selected_count, 1)
        threshold = torch.kthvalue(merged_scores, boundary_index).values.item()
        print(
            f"SSD top-ratio mode selected about {selected_count} entries "
            f"with score >= {threshold:.6f}."
        )

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                retain_score = retain_importance[name]
                forget_score = forget_importance[name]
                selected = self._safe_ratio(forget_score, retain_score) >= threshold
                self._apply_masked_update(param, retain_score, forget_score, selected)


# Legacy name kept so other modules can still import it if needed.
ParameterPerturber = ImportanceGuidedDampener


def ssd_tuning(
    model: nn.Module,
    forget_train_dl: DataLoader,
    dampening_constant: float,
    selection_weighting: float,
    full_train_dl: DataLoader,
    device: str,
    k_ratio: Optional[float] = None,
) -> nn.Module:
    """
    Run importance estimation on forget and full loaders, then dampen weights.

    The function keeps the public call signature close to the old version, but
    delegates the real work to ``ImportanceGuidedDampener``.
    """
    config = {
        "lower_bound": 1.0,
        "exponent": 1.0,
        "dampening_constant": dampening_constant,
        "selection_weighting": selection_weighting,
    }

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    dampener = ImportanceGuidedDampener(model=model, optimizer=optimizer, device=device, parameters=config)

    forget_importance = dampener.estimate_importance(forget_train_dl)
    retain_importance = dampener.estimate_importance(full_train_dl)

    if k_ratio is None:
        dampener.dampen_by_threshold(retain_importance, forget_importance)
    else:
        dampener.dampen_by_top_ratio(retain_importance, forget_importance, ratio=k_ratio)

    return model


class WarmupLinearDecay(_LRScheduler):
    """
    Learning-rate schedule with linear warmup followed by linear decay.

    The scheduler is intentionally simple and exposes the same behavior through
    ``LinearLR`` below for compatibility with older imports.
    """

    def __init__(self, optimizer, total_steps: int, warmup_steps: int = 100, last_epoch: int = -1):
        self.total_steps = max(float(total_steps), 1.0)
        self.warmup_steps = max(int(warmup_steps), 0)
        super().__init__(optimizer, last_epoch)

    def _scale(self) -> float:
        step = float(self.last_epoch + 1)

        if self.warmup_steps > 0 and self.last_epoch < self.warmup_steps:
            return step / float(self.warmup_steps + 1)

        decay_start = float(self.warmup_steps)
        decay_progress = (float(self.last_epoch) - decay_start) / self.total_steps
        return max(0.0, 1.0 - decay_progress)

    def get_lr(self):
        rate = self._scale()
        return [base_lr * rate for base_lr in self.base_lrs]

    def _get_closed_form_lr(self):
        return self.get_lr()


class LinearLR(WarmupLinearDecay):
    """Compatibility wrapper around ``WarmupLinearDecay``."""

    def __init__(self, optimizer, T, warmup_epochs=100, last_epoch=-1):
        super().__init__(optimizer, total_steps=T, warmup_steps=warmup_epochs, last_epoch=last_epoch)


def seed_everything(seed: int) -> int:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return seed


def feature_mixup(features: torch.Tensor, labels: torch.Tensor, alpha: float = 1.0):
    """
    Generic feature-space mixup.

    This replaces image-box based CutMix. It blends whole feature tensors instead
    of cutting rectangular image regions.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive.")

    lam = float(np.random.beta(alpha, alpha))
    batch_size = features.size(0)
    device = features.device
    permutation = torch.randperm(batch_size, device=device)

    mixed_features = lam * features + (1.0 - lam) * features[permutation]
    return mixed_features, labels, labels[permutation], lam


def get_targeted_classes(dataset: str) -> Tuple[int, int]:
    """Return a pair of target classes used by label-swap experiments."""
    table = {
        "CIFAR10": (3, 5),
        "CIFAR100": (47, 53),
        "PCAM": (0, 1),
        "DermNet": (0, 1),
        "Pneumonia": (0, 1),
    }

    if dataset in table:
        return table[dataset]

    if dataset in {"LFWPeople", "CelebA"}:
        raise NotImplementedError(f"No target-class pair is defined for {dataset}.")

    raise KeyError(f"Unknown dataset name: {dataset}")


def unlearn_func(model: nn.Module, method: str, factor: float = 0.1, device: str = "cuda") -> nn.Module:
    """
    Create a modified model copy for unlearning baselines.

    ``EU`` resets supported layers. ``Mixed`` scales supported layer parameters.
    Other method names return a plain deep copy.
    """
    cloned = copy.deepcopy(model).cpu()

    if method == "EU":
        cloned.apply(reset_supported_layer)
    elif method == "Mixed":
        cloned.apply(partial(scale_supported_layer, factor=factor))

    return cloned.to(device)


def reset_supported_layer(module: nn.Module) -> None:
    """Reset common trainable layers if the layer exposes reset parameters."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.Linear)):
        module.reset_parameters()
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0)


def initialize_weights(module: nn.Module) -> None:
    """Compatibility alias for the old reset helper."""
    reset_supported_layer(module)


def scale_supported_layer(module: nn.Module, factor: float = 0.1) -> None:
    """Scale parameters of common trainable layers."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        module.weight.data.mul_(factor)
        if module.bias is not None:
            module.bias.data.mul_(factor)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)) and module.affine:
        module.weight.data.mul_(factor)
        module.bias.data.mul_(factor)


def modify_weights(module: nn.Module, factor: float = 0.1) -> None:
    """Compatibility alias for the old scaling helper."""
    scale_supported_layer(module, factor=factor)


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute temperature-scaled KL divergence for distillation."""
    log_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)

    loss = F.kl_div(log_student, soft_teacher, reduction=reduction)
    if reduction == "none":
        loss = loss.sum(dim=1)

    return loss * (temperature ** 2) / student_logits.shape[0]


def compute_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """Return top-1 accuracy for a NumPy prediction matrix."""
    predicted_labels = np.argmax(preds, axis=1)
    return float(np.equal(predicted_labels, labels).mean())


class SubsetSequentialSampler(Sampler):
    """Yield a fixed subset of indices in the exact provided order."""

    def __init__(self, indices):
        self.indices = list(indices)

    def __iter__(self) -> Iterator[int]:
        for index in self.indices:
            yield int(index)

    def __len__(self) -> int:
        return len(self.indices)


class FeatureScaleWrapper(nn.Module):
    """
    Lightweight inference wrapper for generic tensors.

    This replaces the old flip-based test-time augmentation wrapper. It simply
    multiplies the model output by a constant and does not assume image layout.
    """

    def __init__(self, model: nn.Module, multiplier: float = 1.0):
        super().__init__()
        self.model = model
        self.multiplier = multiplier

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model(features) * self.multiplier
