from __future__ import annotations

import copy
import time
from os import makedirs
from os.path import exists
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchmetrics
import tqdm
from sklearn.cluster import KMeans
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from utils import LinearLR, distill_kl_loss, ssd_tuning, unlearn_func

try:
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments
    from kronfluence.task import Task
except Exception:
    # These imports are optional in this rewrite. Influence-based methods will
    # raise a clearer error if the dependency is unavailable at runtime.
    Analyzer = None
    FactorArguments = None
    Task = object

try:
    from torch.cuda.amp import GradScaler, autocast
except Exception:
    GradScaler = None

    class autocast:
        """Fallback context manager used when AMP is not installed."""

        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False


BatchLike = Tuple[torch.Tensor, torch.Tensor]
TORCH_DATASETS = (Dataset,)


def _device_from_options(opt: Any) -> torch.device:
    """Resolve the target device without assuming that CUDA is always present."""
    requested = getattr(opt, "device", "cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _move_tensor(value: Any, device: torch.device) -> Any:
    """Move tensors to the selected device while leaving metadata untouched."""
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    return value


def _split_supervised_batch(batch: Sequence[Any]) -> Tuple[Any, torch.Tensor, Optional[Any]]:
    """Normalize two-field and three-field batches.

    The original file used image naming and assumed a third flag in many loops.
    This rewrite treats the first field as a generic sample tensor and keeps the
    optional third field only when it is provided by the dataset.
    """
    if len(batch) < 2:
        raise ValueError("A supervised batch must contain at least samples and labels.")
    samples = batch[0]
    labels = batch[1]
    marker = batch[2] if len(batch) > 2 else None
    return samples, labels, marker


def _metric_factory(opt: Any) -> torchmetrics.Metric:
    """Create a multiclass accuracy metric for the configured number of classes."""
    metric = torchmetrics.Accuracy(
        task="multiclass",
        num_classes=int(getattr(opt, "num_classes", 2)),
    )
    device = _device_from_options(opt)
    return metric.to(device)


def _safe_numpy(items: List[np.ndarray]) -> np.ndarray:
    """Concatenate prediction fragments, returning an empty array when needed."""
    if not items:
        return np.empty((0,))
    return np.concatenate(items, axis=0)


def _make_loader_from_kept_indices(loader: DataLoader, remove_indices: Iterable[int]) -> DataLoader:
    """Build a simple filtered DataLoader from an existing loader."""
    blocked = set(int(i) for i in remove_indices)
    compact_dataset = [sample for idx, sample in enumerate(loader.dataset) if idx not in blocked]
    return DataLoader(
        compact_dataset,
        batch_size=getattr(loader, "batch_size", 1),
        shuffle=True,
        num_workers=getattr(loader, "num_workers", 0),
        pin_memory=getattr(loader, "pin_memory", False),
    )


class DataSetWrapper(Dataset):
    """Return only the feature tensor and label from an arbitrary dataset item."""

    def __init__(self, dataset: Dataset):
        self.source = dataset

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> BatchLike:
        item = self.source[index]
        return item[0], item[1]


class CollectedDataset(Dataset):
    """Materialize a loader into tensors so influence tools can index it directly."""

    def __init__(self, loader: DataLoader):
        feature_blocks: List[torch.Tensor] = []
        label_blocks: List[torch.Tensor] = []
        marker_blocks: List[torch.Tensor] = []
        self.has_marker = False

        for batch in loader:
            samples, labels, marker = _split_supervised_batch(batch)
            feature_blocks.append(samples.detach().cpu())
            if labels.ndim == 0:
                labels = labels.unsqueeze(0)
            label_blocks.append(labels.detach().cpu())
            if marker is not None:
                self.has_marker = True
                marker_blocks.append(marker.detach().cpu())

        self.features = torch.cat(feature_blocks, dim=0) if feature_blocks else torch.empty(0)
        self.labels = torch.cat(label_blocks, dim=0) if label_blocks else torch.empty(0, dtype=torch.long)
        self.markers = torch.cat(marker_blocks, dim=0) if marker_blocks else None

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> Tuple[Any, ...]:
        if self.markers is None:
            return self.features[index], self.labels[index]
        return self.features[index], self.labels[index], self.markers[index]


class CustomDataset(Dataset):
    """Small tensor dataset used by detector variants."""

    def __init__(self, features: Sequence[Any], labels: Sequence[Any]):
        self.features = list(features)
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> BatchLike:
        return self.features[index], self.labels[index]


class Naive:
    """Plain iterative trainer used as the base class for unlearning variants."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        self.opt = opt
        self.device = _device_from_options(opt)
        self.curr_step = 0
        self.best_top1 = 0.0
        self.best_model: Optional[nn.Module] = None
        self.prenet: Optional[nn.Module] = None
        self.model: nn.Module
        self.set_model(model, prenet)

        self.save_files: Dict[str, Any] = {
            "train_top1": [],
            "val_top1": [],
            "train_time_taken": 0.0,
        }

        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(getattr(self.opt, "max_lr", 0.1)),
            momentum=0.9,
            weight_decay=float(getattr(self.opt, "wd", 0.0)),
        )
        total_iters = int(getattr(self.opt, "train_iters", 1))
        warmup = max(1, total_iters // 100)
        self.scheduler = LinearLR(self.optimizer, T=total_iters * 1.25, warmup_epochs=warmup)
        self.top1 = _metric_factory(opt)
        self.scaler = GradScaler() if GradScaler is not None else None

    def set_model(self, model: nn.Module, prenet: Optional[nn.Module] = None) -> None:
        """Attach the model and optional frozen prefix network."""
        self.model = model.to(self.device)
        self.prenet = prenet.to(self.device).eval() if prenet is not None else None

    def _model_output(self, samples: torch.Tensor) -> torch.Tensor:
        """Run the optional prefix network before the trainable suffix."""
        if self.prenet is None:
            return self.model(samples)
        with torch.no_grad():
            intermediate = self.prenet(samples)
        return self.model(intermediate)

    def forward_pass(
        self,
        samples: torch.Tensor,
        labels: torch.Tensor,
        marker: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute a standard classification objective."""
        logits = self._model_output(samples)
        loss = F.cross_entropy(logits, labels)
        self.top1(logits, labels)
        return loss

    def train_one_epoch(self, loader: DataLoader) -> None:
        """Perform training steps until the configured iteration budget is reached."""
        self.model.train()
        self.top1.reset()

        for batch in tqdm.tqdm(loader):
            samples, labels, marker = _split_supervised_batch(batch)
            samples = _move_tensor(samples, self.device)
            labels = _move_tensor(labels, self.device)
            marker = _move_tensor(marker, self.device)

            self.optimizer.zero_grad(set_to_none=True)
            loss = self.forward_pass(samples, labels, marker)

            if torch.isnan(loss).any() or torch.isinf(loss).any():
                print("Skipped one batch because the loss was not finite.")
                continue

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            self.curr_step += 1

            if self.curr_step >= int(getattr(self.opt, "train_iters", 1)):
                break

        train_score = float(self.top1.compute().detach().cpu())
        self.top1.reset()
        self.save_files["train_top1"].append(train_score)
        print(f"Step {self.curr_step}: train top-1 = {train_score:.4f}")

    def eval(
        self,
        loader: DataLoader,
        save_model: bool = True,
        save_preds: bool = False,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Evaluate the current model and optionally return raw predictions."""
        self.model.eval()
        self.top1.reset()
        pred_chunks: List[np.ndarray] = []
        target_chunks: List[np.ndarray] = []

        with torch.no_grad():
            for batch in tqdm.tqdm(loader):
                samples, labels, _ = _split_supervised_batch(batch)
                samples = _move_tensor(samples, self.device)
                labels = _move_tensor(labels, self.device)
                with autocast():
                    logits = self._model_output(samples)
                self.top1(logits, labels)

                if save_preds:
                    pred_chunks.append(logits.detach().cpu().numpy())
                    target_chunks.append(labels.detach().cpu().numpy())

        score = float(self.top1.compute().detach().cpu())
        self.top1.reset()

        if not save_preds:
            print(f"Step {self.curr_step}: validation top-1 = {score * 100:.2f}")

        if save_model:
            self.save_files["val_top1"].append(score)
            if score > self.best_top1 or self.best_model is None:
                self.best_top1 = score
                self.best_model = copy.deepcopy(self.model).cpu()

        self.model.train()

        if save_preds:
            return _safe_numpy(pred_chunks), _safe_numpy(target_chunks)
        return None

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
    ) -> None:
        """Default behavior: continue ordinary training on the supplied loader."""
        while self.curr_step < int(getattr(self.opt, "train_iters", 1)):
            started = time.process_time()
            self.train_one_epoch(train_loader)
            self.eval(test_loader)
            self.save_files["train_time_taken"] += time.process_time() - started

    def get_save_prefix(self) -> None:
        """Build the output directory name for this run."""
        root = getattr(self.opt, "pretrain_file_prefix", ".")
        method = getattr(self.opt, "unlearn_method", self.__class__.__name__)
        name = getattr(self.opt, "exp_name", "experiment")
        if method == "Naive":
            self.unlearn_file_prefix = f"{root}/{method}_{name}"
        else:
            size = getattr(self.opt, "deletion_size", "unknown")
            self.unlearn_file_prefix = f"{root}/{size}_{method}_{name}"

    def compute_and_save_results(
        self,
        train_test_loader: Optional[DataLoader],
        test_loader: Optional[DataLoader],
        adversarial_train_loader: Optional[DataLoader],
        adversarial_test_loader: Optional[DataLoader],
    ) -> None:
        """Persist the selected model and optional prediction arrays."""
        self.get_save_prefix()
        print(self.unlearn_file_prefix)
        if not exists(self.unlearn_file_prefix):
            makedirs(self.unlearn_file_prefix)

        if self.best_model is None:
            self.best_model = copy.deepcopy(self.model).cpu()

        torch.save(self.best_model.state_dict(), f"{self.unlearn_file_prefix}/model.pth")
        np.save(f"{self.unlearn_file_prefix}/train_top1.npy", self.save_files["train_top1"])
        np.save(f"{self.unlearn_file_prefix}/val_top1.npy", self.save_files["val_top1"])
        np.save(f"{self.unlearn_file_prefix}/unlearn_time.npy", self.save_files["train_time_taken"])

        self.model = self.best_model.to(self.device)
        print(f"Completed unlearning in {self.save_files['train_time_taken']:.3f} CPU seconds.")

        named_loaders = [
            ("train", train_test_loader),
            ("test", test_loader),
            ("adv_train", adversarial_train_loader),
            ("adv_test", adversarial_test_loader),
        ]
        for name, loader in named_loaders:
            if loader is None:
                continue
            result = self.eval(loader=loader, save_model=False, save_preds=True)
            if result is None:
                continue
            predictions, targets = result
            np.save(f"{self.unlearn_file_prefix}/preds_{name}.npy", predictions)
            np.save(f"{self.unlearn_file_prefix}/targets_{name}.npy", targets)

    def save_results(self, test_loader: Optional[DataLoader] = None) -> None:
        """Write a compact result set used by the project scripts."""
        self.get_save_prefix()
        print(f"Output directory: {self.unlearn_file_prefix}")
        if not exists(self.unlearn_file_prefix):
            makedirs(self.unlearn_file_prefix)

        if self.best_model is None:
            self.best_model = copy.deepcopy(self.model).cpu()

        torch.save(self.best_model.state_dict(), f"{self.unlearn_file_prefix}/unlearned_model.pth")
        np.save(f"{self.unlearn_file_prefix}/unlearn_time.npy", self.save_files["train_time_taken"])
        self.model = self.best_model.to(self.device)


class ApplyK(Naive):
    """Train only a suffix of the model after cutting it at a selected point."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)

    def set_model(self, model: nn.Module, prenet: Optional[nn.Module] = None) -> None:
        frozen_prefix, trainable_tail = self.divide_model(
            model=model,
            k=int(getattr(self.opt, "k", -1)),
            model_name=str(getattr(self.opt, "model", "")),
        )
        adjusted_tail = unlearn_func(
            model=trainable_tail,
            method=getattr(self.opt, "unlearn_method", "Naive"),
            factor=getattr(self.opt, "factor", 1.0),
            device=getattr(self.opt, "device", self.device if hasattr(self, "device") else "cpu"),
        )
        self.model = adjusted_tail.to(self.device if hasattr(self, "device") else _device_from_options(self.opt))
        self.prenet = frozen_prefix.to(self.device).eval() if frozen_prefix is not None else None

    def divide_model(self, model: nn.Module, k: int, model_name: str) -> Tuple[Optional[nn.Module], nn.Module]:
        """Split known architectures into prefix and suffix modules.

        Vision-specific branches from the previous file were reduced. The method
        now prefers generic sequential layer extraction and keeps only simple
        fallbacks for architecture names that may still be used by surrounding
        scripts.
        """
        if k == -1:
            return None, model

        modules: List[nn.Module] = []

        if model_name == "mlp4features" and hasattr(model, "features"):
            for block in model.features.children():
                if isinstance(block, nn.Sequential):
                    modules.extend(list(block.children()))
                else:
                    modules.append(block)
            if hasattr(model, "classifier"):
                modules.append(model.classifier)

        elif model_name == "resnet9":
            candidate_names = ["conv1", "conv2", "res1", "conv3", "res2", "conv4", "fc"]
            modules = [getattr(model, name) for name in candidate_names if hasattr(model, name)]

        elif model_name == "resnetwide28x10":
            candidate_names = ["conv1", "layer1", "layer2", "layer3", "norm", "fc"]
            modules = [getattr(model, name) for name in candidate_names if hasattr(model, name)]

        elif isinstance(model, nn.Sequential):
            modules = list(model.children())

        else:
            children = list(model.children())
            if not children:
                return None, model
            modules = children

        split_point = max(0, min(k, len(modules)))
        prefix_layers = modules[:split_point]
        tail_layers = modules[split_point:]

        prefix = nn.Sequential(*prefix_layers) if prefix_layers else None
        tail = nn.Sequential(*tail_layers) if tail_layers else model
        return prefix, tail

    def get_save_prefix(self) -> None:
        root = getattr(self.opt, "pretrain_file_prefix", ".")
        size = getattr(self.opt, "deletion_size", "unknown")
        method = getattr(self.opt, "unlearn_method", self.__class__.__name__)
        name = getattr(self.opt, "exp_name", "experiment")
        steps = getattr(self.opt, "train_iters", "steps")
        cut = getattr(self.opt, "k", "all")
        self.unlearn_file_prefix = f"{root}/{size}_{method}_{name}_{steps}_{cut}"


class Scrub(ApplyK):
    """Scrub-style method using a frozen teacher model and alternating phases."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)
        self.teacher_model = copy.deepcopy(model).to(self.device).eval()
        self.maximize = False

    def forward_pass(
        self,
        samples: torch.Tensor,
        labels: torch.Tensor,
        marker: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        student_logits = self._model_output(samples)
        with torch.no_grad():
            teacher_logits = self.teacher_model(samples)

        supervised = F.cross_entropy(student_logits, labels)
        distill = distill_kl_loss(student_logits, teacher_logits, getattr(self.opt, "kd_T", 1.0))
        loss = supervised + float(getattr(self.opt, "alpha", 0.0)) * distill

        if self.maximize:
            loss = -loss

        self.top1(student_logits, labels)
        return loss

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        forget_loader: DataLoader,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
    ) -> None:
        while self.curr_step < int(getattr(self.opt, "train_iters", 1)):
            if self.curr_step < int(getattr(self.opt, "msteps", 0)):
                self.maximize = True
                started = time.process_time()
                self.train_one_epoch(forget_loader)
                self.save_files["train_time_taken"] += time.process_time() - started
                self.eval(test_loader)

            self.maximize = False
            started = time.process_time()
            self.train_one_epoch(train_loader)
            self.save_files["train_time_taken"] += time.process_time() - started
            self.eval(test_loader)

    def get_save_prefix(self) -> None:
        root = getattr(self.opt, "pretrain_file_prefix", ".")
        size = getattr(self.opt, "deletion_size", "unknown")
        method = getattr(self.opt, "unlearn_method", "Scrub")
        name = getattr(self.opt, "exp_name", "experiment")
        steps = getattr(self.opt, "train_iters", "steps")
        self.unlearn_file_prefix = f"{root}/{size}_{method}_{name}_{steps}"


class BadT(ApplyK):
    """BadT-style teacher mixing with a clean teacher and a randomized teacher."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)
        self.clean_teacher = copy.deepcopy(model).to(self.device).eval()
        self.random_teacher = unlearn_func(model, "EU").to(self.device).eval()
        self.kl_temperature = 1.0

    def forward_pass(
        self,
        samples: torch.Tensor,
        labels: torch.Tensor,
        marker: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        student_logits = self._model_output(samples)

        with torch.no_grad():
            clean_logits = self.clean_teacher(samples)
            random_logits = self.random_teacher(samples)
            clean_probs = F.softmax(clean_logits / self.kl_temperature, dim=1)
            random_probs = F.softmax(random_logits / self.kl_temperature, dim=1)

        if marker is None:
            marker = torch.zeros(labels.shape[0], device=labels.device, dtype=clean_probs.dtype)
        marker = marker.to(device=labels.device, dtype=clean_probs.dtype).view(-1, 1)

        mixed_teacher = marker * random_probs + (1.0 - marker) * clean_probs
        student_log_probs = F.log_softmax(student_logits / self.kl_temperature, dim=1)
        loss = F.kl_div(student_log_probs, mixed_teacher, reduction="batchmean")

        self.top1(student_logits, labels)
        return loss

    def get_save_prefix(self) -> None:
        root = getattr(self.opt, "pretrain_file_prefix", ".")
        size = getattr(self.opt, "deletion_size", "unknown")
        method = getattr(self.opt, "unlearn_method", "BadT")
        name = getattr(self.opt, "exp_name", "experiment")
        steps = getattr(self.opt, "train_iters", "steps")
        self.unlearn_file_prefix = f"{root}/{size}_{method}_{name}_{steps}"


class SSD(ApplyK):
    """Wrapper around the external SSD tuning routine."""

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        forget_loader: DataLoader,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
        k_ratio: Optional[float] = None,
    ) -> None:
        started = time.process_time()
        self.best_model = ssd_tuning(
            self.model,
            forget_loader,
            getattr(self.opt, "SSDdampening", 0.0),
            getattr(self.opt, "SSDselectwt", 0.0),
            train_loader,
            getattr(self.opt, "device", str(self.device)),
            k_ratio=k_ratio,
        )
        self.save_files["train_time_taken"] += time.process_time() - started

    def get_save_prefix(self) -> None:
        root = getattr(self.opt, "pretrain_file_prefix", ".")
        size = getattr(self.opt, "deletion_size", "unknown")
        method = getattr(self.opt, "unlearn_method", "SSD")
        name = getattr(self.opt, "exp_name", "experiment")
        steps = getattr(self.opt, "train_iters", "steps")
        select_weight = getattr(self.opt, "SSDselectwt", "sel")
        dampening = getattr(self.opt, "SSDdampening", "damp")
        self.unlearn_file_prefix = f"{root}/{size}_{method}_{name}_{steps}_{select_weight}_{dampening}"


class SpectralSignature(ApplyK):
    """Simple spectral filtering routine over model outputs or activations."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)
        self.singular_value_threshold = 1000.0
        self.row_contribution_threshold = 10.0

    def spectral_analysis(self, activations: torch.Tensor) -> torch.Tensor:
        """Flag rows whose contribution to large singular directions is high."""
        matrix = activations.float()
        left_vectors, singular_values, _ = torch.svd(matrix, some=True, compute_uv=True)
        useful = singular_values > self.singular_value_threshold

        if not torch.any(useful):
            return torch.zeros(matrix.shape[0], dtype=torch.bool, device=matrix.device)

        weighted_rows = torch.matmul(left_vectors[:, useful], torch.diag(singular_values[useful]))
        return weighted_rows.norm(dim=1) > self.row_contribution_threshold

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
    ) -> None:
        self.model.train()

        for batch in train_loader:
            samples, labels, _ = _split_supervised_batch(batch)
            samples = _move_tensor(samples, self.device)
            labels = _move_tensor(labels, self.device)

            self.optimizer.zero_grad(set_to_none=True)
            activations = self._model_output(samples)
            discard_mask = self.spectral_analysis(activations)
            keep_mask = ~discard_mask
            print(f"Spectral filter kept {int(keep_mask.sum())} of {len(keep_mask)} samples.")

            if int(keep_mask.sum()) == 0:
                continue

            logits = self._model_output(samples[keep_mask])
            loss = F.cross_entropy(logits, labels[keep_mask])
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

        self.eval(test_loader)

    def get_save_prefix(self) -> None:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_spectral"


class ActivationClustering(ApplyK):
    """Cluster model responses and retrain after removing the smallest cluster."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)
        self.nb_clusters = 2
        self.clusterer = KMeans(n_clusters=self.nb_clusters, random_state=0)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(getattr(self.opt, "unlearn_lr", 1e-3)))
        self.epoch_loss = 0.0

    def _collect_responses(self, data_loader: DataLoader) -> np.ndarray:
        """Collect detached model responses for clustering."""
        chunks: List[torch.Tensor] = []
        self.model.eval()
        with torch.no_grad():
            for batch in data_loader:
                samples, _, _ = _split_supervised_batch(batch)
                samples = _move_tensor(samples, self.device)
                chunks.append(self._model_output(samples).detach().cpu())
        if not chunks:
            return np.empty((0, 0))
        return torch.cat(chunks, dim=0).numpy()

    def _minority_cluster_indices(self, cluster_labels: np.ndarray) -> np.ndarray:
        """Return indices belonging to the least populated cluster."""
        counts = np.bincount(cluster_labels)
        selected = int(np.argmin(counts))
        return np.where(cluster_labels == selected)[0]

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        forget_loader: Optional[DataLoader] = None,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
    ) -> None:
        print("Starting activation-clustering unlearning.")
        responses = self._collect_responses(train_loader)
        if responses.size == 0:
            print("No responses were collected; skipping clustering.")
            return

        cluster_labels = self.clusterer.fit_predict(responses)
        removal_indices = self._minority_cluster_indices(cluster_labels)
        print(f"Activation clustering selected {len(removal_indices)} samples for removal.")

        filtered_loader = _make_loader_from_kept_indices(train_loader, removal_indices)
        for _ in range(int(getattr(self.opt, "unlearn_iters", 1))):
            self.train_one_epoch(filtered_loader)

        self.eval(test_loader)

    def train_one_epoch(self, loader: DataLoader) -> None:
        """Use an Adam step for this detector-specific retraining phase."""
        self.model.train()
        total_loss = 0.0
        total_count = 0

        for batch in loader:
            samples, labels, _ = _split_supervised_batch(batch)
            samples = _move_tensor(samples, self.device)
            labels = _move_tensor(labels, self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self._model_output(samples)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += float(loss.detach().cpu()) * int(labels.shape[0])
            total_count += int(labels.shape[0])

        self.epoch_loss = total_loss / max(1, total_count)
        print(f"Detector retraining loss = {self.epoch_loss:.6f}")

    def get_save_prefix(self) -> None:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_clustered"


class TorchInfluenceFunction(ApplyK):
    """Legacy placeholder for the optional pytorch-influence-functions path."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        super().__init__(opt, model, prenet)
        self.threshold = 0.0
        self.config = {
            "recursion_depth": 1000,
            "r": 1,
            "damp": 0.01,
            "scale": 25,
            "device": str(self.device),
        }

    def eval_influence(self, train_loader: DataLoader, test_loader: DataLoader) -> Dict[str, Any]:
        """This branch was intentionally left as a stub in the rewrite."""
        raise RuntimeError("The legacy influence backend is not enabled in this reworked file.")

    def unlearn(self, train_loader: DataLoader, test_loader: DataLoader) -> None:
        """Fallback behavior when the legacy backend is unavailable."""
        print("Legacy influence backend is disabled; using ordinary retraining instead.")
        self.train_model(train_loader)
        self.eval(test_loader)

    def train_model(self, train_loader: DataLoader) -> None:
        for _ in range(int(getattr(self.opt, "num_epochs", 1))):
            self.train_one_epoch(train_loader)

    def get_save_prefix(self) -> str:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_legacy_influence"
        return self.unlearn_file_prefix


class ClassificationTask(Task):
    """Kronfluence task definition for multiclass classification."""

    def compute_train_loss(
        self,
        batch: BatchLike,
        model: nn.Module,
        sample: bool = False,
    ) -> torch.Tensor:
        inputs, labels = batch
        logits = model(inputs)

        if sample:
            with torch.no_grad():
                probabilities = F.softmax(logits, dim=-1)
                labels = torch.multinomial(probabilities, num_samples=1).flatten()

        return F.cross_entropy(logits, labels.detach() if sample else labels, reduction="sum")

    def compute_measurement(self, batch: BatchLike, model: nn.Module) -> torch.Tensor:
        inputs, labels = batch
        logits = model(inputs)

        row_index = torch.arange(logits.shape[0], device=logits.device)
        correct_logits = logits[row_index, labels]

        masked_logits = logits.clone()
        masked_logits[row_index, labels] = torch.tensor(-torch.inf, device=logits.device, dtype=logits.dtype)

        margin = correct_logits - masked_logits.logsumexp(dim=-1)
        return -margin.sum()


class InfluenceFunction(Naive):
    """Kronfluence-based sample filtering."""

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        if Analyzer is None or prepare_model is None:
            raise RuntimeError("kronfluence is required for InfluenceFunction.")
        super().__init__(opt, model, prenet)
        self.task = ClassificationTask()
        self.model = prepare_model(model=self.model, task=self.task)
        self.analyzer = Analyzer(analysis_name="unlearn_analysis", model=self.model, task=self.task)
        self.threshold = 0.0

    def fit_influence_factors(self, train_loader: DataLoader) -> None:
        """Fit EKFAC factors on the current training dataset."""
        wrapped_dataset = DataSetWrapper(CollectedDataset(train_loader))
        self.analyzer.fit_all_factors(
            factors_name="ekfac",
            dataset=wrapped_dataset,
            per_device_batch_size=None,
            factor_args=FactorArguments(strategy="ekfac"),
            overwrite_output_dir=True,
        )

    def compute_influences(self, test_loader: DataLoader, train_loader: DataLoader) -> np.ndarray:
        """Compute pairwise influence scores for test queries against train samples."""
        train_dataset = DataSetWrapper(CollectedDataset(train_loader))
        query_dataset = DataSetWrapper(CollectedDataset(test_loader))

        self.analyzer.compute_pairwise_scores(
            scores_name="unlearn_scores",
            factors_name="ekfac",
            query_dataset=query_dataset,
            train_dataset=train_dataset,
            per_device_query_batch_size=1024,
            overwrite_output_dir=True,
        )
        score_bundle = self.analyzer.load_pairwise_scores(scores_name="unlearn_scores")
        return score_bundle["all_modules"]

    def identify_harmful(self, influences: np.ndarray) -> List[int]:
        """Select samples whose aggregate influence falls below the threshold."""
        aggregate_scores = influences.sum(axis=0)
        return [idx for idx, score in enumerate(aggregate_scores) if score < self.threshold]

    def filter_training_data(self, train_loader: DataLoader, harmful_indices: Iterable[int]) -> DataLoader:
        return _make_loader_from_kept_indices(train_loader, harmful_indices)

    def unlearn(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        eval_loaders: Optional[Dict[str, DataLoader]] = None,
    ) -> None:
        self.fit_influence_factors(train_loader)
        influences = self.compute_influences(test_loader, train_loader)
        harmful_indices = self.identify_harmful(influences)
        print(f"Influence filtering selected {len(harmful_indices)} samples.")

        filtered_loader = self.filter_training_data(train_loader, harmful_indices)
        while self.curr_step < int(getattr(self.opt, "train_iters", 1)):
            self.train_one_epoch(filtered_loader)
            self.eval(test_loader)

    def get_save_prefix(self) -> None:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_kronfluence"


class FlippingInfluence(Naive):
    """Generic perturbation-based influence detector.

    The old image-horizontal-flip routine was replaced with a feature-level sign
    perturbation so the method no longer depends on image tensors.
    """

    def __init__(self, opt: Any, model: nn.Module, prenet: Optional[nn.Module] = None):
        if Analyzer is None or prepare_model is None:
            raise RuntimeError("kronfluence is required for FlippingInfluence.")
        super().__init__(opt, model, prenet)
        self.task = ClassificationTask()
        self.model = prepare_model(model=self.model, task=self.task)
        self.analyzer = Analyzer(analysis_name="unlearn_analysis", model=self.model, task=self.task)

    def fit_influence_factors(self, train_loader: DataLoader) -> None:
        train_dataset = DataSetWrapper(CollectedDataset(train_loader))
        self.analyzer.fit_all_factors(
            factors_name="ekfac",
            dataset=train_dataset,
            per_device_batch_size=25,
            factor_args=FactorArguments(strategy="ekfac"),
            overwrite_output_dir=True,
        )

    def compute_influences(self, train_dataset: Dataset, query_dataset: Dataset, score_name: str) -> Dict[str, Any]:
        self.analyzer.compute_pairwise_scores(
            scores_name=score_name,
            factors_name="ekfac",
            train_dataset=train_dataset,
            query_dataset=query_dataset,
            per_device_query_batch_size=25,
            overwrite_output_dir=True,
        )
        return self.analyzer.load_pairwise_scores(score_name)

    def perturb_features(self, loader_or_dataset: Iterable[Any]) -> DataLoader:
        """Create a perturbed copy by negating feature tensors."""
        perturbed_features: List[torch.Tensor] = []
        labels: List[torch.Tensor] = []

        for item in loader_or_dataset:
            samples, targets, _ = _split_supervised_batch(item if isinstance(item, (tuple, list)) else item)
            perturbed_features.append(-samples)
            labels.append(targets)

        return DataLoader(CustomDataset(perturbed_features, labels), batch_size=50, shuffle=True)

    def detect_poisons(
        self,
        n_tolerate: int,
        train_loader: DataLoader,
        deletion_loader: DataLoader,
        save_dir: str,
    ) -> List[int]:
        """Compare influence ranks before and after generic feature perturbation."""
        train_dataset = DataSetWrapper(CollectedDataset(train_loader))
        delete_dataset = DataSetWrapper(CollectedDataset(deletion_loader))

        old_scores = self.compute_influences(train_dataset, delete_dataset, "old_scores")["all_modules"]

        perturbed_loader = self.perturb_features(delete_dataset)
        perturbed_dataset = DataSetWrapper(CollectedDataset(perturbed_loader))
        new_scores = self.compute_influences(train_dataset, perturbed_dataset, "new_scores")["all_modules"]

        rank_changes = np.argsort(new_scores, axis=1) - np.argsort(old_scores, axis=1)
        votes: Dict[int, int] = {}
        for row in rank_changes:
            suspicious = np.where(row < -abs(int(n_tolerate)))[0]
            for idx in suspicious:
                votes[int(idx)] = votes.get(int(idx), 0) + 1

        selected = [idx for idx, count in votes.items() if count > 0]
        np.save(save_dir, np.array(selected, dtype=int))
        return selected

    def filter_training_data(self, train_loader: DataLoader, harmful_indices: Iterable[int]) -> DataLoader:
        return _make_loader_from_kept_indices(train_loader, harmful_indices)

    def unlearn(
        self,
        n_tolerate: int,
        train_loader: DataLoader,
        test_loader: DataLoader,
        deletion_loader: DataLoader,
        save_dir: str,
    ) -> None:
        self.fit_influence_factors(train_loader)
        harmful_indices = self.detect_poisons(n_tolerate, train_loader, deletion_loader, save_dir)
        print(f"Perturbation influence selected {len(harmful_indices)} samples.")

        filtered_loader = self.filter_training_data(train_loader, harmful_indices)
        while self.curr_step < int(getattr(self.opt, "train_iters", 1)):
            self.train_one_epoch(filtered_loader)
            self.eval(test_loader)

    def get_save_prefix(self) -> None:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_perturb_influence"


class InfluenceWitchesBrew(FlippingInfluence):
    """Variant name kept for compatibility with surrounding experiment scripts."""

    def detect_poisons(
        self,
        n_tolerate: int,
        train_loader: DataLoader,
        deletion_loader: DataLoader,
        save_dir: str,
    ) -> List[int]:
        """Use the same generic perturbation detector with a distinct score label."""
        selected = super().detect_poisons(n_tolerate, train_loader, deletion_loader, save_dir)
        print(f"Witches-brew detector selected {len(selected)} candidate samples.")
        return selected

    def get_save_prefix(self) -> None:
        super().get_save_prefix()
        self.unlearn_file_prefix += "_witches_brew"
