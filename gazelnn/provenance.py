"""Versioned, hash-bound training records next to plain state-dict weights.

These records describe training and checkpoint selection, not a resumable
optimizer/RNG snapshot. Historical weights without records remain unknown.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import uuid

import torch

from gazelnn.paths import PROJECT_ROOT, file_sha256


PROVENANCE_VERSION = 1


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_value(value):
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_value(v) for v in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return json_value(value.item())
    return str(value)


def fingerprint(path):
    path = Path(path).expanduser().resolve()
    return dict(path=str(path), sha256=file_sha256(path))


def sidecar_path(checkpoint):
    return Path(str(Path(checkpoint).expanduser().resolve()) + ".training.json")


def read_training_record(checkpoint):
    """None means unknown history; a mismatched record is an error, not evidence."""
    path = sidecar_path(checkpoint)
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("schema_version") != 1 or \
            record.get("checkpoint_sha256") != file_sha256(checkpoint):
        raise ValueError(f"Training record does not match checkpoint weights: {path}")
    return record


def checkpoint_initialization(checkpoint):
    source = fingerprint(checkpoint)
    try:
        record = read_training_record(checkpoint)
    except ValueError as exc:
        # Raw weights remain available for explicitly unverified diagnostics.
        # Never attach a stale sidecar as their actual initialization history.
        return dict(kind="checkpoint_weights", checkpoint=source, optimizer_restored=False,
                    parent_training_provenance="invalid", parent_provenance_note=str(exc))
    result = dict(kind="checkpoint_weights", checkpoint=source, optimizer_restored=False,
                  parent_training_provenance="unknown" if record is None else "recorded")
    if record is not None:
        # Capture the parent before a same-path training run overwrites it.
        result["parent_record"] = deepcopy(record)
        result["parent_record_sha256"] = file_sha256(sidecar_path(checkpoint))
    return result


def architecture_record(model):
    parameters = dict(getattr(model, "hparams", {}))
    parameters.pop("pretrained_backbone", None)  # initialization, not topology
    source = inspect.getsourcefile(type(model))
    return dict(name=getattr(model, "ARCHITECTURE_NAME", f"{type(model).__module__}.{type(model).__qualname__}"),
                version=getattr(model, "ARCHITECTURE_VERSION", "unversioned"),
                constructor=json_value(parameters), source=fingerprint(source) if source else None,
                state_dict_signature_sha256=hashlib.sha256(json.dumps([
                    (name, list(tensor.shape), str(tensor.dtype)) for name, tensor in model.state_dict().items()
                ]).encode()).hexdigest())


def environment_record(source_paths):
    packages = {}
    for package in ("torch", "torchvision", "numpy", "scipy", "ncps", "pytorch-lightning", "Pillow", "opencv-python", "opencv-python-headless"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    revision, dirty = None, None
    try:
        revision_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                         capture_output=True, text=True, timeout=5)
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, timeout=5)
        revision = revision_result.stdout.strip() if revision_result.returncode == 0 else None
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                torch_cuda=torch.version.cuda, torch_initial_seed=torch.initial_seed(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                git_revision=revision, git_dirty=dirty,
                sources=[fingerprint(p) for p in dict.fromkeys(source_paths) if Path(p).is_file()])


def loader_record(loader):
    sampler = getattr(loader, "batch_sampler", None)
    dataset_source = inspect.getsourcefile(type(loader.dataset))
    return dict(samples=len(loader.dataset), batches=len(loader), batch_size=loader.batch_size,
                dataset_class=f"{type(loader.dataset).__module__}.{type(loader.dataset).__qualname__}",
                dataset_source=fingerprint(dataset_source) if dataset_source and Path(dataset_source).is_file() else None,
                num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                drop_last=loader.drop_last, sampler=type(loader.sampler).__name__,
                batch_sampler=type(sampler).__name__,
                videos_per_batch=getattr(sampler, "videos_per_batch", None),
                shuffle_videos=getattr(sampler, "shuffle_videos", None), sampler_seed=getattr(sampler, "seed", None))


def osie_loader_record(loader):
    """Record exact base-sample indices even for nested sample-capped Subsets."""
    from torch.utils.data import Subset
    dataset = loader.dataset
    indices = list(range(len(dataset)))
    while isinstance(dataset, Subset):
        indices = [int(dataset.indices[i]) for i in indices]
        dataset = dataset.dataset
    samples = getattr(dataset, "samples", None)
    identities = ([dict(index=i, image=samples[i]["img_name"], subject_index=samples[i].get("subject_index"))
                   for i in indices] if samples is not None else None)
    return dict(loader=loader_record(loader), dataset=getattr(dataset, "provenance", None),
                selected_base_indices=indices, selected_samples=identities)


def diem_loader_record(loader):
    dataset = loader.dataset
    return dict(loader=loader_record(loader), window_len=dataset.window_len, stride=dataset.stride,
                temporal_policy=getattr(dataset, "temporal_policy", None),
                transform=repr(dataset.transform), window_index=[list(pair) for pair in dataset.index],
                input_preprocessing=getattr(dataset, "input_preprocessing", None),
                frames_preparation=getattr(dataset, "frames_preparation", None),
                frame_integrity=getattr(dataset, "frame_integrity", None),
                videos=[dict(name=entry.name, frames_dir=str(entry.frames_dir.resolve()),
                             num_frames=entry.num_frames, targets=fingerprint(entry.heatmap_npz))
                        for entry in dataset.entries])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize before touching an existing artifact; reject NaN/Infinity.
    payload = json.dumps(json_value(value), indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(prefix="provenance_", dir=path.parent) as tmp:
        pending = Path(tmp) / "record.json"
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)


class TrainingRecorder:
    def __init__(self, model, checkpoint, *, dataset, splits, hyperparameters, sources,
                 split_binding=None, initialization=None, input_preprocessing=None):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.record = dict(schema_version=1, provenance_version=PROVENANCE_VERSION,
            run_id=str(uuid.uuid4()), dataset=dataset, started_at_utc=utc_now(), updated_at_utc=utc_now(),
            status="running", architecture=architecture_record(model),
            split=json_value(splits), hyperparameters=json_value(hyperparameters),
            input_preprocessing=deepcopy(input_preprocessing),
            initialization=deepcopy(initialization if initialization is not None else
                                    getattr(model, "_initialization_provenance", dict(kind="unknown", reason="Caller supplied model without recorded initialization"))),
            environment=environment_record(sources), history=[], selection=dict(
                metric="val_loss", mode="min", best_epoch=None, best_value=None),
            checkpoint_format="plain PyTorch state_dict; no optimizer, scaler or RNG restore state",
            history_scope="All completed epochs of this run; selected weights are identified by selection.best_epoch")
        self.record.update(deepcopy(split_binding or {}))
        self.saved = False

    def epoch(self, epoch, train_loss, val_loss, duration_s, **details):
        if not all(math.isfinite(v) for v in (train_loss, val_loss, duration_s)):
            raise ValueError("Non-finite epoch loss/timing; checkpoint selection cannot proceed")
        self.record["history"].append(dict(epoch=epoch, train_loss=float(train_loss), val_loss=float(val_loss),
                                           duration_s=float(duration_s), **json_value(details)))

    def save_best(self, model):
        current = self.record["history"][-1]
        record = deepcopy(self.record)
        record["selection"].update(best_epoch=current["epoch"], best_value=current["val_loss"])
        record["checkpoint_path"] = str(self.checkpoint)
        record["updated_at_utc"] = utc_now()
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="checkpoint_", dir=self.checkpoint.parent) as tmp:
            pending_weights = Path(tmp) / "weights.pt"
            torch.save(model.state_dict(), pending_weights)
            record["checkpoint_sha256"] = file_sha256(pending_weights)
            # Prepare both files before replacing weights. A process crash between
            # the two replacements is detected by the hash-binding reader.
            pending_record = Path(tmp) / "training.json"
            atomic_json(pending_record, record)
            pending_weights.replace(self.checkpoint)
            pending_record.replace(sidecar_path(self.checkpoint))
        self.record = record
        self.saved = True
        self._write_history()

    def _write_history(self):
        atomic_json(self.checkpoint.with_suffix(".history.json"), {
            key: [row[key] for row in self.record["history"]] for key in ("train_loss", "val_loss")})

    def update(self):
        if self.saved:
            self.record["updated_at_utc"] = utc_now()
            atomic_json(sidecar_path(self.checkpoint), self.record)
            self._write_history()

    @contextmanager
    def run(self):
        try:
            yield self
        except BaseException as exc:
            self.record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.record["termination"] = dict(type=type(exc).__name__, message=str(exc))
            self.update()
            raise
        else:
            if self.record["status"] == "running":
                self.record["status"] = "completed"
            if self.saved and file_sha256(self.checkpoint) != self.record["checkpoint_sha256"]:
                raise ValueError("Checkpoint weights changed while their training record was being written")
            self.update()
