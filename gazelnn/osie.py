"""OSIE data and autoregressive training loops (used by train_osie.py).

The architecture and loss live in gazelnn.model / gazelnn.losses and are shared by every entry point.
"""

import os
import random
import time
from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import scipy.io as sio
from PIL import Image
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from gazelnn.preprocessing import GazePreprocessor, training_preprocessing
from tqdm import tqdm

from gazelnn.heatmaps import center_gaussian, gaussian_heatmap
from gazelnn.paths import OSIE_CHECKPOINT, source_files
from gazelnn.model import load_model_weights
from gazelnn.losses import KLDTWLoss
from gazelnn.provenance import TrainingRecorder, osie_loader_record, loader_record, fingerprint

def _pad_or_truncate(
    seq: List,
    max_len: int,
    pad_value,
) -> Tuple[List, List[bool]]:
    """Truncate to max_len and return (padded_seq, mask).
    mask[i] = True  →  real fixation
    mask[i] = False →  padding (loss should ignore these)
    """
    real_len = min(len(seq), max_len)
    mask = [True] * real_len + [False] * (max_len - real_len)
    seq = seq[:real_len] + [pad_value] * (max_len - real_len)
    return seq, mask

def extract_scanpaths(
    entry: Dict,
    min_len: int = 4,
    max_len: int = 8,
) -> List[Dict]:
    """
    Extract per-subject scanpaths from one OSIE entry.

    Returns a list of dicts, each with keys:
        img_name  : str
        fix_x     : list[float]  (length <= max_len)
        fix_y     : list[float]
        fix_dt    : list[float]  (durations in ms)
        mask      : list[bool]   (True = real, False = padding)
    """
    scanpaths = []
    img_name = entry['img']

    for subject_index, subj in enumerate(entry['subjects']):
        xs  = np.atleast_1d(np.array(subj['fix_x'],        dtype=np.float32)).tolist()
        ys  = np.atleast_1d(np.array(subj['fix_y'],        dtype=np.float32)).tolist()
        dts = np.atleast_1d(np.array(subj['fix_duration'], dtype=np.float32)).tolist()

        if len(xs) < min_len:
            continue  # discard short scanpaths per GazeLNN / tSPM-Net

        xs, mask = _pad_or_truncate(xs, max_len, pad_value=xs[-1])
        ys, _    = _pad_or_truncate(ys, max_len, pad_value=ys[-1])
        dts, _   = _pad_or_truncate(dts, max_len, pad_value=0.0)

        scanpaths.append({
            'img_name': img_name,
            'subject_index': subject_index,
            'fix_x':    xs,
            'fix_y':    ys,
            'fix_dt':   dts,
            'mask':     mask,
        })

    return scanpaths

class OSIEDataset(Dataset):
    """
    PyTorch Dataset for OSIE scanpath prediction.

    Each item is one (image, scanpath) pair — one subject's viewing of one
    image.  With 700 images × ~15 subjects the dataset has ~10 500 items
    before filtering.

    Args:
        data_root   : path to the osie/ folder containing stimuli/ and eye/
        split       : 'train' | 'val' | 'test'
        img_size    : (H, W) to resize images to. GazeLNN uses (256, 384).
        downsample  : spatial downsampling factor for heatmaps.
                      heatmap size = (img_size[0]//ds, img_size[1]//ds)
        min_len     : discard scanpaths shorter than this
        max_len     : truncate/pad scanpaths to this length
        sigma       : Gaussian std-dev (in heatmap pixels) for fixation blobs
        seed        : random seed for the 80/10/10 image split
    """

    # 80 / 10 / 10  image-level split (consistent with the paper)
    SPLIT_RATIOS = {'train': 0.80, 'val': 0.10, 'test': 0.10}

    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        img_size: Tuple[int, int] = (256, 384),
        downsample: int = 8,
        min_len: int = 4,
        max_len: int = 8,
        sigma: float = 1.5,
        seed: int = 42,
    ):
        assert split in ('train', 'val', 'test')
        self.stimuli_dir = os.path.join(data_root, 'stimuli')
        self.img_size    = img_size          # (H, W)
        self.hmap_size   = (img_size[0] // downsample, img_size[1] // downsample)
        self.max_len     = max_len
        self.sigma       = sigma

        # ---- load fixations ------------------------------------------------
        mat_path = os.path.join(data_root, 'eye', 'fixations.mat')
        raw = sio.loadmat(mat_path, simplify_cells=True)
        all_entries = raw['fixations']          # length 700

        # ---- deterministic image-level split --------------------------------
        n_total = len(all_entries)
        indices = list(range(n_total))
        rng = random.Random(seed)
        rng.shuffle(indices)

        n_train = int(n_total * 0.80)
        n_val   = int(n_total * 0.10)

        if split == 'train':
            chosen = indices[:n_train]
        elif split == 'val':
            chosen = indices[n_train : n_train + n_val]
        else:
            chosen = indices[n_train + n_val:]

        self.provenance = dict(dataset="OSIE", split=split, split_unit="image", seed=seed,
            assignment="Python random.Random(seed).shuffle over fixation MAT entry order; 80/10/10",
            data_root=str(Path(data_root).expanduser().resolve()), annotations=fingerprint(mat_path),
            image_indices=chosen, images=[str(all_entries[i]['img']) for i in chosen],
            preprocessing=dict(img_size=list(img_size), downsample=downsample, min_len=min_len,
                max_len=max_len, gaussian_sigma=sigma, input="RGB scaled to [0,1], ImageNet mean/std normalization",
                time_policy="raw fixation duration values from MAT, milliseconds"))

        # ---- flatten to (image, subject) scanpath pairs --------------------
        self.samples: List[Dict] = []
        for idx in chosen:
            entry = all_entries[idx]
            scanpaths = extract_scanpaths(entry, min_len=min_len, max_len=max_len)
            self.samples.extend(scanpaths)

        # ---- image transforms ----------------------------------------------
        self.transform = GazePreprocessor(img_size)
        self.input_preprocessing = self.transform.spec
        self.provenance['preprocessing']['input'] = self.input_preprocessing

        print(
            f"[OSIEDataset] split={split:5s} | "
            f"images={len(chosen)} | scanpath pairs={len(self.samples)}"
        )


    def __len__(self) -> int:
        return len(self.samples)


    def __getitem__(self, idx: int):
        sample   = self.samples[idx]
        img_H, img_W = self.img_size
        hmap_H, hmap_W = self.hmap_size

        #  load & transform image
        img_path = os.path.join(self.stimuli_dir, sample['img_name'])
        img = Image.open(img_path).convert('RGB')

        # original size needed to scale fixation coords
        orig_W, orig_H = img.size   # PIL gives (W, H)

        img_tensor = self.transform(img)   # (3, H, W)

        # ---- build heatmap sequence ----------------------------------------
        heatmap_seq = []
        for i in range(self.max_len):
            if sample['mask'][i]:
                hmap = gaussian_heatmap(
                    x=sample['fix_x'][i],
                    y=sample['fix_y'][i],
                    img_w=orig_W,
                    img_h=orig_H,
                    hmap_w=hmap_W,
                    hmap_h=hmap_H,
                    sigma=self.sigma,
                )
            else:
                # padding step — zero heatmap
                hmap = np.zeros((hmap_H, hmap_W), dtype=np.float32)

            heatmap_seq.append(hmap)

        heatmap_seq = torch.from_numpy(
            np.stack(heatmap_seq, axis=0)
        )  # (T, hmap_H, hmap_W)

        # ---- fixation durations (∆t for CfC) --------------------------------
        dt_seq = torch.tensor(sample['fix_dt'], dtype=torch.float32)  # (T,)

        # first fixation ∆t = 0 per the paper
        dt_seq[0] = 0.0

        # ---- padding mask ---------------------------------------------------
        mask = torch.tensor(sample['mask'], dtype=torch.bool)  # (T,)

        return img_tensor, heatmap_seq, dt_seq, mask

def build_dataloaders(
    data_root: str,
    img_size: Tuple[int, int] = (256, 384),
    downsample: int = 8,
    min_len: int = 4,
    max_len: int = 8,
    sigma: float = 1.5,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).

    Each batch yields:
        imgs         : (B, 3, H, W)       — normalised image tensor
        heatmap_seq  : (B, T, Hd, Wd)     — per-fixation Gaussian heatmaps
        dt_seq       : (B, T)             — fixation durations in ms
        padding_mask : (B, T)             — True where fixation is real
    """
    kwargs = dict(
        data_root  = data_root,
        img_size   = img_size,
        downsample = downsample,
        min_len    = min_len,
        max_len    = max_len,
        sigma      = sigma,
        seed       = seed,
    )

    train_ds = OSIEDataset(split='train', **kwargs)
    val_ds   = OSIEDataset(split='val',   **kwargs)
    test_ds  = OSIEDataset(split='test',  **kwargs)

    loader_kwargs = dict(
        batch_size  = batch_size,
        num_workers = num_workers,
        pin_memory  = True,
    )

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader

def train_epoch(model, loader, optimizer, criterion, device):
    """
    Runs one full pass over the training dataloader.

    Args:
        model     : GazeLLNArch instance
        loader    : training DataLoader
        optimizer : Adam optimizer
        criterion : KLDTWLoss instance
        device    : "cuda" or "cpu"

    Returns:
        avg_loss : float — mean loss over all batches
    """
    model.train()
    # no_grad() alone does not freeze BatchNorm buffers or disable dropout.
    model.feature_extractor.requires_grad_(False)
    model.feature_extractor.eval()
    total_loss = 0.0

    # Adds a progress bar to see the batches processing
    for imgs, hmap_seq, dt_seq, mask in tqdm(loader, desc="Training", leave=False):

        # move everything to device
        imgs    = imgs.to(device)       # (B, 3, H, W)
        hmap_seq = hmap_seq.to(device)   # (B, T, hmap_H, hmap_W)  ← targets
        mask    = mask.to(device)       # (B, T)
        dt_seq = dt_seq.to(device)


        B  = imgs.shape[0]
        T  = hmap_seq.shape[1]
        hmap_H = hmap_seq.shape[2]
        hmap_W = hmap_seq.shape[3]

        with torch.no_grad():
            vis_features = model.extract_features(imgs)             # (B, 960)


        # initialise recurrent state
        # prev_hmap = torch.zeros(B, 1, hmap_H, hmap_W, device=device)
        prev_hmap = center_gaussian(B, hmap_H, hmap_W, device=device, sigma = 1.5)    # (B, 1, hmap_H, hmap_W)
        hx        = None                                                # CfC hidden state
        # ts      = torch.ones(B, device=device)                        # fixed ts=1 per paper

        # autoregressive forward pass
        predictions = []

        for t in range(T):

            ts = dt_seq[:,t].view(-1, 1)
            out_hmap, hx = model(vis_features, prev_hmap, hx, ts)  # (B, 1, hmap_H, hmap_W)
            predictions.append(out_hmap.squeeze(1))
            prev_hmap = out_hmap.detach()

            # next step uses current prediction as history
            # detach to avoid backprop through the full sequence history
            prev_hmap = out_hmap.detach()     # (B, 1, hmap_H, hmap_W)

        # stack predictions: (B, T, hmap_H, hmap_W)
        predictions = torch.stack(predictions, dim=1)

        # compute loss
        loss = criterion(predictions, hmap_seq, mask)

        # backprop
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clipping
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def eval_epoch(model, loader, criterion, device):
    """
    Runs one full pass over a validation or test dataloader.
    No gradient computation — inference only.

    Args:
        model     : GazeLLNArch instance
        loader    : val or test DataLoader
        criterion : KLDTWLoss instance
        device    : "cuda" or "cpu"

    Returns:
        avg_loss : float — mean loss over all batches
    """

    model.eval()
    with torch.no_grad():
        total_loss = 0.0

        for batch in tqdm(loader, desc="Validating", leave=False):
            imgs, hmap_seq, dt_seq, mask = batch[:4]

            imgs     = imgs.to(device)
            hmap_seq = hmap_seq.to(device)
            mask     = mask.to(device)
            dt_seq = dt_seq.to(device)

            B      = imgs.shape[0]
            T      = hmap_seq.shape[1]
            hmap_H = hmap_seq.shape[2]
            hmap_W = hmap_seq.shape[3]

            with torch.no_grad():
                vis_features = model.extract_features(imgs)  # (B, 960)

            # prev_hmap = torch.zeros(B, 1, hmap_H, hmap_W, device=device)
            prev_hmap = center_gaussian(B, hmap_H, hmap_W, device=device, sigma = 1.5)
            hx        = None
            # ts      = torch.ones(B, device=device)

            predictions = []

            for t in range(T):
                ts = dt_seq[:, t].view(-1, 1)
                out_hmap, hx = model(vis_features, prev_hmap, hx, ts)
                predictions.append(out_hmap.squeeze(1))
                prev_hmap = out_hmap

            predictions = torch.stack(predictions, dim=1)
            loss = criterion(predictions, hmap_seq, mask)
            total_loss += loss.item()

        return total_loss / len(loader)

def train(
    model,
    train_loader,
    val_loader,
    device:      str   = "cuda",
    epochs:      int   = 100,
    lr:          float = 0.0001,
    patience:    int   = 20,
    gamma:       float = 0.1,
    checkpoint:  str   = OSIE_CHECKPOINT,
    initialization=None,
    run_settings=None,
    test_loader=None,
):
    """
    Full training loop with Adam optimiser, KL-DTW loss, and early stopping.

    Args:
        model        : GazeLLNArch instance
        train_loader : training DataLoader
        val_loader   : validation DataLoader
        device       : "cuda" or "cpu"
        epochs       : maximum number of epochs (default 100)
        lr           : learning rate for Adam (default 0.0001)
        patience     : early stopping patience in epochs (default 20)
        gamma        : soft-DTW smoothing temperature (default 0.1)
        checkpoint   : path to save the best model weights

    Returns:
        history : dict with keys "train_loss" and "val_loss" (lists)
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model     = model.to(device)
    model.feature_extractor.requires_grad_(False)
    model.feature_extractor.eval()

    optimizer = optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=1e-4,
    )    
    
    criterion = KLDTWLoss(gamma=gamma)
    split_records = {"train": osie_loader_record(train_loader), "val": osie_loader_record(val_loader)}
    if test_loader is not None:
        split_records["test"] = osie_loader_record(test_loader)
    recorder = TrainingRecorder(model, checkpoint, dataset="OSIE", splits=split_records,
        initialization=initialization, input_preprocessing=training_preprocessing(train_loader, val_loader, model),
        hyperparameters=dict(epochs=epochs, lr=lr, patience=patience, gamma=gamma, device=str(device),
            optimizer=dict(name="torch.optim.Adam", defaults=optimizer.defaults),
            loss=dict(name="gaze_losses.KLDTWLoss", gamma=gamma, eps=criterion.eps,
                      mask_policy=criterion.mask_policy),
            gradient_clip_norm=1.0, backbone_gradients=False,
            backbone_buffers="feature_extractor.eval(); BatchNorm running statistics frozen",
            feedback="autoregressive detached previous prediction; recurrent state resets per batch",
            initial_heatmap="center Gaussian, sigma=1.5 grid pixels", run_settings=run_settings,
            train_loader=loader_record(train_loader), val_loader=loader_record(val_loader)),
        sources=source_files("train_osie.py", *(f"gazelnn/{name}.py" for name in (
            "osie", "model", "losses", "provenance", "preprocessing"))))

    best_val_loss    = float('inf')
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': []}

    print(f"Training on {device} | epochs={epochs} | lr={lr} | patience={patience}\n")

    with recorder.run():
        for epoch in range(1, epochs + 1):

            start_time = time.time()

            train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss   = eval_epoch(model, val_loader,   criterion, device)

            end_time = time.time()
            elapsed_time = end_time - start_time
            recorder.epoch(epoch, train_loss, val_loss, elapsed_time, learning_rates=[group["lr"] for group in optimizer.param_groups])
            mins = int(elapsed_time // 60)
            secs = int(elapsed_time % 60)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)

            print(f"Epoch {epoch:03d}/{epochs} | time={mins}m {secs:02d}s | train={train_loss:.4f} | val={val_loss:.4f}", end="")

            # ---- check for improvement ----------------------------------------
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                recorder.save_best(model)
                print("  ← saved best model", end="")
            else:
                epochs_no_improve += 1
                print(f"  (no improvement for {epochs_no_improve}/{patience} epochs)", end="")

            print()

            # ---- early stopping -----------------------------------------------
            recorder.update()

            if epochs_no_improve >= patience:
                recorder.record["status"] = "early_stopped"
                print(f"\nEarly stopping triggered at epoch {epoch}.")
                print(f"Best val loss: {best_val_loss:.4f}")
                break

    print("\nTraining complete.")
    print(f"Best model saved to: {checkpoint}")

    return history

def evaluate_test(model, test_loader, device="cuda", checkpoint=OSIE_CHECKPOINT):
    """
    Loads the best saved weights and evaluates on the test set.

    Returns:
        test_loss : float
    """
    load_model_weights(model, checkpoint, device)
    model = model.to(device)
    criterion = KLDTWLoss()

    test_loss = eval_epoch(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}")
    return test_loss
