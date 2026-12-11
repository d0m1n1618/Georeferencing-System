"""LEVIR-CD+ dla PyTorch.

mode: "train" - losowe wycinki z augmentacją, "tiles" - stała siatka kafli, "full" - cały obraz
1024 x 1024 (walidacja i test). Czytanie i cięcie jest w PairSource (sam NumPy), a dataset
tylko robi z tego tensory.
"""
from __future__ import annotations

import json
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_config, resolve
from .transforms import PairAugment, tile_origins

IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def load_norm(splits_dir: Path) -> dict:
    f = splits_dir / "norm_stats.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["AB"]
    warnings.warn("Brak norm_stats.json - używam statystyk ImageNet. "
                  "Uruchom data_check (bez --skip-rgb) i make_splits.")
    return IMAGENET


class PairSource:
    """Wczytuje trójki (A, B, maska) z CSV podziału i wycina z nich próbki."""

    def __init__(self, split_csv: str | Path, data_root: str | Path, mode: str = "train",
                 patch_size: int = 256, augment: PairAugment | None = None,
                 mask_threshold: int = 127, crops_per_image: int = 1,
                 tile_stride: int | None = None, preload: bool = False, cache_size: int = 4):
        if mode not in ("train", "tiles", "full"):
            raise ValueError(f"Nieznany tryb: {mode}")
        self.df = pd.read_csv(split_csv, dtype={"id": str}).reset_index(drop=True)
        self.root = Path(data_root)
        self.mode, self.patch, self.augment = mode, patch_size, augment
        self.thr, self.crops = mask_threshold, max(1, crops_per_image)
        self._cache: OrderedDict[int, tuple] = OrderedDict()
        self._cache_size = cache_size
        self._preloaded = [self._read(i) for i in range(len(self.df))] if preload else None
        if mode == "tiles":
            h = w = self._image_size()
            ys, xs = tile_origins(h, patch_size, tile_stride), tile_origins(w, patch_size, tile_stride)
            self.tiles = [(y, x) for y in ys for x in xs]

    def _image_size(self) -> int:
        with Image.open(self.root / self.df.loc[0, "path_label"]) as im:
            if im.width != im.height:
                raise ValueError("Tryb 'tiles' zakłada obrazy kwadratowe")
            return im.width

    def __len__(self) -> int:
        n = len(self.df)
        if self.mode == "train":
            return n * self.crops
        if self.mode == "tiles":
            return n * len(self.tiles)
        return n

    def _read(self, i: int):
        r = self.df.loc[i]
        # np.array zamiast np.asarray: dostajemy zapisywalną kopię i PyTorch nie ostrzega przy from_numpy
        a = np.array(Image.open(self.root / r["path_A"]).convert("RGB"))
        b = np.array(Image.open(self.root / r["path_B"]).convert("RGB"))
        lab = np.array(Image.open(self.root / r["path_label"]))
        if lab.ndim == 3:
            lab = lab[..., 0]
        m = (lab > self.thr).astype(np.uint8)  # maski mają 0/255 i kilkaset pikseli 156/254
        if not (a.shape[:2] == b.shape[:2] == m.shape):
            raise ValueError(f"{r['id']}: niezgodne rozmiary {a.shape} {b.shape} {m.shape}")
        return a, b, m

    def load(self, i: int):
        if self._preloaded is not None:
            return self._preloaded[i]
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        item = self._read(i)
        self._cache[i] = item
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return item

    def get(self, index: int, rng: np.random.Generator | None = None) -> dict:
        """Zwraca słownik z tablicami uint8: A, B (H,W,3), mask (H,W) 0/1."""
        if self.mode == "train":
            i = index // self.crops
            a, b, m = self.load(i)
            rng = rng or np.random.default_rng()
            aug = self.augment or PairAugment(patch_size=self.patch, hflip=0, vflip=0, rot90=False,
                                              photometric={"p": 0})
            a, b, m = aug(a, b, m, rng)
            y = x = -1  # po odbiciach i obrotach położenie wycinka nic już nie mówi
        elif self.mode == "tiles":
            i, t = divmod(index, len(self.tiles))
            y, x = self.tiles[t]
            a, b, m = self.load(i)
            sl = (slice(y, y + self.patch), slice(x, x + self.patch))
            a, b, m = a[sl], b[sl], m[sl]
        else:
            i, y, x = index, 0, 0
            a, b, m = self.load(i)
        return {"A": a, "B": b, "mask": m, "id": self.df.loc[i, "id"], "y": y, "x": x}


try:
    import torch
    from torch.utils.data import DataLoader, Dataset

    class LevirCDPlusDataset(Dataset):
        def __init__(self, source: PairSource, norm: dict):
            self.src = source
            self.mean = torch.tensor(norm["mean"], dtype=torch.float32).view(3, 1, 1)
            self.std = torch.tensor(norm["std"], dtype=torch.float32).view(3, 1, 1)

        def __len__(self):
            return len(self.src)

        def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            return (t - self.mean) / self.std

        def __getitem__(self, index):
            # ziarno z torch: inne w każdym workerze, a przebieg i tak powtarzalny
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            s = self.src.get(index, rng)
            return {"A": self._to_tensor(s["A"]), "B": self._to_tensor(s["B"]),
                    "mask": torch.from_numpy(s["mask"]).unsqueeze(0).float(),
                    "id": s["id"], "y": s["y"], "x": s["x"]}

    def build_dataset(subset: str, cfg: dict | None = None, mode: str | None = None,
                      norm: dict | None = None, split_csv: str | Path | None = None,
                      augment: bool | None = None) -> "LevirCDPlusDataset":
        """subset: train/val/test. split_csv podmienia listę obrazów (przydaje się w teście przeuczenia)."""
        cfg = cfg or load_config()
        splits_dir = resolve(cfg["data"]["splits_dir"])
        mode = mode or ("train" if subset == "train" else "tiles")
        augment = (mode == "train") if augment is None else augment
        lc = cfg["loader"]
        csv_path = Path(split_csv) if split_csv else splits_dir / f"{subset}.csv"
        src = PairSource(csv_path, resolve(cfg["data"]["root"]), mode=mode,
                         patch_size=lc["patch_size"],
                         augment=PairAugment.from_config(cfg) if (mode == "train" and augment) else None,
                         mask_threshold=cfg["data"]["mask_threshold"],
                         crops_per_image=lc.get("crops_per_image", 1) if mode == "train" else 1,
                         preload=lc.get("preload", False))
        return LevirCDPlusDataset(src, norm or load_norm(splits_dir))

    def build_loader(subset: str, cfg: dict | None = None, mode: str | None = None,
                     shuffle: bool | None = None) -> DataLoader:
        cfg = cfg or load_config()
        ds = build_dataset(subset, cfg, mode)
        lc = cfg["loader"]
        shuffle = (subset == "train") if shuffle is None else shuffle
        return DataLoader(ds, batch_size=lc["batch_size"], shuffle=shuffle,
                          num_workers=lc.get("num_workers", 0), pin_memory=torch.cuda.is_available(),
                          drop_last=(subset == "train"), persistent_workers=lc.get("num_workers", 0) > 0)

except ImportError:  # bez PyTorch zostaje samo PairSource
    torch = None
