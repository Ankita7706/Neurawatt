"""PyTorch DataModule abstraction for train/validation/test DataLoaders."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from app.data.datasets.torch_dataset import NILMDataset


class NILMDataModule:
    """Manages train, validation, and test PyTorch DataLoaders from exported windows."""

    def __init__(
        self,
        windows_dir: Path,
        batch_size: int = 32,
        num_workers: int = 0,
        selected_appliances: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        self.windows_dir = windows_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.selected_appliances = selected_appliances
        self.seed = seed

        self.train_dataset: Optional[NILMDataset] = None
        self.val_dataset: Optional[NILMDataset] = None
        self.test_dataset: Optional[NILMDataset] = None
        self.appliance_names: List[str] = []

    def setup(self) -> None:
        train_npz = self.windows_dir / "train" / "windows.npz"
        val_npz = self.windows_dir / "validation" / "windows.npz"
        test_npz = self.windows_dir / "test" / "windows.npz"

        if not train_npz.exists():
            raise FileNotFoundError(f"Training windows not found at '{train_npz}'.")

        self.train_dataset = NILMDataset.from_npz(train_npz, self.selected_appliances)
        self.appliance_names = list(self.train_dataset.appliance_names)

        if val_npz.exists():
            self.val_dataset = NILMDataset.from_npz(val_npz, self.selected_appliances)
        if test_npz.exists():
            self.test_dataset = NILMDataset.from_npz(test_npz, self.selected_appliances)

    def _generator(self) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed)
        return g

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup()
        assert self.train_dataset is not None
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            generator=self._generator(),
        )

    def val_dataloader(self) -> Optional[DataLoader]:
        if self.train_dataset is None:
            self.setup()
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self) -> Optional[DataLoader]:
        if self.train_dataset is None:
            self.setup()
        if self.test_dataset is None or len(self.test_dataset) == 0:
            return None
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
