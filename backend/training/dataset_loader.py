"""Dataset loading and preprocessing."""
import random
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from backend.shared.config import config
from backend.shared.logging import setup_logging

logger = setup_logging(__name__)


class ForensicDataset(Dataset):
    """Dataset for forensic image classification."""

    def __init__(
        self,
        real_dir: Path,
        fake_dir: Path,
        transform=None,
        seed: int = None
    ):
        """Initialize dataset.

        Args:
            real_dir: Directory with real images
            fake_dir: Directory with fake images
            transform: Optional transform function
            seed: Random seed
        """
        self.real_dir = Path(real_dir)
        self.fake_dir = Path(fake_dir)
        self.transform = transform

        # Collect image paths
        self.real_images = list(self.real_dir.glob("*.png")) + list(self.real_dir.glob("*.jpg"))
        self.fake_images = list(self.fake_dir.glob("*.png")) + list(self.fake_dir.glob("*.jpg"))

        if seed:
            random.seed(seed)
            np.random.seed(seed)

        logger.info(f"Loaded {len(self.real_images)} real and {len(self.fake_images)} fake images")

    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.real_images) + len(self.fake_images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get item.

        Args:
            idx: Index

        Returns:
            Tuple of (image tensor, label: 0=real, 1=fake)
        """
        if idx < len(self.real_images):
            img_path = self.real_images[idx]
            label = 0
        else:
            img_path = self.fake_images[idx - len(self.real_images)]
            label = 1

        # Load image
        img = Image.open(img_path).convert("RGB")
        img = np.array(img, dtype=np.uint8)

        # Apply transform
        if self.transform:
            img = self.transform(img)

        # Convert to tensor
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).float()
            if img.ndim == 3:
                img = img.permute(2, 0, 1)  # HWC to CHW

        return img, label


def create_data_loaders(
    dataset_root: Path,
    batch_size: int = 32,
    train_split: float = 0.7,
    val_split: float = 0.15,
    seed: int = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test data loaders.

    Args:
        dataset_root: Root dataset directory with real/ and fake/ subdirs
        batch_size: Batch size
        train_split: Training split ratio
        val_split: Validation split ratio
        seed: Random seed

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    dataset = ForensicDataset(
        dataset_root / "real",
        dataset_root / "fake",
        seed=seed
    )

    # Split dataset
    total_size = len(dataset)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed or config.training_seed)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    return train_loader, val_loader, test_loader

