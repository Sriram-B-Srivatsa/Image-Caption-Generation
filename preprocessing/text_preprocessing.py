"""
Text Preprocessing & PyTorch Dataset for Teacher-Forcing Sequence Training.
Implements input/target sequence alignment, caption length computation, and DataLoader batching.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader

from preprocessing.vocabulary import Vocabulary
from training.config import CONFIG


class CaptionFeatureDataset(Dataset):
    """
    Dataset pairing cached CNN spatial features (49 x D) with tokenized captions
    for fast Teacher-Forcing decoder training.
    """

    def __init__(
        self,
        records: List[Dict],
        features_dict: Dict[str, torch.Tensor],
        vocab: Vocabulary,
        max_len: int = CONFIG.max_caption_length,
    ):
        self.samples: List[Tuple[str, str, int]] = []
        self.features_dict = features_dict
        self.vocab = vocab
        self.max_len = max_len

        for rec in records:
            img_name = rec["image"]
            cat_id = rec.get("category_id", 0)
            if img_name not in features_dict:
                continue
            for cap in rec["captions"]:
                self.samples.append((img_name, cap, cat_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, int, str]:
        img_name, caption_str, cat_id = self.samples[idx]
        spatial_feat = self.features_dict[img_name]  # (49, D)

        raw_ids = [self.vocab.START_IDX] + self.vocab.numericalize(caption_str)[: self.max_len - 2] + [self.vocab.END_IDX]
        cap_len = len(raw_ids)
        padded_ids = raw_ids + [self.vocab.PAD_IDX] * (self.max_len - cap_len)

        caption_tensor = torch.tensor(padded_ids, dtype=torch.long)
        return spatial_feat, caption_tensor, cap_len, cat_id, img_name


def create_dataloaders(
    split_data: Dict,
    features_dict: Dict[str, torch.Tensor],
    vocab: Vocabulary,
    batch_size: int = CONFIG.batch_size,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = CaptionFeatureDataset(split_data["train"], features_dict, vocab)
    val_ds = CaptionFeatureDataset(split_data["val"], features_dict, vocab)
    test_ds = CaptionFeatureDataset(split_data["test"], features_dict, vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=CONFIG.num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=CONFIG.num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=CONFIG.num_workers)
    return train_loader, val_loader, test_loader
