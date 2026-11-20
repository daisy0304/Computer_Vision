"""MVTec AD 팀 공용 로더. split.csv에 기록된 한 카테고리·한 분할만 읽는다."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


SIZE = (256, 256)
CONDITIONS = ("C0", "C1", "C2_dark", "C2_bright")


def read_pair(image_path, mask_path=None):
    """RGB uint8 [H,W,3], 이진 uint8 [H,W]. mask_path=None은 정상 이미지다."""
    with Image.open(image_path) as source:
        original_size = source.size
        rgb = source.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    if mask_path is None:
        mask = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    else:
        with Image.open(mask_path) as source:
            if source.size != original_size:
                raise ValueError(f"원본 이미지와 마스크 크기가 다릅니다: {image_path}, {mask_path}")
            nearest = source.convert("L").resize(SIZE, Image.Resampling.NEAREST)
        mask = (np.asarray(nearest) > 0).astype(np.uint8)
    return np.array(rgb), mask


class MVTecSplit:
    """PyTorch DataLoader에서 사용할 수 있는 인덱스형 데이터셋."""

    def __init__(self, data_root, output_dir, category, split, condition="C0"):
        self.data_root = Path(data_root)
        self.output_dir = Path(output_dir)
        if condition not in CONDITIONS or split not in {"train", "val", "test"}:
            raise ValueError(f"알 수 없는 split/condition: {split}, {condition}")
        if split != "test" and condition != "C0":
            raise ValueError("변형 이미지는 최종 test에서만 사용합니다.")

        if condition == "C0":
            table = pd.read_csv(self.output_dir / "split.csv", keep_default_na=False)
            self.image_root = self.data_root
        else:
            index = self.output_dir / "robustness_index.csv"
            if not index.is_file():
                raise FileNotFoundError("노트북의 ⑦ 변형 테스트셋 생성 셀을 먼저 실행하세요.")
            table = pd.read_csv(index, keep_default_na=False)
            table = table[table["condition"].eq(condition)]
            self.image_root = self.output_dir

        selected = table[table["category"].eq(category) & table["split"].eq(split)]
        if selected.empty:
            raise ValueError(f"CSV에 해당 데이터가 없습니다: {category}/{split}/{condition}")
        self.rows = list(selected.sort_values("sample_id").itertuples(index=False))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = self.image_root / row.image_path
        if row.label == 1 and not row.mask_path:
            raise ValueError(f"불량 이미지의 마스크 경로가 비어 있습니다: {row.sample_id}")
        mask_path = self.data_root / row.mask_path if row.label == 1 else None
        rgb, mask = read_pair(image_path, mask_path)
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        return {
            "image": image, "gt_mask": mask, "gt_label": int(row.label),
            "sample_id": row.sample_id, "image_path": str(image_path),
        }


def _anomalib_batch(samples):
    from anomalib.data import ImageBatch
    from torch.utils.data import default_collate

    batch = default_collate(samples)
    return ImageBatch(
        image=batch["image"], gt_mask=batch["gt_mask"].bool(),
        gt_label=batch["gt_label"].bool(), image_path=batch["image_path"],
    )


def make_loader(data_root, output_dir, category, split, batch_size=4,
                condition="C0", as_anomalib=False, seed=42):
    """기본 배치는 dict. as_anomalib=True이면 anomalib 2.x용 ImageBatch를 반환한다."""
    import torch
    from torch.utils.data import DataLoader

    dataset = MVTecSplit(data_root, output_dir, category, split, condition)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=(split == "train"), num_workers=0,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_anomalib_batch if as_anomalib else None,
    )
