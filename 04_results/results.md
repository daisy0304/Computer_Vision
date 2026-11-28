[Download the results](https://drive.google.com/drive/folders/1c2k-7aYLXxAkgMAAnS3dWHdwdc-8oay2?usp=drive_link)

Each model has results for both categories (metal_nut, screw).

- `PatchCore`, `PaDiM`, `EfficientAD`, `FastFlow`
- Folder structure: `results/<model>/<category>/{validation, test}`
- `*_scores.npy` image anomaly scores, `*_maps.npy` anomaly maps, `*_labels.npy` / `*_masks.npy` ground truth
- PaDiM was run on CPU because of a Colab GPU error (scores are the same, only timing differs)
