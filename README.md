---
library_name: pytorch
pipeline_tag: image-classification
tags: [medical-imaging, lung-cancer, ct-scan, efficientnet, multi-task, research]
---
# Lung CT classifier (cancer type)

**RESEARCH / EDUCATION ONLY — not a medical device, not for diagnosis or treatment decisions.**

## Model
EfficientNet-B0 backbone (ImageNet-pretrained) with two heads on a single 2-D CT slice:
* **Type**: adenocarcinoma, benign, large.cell.carcinoma, normal, squamous.cell.carcinoma
* **Stage head**: not trained (dataset has no stage labels)

## Data & protocol
Kaggle "CT Scan Images of Lung Cancer Patients" (mdnafeesimtiaz). Exact and near-duplicate images were removed and files with conflicting labels dropped
before splitting; splits are grouped by duplicate cluster so no near-copy of a training image is in the test set.
Dataset has no patient IDs, so the split may still share patients across sets — results are likely optimistic.

## Test results (143 held-out unique images)
| metric | value |
|---|---|
| type accuracy | 0.916 |
| type macro-F1 | 0.871 (95% CI 0.786–0.930) |


## Limitations
* Small dataset, single source, no external validation.
* Stage from one 2-D slice is unreliable; real staging needs PET-CT, biopsy and a specialist.
* `knowledge_base.json` (survival ranges, costs, drug lists, diet) is rule-based reference data with placeholder values, not model output.

## Usage
```python
from inference import predict
print(predict("scan.png", path="."))
```
