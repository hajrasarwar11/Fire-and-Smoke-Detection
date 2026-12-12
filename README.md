# Fire and Smoke Detection: Cross-Dataset Generalization and False-Alarm Analysis

Benchmark of five object detectors (YOLOv10l, YOLO26l, RT-DETR-L, Faster R-CNN, FCOS) trained on a cleaned,
leakage-free version of **FASDD\_CV** and tested, without retraining, on **D-Fire**.
All experiments run in Kaggle notebooks on a single NVIDIA Tesla T4 GPU.

> Course project, Deep Learning, Fatima Jinnah Women University, Rawalpindi.  
> Authors: TBD  |  Paper (Overleaf): TBD

**Status:** baseline finished for YOLOv10l, YOLO26l and RT-DETR-L. Faster R-CNN and FCOS are still training.
Joint fine-tuning is run for the two best baselines (YOLOv10l, YOLO26l).

## 1\. Repository structure

```
README.md
data\_preparation/
    fasdd-cv-data-check.ipynb          # audit of FASDD\_CV
    fasdd-cv-preprocessing.ipynb       # cleaning, resize, YOLO + COCO export
baseline/
    YOLOv10l/    YOLOv10l\_baseline.ipynb    + results/
    YOLO26l/     YOLO26l\_baseline.ipynb     + results/
    RT-DETR-L/   RTDETR-L\_baseline.ipynb    + results/
    FasterRCNN/  FasterRCNN\_baseline.ipynb  + results/   (in progress)
    FCOS/        FCOS\_baseline.ipynb        + results/   (in progress)
finetune/
    YOLOv10l/    YOLOv10l\_finetune.ipynb    + results/
    YOLO26l/     YOLO26l\_finetune.ipynb     + results/
results/
    baseline\_results.csv               # all metrics, one row per model and test set
weights/
    README.md                          # links to trained weights (no .pt files in the repo)
```

Each `results/` folder holds the metric files (`\*.json`), the training log (`results.csv`) and exported tables.
Trained weights (`best.pt`, 52 to 66 MB each) are **not** stored in the repository; see Section 6.

## 2\. Data

|Dataset|Use|Source|
|-|-|-|
|FASDD\_CV (original)|training, validation, in-domain test|Wang et al. 2025, https://doi.org/10.57760/sciencedb.j00104.00103 (CC BY 4.0)|
|fasdd-cv-clean (this work)|cleaned FASDD\_CV, same partitions|https://www.kaggle.com/datasets/zuhairfan1/fasdd-cv-clean|
|D-Fire|zero-shot cross-dataset test, fine-tuning|de Venâncio et al. 2022; Kaggle copy `sayedgamal99/smoke-fire-detection-yolo`|

Class order used everywhere: `0 = fire`, `1 = smoke` (D-Fire is stored the other way round and is remapped).

**Cleaning of FASDD\_CV**

||Train|Val|Test|
|-|-|-|-|
|Original|47,660|31,770|15,884|
|Cleaned|47,597|31,719|15,848|

* 150 duplicate images removed (60 duplicate groups crossed train/val/test, 17 groups had different labels).
* Boxes clipped to the image frame (138) or dropped when smaller than 2 px (15).
* Images resized to a longest side of 1280 px (18,588 images); labels exported as YOLO and COCO.

**D-Fire after removing overlap with FASDD\_CV**

7,334 of 21,527 D-Fire images (34.1%) also occur in FASDD\_CV and were removed.

||Train|Val|Test|
|-|-|-|-|
|Images|9,303|1,987|2,903|
|Fire boxes|2,342|504|763|
|Smoke boxes|2,971|668|932|

## 3\. Training recipes (baseline, FASDD\_CV only)

All detectors: COCO-pretrained, 640 px input, 8 epochs, seed 42, best checkpoint by mAP@50 on 5,000 validation images.

|Detector|Optimiser|Batch|
|-|-|-|
|YOLOv10l|SGD, lr 0.01, momentum 0.937, wd 5e-4, cosine|16|
|YOLO26l|Ultralytics `auto`|16|
|RT-DETR-L|AdamW, lr 1e-4, wd 1e-4, cosine|8|
|Faster R-CNN (ResNet-50-FPN v2)|AdamW, lr 1e-4, wd 1e-4, cosine, warm-up 300 it|8|
|FCOS (ResNet-50-FPN)|AdamW, lr 1e-4, wd 1e-4, cosine, warm-up 300 it|8|

## 4\. Results (baseline)

Metrics at confidence 0.25 (P, R, F1, kappa, false alarms); AP over all confidences. F1 interval: bootstrap 95% CI over
test images. FAR = share of negative images with at least one detection.

**In-domain: FASDD\_CV test (15,848 images)**

|Detector|P|R|F1 \[95% CI]|mAP@50|mAP@50-95|Kappa|FAR (img)|FP / neg. img|
|-|-|-|-|-|-|-|-|-|
|YOLOv10l|0.810|0.779|0.794 \[0.788, 0.800]|0.837|0.569|0.454|13.8%|0.176|
|YOLO26l|0.796|0.792|0.794 \[0.788, 0.800]|0.844|0.561|0.454|14.8%|0.199|
|RT-DETR-L|0.426|0.881|0.574 \[0.567, 0.581]|0.826|0.555|0.208|28.6%|0.778|
|Faster R-CNN|in progress||||||||
|FCOS|in progress||||||||

**Zero-shot: D-Fire test (2,903 images, overlap removed)**

|Detector|P|R|F1 \[95% CI]|mAP@50|mAP@50-95|Kappa|FAR (img)|FP / neg. img|
|-|-|-|-|-|-|-|-|-|
|YOLOv10l|0.461|0.503|0.481 \[0.456, 0.503]|0.447|0.247|-0.026|27.1%|0.328|
|YOLO26l|0.480|0.527|0.503 \[0.477, 0.526]|0.472|0.256|0.004|26.6%|0.327|
|RT-DETR-L|0.187|0.678|0.293 \[0.276, 0.309]|0.413|0.226|-0.007|49.9%|1.251|
|Faster R-CNN|in progress||||||||
|FCOS|in progress||||||||

**Generalisation gap (mAP@50)**

|Detector|FASDD\_CV test|D-Fire test|Absolute drop|Relative drop|
|-|-|-|-|-|
|YOLOv10l|0.837|0.447|0.390|46.6%|
|YOLO26l|0.844|0.472|0.372|44.1%|
|RT-DETR-L|0.826|0.413|0.413|50.0%|

**AP by object size (COCO area ranges)**

|Detector|FASDD S|FASDD M|FASDD L|D-Fire S|D-Fire M|D-Fire L|
|-|-|-|-|-|-|-|
|YOLOv10l|0.166|0.432|0.682|0.076|0.231|0.343|
|YOLO26l|0.163|0.444|0.669|0.079|0.237|0.347|
|RT-DETR-L|0.158|0.449|0.661|0.070|0.221|0.312|

**Efficiency** (parameters and GFLOPs of the fused model, speed from the Ultralytics validation run on a T4)

|Detector|Params (M)|GFLOPs|Inference (ms/img)|Training time, 8 epochs (h)|
|-|-|-|-|-|
|YOLOv10l|24.3|120.1|14.5|5.3|
|YOLO26l|24.7|86.5|11.6|4.8|
|RT-DETR-L|32.0|105.3|21.9|7.8|

**Joint fine-tuning (best baselines only; 2 epochs on FASDD\_CV + D-Fire train)**

|Detector|D-Fire mAP@50 before|after|FASDD\_CV mAP@50 before|after|D-Fire FAR before|after|
|-|-|-|-|-|-|-|
|YOLOv10l|0.447|TBD|0.837|TBD|27.1%|TBD|
|YOLO26l|0.472|TBD|0.844|TBD|26.6%|TBD|

D-Fire scores after fine-tuning measure adaptation, not generalisation, because D-Fire training images are seen.

## 5\. How to reproduce (Kaggle)

1. Create the Secrets `KAGGLE\_USERNAME` and `KAGGLE\_KEY` (used only to back up checkpoints as a private dataset).
2. Open a baseline notebook, set **Accelerator: GPU T4**, **Internet: on**.
3. Add inputs: `fasdd-cv-clean` and the D-Fire dataset.
4. Run all cells. If a session stops after 12 h, add the backup dataset of that model (`fasdd-base-...`) as an input and run again; training resumes from the last checkpoint.
5. Fine-tuning: add the same inputs plus the backup dataset of the chosen model, set `MODELS = \["<model>"]`, run all cells.

## 6\. Trained weights

Only `best.pt` per model (not `last.pt`). Files are attached to the GitHub Release `weights-v1`
and are also in the Kaggle backup datasets.

|Model|File|Size|Kaggle dataset|
|-|-|-|-|
|YOLOv10l|`YOLOv10l\_best.pt`|52 MB|`zuhairfan1/fasdd-base-yolov10l`|
|YOLO26l|`YOLO26l\_best.pt`|53 MB|`hlofaam/fasdd-base-yolo26l`|
|RT-DETR-L|`RTDETR-L\_best.pt`|66 MB|`zuhairfan1/fasdd-base-rtdetr-l`|
|Faster R-CNN|TBD|TBD|`hlofaam/fasdd-base-fasterrcnn`|
|FCOS|TBD|TBD|TBD|

## 7\. Limitations

Single run per detector (one seed), 8 epochs at 640 px, each detector with its own recipe, D-Fire test set reduced by
overlap removal (a third of D-Fire also occurs in FASDD\_CV).

## 8\. Licence and citation

Cleaned dataset: CC BY 4.0 (derivative of FASDD\_CV; please cite the original). Code: TBD (e.g. MIT).

```
Wang, M., Yue, P., Jiang, L., Yu, D., Tuo, T., Li, J. (2025). An open flame and smoke detection dataset for deep
learning in remote sensing based fire detection. Geo-Spatial Information Science 28(2), 511-526.
de Venâncio, P.V.A.B., Lisboa, A.C., Barbosa, A.V. (2022). An automatic fire detection system based on deep
convolutional neural networks for low-power, resource-constrained devices. Neural Computing and Applications 34.
```

