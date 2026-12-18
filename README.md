# Deep Learning Final Project, KBTU Fall 2026 
[![Open Demo In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NurkhanZ/DeepLearning2026/blob/main/notebooks/notebook.ipynb)
## Option B: Object Detection

### Overview 

- <b>Task</b>: Detection of Almaty street litter, 3 classes (cigarette_butt, paper, plastic)
- <b>Questions</b>: Does larger image size input resolution, stronger augmentation or frozen backbone improve fine-tuned `YOLOv8n` on own made dataset.
---
### Dataset and labeling rules
- <b>Dataset summary</b>: dataset was sampled from 1595 images from real Almaty trash on the street, all photos taken in mid-late summer. `train`, `val` and `test` sets are split based on photographing sessions and short bursts (10 mins and 30 seconds apart, respectively), which allows us to separate photos of a single object or background, made from different angles in a short period of time. This way we can ensure no data leakage through splits.
- Images were resized from 4000x3000 to 1280 on longer side and labeled with <b>Label Studio</b>, assisted with Grounding DINO prelabeling. `test` set was labeled first, manually and committed before the training started `commit d54ed51`. Checked against missing labels, invalid boxes, corrupt images, duplicates and no faces, car plates or personal info -> all 0.
- <b>Splits:</b>
    - `train`: session 1-18, up to 2 photos per burst -> 140
    - `val`: session 19-27, 1 photo per burst -> 63
    - `test`: session 28-38, 1 photo per burst + background images without target objects -> 92
- <b>Labeling rules:</b>
    Boxes are placed on visible parts only, >= 30% of visible object, separate box per item (if overlapping), leave unclear and non-target objects (glass bottles, metal cans) unlabeled. Note: cardboard objects are labeled as paper.
- <b>Script:</b>`scripts/group.py` `scripts/split.py` `scripts/resize.py` `scripts/check.py` `scripts/prelabel.py`
![composite_and_unknown](results/label_rules_examples/composite_and_unknown.png)
![negative_classes_and_unknown](results/label_rules_examples/negative_classes_and_unknown.png)
![trash_pile](results/label_rules_examples/trash_pile.png)
---
### Used hardware and environment
- Hardware: NVIDIA RTX 4060 Laptop GPU 8 GB VRAM.
- Environment: python 3.12.3, torch==2.5.1+cu124, ultralytics==8.3.49 (in requirements.txt)
- Seeds used: 2005, 1524, 3052
---
### Setup, weights and commands

```cmd 
# 1. Install all requirements
pip install -r requirements.txt
```
[![Open Demo In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NurkhanZ/DeepLearning2026/blob/main/notebooks/notebook.ipynb)


```cmd 
# 2. Run training from colab notebook or with scripts
# All training runs logged in experiments.csv and saved in results/
python scripts/train.py --name name_of_run --model yolov8n.pt --imgsz 640 --epochs 50 --seed 2005 --notes "baseline run"

# 2.1 Experiment training setup 1
python scripts/train.py --name name_of_run --model yolov8n.pt --imgsz 960 --epochs 50 --seed 2005 --notes "imgsz increased experiment run"

# 2.2 Experiment training setup 2
python scripts/train.py --name name_of_run --model yolov8n.pt --imgsz 640 --epochs 50 --seed 2005 --strong-aug --notes "different augmentation experiment run"

# 2.3 Experiment training setup 3
python scripts/train.py --name name_of_run --model yolov8n.pt --imgsz 640 --epochs 50 --seed 2005 --freeze 10 --notes "frozen backbone experiment run"
```

```cmd
# 3. Evaluate best weights on test set, with best weights
# Results are saved in results/test_eval
python scripts/test_eval.py --pt runs/imgsz960_s3052/weights/best.pt

# 4. Recompute mAP@0.5 with given ground_truth.json and preds_run_name.json and conf
python scripts/compute_map.py --gt results/test_eval/ground_truth.json --pred results/test_eval/preds_imgsz960_s3052.json --conf 0.10
```
```cmd
# 5. Generate error comparison plots
python scripts/errors.py  
```

---
### Experiment results
[experiments.csv](experiments.csv) - Main training logs

[weights/best.pt](weights/best.pt) - Final weights

![Baseline Loss Curves](results/baseline_s3052/results.png)
Baseline Loss Curves
![Experiment Loss Curves](results/imgsz960_s3052/results.png)
Experiment Loss Curves

### Validation summary
| Setup | Seeds | Val `mAP@0.5` | Val `mAP@0.5:0.95` | Avg Time | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| Baseline (`imgsz=640`) | 3 (`2005, 1524, 3052`) | `0.2421 ± 0.0030` | `0.1517` | `175.5 s` | Default YOLOv8n baseline |
| Experiment (`imgsz=960`) | 3 (`2005, 1524, 3052`) | **`0.2869 ± 0.0227`** | **`0.1801`** | `241.0 s` | Selected (+18.5% val mAP@0.5) |
| `imgsz=320` *(negative)* | 1 (`2005`) | `0.1755` | `0.0962` | `145.2 s` | Shrinking resolution destroys tiny butts |
| `strong-aug`: `640` *(negative)* | 1 (`2005`) | `0.2266` | `0.1398` | `174.5 s` | Rotation loosens boxes; mixup blurs small litter |
| `strong-aug`: `960` | 1 (`2005`) | `0.2629` | `0.1466` | `241.4 s` | Higher recall (`0.3817`), worse box tightness |
| `freeze=10` : `640` *(negative)* | 1 (`2005`) | `0.2002` | `0.1280` | `156.5 s` | Frozen COCO backbone misses small street litter |
| `freeze=10` : `960` | 1 (`2005`) | `0.2825` | `0.1861` | `204.6 s` | Mild regularization on `s2005`, 16% faster |

**Why negative runs downgraded the metrics:**
- **`imgsz=320`** (`0.1755` vs `0.2454` on seed `2005`): downscaling to 320px shrinks cigarette butts to a few pixels, below YOLOv8's finest stride-8 feature grid.
- **`strong-aug` (`flipud=0.5, degrees=15, mixup=0.1`)** (`0.2266` at `640`): rotating thin rectangles like cigarette butts inflates axis-aligned bounding boxes, hurting localization (`mAP@0.5:0.95` dropped at both `640` and `960`), and `mixup` fades small items into background clutter.
- **`freeze=10` at `640`** (`0.2002`): freezing the COCO-pretrained backbone stops low-level layers from adapting to tiny outdoor litter textures.

#### Held-out test table
Confidence threshold chosen on validation by maximizing F1: **`conf = 0.10`** (`val F1 = 0.3165`).

#### Held-out test table
| Setup (3 seeds) | Test `mAP@0.5` | `cigarette_butt` AP | `paper` AP | `plastic` AP | Precision | Recall |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`640`) | `0.1763 ± 0.0179` | `0.0880` | `0.1722` | `0.2689` | `0.2092 ± 0.0707` | `0.2843 ± 0.0321` |
| Experiment (`960`) | `0.1986 ± 0.0198` | `0.1388` | `0.1880` | `0.2692` | `0.2442 ± 0.0339` | `0.3039 ± 0.0357` |

## RESULT: imgsz960_s3052 run had the highest mAP@0.5 score, driven by highest relative AP increase of +57.7% on cigarette_butts class

### Error analysis

All 12 side-by-side Ground Truth vs. Prediction visuals for `imgsz960_s3052` are saved in [results/error_analysis/](results/error_analysis/).

| Error Group | Error Images | Error Type | Cause & Summary |
| --- | --- | --- | --- |
| **1. Crowded scenes, tiny objects** | `error_09`, `error_01`, `error_11` | Missed objects (FN) | One dark drain (`error_09`) packed with 59 tiny cigarette butts accounts for **60/187 (32%) of all missed test objects**. |
| **2. Non-target trash** | `error_08`, `error_05`, `error_02` | False boxes (FP) | Cylindrical metal cans share bottle-like shape/labels and trigger high-confidence `plastic` FPs (up to `0.97`). |
| **3. Natural background distractions** | `error_06`, `error_07` | False boxes on negatives | Pale twigs and curled dry leaves mimic plastic/cigarettes; amplified by low val-chosen `conf=0.10` (`val` had 1 negative vs 19 in `test`). |
| **4. Strong shadows and occlusions** | `error_10`, `error_12` | Missed + split boxes | Bench shadows hide cigarettes (`error_10`); sun glare + a metal fence bar splits one plastic bottle into overlapping fragments (`error_12`). |
| **5. Class confusion (`paper` and `plastic`)** | `error_03`, `error_04` | Wrong class | Reflective white paper scraps get labeled as `plastic` (`0.61`), worsened by class imbalance (`73` paper vs `197` plastic train boxes). |

![Crowded drain missed butts](results/error_analysis/error_09.png)
- **`error_09` (Crowded & small):** 60 missed tiny cigarette butts in a dark drain (32% of all test false negatives); only the blue plastic wrapper (`0.94`) was detected.

![Metal can false positive](results/error_analysis/error_08.png)
- **`error_08` (Non-target metal can on negative image):** Green metal can falsely detected as `plastic (0.97)`.

![Clean background false positives](results/error_analysis/error_06.png)
- **`error_06` (Natural distractors on clean negative `neg_10.jpg`):** Pale birch twigs and dry leaves triggered 7 low-confidence `plastic` boxes at `conf=0.10`.

![Fence occlusion and glare](results/error_analysis/error_12.png)
- **`error_12` (Occlusion & glare):** A metal fence bar crossing a plastic bottle split it into multiple overlapping `plastic` boxes, and a pale pipe was flagged as `cigarette_butt (0.30)`.