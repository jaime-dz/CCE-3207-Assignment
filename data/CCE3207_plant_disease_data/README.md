# CCE3207 Plant Disease Dataset

Training and test data for the CCE3207 (Computer Vision) assignment
*Plant disease classification, from lab to field*.

Your model must, given a photo of a single leaf, output a **disease label** (with a score per
class) and a **leaf mask**. This dataset gives you labelled lab images and leaf masks to build
both parts. Your final grade is measured on **field photos that are not in this dataset**.
They show the same 14 classes, but they are taken under different conditions
(backgrounds, cameras, lighting).

## Contents

```text
CCE3207_plant_disease_data/
├── README.md            this file
├── classes.csv          label id -> class name
├── train/
│   ├── images/          img_000001.jpg ...  (17,418 colour images)
│   ├── masks/           img_000001.png ...  (binary leaf masks, same names)
│   └── labels.csv       file,label,mask,mask_ok,group
├── test/
│   ├── images/          (3,076 colour images)
│   ├── masks/
│   └── labels.csv
└── holdout_samples/     20 labelled example field photos (not graded)
```

Total: **20,494 images** in **14 classes** (tomato, grape and corn).

## How to find the label of an image

Each split folder has a `labels.csv`:

| column | meaning |
|---|---|
| `file` | image file name in `images/` |
| `label` | integer class id; look it up in `classes.csv` |
| `mask` | mask file name in `masks/` |
| `mask_ok` | `1` if the mask passed our quality checks, `0` if not (see *Masks*) |
| `group` | integer shared by all photos of the same leaf (see *Train / test split*) |

`classes.csv` maps each id to its class name (`label,name`).

```python
import csv

with open("classes.csv", newline="") as f:
    classes = {int(row["label"]): row["name"] for row in csv.DictReader(f)}
with open("train/labels.csv", newline="") as f:
    labels = list(csv.DictReader(f))

for row in labels[:5]:
    print(row["file"], row["label"], classes[int(row["label"])], row["mask_ok"])
```

File names are deliberately meaningless: `img_000001.jpg` says nothing about the class.
Images are numbered in random order.

## Classes

| id | class name | crop | disease | train | test | mask_ok = 0 |
|---:|---|---|---|---:|---:|---:|
| 0 | `Tomato___Early_blight` | Tomato | Early blight | 850 | 150 | 46 |
| 1 | `Tomato___Late_blight` | Tomato | Late blight | 1623 | 286 | 122 |
| 2 | `Tomato___Septoria_leaf_spot` | Tomato | Septoria leaf spot | 1505 | 266 | 21 |
| 3 | `Tomato___Leaf_Mold` | Tomato | Leaf mold | 809 | 143 | 35 |
| 4 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato | Yellow leaf curl virus | 4553 | 804 | 46 |
| 5 | `Tomato___healthy` | Tomato | healthy | 1352 | 239 | 66 |
| 6 | `Grape___Black_rot` | Grape | Black rot | 1003 | 177 | 13 |
| 7 | `Grape___Esca_(Black_Measles)` | Grape | Esca (black measles) | 1176 | 207 | 8 |
| 8 | `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | Grape | Leaf blight (Isariopsis leaf spot) | 915 | 161 | 5 |
| 9 | `Grape___healthy` | Grape | healthy | 360 | 63 | 0 |
| 10 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | Corn | Cercospora / gray leaf spot | 434 | 79 | 30 |
| 11 | `Corn_(maize)___Common_rust_` | Corn | Common rust | 1013 | 179 | 2 |
| 12 | `Corn_(maize)___Northern_Leaf_Blight` | Corn | Northern leaf blight | 837 | 148 | 29 |
| 13 | `Corn_(maize)___healthy` | Corn | healthy | 988 | 174 | 3 |

The classes are **imbalanced**: the largest class has 5,357 images and the smallest
has 423. Think about how this affects training and how you report results.
Macro-F1, the grading metric, weights every class equally.

## Masks

Each image has a binary mask in `masks/` with the same file name and size: `0` = background,
`255` = leaf. PNG, 8-bit, one channel.

The masks were derived from the "segmented" versions in the original dataset (leaf on a black
background) by thresholding and cleaning up (largest connected region, holes filled). The
original segmentation is not perfect, especially on heavily diseased leaves, where dark
diseased tissue was sometimes cut away. We checked every mask automatically.
**Masks that failed those checks: 426 (2.1%). They have
`mask_ok = 0`.** Typical failures: parts of the leaf missing, background included, or the leaf
broken into pieces. They are still included (nothing is withheld), so you decide how to use
them. For example, you could:

- leave `mask_ok = 0` masks out when training a segmentation model;
- keep those images for classification (their labels are fine);
- use them to test how robust your segmenter is.

A small number of masks marked `mask_ok = 1` may still be imperfect. The checks are
conservative.

**1,266 masks cover 95% or more of the image** (1,156 of them
Corn healthy, whose photos are full-frame close-ups). They are correct and have
`mask_ok = 1`, but they teach a segmentation model little beyond "everything is leaf".
Consider down-weighting them when you train a segmenter.

## Train / test split

The split is about 15% test, stratified by class, so every class has the same share in
test. Some leaves were photographed several times, and a few images are near-copies (flipped,
rotated or re-saved). **All photos of the same leaf, and all near-copies, share a `group`
number and are on the same side of the split**, so the test set measures generalisation to new
leaves, not memory of seen ones.

Use `train/` to train, and `test/` to measure and compare your models. Do not tune on `test/`
directly: carve a validation set out of `train/` for that, and **keep each `group` on one
side** so your validation score is not inflated by photos of leaves the model has already seen:

```python
from sklearn.model_selection import StratifiedGroupKFold

train = pd.read_csv("train/labels.csv")
folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
fit_idx, val_idx = next(folds.split(train, y=train["label"], groups=train["group"]))
```

The `group` numbers carry no other meaning: they are assigned in random order.

## Example field photos (`holdout_samples/`)

Your pipeline will be tested on a **hidden set of field photos** of the same classes.
`holdout_samples/` holds a few labelled examples of that kind of photo, so you can see
what to expect: `images/` and a `labels.csv` with columns `file,label` (the same class
numbers as in `classes.csv`). They are **not** part of the training or test data, they
are **not graded**, and they are far too few to train on. Use them to check your
pipeline by eye, not to tune it.

## Things to watch out for

These are lab images, and lab images contain shortcuts that do not carry over to field photos.

- **Background bias.** Every image was taken on a similar plain background. Models can learn
  the background instead of the disease: a model trained on only 8 background pixels per image
  reaches 49% accuracy on the original dataset (Noyan, 2022, arXiv:2206.04374). Segmenting the
  leaf is one way to fight this.
- **Corn healthy is different.** Almost every *Corn healthy* photo is a close-up where the leaf
  fills the whole frame (its mask covers the whole image), while photos of diseased corn
  usually show some background. A model can learn "no background = healthy corn". It will not
  hold in the field.
- **Lab vs field.** Field photos have cluttered backgrounds, hands, shadows, other leaves,
  different cameras and lighting. Expect your test score here to be much higher than on field
  images. Closing that gap is the point of the assignment.

## Source and citation

The images come from the **PlantVillage** dataset (lab photos of single leaves), restricted to
14 tomato, grape and corn classes, renamed, split and given derived masks for this assignment.

- D. P. Hughes and M. Salathé, *An open access repository of images on plant health to enable
  the development of mobile disease diagnostics*, arXiv:1511.08060, 2015.
- S. P. Mohanty, D. P. Hughes and M. Salathé, *Using Deep Learning for Image-Based Plant
  Disease Detection*, Frontiers in Plant Science 7:1419, 2016. doi:10.3389/fpls.2016.01419
- Original repository:
  [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

Cite the papers above if you use these images outside this course. The images are provided
for teaching use within CCE3207. Check the original source for terms before any other use.
