# =====================================================================================
# EXPORT OF THE EXACT TRAINING / TEST SPLITS (no model is trained, no descriptor is computed)
#
# The run scripts build one pooled list per task (train folder first, then test folder,
# classes and files in sorted order) and call
#     train_test_split(pooled, test_size=0.2, stratify=labels, random_state=SEED + fold)
# for fold = 0..3. This script lists the same folders, repeats exactly these calls and writes
# one file per task, split_manifest_<task>.csv, with the role of every image in every split:
#   held-out design    : trained on `tr`, scored on the remaining random 20 %
#   overlapping design : trained on `tr`, scored on the fixed test folder, whether or not
#                        a test-folder image is in `tr`
# It also compares the share of test-folder images that fall into `tr` with the percentages
# printed in the run logs (chronological 75/75/88/75, mint attribution 69/81/81/75), which
# confirms that the pooled order used here is the one used in the runs.
# Runs in about a second; needs only numpy and scikit-learn.
# =====================================================================================
import os, csv
import numpy as np
from sklearn.model_selection import train_test_split

BASE = "/content/drive/MyDrive/UABandThesis/ThesisPhD/Original_Codes_Chapter5/"
TASKS = {"chrono": BASE + "MetaCoinsChro/",       # two classes, 20 images each
         "mint":   BASE + "MetaCoinsGeo/"}        # four classes, 20 images each
OUT_DIR = BASE + "split_export/"                  # the same folder is given to check_specimen_overlap.py --out
SEED, FOLDS, TEST_SIZE = 123, 4, 0.2
LOGGED_OVERLAP_PCT = {"chrono": [75, 75, 88, 75], "mint": [69, 81, 81, 75]}   # from the run logs
EXTS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")   # torchvision's list


def list_pool(root):
    """Pooled image list in the order the run scripts use: train folder, then test folder;
    inside each folder the classes in sorted order and the files of a class in sorted order."""
    classes = sorted(d for d in os.listdir(os.path.join(root, "train"))
                     if os.path.isdir(os.path.join(root, "train", d)))
    assert classes == sorted(d for d in os.listdir(os.path.join(root, "test"))
                             if os.path.isdir(os.path.join(root, "test", d))), \
        "train and test folders have different classes"
    pool = []                                     # (folder, class index, class name, file name)
    for folder in ("train", "test"):
        for ci, cn in enumerate(classes):
            for fn in sorted(os.listdir(os.path.join(root, folder, cn))):
                if fn.lower().endswith(EXTS):
                    pool.append((folder, ci, cn, fn))
    return pool, classes


def export_task(task, root, out_dir):
    pool, classes = list_pool(root)
    labels = np.array([p[1] for p in pool])
    is_test_folder = np.array([p[0] == "test" for p in pool])
    n = len(pool)
    print(f"\n{task}: {n} images ({int((~is_test_folder).sum())} train folder, "
          f"{int(is_test_folder.sum())} test folder), classes {classes}")
    rows, pct = [], []
    for fold in range(FOLDS):
        # Section A of the run scripts (list of indices) ...
        tr, va = train_test_split(list(range(n)), test_size=TEST_SIZE, stratify=labels,
                                  random_state=SEED + fold)
        # ... and Section D (range of indices): the same call, so the same split
        tr_d, te_d = train_test_split(range(n), test_size=TEST_SIZE, stratify=labels,
                                      random_state=SEED + fold)
        assert sorted(tr) == sorted(tr_d) and sorted(va) == sorted(te_d), "Sections A and D would differ"
        trs = set(tr)
        scored = np.where(is_test_folder)[0]
        pct.append(round(100 * sum(int(i) in trs for i in scored) / len(scored)))
        for i, (folder, ci, cn, fn) in enumerate(pool):
            rows.append({"task": task, "split": fold, "seed": SEED + fold, "file": fn, "cls": cn,
                         "folder": folder, "pooled_index": i,
                         "heldout_role": "train" if i in trs else "test",
                         "overlap_design_train": i in trs,
                         "overlap_design_scored": folder == "test",
                         "overlap_design_scored_also_in_train": folder == "test" and i in trs})
        print(f"  split {fold} (seed {SEED + fold}): train {len(tr)} | held-out test {len(va)} | "
              f"test-folder images also in train: {pct[-1]}%")
    ref = LOGGED_OVERLAP_PCT[task]
    print(f"  overlap per split {pct} | run logs {ref} -> {'MATCH' if pct == ref else 'DIFFERS'}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"split_manifest_{task}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"  written: {path} ({len(rows)} rows)")
    return pct == ref


if __name__ == "__main__":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception:
        pass
    ok = {t: export_task(t, r, OUT_DIR) for t, r in TASKS.items()}
    print("\nSummary:", {t: ("MATCH" if v else "DIFFERS") for t, v in ok.items()})
    if not all(ok.values()):
        print("DIFFERS: the pooled order or the folder contents differ from the runs; "
              "do not publish these files before this is resolved.")
