# =====================================================================================
# ALL-PAIRS SPECIMEN CHECK — CELL 2 of 2: answers, specimen groups, overlap
#
# NEW_ANSWERS: one letter per NEW PAIR of Cell 1, in order (y = same physical coin, n = different).
# The earlier 21-pair list is NOT used: candidate_pairs.csv is rebuilt from this review only
# (the old file is kept as candidate_pairs.csv.before_allpairs.bak).
# Spaces are allowed, e.g. "nnnnn nnnnn n".
# =====================================================================================
NEW_ANSWERS = ""

import os, csv, json, shutil, importlib.util
BASE = "/content/drive/MyDrive/UABandThesis/ThesisPhD/Original_Codes_Chapter5"
OUT  = f"{BASE}/split_export"
CP   = f"{OUT}/candidate_pairs.csv"
COLS = ["task", "file_a", "folder_a", "class_a", "file_b", "folder_b", "class_b", "crosses_train_test",
        "same_class", "phash_dist", "dhash_dist", "emb_cos", "reasons", "same_specimen"]

new = json.load(open(f"{OUT}/allpairs_review_list.json"))
na = NEW_ANSWERS.replace(" ", "").lower()
assert set(na) <= {"y", "n"}, "NEW_ANSWERS: use only y and n"
assert len(na) == len(new), f"NEW_ANSWERS has {len(na)} letters for {len(new)} new pairs"

old = []
rows = [{c: r.get(c, "") for c in COLS} for r in old]
cross_yes = []
for p, a in zip(new, na):
    ans = "yes" if a == "y" else "no"
    if not p["same_task"]:
        if ans == "yes": cross_yes.append(p)      # chronological vs mint image: cannot leak, only reported
        continue
    rows.append({"task": p["task_a"], "file_a": p["file_a"], "folder_a": p["folder_a"], "class_a": p["class_a"],
                 "file_b": p["file_b"], "folder_b": p["folder_b"], "class_b": p["class_b"],
                 "crosses_train_test": p["crosses_train_test"], "same_class": p["same_class"],
                 "phash_dist": p["phash_dist"], "dhash_dist": p["dhash_dist"], "emb_cos": p["emb_cos"],
                 "reasons": f"all-pairs check: {p['why']}; SIFT {p['sift_inliers']}", "same_specimen": ans})
if os.path.exists(CP): shutil.copy(CP, CP + ".before_allpairs.bak")
with open(CP, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
print(f"candidate_pairs.csv: {len(rows)} reviewed pairs ({sum(r['same_specimen'] == 'yes' for r in rows)} marked same coin)")
if cross_yes:
    print(f"NOTE: {len(cross_yes)} pair(s) across the two tasks marked same coin (not leakage between training and test):")
    for p in cross_yes: print(f"  {p['task_a']}/{p['file_a']}  -  {p['task_b']}/{p['file_b']}")

for d in ("/content", BASE):
    pth = os.path.join(d, "check_specimen_overlap.py")
    if os.path.exists(pth): break
spec = importlib.util.spec_from_file_location("cso", pth); cso = importlib.util.module_from_spec(spec); spec.loader.exec_module(cso)
cso.main(["--out", OUT, "--apply-review"])

import pandas as pd
P = pd.read_csv(f"{OUT}/all_pairs_metrics.csv"); P = P[P["same_task"]]
summary = open(f"{OUT}/overlap_summary.txt", encoding="utf-8").read()
summary += (f"\nall-pairs check: {len(P)} within-task image pairs compared (SHA-256, pHash, dHash, ResNet18 cosine, "
            f"SIFT + RANSAC); {len(new)} pairs passed a threshold or were among the highest SIFT scores and were "
            f"reviewed visually. "
            f"Max SIFT inliers inside a task: {int(P['sift_inliers'].max())}; identical files: {int(P['sha_equal'].sum())}.\n")
open(f"{OUT}/overlap_summary.txt", "w", encoding="utf-8").write(summary)
print("\n" + "=" * 70 + "\noverlap_summary.txt (send this text)\n" + "=" * 70)
print(summary)
