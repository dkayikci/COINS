# =====================================================================================
# ALL-PAIRS SPECIMEN CHECK — CELL 1 of 2: compare every image with every other image
#
# Run in a NEW cell (after the earlier leakage-check cells; Drive must be mounted).
# All 120 images are compared pairwise: 120 x 119 / 2 = 7,140 pairs
# (3,940 inside a task: 780 chronological + 3,160 mint attribution; 3,200 across tasks).
# Five measures are computed for EVERY pair:
#   sha   : identical file content (SHA-256)
#   phash : perceptual-hash distance (0 = same picture; robust to resizing / compression)
#   dhash : difference-hash distance
#   emb   : cosine similarity of ResNet18 (ImageNet) embeddings
#   sift  : SIFT keypoints matched under a RANSAC homography (number of geometrically
#           consistent matches). Two photographs of the same physical coin, even from
#           different sources, angles or lighting, share many such matches (wear, cracks,
#           flan edge); different coins of the same type share far fewer.
# Every pair and its five values are written to split_export/all_pairs_metrics.csv.
# Pairs that pass any threshold, plus the 5 highest SIFT pairs of each task, are shown
# numbered for visual review.
# Then fill ANSWERS in Cell 2. Takes a few minutes; nothing in the image folders is changed.
# =====================================================================================
import os, csv, hashlib, itertools, json, time
import numpy as np, cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.fft import dct

BASE  = "/content/drive/MyDrive/UABandThesis/ThesisPhD/Original_Codes_Chapter5"
ROOTS = {"chrono": f"{BASE}/MetaCoinsChro", "mint": f"{BASE}/MetaCoinsGeo"}
OUT   = f"{BASE}/split_export"
TH = {"phash": 10, "dhash": 10, "emb": 0.92, "sift": 20}   # a pair is shown if ANY threshold is met
TOP_SIFT_PER_TASK = 5
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
for _r in ROOTS.values():
    if not os.path.isdir(os.path.join(_r, "train")):
        raise FileNotFoundError(f"{_r}/train not found; check BASE")
os.makedirs(OUT, exist_ok=True)

# ---- image list ----
IMGS = []
for task, root in ROOTS.items():
    for folder in ("train", "test"):
        for cls in sorted(os.listdir(os.path.join(root, folder))):
            d = os.path.join(root, folder, cls)
            if not os.path.isdir(d): continue
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith(EXTS):
                    IMGS.append({"task": task, "folder": folder, "cls": cls, "file": fn, "path": os.path.join(d, fn)})
N = len(IMGS)
print(f"{N} images -> {N*(N-1)//2} pairs")

# ---- per-image features ----
def phash(g):
    a = np.asarray(g.resize((32, 32), Image.LANCZOS), dtype=float)
    c = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    return (c > np.median(c)).flatten()
def dhash(g):
    a = np.asarray(g.resize((9, 8), Image.LANCZOS), dtype=float)
    return (a[:, 1:] > a[:, :-1]).flatten()

t0 = time.time()
sift = cv2.SIFT_create(nfeatures=2000)
for r in IMGS:
    raw = open(r["path"], "rb").read()
    r["sha"] = hashlib.sha256(raw).hexdigest()
    im = Image.open(r["path"]).convert("RGB"); g = im.convert("L")
    r["ph"], r["dh"] = phash(g), dhash(g)
    s = 640 / max(g.size); gs = g.resize((max(1, int(g.size[0]*s)), max(1, int(g.size[1]*s)))) if s < 1 else g
    kp, des = sift.detectAndCompute(np.asarray(gs, dtype=np.uint8), None)
    r["kp"] = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32); r["des"] = des
print(f"hashes and SIFT keypoints: {time.time()-t0:.0f}s")

EMB = None
try:
    import torch, torchvision
    from torchvision.models import resnet18, ResNet18_Weights
    w = ResNet18_Weights.DEFAULT; net = resnet18(weights=w); net.fc = torch.nn.Identity(); net.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net.to(dev); tf = w.transforms()
    with torch.no_grad():
        E = torch.cat([net(tf(Image.open(r["path"]).convert("RGB")).unsqueeze(0).to(dev)).cpu() for r in IMGS])
    EMB = torch.nn.functional.normalize(E, dim=1).numpy()
    print("ResNet18 embeddings: done")
except Exception as e:
    print(f"embeddings skipped ({e!r})")

# ---- every pair ----
bf = cv2.BFMatcher(cv2.NORM_L2)
def sift_inliers(a, b):
    if a["des"] is None or b["des"] is None or len(a["des"]) < 8 or len(b["des"]) < 8: return 0
    good = [m for m, n in (p for p in bf.knnMatch(a["des"], b["des"], k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8: return len(good) // 4
    src = a["kp"][[m.queryIdx for m in good]]; dst = b["kp"][[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0

t0 = time.time(); P = []
for i, j in itertools.combinations(range(N), 2):
    a, b = IMGS[i], IMGS[j]
    P.append({"task_a": a["task"], "folder_a": a["folder"], "class_a": a["cls"], "file_a": a["file"],
              "task_b": b["task"], "folder_b": b["folder"], "class_b": b["cls"], "file_b": b["file"],
              "same_task": a["task"] == b["task"],
              "crosses_train_test": a["task"] == b["task"] and a["folder"] != b["folder"],
              "same_class": a["task"] == b["task"] and a["cls"] == b["cls"],
              "sha_equal": a["sha"] == b["sha"],
              "phash_dist": int((a["ph"] != b["ph"]).sum()), "dhash_dist": int((a["dh"] != b["dh"]).sum()),
              "emb_cos": round(float(EMB[i] @ EMB[j]), 4) if EMB is not None else "",
              "sift_inliers": sift_inliers(a, b)})
print(f"{len(P)} pairs compared: {time.time()-t0:.0f}s")
with open(f"{OUT}/all_pairs_metrics.csv", "w", newline="", encoding="utf-8") as fh:
    w_ = csv.DictWriter(fh, fieldnames=list(P[0])); w_.writeheader(); w_.writerows(P)

# ---- which pairs to look at ----
def reasons(p):
    r = []
    if p["sha_equal"]: r.append("identical file")
    if p["phash_dist"] <= TH["phash"]: r.append(f"pHash {p['phash_dist']}")
    if p["dhash_dist"] <= TH["dhash"]: r.append(f"dHash {p['dhash_dist']}")
    if p["emb_cos"] != "" and p["emb_cos"] >= TH["emb"]: r.append(f"emb {p['emb_cos']}")
    if p["sift_inliers"] >= TH["sift"]: r.append(f"SIFT {p['sift_inliers']}")
    return r
show = {}
for k, p in enumerate(P):
    if reasons(p): show[k] = ", ".join(reasons(p))
for t in ROOTS:
    same = sorted((k for k, p in enumerate(P) if p["task_a"] == t and p["task_b"] == t),
                  key=lambda k: -P[k]["sift_inliers"])[:TOP_SIFT_PER_TASK]
    for k in same: show.setdefault(k, f"top-{TOP_SIFT_PER_TASK} SIFT in {t}")
REVIEW = sorted(show, key=lambda k: -P[k]["sift_inliers"])
json.dump([dict(P[k], why=show[k]) for k in REVIEW], open(f"{OUT}/allpairs_review_list.json", "w"), indent=1)

# ---- overview ----
inside = [p for p in P if p["same_task"]]
print("\nOVERVIEW (pairs inside a task)")
print(f"  identical files: {sum(p['sha_equal'] for p in inside)} | pHash <= {TH['phash']}: {sum(p['phash_dist'] <= TH['phash'] for p in inside)}"
      f" | dHash <= {TH['dhash']}: {sum(p['dhash_dist'] <= TH['dhash'] for p in inside)}"
      + (f" | emb >= {TH['emb']}: {sum(p['emb_cos'] >= TH['emb'] for p in inside)}" if EMB is not None else "")
      + f" | SIFT >= {TH['sift']}: {sum(p['sift_inliers'] >= TH['sift'] for p in inside)}")
s = np.array([p["sift_inliers"] for p in inside])
print(f"  SIFT inliers over all {len(inside)} pairs: median {np.median(s):.0f}, 99th percentile {np.percentile(s, 99):.0f}, max {s.max()}")
print(f"  across tasks: {sum(bool(reasons(p)) for p in P if not p['same_task'])} pairs pass a threshold (shown, but they cannot cause leakage)")
print(f"\n{len(REVIEW)} pairs to review. Note y / n for each NEW PAIR number.\n")

for n_, k in enumerate(REVIEW, 1):
    p = P[k]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for a, s_ in zip(ax, "ab"):
        pth = os.path.join(ROOTS[p["task_" + s_]], p["folder_" + s_], p["class_" + s_], p["file_" + s_])
        a.imshow(Image.open(pth).convert("RGB")); a.axis("off")
        a.set_title(f"{p['file_' + s_]}\n[{p['task_' + s_]} / {p['folder_' + s_]} / {p['class_' + s_]}]", fontsize=9)
    fig.suptitle(f"NEW PAIR {n_}  |  {show[k]}  |  SIFT {p['sift_inliers']}  pHash {p['phash_dist']}  emb {p['emb_cos']}",
                 fontsize=10, fontweight="bold")
    plt.tight_layout(); plt.show()
