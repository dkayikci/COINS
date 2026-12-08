#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_specimen_overlap.py
=========================
Specimen-level leakage check and split export for the manuscript
"Mint Attribution and Chronology of Ancient Coins Under Severe Data Scarcity"
(MDPI Heritage, heritage-4601293).  Written for Google Colab; also runs locally.

What it does
------------
Step 1  (run once)        python check_specimen_overlap.py --out OUTDIR [--embeddings]
   * lists every image of both tasks (train/ and test/ folders, one sub-folder per class);
   * parses the numeric Corpus Nummorum identifier and the optional source suffix from
     the file name (e.g. 11838gallica.jpg -> id 11838, suffix 'gallica');
   * flags candidate "same specimen" pairs by (a) identical numeric identifier,
     (b) identical file content (SHA-256), (c) near-identical perceptual hashes
     (pHash/dHash), (d) optionally, high cosine similarity of ResNet18 embeddings,
     and (e) always the K most similar cross-folder pairs per task, so that a human
     reviews the closest pairs even when no threshold is crossed;
   * writes specimen_manifest.csv, candidate_pairs.csv (with an empty column
     'same_specimen' to fill in with yes / no) and contact sheets (PNG) that put the
     two images of each candidate pair side by side for visual same-coin / same-die review.

Step 2  (after filling in candidate_pairs.csv)   python check_specimen_overlap.py --out OUTDIR --apply-review
   * builds specimen groups (identical files + pairs marked 'yes'), writes
     specimen_groups.csv and, if split logs exist in OUTDIR (split_manifest.csv and/or the
     split_manifest_chrono.csv / split_manifest_mint.csv written by the pipeline scripts;
     all are read and merged), counts how many specimens
     have images on both sides of each split, for the held-out and the overlapping design;
   * writes overlap_summary.txt with the numbers to quote in the manuscript.

Step 3  (exact splits)   -- see log_split() / save_split_log() below
   * the training/test assignment of every image in every split is exported from the
     SAME pooled list that the notebooks split, so the file is exact, not reconstructed.
     (Re-running only the split generation costs seconds; no model has to be retrained.)

Optional  --check-ordering : tests which pooled ordering reproduces the "test images also
   in training %" printed in the run logs (75/75/88/75 chronological, 69/81/81/75 mint
   attribution).  If more than one ordering reproduces them, the splits cannot be
   reconstructed uniquely from the folders alone; use log_split() in the notebook.

Optional  make_group_splits() : stratified, specimen-grouped 80/20 splits (same seeds 123+k)
   for a sensitivity run, if specimens spanning both sides of a split are found.

Nothing here modifies the image folders.
"""
import argparse, csv, hashlib, itertools, json, os, re, sys
from collections import defaultdict

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------- config
TASKS = {  # task -> root with train/<class>/* and test/<class>/*   (edit if needed)
    "chrono": "/content/drive/MyDrive/Meta_Archaeology/MetaCoinsChro",
    "mint":   "/content/drive/MyDrive/Meta_Archaeology/MetaCoinsGeo",
}
SEED, N_SPLITS, TEST_SIZE = 123, 4, 0.2
# "test images also in training %" printed by the MAML runs (overlapping design), per split k=0..3
LOGGED_OVERLAP_PCT = {"chrono": [75, 75, 88, 75], "mint": [69, 81, 81, 75]}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ID_RE = re.compile(r"^(\d+)(.*)$")

# ----------------------------------------------------------------------------- listing
def list_images(root):
    """-> list of dicts, in ImageFolder order inside each folder (sorted classes, sorted files)."""
    rows = []
    for folder in ("train", "test"):
        base = os.path.join(root, folder)
        if not os.path.isdir(base):
            raise FileNotFoundError(base)
        for cls in sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))):
            for fn in sorted(os.listdir(os.path.join(base, cls))):
                if os.path.splitext(fn)[1].lower() in EXTS:
                    rows.append({"file": fn, "folder": folder, "cls": cls,
                                 "path": os.path.join(base, cls, fn)})
    return rows


def parse_id(fn):
    stem = os.path.splitext(fn)[0]
    m = ID_RE.match(stem)
    return (m.group(1), m.group(2).strip("_- ")) if m else ("", stem)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# ----------------------------------------------------------------------------- hashes
def _gray(im, size):
    return np.asarray(im.convert("L").resize(size, Image.LANCZOS), dtype=np.float64)

def dhash(im):
    a = _gray(im, (9, 8))
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)

_N = 32
_DCT = np.array([[np.cos(np.pi * (2 * x + 1) * u / (2 * _N)) for x in range(_N)] for u in range(_N)])
def phash(im):
    a = _gray(im, (_N, _N))
    d = _DCT @ a @ _DCT.T
    blk = d[:8, :8].flatten()
    med = np.median(blk[1:])
    bits = blk > med
    return int("".join("1" if b else "0" for b in bits), 2)

def ham(a, b):
    return bin(a ^ b).count("1")

def embeddings(paths):
    """ResNet18 (ImageNet) global-average-pooled 512-d vectors, L2-normalised.  Needs torch+torchvision."""
    import torch, torchvision
    from torchvision import transforms as T
    try:
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    except Exception:
        m = torchvision.models.resnet18(pretrained=True)
    m.fc = torch.nn.Identity(); m.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 16]])
            out.append(m(x).numpy())
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)

# ----------------------------------------------------------------------------- step 1
def build_manifest(use_emb=False):
    man = {}
    for task, root in TASKS.items():
        rows = list_images(root)
        for r in rows:
            r["cn_id"], r["suffix"] = parse_id(r["file"])
            r["sha256"] = sha256(r["path"])
            with Image.open(r["path"]) as im:
                r["w"], r["h"] = im.size
                r["phash"], r["dhash"] = phash(im), dhash(im)
        if use_emb:
            E = embeddings([r["path"] for r in rows])
            for r, e in zip(rows, E):
                r["emb"] = e
        man[task] = rows
    return man


def candidate_pairs(man, phash_t=8, emb_t=0.95, topk=10):
    out = []
    for task, rows in man.items():
        n = len(rows)
        reasons = defaultdict(list)
        sims = {}
        for i, j in itertools.combinations(range(n), 2):
            a, b = rows[i], rows[j]
            pd, dd = ham(a["phash"], b["phash"]), ham(a["dhash"], b["dhash"])
            es = float(a["emb"] @ b["emb"]) if "emb" in a else None
            sims[(i, j)] = (pd, dd, es)
            if a["cn_id"] and a["cn_id"] == b["cn_id"]:
                reasons[(i, j)].append("same_numeric_id")
            if a["sha256"] == b["sha256"]:
                reasons[(i, j)].append("identical_file")
            if pd <= phash_t:
                reasons[(i, j)].append(f"phash<={phash_t}")
            if es is not None and es >= emb_t:
                reasons[(i, j)].append(f"emb_cos>={emb_t}")
        # K closest cross-folder pairs (by pHash, then embedding) are always listed for visual review
        cross = [(sims[p][0] + sims[p][1], -(sims[p][2] or 0), p) for p in sims
                 if rows[p[0]]["folder"] != rows[p[1]]["folder"]]
        for _, _, p in sorted(cross)[:topk]:
            reasons[p].append(f"top{topk}_closest_cross_folder")
        for (i, j), rs in reasons.items():
            a, b = rows[i], rows[j]
            pd, dd, es = sims[(i, j)]
            out.append({"task": task, "file_a": a["file"], "folder_a": a["folder"], "class_a": a["cls"],
                        "file_b": b["file"], "folder_b": b["folder"], "class_b": b["cls"],
                        "crosses_train_test": a["folder"] != b["folder"], "same_class": a["cls"] == b["cls"],
                        "phash_dist": pd, "dhash_dist": dd, "emb_cos": "" if es is None else round(es, 4),
                        "reasons": ";".join(rs), "same_specimen": ""})
    return out


def contact_sheets(man, pairs, outdir, per_page=6, thumb=300):
    from PIL import ImageDraw
    d = os.path.join(outdir, "contact_sheets"); os.makedirs(d, exist_ok=True)
    idx = {t: {(r["folder"], r["cls"], r["file"]): r for r in rows} for t, rows in man.items()}
    for task in man:
        P = [p for p in pairs if p["task"] == task]
        for pg in range(0, len(P), per_page):
            chunk = P[pg:pg + per_page]
            sheet = Image.new("RGB", (2 * thumb + 20, len(chunk) * (thumb + 46)), "white")
            dr = ImageDraw.Draw(sheet)
            for k, p in enumerate(chunk):
                y = k * (thumb + 46)
                for s, side in enumerate("ab"):
                    r = idx[task][(p["folder_" + side], p["class_" + side], p["file_" + side])]
                    im = Image.open(r["path"]).convert("RGB"); im.thumbnail((thumb, thumb))
                    sheet.paste(im, (s * (thumb + 20), y + 30))
                    dr.text((s * (thumb + 20) + 2, y + 2), f"{p['file_' + side]} [{p['folder_' + side]}/{p['class_' + side]}]", fill="black")
                dr.text((2, y + thumb + 32), f"pHash {p['phash_dist']}  dHash {p['dhash_dist']}  emb {p['emb_cos']}  {p['reasons']}", fill="darkred")
            sheet.save(os.path.join(d, f"{task}_page{pg // per_page + 1:02d}.png"))


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def step1(outdir, use_emb, phash_t, emb_t, topk):
    os.makedirs(outdir, exist_ok=True)
    man = build_manifest(use_emb)
    flat = [dict(r, task=t) for t, rows in man.items() for r in rows]
    write_csv(os.path.join(outdir, "specimen_manifest.csv"), flat,
              ["task", "file", "cn_id", "suffix", "cls", "folder", "sha256", "w", "h", "phash", "dhash"])
    pairs = candidate_pairs(man, phash_t, emb_t, topk)
    write_csv(os.path.join(outdir, "candidate_pairs.csv"), pairs,
              ["task", "file_a", "folder_a", "class_a", "file_b", "folder_b", "class_b", "crosses_train_test",
               "same_class", "phash_dist", "dhash_dist", "emb_cos", "reasons", "same_specimen"])
    contact_sheets(man, pairs, outdir)
    print(f"{len(flat)} images; {len(pairs)} candidate pairs written to {outdir}")
    print("Next: open candidate_pairs.csv, look at contact_sheets/*.png, fill the column same_specimen with yes / no,"
          " then run again with --apply-review.")
    return man, pairs

# ----------------------------------------------------------------------------- step 2
class UF:
    def __init__(self): self.p = {}
    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def u(self, a, b): self.p[self.f(a)] = self.f(b)


def read_split_logs(outdir):
    """Read and merge split_manifest.csv and every split_manifest_<task>.csv found in outdir.
    Rows are de-duplicated on (task, split, folder, cls, file); conflicting duplicates are reported."""
    import glob
    paths = sorted(set(glob.glob(os.path.join(outdir, "split_manifest*.csv"))))
    merged, notes, dup, conflict = {}, [], 0, 0
    for pth in paths:
        for r in csv.DictReader(open(pth, encoding="utf-8")):
            key = (r["task"], r["split"], r.get("folder", ""), r["cls"], r["file"])
            if key in merged:
                dup += 1
                if merged[key]["heldout_role"] != r["heldout_role"]: conflict += 1
            else:
                merged[key] = r
    if paths:
        notes.append(f"split logs read: {', '.join(os.path.basename(x) for x in paths)}; rows: {len(merged)}; "
                     f"duplicate rows ignored: {dup}; conflicting duplicates: {conflict}")
        if conflict: notes.append("WARNING: the same image has different roles in different split logs; resolve before quoting.")
    return list(merged.values()), notes


def step2(outdir):
    man = list(csv.DictReader(open(os.path.join(outdir, "specimen_manifest.csv"), encoding="utf-8")))
    pairs = list(csv.DictReader(open(os.path.join(outdir, "candidate_pairs.csv"), encoding="utf-8")))
    unrev = [p for p in pairs if p["same_specimen"].strip().lower() not in ("yes", "no")]
    if unrev:
        print(f"WARNING: {len(unrev)} candidate pairs have no yes/no in 'same_specimen'; they are treated as NOT reviewed"
              " and do not enter the groups.  Do not quote the summary as final until this is 0.")
    uf = UF(); key = lambda t, f, fo, c: (t, fo, c, f)
    by_hash = defaultdict(list)
    for r in man:
        uf.f(key(r["task"], r["file"], r["folder"], r["cls"])); by_hash[(r["task"], r["sha256"])].append(r)
    for rs in by_hash.values():
        for a, b in zip(rs, rs[1:]):
            uf.u(key(a["task"], a["file"], a["folder"], a["cls"]), key(b["task"], b["file"], b["folder"], b["cls"]))
    for p in pairs:
        if p["same_specimen"].strip().lower() == "yes":
            uf.u(key(p["task"], p["file_a"], p["folder_a"], p["class_a"]), key(p["task"], p["file_b"], p["folder_b"], p["class_b"]))
    gid, groups = {}, defaultdict(list)
    for r in man:
        k = key(r["task"], r["file"], r["folder"], r["cls"]); root = uf.f(k)
        gid.setdefault(root, f"{r['task']}_G{len(gid) + 1:03d}")
        r["group_id"] = gid[root]; groups[gid[root]].append(r)
    write_csv(os.path.join(outdir, "specimen_groups.csv"), man, ["task", "file", "cn_id", "cls", "folder", "group_id"])
    lines = [f"images: {len(man)}; specimen groups: {len(groups)}; groups with more than one image: "
             f"{sum(len(v) > 1 for v in groups.values())}; unreviewed candidate pairs: {len(unrev)}"]
    for g, v in sorted(groups.items()):
        if len(v) > 1:
            lines.append(f"  {g}: " + ", ".join(f"{r['folder']}/{r['cls']}/{r['file']}" for r in v))
    # leakage per split, if split logs exist (split_manifest.csv and/or split_manifest_<task>.csv)
    S, notes = read_split_logs(outdir)
    lines += notes
    if S:
        gk_full = {(r["task"], r["folder"], r["cls"], r["file"]): r["group_id"] for r in man}
        cnt = defaultdict(int)
        for r in man: cnt[(r["task"], r["file"])] += 1
        gk_name = {(r["task"], r["file"]): r["group_id"] for r in man if cnt[(r["task"], r["file"])] == 1}
        def group_of(task, s):
            k = (task, s.get("folder", ""), s["cls"], s["file"])
            if k in gk_full: return gk_full[k]
            return gk_name.get((task, s["file"]))
        for task in sorted({s["task"] for s in S}):
            for k in sorted({int(s["split"]) for s in S if s["task"] == task}):
                rows = [s for s in S if s["task"] == task and int(s["split"]) == k]
                miss = [s["file"] for s in rows if group_of(task, s) is None]
                if miss:
                    lines.append(f"{task} split {k}: {len(miss)} files of the split log are not in specimen_manifest.csv "
                                 f"(e.g. {miss[0]}); this split is skipped - check the folder roots used in step 1.")
                    continue
                tr_g, te_g = defaultdict(int), defaultdict(int)
                for s in rows:
                    (tr_g if s["heldout_role"] == "train" else te_g)[group_of(task, s)] += 1
                both = [g for g in te_g if g in tr_g]
                te_img = sum(te_g.values())
                te_img_shared = sum(n for g, n in te_g.items() if g in tr_g)
                # overlapping design: images of the fixed test folder that are scored (a) are themselves in training,
                # (b) have ANOTHER image of the same specimen in training
                sc = [s for s in rows if s["overlap_design_scored"] == "True"]
                in_tr = sum(s["overlap_design_scored_also_in_train"] == "True" for s in sc)
                tr_grp = defaultdict(set)   # group -> identities of its images in training
                for s in rows:
                    if s["heldout_role"] == "train":
                        tr_grp[group_of(task, s)].add((s.get("folder", ""), s["cls"], s["file"]))
                other = sum(1 for s in sc if tr_grp.get(group_of(task, s), set()) - {(s.get("folder", ""), s["cls"], s["file"])})
                lines.append(
                    f"{task} split {k}: held-out design: {len(both)} specimens have images on both sides "
                    f"({te_img_shared} of {te_img} held-out images); overlapping design: {in_tr} of {len(sc)} scored images "
                    f"are themselves in training; for {other} a different image of the same specimen is in training")
    else:
        lines.append("No split log found: run the pipeline scripts (they write split_manifest_<task>.csv) or log_split()/"
                     "save_split_log(), copy the file(s) into --out, then repeat --apply-review.")
    open(os.path.join(outdir, "overlap_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

# ----------------------------------------------------------------------------- step 3: exact splits
_LOG = []
def log_split(task, split_k, pool_files, labels, train_idx, test_idx, test_folder_files, class_names=None, seed=SEED):
    """Call inside the notebook, right after train_test_split(...), with the SAME arrays used there.

    pool_files        : list of file names (basename, e.g. '11838gallica.jpg') in the pooled order that was split
    labels            : list/array of class indices (or names) in that order
    train_idx/test_idx: the index arrays returned by train_test_split
    test_folder_files : file names of the fixed test folder (the images scored by the overlapping design)
    """
    tr, te, scored = set(map(int, train_idx)), set(map(int, test_idx)), set(test_folder_files)
    for i, fn in enumerate(pool_files):
        cls = class_names[labels[i]] if class_names is not None else labels[i]
        _LOG.append({"task": task, "split": split_k, "seed": seed + split_k, "file": fn, "cls": cls,
                     "heldout_role": "train" if i in tr else ("test" if i in te else "unused"),
                     "overlap_design_train": i in tr,
                     "overlap_design_scored": fn in scored,
                     "overlap_design_scored_also_in_train": (fn in scored) and (i in tr)})

def save_split_log(outdir, name="split_manifest.csv"):
    os.makedirs(outdir, exist_ok=True)
    write_csv(os.path.join(outdir, name), _LOG,
              ["task", "split", "seed", "file", "cls", "heldout_role", "overlap_design_train",
               "overlap_design_scored", "overlap_design_scored_also_in_train"])
    # same figure as in the run logs: % of scored (test-folder) images that are also in training
    for task in sorted({r["task"] for r in _LOG}):
        pct = []
        for k in sorted({r["split"] for r in _LOG if r["task"] == task}):
            sc = [r for r in _LOG if r["task"] == task and r["split"] == k and r["overlap_design_scored"]]
            pct.append(round(100 * sum(r["overlap_design_scored_also_in_train"] for r in sc) / max(len(sc), 1)))
        print(f"{task}: test images also in training per split = {pct}; run logs say {LOGGED_OVERLAP_PCT.get(task)}")
    print(f"written: {os.path.join(outdir, name)}  ({len(_LOG)} rows)")

# ----------------------------------------------------------------------------- optional helpers
def check_ordering(task, rows, seed=SEED, n_splits=N_SPLITS):
    """Which pooled ordering reproduces the logged overlap percentages?  Returns the list of matching names."""
    from sklearn.model_selection import train_test_split
    tr_rows = [r for r in rows if r["folder"] == "train"]; te_rows = [r for r in rows if r["folder"] == "test"]
    classes = sorted({r["cls"] for r in rows})
    orderings = {"train_then_test": tr_rows + te_rows}
    orderings["class_major_train_then_test"] = [r for c in classes for fo in ("train", "test") for r in rows if r["cls"] == c and r["folder"] == fo]
    orderings["class_major_sorted_by_name"] = [r for c in classes for r in sorted([x for x in rows if x["cls"] == c], key=lambda x: x["file"])]
    ok = []
    for name, pool in orderings.items():
        labels = [classes.index(r["cls"]) for r in pool]
        pct = []
        for k in range(n_splits):
            tr, _ = train_test_split(range(len(pool)), test_size=TEST_SIZE, stratify=labels, random_state=seed + k)
            trs = {pool[i]["path"] for i in tr}
            sc = [r for r in pool if r["folder"] == "test"]
            pct.append(round(100 * sum(r["path"] in trs for r in sc) / len(sc)))
        print(f"{task:7s} {name:30s} {pct}  (logged {LOGGED_OVERLAP_PCT[task]})")
        if pct == LOGGED_OVERLAP_PCT[task]:
            ok.append(name)
    print(f"{task}: matching orderings = {ok or 'none'}"
          + ("  -> NOT unique; export the splits from the notebook with log_split()" if len(ok) != 1 else ""))
    return ok


def make_group_splits(rows, groups, seed=SEED, n_splits=N_SPLITS, test_per_class=None):
    """Stratified, specimen-grouped 80/20 splits for a sensitivity run.
    rows: list of dicts with 'file','cls'; groups: dict file -> group_id.  Returns {k: (train_files, test_files)}."""
    cls = sorted({r["cls"] for r in rows}); out = {}
    for k in range(n_splits):
        rng = np.random.RandomState(seed + k); test = []
        for c in cls:
            members = [r["file"] for r in rows if r["cls"] == c]
            target = test_per_class or int(round(TEST_SIZE * len(members)))
            gs = defaultdict(list)
            for f in members: gs[groups.get(f, f)].append(f)
            keys = list(gs); rng.shuffle(keys); got = []
            for g in keys:
                if len(got) + len(gs[g]) <= target: got += gs[g]
                if len(got) == target: break
            test += got
        out[k] = ([r["file"] for r in rows if r["file"] not in set(test)], test)
    return out

# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder, e.g. /content/drive/MyDrive/Meta_Archaeology/split_export")
    ap.add_argument("--apply-review", action="store_true", help="step 2: build groups from the reviewed candidate_pairs.csv")
    ap.add_argument("--embeddings", action="store_true", help="also use ResNet18 embeddings (needs torch/torchvision)")
    ap.add_argument("--check-ordering", action="store_true", help="test which pooled ordering reproduces the logged overlap %%")
    ap.add_argument("--phash-thresh", type=int, default=8); ap.add_argument("--emb-thresh", type=float, default=0.95)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--chrono-root"); ap.add_argument("--mint-root")
    a = ap.parse_args(argv)
    if a.chrono_root: TASKS["chrono"] = a.chrono_root
    if a.mint_root: TASKS["mint"] = a.mint_root
    if a.check_ordering:
        for t, root in TASKS.items(): check_ordering(t, list_images(root))
    elif a.apply_review: step2(a.out)
    else: step1(a.out, a.embeddings, a.phash_thresh, a.emb_thresh, a.topk)

if __name__ == "__main__":
    main()
