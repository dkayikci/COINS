# =====================================================================================
# ALL 7,140 IMAGE PAIRS AS A PRINTABLE PDF — single Colab cell (run in a NEW cell)
#
# Every pair of the 120 images is drawn as two thumbnails side by side, like the earlier
# 21-pair review, but at one tenth of its size (SCALE = 0.1), on A4 pages.
# Order: chronological pairs, then mint-attribution pairs, then pairs across the two tasks.
# If split_export/all_pairs_metrics.csv exists (all-pairs Cell 1), pairs inside each block
# are sorted by SIFT inliers, highest first, and the SIFT value is printed under each pair.
# Each pair carries its number; split_export/all_pairs_index.csv lists number -> file names.
# Output: split_export/all_pairs_print.pdf  (nothing in the image folders is changed)
# =====================================================================================
import os, csv, itertools, math
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm

BASE  = "/content/drive/MyDrive/UABandThesis/ThesisPhD/Original_Codes_Chapter5"
ROOTS = {"chrono": f"{BASE}/MetaCoinsChro", "mint": f"{BASE}/MetaCoinsGeo"}
OUT   = f"{BASE}/split_export"
SCALE = 0.1                     # 1.0 = size of the earlier 21-pair review; 0.1 = one tenth
DPI   = 300                     # print resolution
EXTS  = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
# ---- Google Drive (mounted here if this runtime has not mounted it yet) ----
if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
for _t, _r in ROOTS.items():
    for _f in ("train", "test"):
        if not os.path.isdir(os.path.join(_r, _f)):
            raise FileNotFoundError(f"{os.path.join(_r, _f)} not found. Check BASE above: open the Files panel, "
                                    f"right-click the MetaCoinsChro folder, 'Copy path', and use the part before /MetaCoinsChro.")
os.makedirs(OUT, exist_ok=True)

# ---- images (thumbnails made once) ----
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
# earlier review: each coin ~3.3 inch wide on the page -> SCALE of that, in pixels at DPI
TH = max(24, int(round(3.3 * SCALE * DPI)))
for r in IMGS:
    im = Image.open(r["path"]).convert("RGB"); im.thumbnail((TH, TH))
    c = Image.new("RGB", (TH, TH), "white"); c.paste(im, ((TH - im.width) // 2, (TH - im.height) // 2)); r["thumb"] = c

# ---- pairs and order ----
key = lambda r: (r["task"], r["folder"], r["cls"], r["file"])
metrics = {}
mpath = f"{OUT}/all_pairs_metrics.csv"
if os.path.exists(mpath):
    for m in csv.DictReader(open(mpath, encoding="utf-8")):
        a = (m["task_a"], m["folder_a"], m["class_a"], m["file_a"]); b = (m["task_b"], m["folder_b"], m["class_b"], m["file_b"])
        metrics[frozenset([a, b])] = m
pairs = []
for i, j in itertools.combinations(range(N), 2):
    a, b = IMGS[i], IMGS[j]
    m = metrics.get(frozenset([key(a), key(b)]))
    block = 0 if a["task"] == b["task"] == "chrono" else 1 if a["task"] == b["task"] == "mint" else 2
    pairs.append((block, -int(m["sift_inliers"]) if m else 0, i, j, m))
pairs.sort(key=lambda p: (p[0], p[1], p[2], p[3]))
print(f"{N} images -> {len(pairs)} pairs" + (" (sorted by SIFT inside each block)" if metrics else " (all_pairs_metrics.csv not found: unsorted, no SIFT values)"))

with open(f"{OUT}/all_pairs_index.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["pair_no", "block", "task_a", "folder_a", "class_a", "file_a", "task_b", "folder_b", "class_b", "file_b",
                "crosses_train_test", "sift_inliers", "phash_dist", "emb_cos"])
    for n, (blk, _, i, j, m) in enumerate(pairs, 1):
        a, b = IMGS[i], IMGS[j]
        w.writerow([n, ["chrono", "mint", "across tasks"][blk], a["task"], a["folder"], a["cls"], a["file"],
                    b["task"], b["folder"], b["cls"], b["file"], a["task"] == b["task"] and a["folder"] != b["folder"],
                    m["sift_inliers"] if m else "", m["phash_dist"] if m else "", m["emb_cos"] if m else ""])

# ---- pages ----
PW, PH = int(8.27 * DPI), int(11.69 * DPI); MARGIN = int(0.35 * DPI)
fpath = fm.findfont("DejaVu Sans")
FS = max(14, int(TH * 0.16)); font = ImageFont.truetype(fpath, FS); hfont = ImageFont.truetype(fpath, int(0.12 * DPI))
GAP = max(4, TH // 12)
CW = 2 * TH + GAP + int(0.12 * DPI)                 # cell width: two coins + gap + spacing
CH = TH + 2 * FS + int(0.10 * DPI)                  # cell height: coins + two text lines + spacing
COLS = max(1, (PW - 2 * MARGIN) // CW); ROWS = max(1, (PH - 2 * MARGIN - int(0.25 * DPI)) // CH)
PER = COLS * ROWS; NPAGES = math.ceil(len(pairs) / PER)
print(f"thumbnail {TH}px ({TH / DPI * 2.54:.1f} cm) | {COLS} x {ROWS} = {PER} pairs per page | {NPAGES} pages")
short = {"train": "tr", "test": "te"}
pages = []
for pg in range(NPAGES):
    page = Image.new("RGB", (PW, PH), "white"); dr = ImageDraw.Draw(page)
    chunk = pairs[pg * PER:(pg + 1) * PER]
    first, last = pg * PER + 1, pg * PER + len(chunk)
    blocks = sorted({["chrono", "mint", "across tasks"][p[0]] for p in chunk}, key=["chrono", "mint", "across tasks"].index)
    dr.text((MARGIN, MARGIN // 2), f"All image pairs {first}-{last} of {len(pairs)}  |  {', '.join(blocks)}  |  page {pg + 1}/{NPAGES}"
            f"  |  tr = train folder, te = test folder", fill="black", font=hfont)
    for k, (blk, _, i, j, m) in enumerate(chunk):
        a, b = IMGS[i], IMGS[j]
        x = MARGIN + (k % COLS) * CW; y = MARGIN + int(0.25 * DPI) + (k // COLS) * CH
        page.paste(a["thumb"], (x, y)); page.paste(b["thumb"], (x + TH + GAP, y))
        cross = a["task"] == b["task"] and a["folder"] != b["folder"]
        dr.text((x, y + TH + 2), f"#{first + k}  {short[a['folder']]}-{short[b['folder']]}" + (f"  S{m['sift_inliers']}" if m else ""),
                fill="darkred" if cross else "black", font=font)
        dr.text((x, y + TH + 2 + FS), f"{a['file'][:10]} | {b['file'][:10]}", fill="dimgray", font=font)
    pages.append(page)
pdf = f"{OUT}/all_pairs_print.pdf"
pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
print(f"written: {pdf}\nindex:   {OUT}/all_pairs_index.csv (pair number -> file names and values)")
try:
    from google.colab import files
    files.download(pdf)
except Exception:
    pass
