"""Search Pinterest for TEXT-FREE vertical backgrounds similar to refs/leaf_gradient/:
a soft color gradient header fading to white with faint palm / tropical leaf shadow texture,
clean empty space below (usable as business card / ID card background).

Ranks with local SigLIP AI (reference similarity, style prompts, zero-shot "no text" check)
+ OpenCV sharpness, then picks diverse colors (round-robin across hue buckets).

Output: downloads/leaf_gradient/leaf_bg_XX.<ext> + download_report.csv + contact_sheet.jpg

Examples:
    python download_pinterest_leaf_gradient.py
    python download_pinterest_leaf_gradient.py --count 20 --exclude 123456 789012
"""

import argparse
import colorsys
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import download_pinterest_business_card as bc

ROOT = Path(__file__).resolve().parent
REF_DIR = ROOT / "refs" / "leaf_gradient"
bc.CACHE_DIR = ROOT / "downloads" / "leaf_gradient" / "_cache"

QUERIES = [
    "palm leaf shadow gradient background",
    "tropical leaves gradient background vertical",
    "palm leaf background minimalist",
    "leaf shadow overlay background aesthetic",
    "monstera leaf background minimalist",
    "gradient background with leaves",
    "green leaf gradient background",
    "blue gradient leaf background",
    "pink leaf shadow background",
    "purple gradient tropical leaves background",
    "orange gradient palm leaves background",
    "business card background leaf",
    "id card background design leaf",
    "palm leaves silhouette gradient wallpaper",
    "botanical shadow background pastel",
    "leaf background for card design vertical",
]

STYLE_POSITIVE = [
    "a clean vertical background with a soft color gradient at the top fading to white, with faint palm leaf shadows",
    "minimal background with transparent tropical leaf silhouettes over a smooth gradient and empty white space",
    "a simple botanical leaf shadow overlay background, plain, no text, lots of copy space",
]
STYLE_NEGATIVE = [
    "a photograph of real plants, jungle, garden or forest",
    "dense busy leaf pattern covering everything, seamless wallpaper pattern",
    "a dark black background",
    "a person, animal, room interior or product photo",
    "blurry low resolution pixelated image",
]
# Index 0 = wanted. Used as zero-shot classifier to reject anything with text.
TEXT_CLASSES = [
    "a plain background image without any text, letters or words",
    "an image with text, letters, words, a name, quote, logo or watermark",
    "a business card template with name, phone number and email text",
    "a poster or flyer with typography",
]


def dominant_hue_bucket(img: Image.Image, n_bins: int = 10) -> int:
    """Hue bucket 0..n_bins-1 of colorful pixels; n_bins = neutral/gray."""
    a = np.asarray(img.resize((96, 160))).reshape(-1, 3) / 255.0
    hsv = np.array([colorsys.rgb_to_hsv(*p) for p in a[::3]])
    m = (hsv[:, 1] > 0.18) & (hsv[:, 2] > 0.25)
    if m.mean() < 0.04:
        return n_bins
    hist, _ = np.histogram(hsv[m, 0], bins=n_bins, range=(0, 1))
    return int(hist.argmax())


class Scorer(bc.Scorer):
    def __init__(self, model_name: str, ref_paths: List[Path]):
        bc.STYLE_POSITIVE, bc.STYLE_NEGATIVE, bc.CLASS_PROMPTS = STYLE_POSITIVE, STYLE_NEGATIVE, TEXT_CLASSES
        super().__init__(model_name, ref_paths)

    def score(self, items: List[Dict[str, Any]], bs: int = 16) -> None:
        for s in range(0, len(items), bs):
            chunk = items[s:s + bs]
            e = self._images([x["pil_img"] for x in chunk])
            ref_sim = (e @ self.ref.T).max(-1).values
            pos = (e @ self.pos.T).max(-1).values
            neg = (e @ self.neg.T).max(-1).values
            p_notext = torch.softmax(self.scale * (e @ self.cls.T), dim=-1)[:, 0]
            for it, r, p, n, pn in zip(chunk, ref_sim.tolist(), pos.tolist(), neg.tolist(), p_notext.tolist()):
                sharp = min(1.0, it["lap_var"] / 300.0)  # backgrounds are smooth -> lower scale
                res = min(1.0, it["width"] / 1200.0)
                it.update(ref_sim=round(r, 4), style_margin=round(p - n, 4), p_notext=round(pn, 4),
                          sharpness=round(sharp, 4), res_score=round(res, 4),
                          hue=dominant_hue_bucket(it["pil_img"]))
                it["total_score"] = round(0.40 * r + 0.30 * (p - n) + 0.15 * pn + 0.05 * sharp + 0.10 * res, 4)


def main() -> None:
    p = argparse.ArgumentParser(description="Download text-free vertical leaf-gradient backgrounds.")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--out", type=Path, default=ROOT / "downloads" / "leaf_gradient")
    p.add_argument("--model", default="google/siglip-base-patch16-384")
    p.add_argument("--max-candidates", type=int, default=100)
    p.add_argument("--pages", type=int, default=6)
    p.add_argument("--min-width", type=int, default=700)
    p.add_argument("--min-ratio", type=float, default=1.3)
    p.add_argument("--max-ratio", type=float, default=2.3)
    p.add_argument("--min-notext", type=float, default=0.6, help="Min AI probability of 'no text'.")
    p.add_argument("--per-hue", type=int, default=3, help="Max images per color bucket.")
    p.add_argument("--exclude", nargs="*", default=[], help="Pin IDs to skip (after manual review).")
    a = p.parse_args()

    scorer = Scorer(a.model, sorted(REF_DIR.glob("ref_*.*")))
    cands, seen = [], set()
    for q in QUERIES:
        found = [c for c in bc.search_vertical_pins(q, a.max_candidates, a.min_ratio, a.max_ratio,
                                                     a.min_width, a.pages)
                 if c["url"] not in seen and c["pin_id"] not in a.exclude]
        seen.update(c["url"] for c in found)
        cands += found
        print(f"  '{q}': +{len(found)} (total {len(cands)})")

    with ThreadPoolExecutor(max_workers=12) as pool:
        items = [r for r in pool.map(lambda c: bc.fetch(c, a.min_width, a.min_ratio, a.max_ratio), cands) if r]
    items = [x for x in items if x["lap_var"] >= 15]  # reject very blurry
    print(f"Verified vertical + sharp: {len(items)}")
    scorer.score(items)

    good = [x for x in items if x["p_notext"] >= a.min_notext and x["style_margin"] > 0]
    good.sort(key=lambda x: x["total_score"], reverse=True)
    good = good[: max(a.count * 4, 60)]  # quality pool, then diversify colors
    print(f"Passed no-text + style check: {len(good)}")

    buckets: Dict[int, List[Dict[str, Any]]] = {}
    for it in good:
        buckets.setdefault(it["hue"], []).append(it)
    selected: List[Dict[str, Any]] = []
    rnd = 0
    while len(selected) < a.count and rnd < a.per_hue + 5:
        for h in sorted(buckets, key=lambda h: -buckets[h][0]["total_score"] if buckets[h] else 0):
            lst = buckets[h]
            while lst:
                it = lst.pop(0)
                if any(bin(it["hash"] ^ s["hash"]).count("1") <= 10 for s in selected):
                    continue
                if rnd < a.per_hue or len(selected) < a.count:
                    selected.append(it)
                break
            if len(selected) >= a.count:
                break
        rnd += 1

    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("leaf_bg_*"):
        old.unlink()
    fields = ["filename", "pin_id", "size", "hue", "ref_sim", "style_margin", "p_notext",
              "sharpness", "res_score", "total_score", "title", "url"]
    saved = []
    with (a.out / "download_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for i, it in enumerate(selected, 1):
            name = f"leaf_bg_{i:02d}{it['ext']}"
            (a.out / name).write_bytes(it["raw"])
            saved.append(a.out / name)
            wr.writerow({"filename": name, "pin_id": it["pin_id"], "size": f"{it['width']}x{it['height']}",
                         **{k: it[k] for k in fields[3:11]}, "url": it["url"]})
    bc.contact_sheet(saved, a.out / "contact_sheet.jpg", cols=5)
    print(f"\nSaved {len(selected)} backgrounds -> {a.out}")


if __name__ == "__main__":
    main()
