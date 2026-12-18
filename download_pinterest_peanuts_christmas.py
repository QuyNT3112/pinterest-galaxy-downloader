"""Search Pinterest for sharp SQUARE (1:1) Peanuts / Snoopy Christmas & winter character
stickers/illustrations, rank them by style similarity to refs/peanuts_christmas/ using
local SigLIP + sharpness/resolution scoring, and download the best N images.

Output: downloads/peanuts_christmas/peanuts_christmas_XX.<ext> + download_report.csv.

Examples:
    python download_pinterest_peanuts_christmas.py
    python download_pinterest_peanuts_christmas.py --count 20 --min-side 500
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor

from download_pinterest_chibi_avenger import (
    dhash,
    fetch,
    make_square_bytes,
    search_square_pins,
    to_rgb_on_white,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parent
REF_DIR = ROOT / "refs" / "peanuts_christmas"

QUERIES = [
    "snoopy christmas sticker",
    "snoopy christmas clipart",
    "peanuts christmas sticker",
    "snoopy santa hat cute",
    "snoopy winter outfit cute",
    "peanuts characters christmas",
    "charlie brown lucy christmas sticker",
    "snoopy christmas lights",
    "woodstock snoopy christmas",
    "snoopy christmas png",
    "charlie brown christmas santa hat",
    "lucy peanuts christmas clipart",
    "peanuts snoopy white background christmas",
    "snoopy santa png transparent",
    "charlie brown christmas png",
    "linus christmas clipart",
    "sally brown christmas clipart",
    "woodstock santa hat png",
    "peppermint patty christmas",
    "snoopy reindeer antlers png",
    "snoopy christmas scarf clipart",
    "snoopy holding candy cane",
]

STYLE_POSITIVE = [
    "a cute Peanuts Snoopy or Charlie Brown Christmas cartoon sticker on a clean white background",
    "Peanuts character walking in winter or Christmas outfit like Santa hat, beanie, scarf, or lights on white background",
    "clean crisp Peanuts holiday illustration clipart, single full body character, simple solid background",
]

STYLE_NEGATIVE = [
    "a real photo of a plush toy, mug, ornament, sweater, phone case, or merchandise",
    "a collage, sticker sheet with many stickers, grid of multiple characters, or comic strip panels",
    "multiple characters together, a crowd, or complex busy background scenery",
    "text, quotes, typography, greeting card banner, or watermark",
    "dark busy photographic background, room interior, or outdoor real photo",
    "blurry low resolution pixelated drawing",
]


SINGLE_CLASSES = [
    "a single cartoon character standing alone on a plain white background",
    "two or more cartoon characters together",
    "a cartoon scene with a christmas tree, house, snowman or many decorations",
    "a busy background with pattern, snowflakes, color fill or scenery",
]


XMAS_CLASSES = [
    "a Peanuts cartoon character wearing or holding christmas items like a santa hat, winter scarf, candy cane, stocking, gift or lights",
    "a Peanuts cartoon character in ordinary clothes with no christmas items",
    "a deer, reindeer or other animal that is not Snoopy or Woodstock",
    "a sticker with a die-cut white outline and copyright text",
]


def measure_plain_background(pil_img: Image.Image) -> Dict[str, float]:
    """border_plain: share of border pixels close to the dominant border color (white-ish);
    bg_share: share of the whole image covered by that background color (empty space)."""
    a = np.asarray(pil_img.resize((256, 256), Image.BILINEAR)).astype(np.int16)
    b = 16
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
                             a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    border_plain = float((np.abs(border - bg).sum(-1) < 45).mean())
    bg_share = float((np.abs(a.reshape(-1, 3) - bg).sum(-1) < 45).mean())
    fg = np.abs(a - bg).sum(-1) >= 45
    ys, xs = np.where(fg)
    bbox_frac = float(max(np.ptp(ys), np.ptp(xs)) / 256.0) if len(ys) else 0.0
    return {"border_plain": round(border_plain, 4), "bg_share": round(bg_share, 4),
            "bg_bright": round(float(bg.mean()), 1), "bbox_frac": round(bbox_frac, 4)}


def measure_sharpness(pil_img: Image.Image) -> float:
    """Measure line/edge crispness using Laplacian variance on a 512px-normalized grayscale image."""
    gray = np.asarray(pil_img.convert("L").resize((512, 512), Image.LANCZOS))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Typical crisp cartoon lines on white have lap_var in ~200..2500+. Normalize to [0, 1].
    return min(1.0, lap_var / 1500.0)


class PeanutsStyleScorer:
    """Rank square Peanuts Christmas candidates against reference images and style prompts."""

    def __init__(self, model_name: str, ref_paths: List[Path]):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading local AI model '{model_name}' on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

        self.style_pos = F.normalize(self._text(STYLE_POSITIVE).mean(0, keepdim=True), dim=-1)
        self.style_neg = self._text(STYLE_NEGATIVE)
        self.single_cls = self._text(SINGLE_CLASSES)
        self.xmas_cls = self._text(XMAS_CLASSES)
        self.scale = self.model.logit_scale.exp().item()

        refs = [to_rgb_on_white(Image.open(p)) for p in ref_paths if p.is_file()]
        if not refs:
            raise SystemExit(f"No reference images found in {REF_DIR}")
        self.ref_emb = self._images(refs)
        print(f"Using {len(refs)} reference image(s) for style matching.")

    @torch.no_grad()
    def _text(self, texts: List[str]) -> torch.Tensor:
        inp = self.processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_text_features(**inp), dim=-1)

    @torch.no_grad()
    def _images(self, imgs: List[Image.Image]) -> torch.Tensor:
        inp = self.processor(images=imgs, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_image_features(**inp), dim=-1)

    def score(self, items: List[Dict[str, Any]], batch: int = 16) -> None:
        for s in range(0, len(items), batch):
            chunk = items[s : s + batch]
            emb = self._images([x["pil_img"] for x in chunk])
            ref_sims = emb @ self.ref_emb.T
            ref_sim = 0.5 * ref_sims.mean(-1) + 0.5 * ref_sims.max(-1).values
            style_margin = (emb @ self.style_pos.T).squeeze(-1) - (emb @ self.style_neg.T).max(-1).values

            p_single = torch.softmax(self.scale * (emb @ self.single_cls.T), dim=-1)[:, 0]
            p_xmas = torch.softmax(self.scale * (emb @ self.xmas_cls.T), dim=-1)[:, 0]

            for it, r, sm, ps, px in zip(chunk, ref_sim.tolist(), style_margin.tolist(),
                                         p_single.tolist(), p_xmas.tolist()):
                it["p_single"] = round(ps, 4)
                it["p_xmas"] = round(px, 4)
                it.update(measure_plain_background(it["pil_img"]))
                sharp = measure_sharpness(it["pil_img"])
                res_score = min(1.0, min(it["width"], it["height"]) / 1000.0)
                it["ref_sim"] = round(r, 4)
                it["style_margin"] = round(sm, 4)
                it["sharpness"] = round(sharp, 4)
                it["res_score"] = round(res_score, 4)
                it["total_score"] = round(0.55 * r + 0.30 * sm + 0.08 * sharp + 0.07 * res_score, 4)


def cached_fetch(c: Dict[str, Any], tolerance: float, min_side: int) -> Optional[Dict[str, Any]]:
    """fetch() with an on-disk cache so re-runs with different filters don't re-download."""
    import hashlib
    import io as _io
    cache = ROOT / "downloads" / "_cache_peanuts"
    cache.mkdir(parents=True, exist_ok=True)
    fp = cache / hashlib.md5(c["url"].encode()).hexdigest()
    if not fp.is_file():
        it = fetch(c, tolerance, min_side)
        if it:
            fp.write_bytes(it["raw_bytes"])
        return it
    try:
        raw = fp.read_bytes()
        img = Image.open(_io.BytesIO(raw))
        img.load()
        w, h = img.size
        if min(w, h) < min_side or abs(h / max(w, 1) - 1.0) > tolerance:
            return None
        rgb = to_rgb_on_white(img)
        return {**c, "width": w, "height": h, "raw_bytes": raw, "src_img": img,
                "pil_img": rgb, "hash": dhash(rgb)}
    except Exception:
        return None


def run_download(args: argparse.Namespace) -> int:
    ref_paths = args.ref or sorted(REF_DIR.glob("*.*"))
    scorer = PeanutsStyleScorer(args.model, ref_paths)

    # Exclude images already downloaded in previous batches (by URL and perceptual hash)
    excl_urls: set = set()
    excl_hashes: List[int] = []
    for d in args.exclude_dir or []:
        rep = d / "download_report.csv"
        if rep.is_file():
            with rep.open(encoding="utf-8-sig") as f:
                excl_urls.update(r["url"] for r in csv.DictReader(f))
        for fp in d.glob("*_[0-9][0-9].*"):
            try:
                excl_hashes.append(dhash(to_rgb_on_white(Image.open(fp))))
            except Exception:
                pass
    if excl_urls or excl_hashes:
        print(f"Excluding {len(excl_urls)} previous URLs / {len(excl_hashes)} previous images.")

    candidates: List[Dict[str, Any]] = []
    seen_urls: set = set(excl_urls)
    for q in QUERIES:
        found = search_square_pins(q, args.max_candidates, args.tolerance, args.min_side, pages=args.pages)
        new = [c for c in found if c["url"] not in seen_urls]
        for c in new:
            seen_urls.add(c["url"])
        candidates.extend(new)
        print(f"  '{q}': +{len(new)} square candidates (total {len(candidates)})")

    if not candidates:
        print("No square candidates found.")
        return 0

    with ThreadPoolExecutor(max_workers=12) as pool:
        items = [r for r in pool.map(lambda c: cached_fetch(c, args.tolerance, args.min_side), candidates) if r]
    print(f"Downloaded & verified 1:1 (>= {args.min_side}px): {len(items)}")
    if not items:
        return 0

    items = [x for x in items if not any(bin(x["hash"] ^ h).count("1") <= 8 for h in excl_hashes)]
    print(f"After excluding previous batches: {len(items)}")

    scorer.score(items)
    if args.dump_scores:
        import pickle
        args.out.mkdir(parents=True, exist_ok=True)
        keep = ["url", "pin_id", "width", "height", "hash", "ref_sim", "style_margin", "p_single", "p_xmas",
                "border_plain", "bg_share", "bg_bright", "bbox_frac", "sharpness", "res_score", "total_score"]
        with (args.out / "_all_scores.pkl").open("wb") as f:
            pickle.dump([{k: x[k] for k in keep} for x in items], f)
    # Strict: single character + plain light background + style match
    good = [x for x in items if x["style_margin"] > -0.015
            and x["p_single"] >= args.min_single
            and x["border_plain"] >= args.min_border_plain
            and x["bg_share"] >= args.min_bg_share
            and x["bg_bright"] >= 200
            and x["bbox_frac"] >= args.min_bbox
            and x["p_xmas"] >= args.min_xmas]
    print(f"Passed single-character + plain-background check: {len(good)}")
    if len(good) < args.count:
        rest = sorted([x for x in items if x not in good], key=lambda x: x["total_score"], reverse=True)
        good += rest[: args.count - len(good)]
    good.sort(key=lambda x: x["total_score"], reverse=True)

    selected: List[Dict[str, Any]] = []
    for it in good:
        if any(bin(it["hash"] ^ s["hash"]).count("1") <= args.dup_bits for s in selected):
            continue
        selected.append(it)
        if len(selected) >= args.count:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob(f"{args.prefix}_*"):
        old.unlink()

    report_path = args.out / "download_report.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "filename",
            "pin_id",
            "size",
            "ref_sim",
            "style_margin",
            "p_single",
            "p_xmas",
            "bbox_frac",
            "border_plain",
            "bg_share",
            "sharpness",
            "res_score",
            "total_score",
            "url",
        ]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for i, it in enumerate(selected, 1):
            data, ext, side = make_square_bytes(it)
            name = f"{args.prefix}_{i:02d}{ext}"
            (args.out / name).write_bytes(data)
            wr.writerow(
                {
                    "filename": name,
                    "pin_id": it["pin_id"],
                    "size": f"{side}x{side}",
                    **{k: it[k] for k in fields[3:13]},
                    "url": it["url"],
                }
            )

    from download_pinterest_business_card import contact_sheet
    saved = [args.out / f"{args.prefix}_{i:02d}{make_square_bytes(it)[1]}" for i, it in enumerate(selected, 1)]
    contact_sheet(saved, args.out / "contact_sheet.jpg", cols=6, cell=(220, 220))
    print(f"\nSaved {len(selected)} square images -> {args.out}")
    print(f"Report: {report_path}")
    return len(selected)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download sharp 1:1 Peanuts/Snoopy Christmas sticker images from Pinterest."
    )
    p.add_argument("--count", type=int, default=20, help="Exact number of images to download (default: 20).")
    p.add_argument("--out", type=Path, default=ROOT / "downloads" / "peanuts_christmas")
    p.add_argument("--ref", type=Path, nargs="*", default=None, help="Style reference images.")
    p.add_argument("--model", default="google/siglip-base-patch16-384")
    p.add_argument("--max-candidates", type=int, default=120, help="Max square pins per query.")
    p.add_argument("--pages", type=int, default=8, help="Pinterest search pages per query.")
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.03,
        help="Allowed |h/w - 1| (images are center-cropped to exact 1:1 when saved).",
    )
    p.add_argument("--min-side", type=int, default=500, help="Minimum width/height in px (default: 500).")
    p.add_argument("--prefix", default="peanuts_christmas", help="Output filename prefix.")
    p.add_argument("--exclude-dir", type=Path, nargs="*", default=None,
                   help="Folders of previous batches to exclude (by URL in report + image hash).")
    p.add_argument("--min-single", type=float, default=0.0, help="Min AI prob. of single character.")
    p.add_argument("--min-border-plain", type=float, default=0.0, help="Min plain border share.")
    p.add_argument("--min-bg-share", type=float, default=0.0, help="Min share of empty background.")
    p.add_argument("--min-bbox", type=float, default=0.0, help="Min character bbox size (fraction of side).")
    p.add_argument("--min-xmas", type=float, default=0.0, help="Min AI prob. of Christmas outfit/item.")
    p.add_argument("--dup-bits", type=int, default=6, help="dHash Hamming distance for duplicates.")
    p.add_argument("--dump-scores", action="store_true", help="Save all candidate scores (_all_scores.pkl).")
    args = p.parse_args()
    run_download(args)


if __name__ == "__main__":
    main()
