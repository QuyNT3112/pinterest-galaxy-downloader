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
]

STYLE_POSITIVE = [
    "a cute Peanuts Snoopy or Charlie Brown Christmas cartoon sticker on a clean white background",
    "Peanuts character walking in winter or Christmas outfit like Santa hat, beanie, scarf, or lights on white background",
    "clean crisp Peanuts holiday illustration clipart, single full body character, simple solid background",
]

STYLE_NEGATIVE = [
    "a real photo of a plush toy, mug, ornament, sweater, phone case, or merchandise",
    "a collage, sticker sheet with many stickers, grid of multiple characters, or comic strip panels",
    "text, quotes, typography, greeting card banner, or watermark",
    "dark busy photographic background, room interior, or outdoor real photo",
    "blurry low resolution pixelated drawing",
]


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

            for it, r, sm in zip(chunk, ref_sim.tolist(), style_margin.tolist()):
                sharp = measure_sharpness(it["pil_img"])
                res_score = min(1.0, min(it["width"], it["height"]) / 1000.0)
                it["ref_sim"] = round(r, 4)
                it["style_margin"] = round(sm, 4)
                it["sharpness"] = round(sharp, 4)
                it["res_score"] = round(res_score, 4)
                it["total_score"] = round(0.55 * r + 0.30 * sm + 0.08 * sharp + 0.07 * res_score, 4)


def run_download(args: argparse.Namespace) -> int:
    ref_paths = args.ref or sorted(REF_DIR.glob("*.*"))
    scorer = PeanutsStyleScorer(args.model, ref_paths)

    candidates: List[Dict[str, Any]] = []
    seen_urls: set = set()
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
        items = [r for r in pool.map(lambda c: fetch(c, args.tolerance, args.min_side), candidates) if r]
    print(f"Downloaded & verified 1:1 (>= {args.min_side}px): {len(items)}")
    if not items:
        return 0

    scorer.score(items)
    # Prefer positive style margin and strong reference similarity
    good = [x for x in items if x["style_margin"] > -0.015]
    if len(good) < args.count:
        rest = sorted([x for x in items if x not in good], key=lambda x: x["total_score"], reverse=True)
        good += rest[: args.count - len(good)]
    good.sort(key=lambda x: x["total_score"], reverse=True)

    selected: List[Dict[str, Any]] = []
    for it in good:
        if any(bin(it["hash"] ^ s["hash"]).count("1") <= 6 for s in selected):
            continue
        selected.append(it)
        if len(selected) >= args.count:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("peanuts_christmas_*"):
        old.unlink()

    report_path = args.out / "download_report.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "filename",
            "pin_id",
            "size",
            "ref_sim",
            "style_margin",
            "sharpness",
            "res_score",
            "total_score",
            "url",
        ]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for i, it in enumerate(selected, 1):
            data, ext, side = make_square_bytes(it)
            name = f"peanuts_christmas_{i:02d}{ext}"
            (args.out / name).write_bytes(data)
            wr.writerow(
                {
                    "filename": name,
                    "pin_id": it["pin_id"],
                    "size": f"{side}x{side}",
                    **{k: it[k] for k in fields[3:8]},
                    "url": it["url"],
                }
            )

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
    args = p.parse_args()
    run_download(args)


if __name__ == "__main__":
    main()
