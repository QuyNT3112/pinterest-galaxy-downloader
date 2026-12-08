"""Search Pinterest for sharp VERTICAL business card templates (flat, simple decorations:
diagonal stripes, gradient leaf header, pastel floral corner...) similar to refs/business_card/,
rank them with local SigLIP AI (reference similarity + style prompts) + OpenCV sharpness,
and download the best N images.

Output: downloads/business_card/business_card_XX.<ext> + download_report.csv + contact_sheet.jpg

Examples:
    python download_pinterest_business_card.py
    python download_pinterest_business_card.py --count 30 --min-width 700
"""

import argparse
import csv
import io
import json
import os
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor

from download_pinterest_galaxy import USER_AGENT, create_pinterest_session

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parent
REF_DIR = ROOT / "refs" / "business_card"

QUERIES = [
    "vertical business card template",
    "vertical business card design",
    "vertical business card minimalist",
    "vertical business card floral",
    "vertical business card geometric",
    "vertical business card elegant",
    "vertical business card canva template",
    "vertical business card modern simple",
    "vertical business card green leaf",
    "vertical business card purple",
    "vertical business card watercolor flower",
    "portrait business card design flat",
    "vertical business card background",
    "vertical business card background floral",
    "vertical name card background design",
    "id card background vertical",
    "vertical business card template free canva",
    "vertical business card simple design white",
    "vertical business card pastel",
    "vertical business card abstract shapes",
]

# Zero-shot classes: index 0 is the wanted class (flat single card design filling the frame).
CLASS_PROMPTS = [
    "a flat digital vertical business card template design filling the whole image, no background",
    "a realistic photo mockup of business cards on a table or surface with shadows",
    "several business cards shown together, front and back, stacked or overlapping",
    "a hand holding a card",
    "an advertisement banner with text promoting templates for sale",
    "a portrait photo of a person",
]

STYLE_POSITIVE = [
    "a flat vertical business card template design with name, position, phone, email and address placeholder text",
    "a clean portrait business card graphic with simple decorative corner shapes, diagonal stripes, leaves or flowers and lots of white space",
    "a single vertical name card digital template, flat vector design filling the whole image",
]

STYLE_NEGATIVE = [
    "a realistic photo mockup of business cards lying on a table, desk, wood or marble surface",
    "a hand holding a business card, photographed card with shadows and perspective",
    "multiple business cards, front and back side by side, stack of cards, or a collage of designs",
    "a poster, flyer, wedding invitation, menu, infographic or social media post",
    "a dark cluttered busy design with heavy pattern everywhere",
    "blurry low resolution pixelated image",
]


def search_vertical_pins(query: str, max_candidates: int, min_ratio: float, max_ratio: float,
                         min_width: int, pages: int) -> List[Dict[str, Any]]:
    session, headers, source_url = create_pinterest_session(query)
    endpoint = "https://www.pinterest.com/resource/BaseSearchResource/get/"
    out: List[Dict[str, Any]] = []
    bookmarks: List[str] = []
    for _ in range(pages):
        options: Dict[str, Any] = {"query": query, "scope": "pins", "auto_correction_disabled": False}
        if bookmarks:
            options["bookmarks"] = bookmarks
        params = {"source_url": source_url, "data": json.dumps({"options": options, "context": {}})}
        try:
            resp = session.get(endpoint, headers=headers, params=params, timeout=20)
        except requests.RequestException:
            break
        if resp.status_code != 200:
            break
        rr = resp.json().get("resource_response", {})
        results = rr.get("data", {}).get("results", [])
        if not results:
            break
        for it in results:
            img = (it.get("images") or {}).get("orig") or {}
            url, w, h = img.get("url"), img.get("width") or 0, img.get("height") or 0
            if not url or w < min_width:
                continue
            ratio = h / max(w, 1)
            if not (min_ratio <= ratio <= max_ratio):
                continue
            out.append({"pin_id": str(it.get("id", "")), "url": url, "width": w, "height": h,
                        "title": (it.get("grid_title") or it.get("title") or "")[:120]})
        if len(out) >= max_candidates:
            break
        bm = rr.get("bookmark")
        if not bm or bm == "-end-":
            break
        bookmarks = [bm]
        time.sleep(0.3)
    return out[:max_candidates]


def dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def measure_sharpness(img: Image.Image) -> float:
    """Laplacian variance on a fixed 600px-wide grayscale version (text/lines crispness)."""
    w, h = img.size
    g = np.asarray(img.convert("L").resize((600, int(600 * h / w)), Image.LANCZOS))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def measure_flatness(img: Image.Image) -> float:
    """Share of pixels covered by the 6 most common coarse colors (flat vector designs ~ high,
    photographed mockups with shadows/texture ~ low)."""
    a = np.asarray(img.resize((200, int(200 * img.height / img.width)), Image.BILINEAR)) // 24
    keys = a[..., 0].astype(np.int32) * 121 + a[..., 1].astype(np.int32) * 11 + a[..., 2]
    counts = np.sort(np.bincount(keys.ravel()))[::-1]
    return float(counts[:6].sum() / counts.sum())


CACHE_DIR = ROOT / "downloads" / "business_card" / "_cache"


def fetch(c: Dict[str, Any], min_width: int, min_ratio: float, max_ratio: float) -> Optional[Dict[str, Any]]:
    try:
        ext0 = Path(urllib.parse.urlparse(c["url"]).path).suffix.lower() or ".jpg"
        cache = CACHE_DIR / f"{c['pin_id']}{ext0}"
        if cache.is_file():
            content = cache.read_bytes()
        else:
            r = requests.get(c["url"], headers={"User-Agent": USER_AGENT}, timeout=20)
            if r.status_code != 200 or not r.content:
                return None
            content = r.content
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(content)
        img = Image.open(io.BytesIO(content))
        img.load()
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w < min_width or not (min_ratio <= h / w <= max_ratio):
            return None
        ext = Path(urllib.parse.urlparse(c["url"]).path).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            ext = ".jpg"
        return {**c, "width": w, "height": h, "ratio": round(h / w, 3), "ext": ext,
                "raw": content, "pil_img": rgb, "hash": dhash(rgb), "lap_var": measure_sharpness(rgb),
                "flatness": round(measure_flatness(rgb), 4)}
    except Exception:
        return None


class Scorer:
    def __init__(self, model_name: str, ref_paths: List[Path]):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading local AI model '{model_name}' on {self.device}...")
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.pos = self._text(STYLE_POSITIVE)
        self.neg = self._text(STYLE_NEGATIVE)
        self.cls = self._text(CLASS_PROMPTS)
        self.scale = self.model.logit_scale.exp().item()
        refs = [Image.open(p).convert("RGB") for p in ref_paths if p.is_file()]
        if not refs:
            raise SystemExit(f"No reference images in {REF_DIR}")
        self.ref = self._images(refs)
        print(f"Using {len(refs)} reference image(s).")

    @torch.no_grad()
    def _text(self, t: List[str]) -> torch.Tensor:
        x = self.proc(text=t, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_text_features(**x), dim=-1)

    @torch.no_grad()
    def _images(self, imgs: List[Image.Image]) -> torch.Tensor:
        x = self.proc(images=imgs, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_image_features(**x), dim=-1)

    def score(self, items: List[Dict[str, Any]], bs: int = 16) -> None:
        for s in range(0, len(items), bs):
            chunk = items[s:s + bs]
            e = self._images([x["pil_img"] for x in chunk])
            rs = e @ self.ref.T
            ref_sim = 0.5 * rs.mean(-1) + 0.5 * rs.max(-1).values
            pos = (e @ self.pos.T).max(-1).values
            neg = (e @ self.neg.T).max(-1).values
            p_flat = torch.softmax(self.scale * (e @ self.cls.T), dim=-1)[:, 0]
            for it, r, p, n, pf in zip(chunk, ref_sim.tolist(), pos.tolist(), neg.tolist(), p_flat.tolist()):
                it["p_flat"] = round(pf, 4)
                sharp = min(1.0, it["lap_var"] / 1200.0)
                res = min(1.0, it["width"] / 1200.0)
                it.update(ref_sim=round(r, 4), pos_sim=round(p, 4), neg_max=round(n, 4),
                          style_margin=round(p - n, 4), sharpness=round(sharp, 4), res_score=round(res, 4))
                it["total_score"] = round(0.40 * r + 0.20 * (p - n) + 0.15 * pf + 0.10 * it["flatness"]
                                          + 0.08 * sharp + 0.07 * res, 4)


def contact_sheet(paths: List[Path], out: Path, cols: int = 6, cell=(220, 380)) -> None:
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell[0] - 10, cell[1] - 10))
        x = (i % cols) * cell[0] + (cell[0] - im.width) // 2
        y = (i // cols) * cell[1] + (cell[1] - im.height) // 2
        sheet.paste(im, (x, y))
    sheet.save(out, quality=88)


def main() -> None:
    p = argparse.ArgumentParser(description="Download sharp vertical business card templates from Pinterest.")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--out", type=Path, default=ROOT / "downloads" / "business_card")
    p.add_argument("--ref", type=Path, nargs="*", default=None)
    p.add_argument("--model", default="google/siglip-base-patch16-384")
    p.add_argument("--max-candidates", type=int, default=120, help="Max vertical pins per query.")
    p.add_argument("--pages", type=int, default=8)
    p.add_argument("--min-width", type=int, default=600, help="Minimum width in px (sharpness).")
    p.add_argument("--min-ratio", type=float, default=1.35, help="Min height/width (vertical).")
    p.add_argument("--max-ratio", type=float, default=2.0, help="Max height/width.")
    p.add_argument("--min-lap", type=float, default=80.0, help="Min Laplacian variance (reject blurry).")
    p.add_argument("--min-flat-prob", type=float, default=0.5, help="Min AI probability of flat card design.")
    p.add_argument("--min-flatness", type=float, default=0.55, help="Min share of top-6 flat colors.")
    a = p.parse_args()

    scorer = Scorer(a.model, a.ref or sorted(REF_DIR.glob("*.*")))

    cands: List[Dict[str, Any]] = []
    seen = set()
    for q in QUERIES:
        found = [c for c in search_vertical_pins(q, a.max_candidates, a.min_ratio, a.max_ratio, a.min_width, a.pages)
                 if c["url"] not in seen]
        seen.update(c["url"] for c in found)
        cands += found
        print(f"  '{q}': +{len(found)} (total {len(cands)})")
    if not cands:
        print("No candidates.")
        return

    with ThreadPoolExecutor(max_workers=12) as pool:
        items = [r for r in pool.map(lambda c: fetch(c, a.min_width, a.min_ratio, a.max_ratio), cands) if r]
    items = [x for x in items if x["lap_var"] >= a.min_lap]
    print(f"Downloaded & verified vertical + sharp: {len(items)}")
    if not items:
        return

    scorer.score(items)
    ok = lambda x: x["p_flat"] >= a.min_flat_prob and x["flatness"] >= a.min_flatness
    good = sorted([x for x in items if ok(x)], key=lambda x: x["total_score"], reverse=True)
    print(f"Passed AI flat-design check: {len(good)}")
    if len(good) < a.count:
        rest = sorted([x for x in items if not ok(x)], key=lambda x: x["total_score"], reverse=True)
        good += rest[: a.count - len(good)]

    selected: List[Dict[str, Any]] = []
    for it in good:
        if any(bin(it["hash"] ^ s["hash"]).count("1") <= 8 for s in selected):
            continue
        selected.append(it)
        if len(selected) >= a.count:
            break

    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("business_card_*"):
        old.unlink()

    fields = ["filename", "pin_id", "size", "ratio", "ref_sim", "style_margin", "p_flat", "flatness",
              "sharpness", "res_score", "total_score", "title", "url"]
    saved: List[Path] = []
    with (a.out / "download_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for i, it in enumerate(selected, 1):
            name = f"business_card_{i:02d}{it['ext']}"
            (a.out / name).write_bytes(it["raw"])
            saved.append(a.out / name)
            wr.writerow({"filename": name, "pin_id": it["pin_id"], "size": f"{it['width']}x{it['height']}",
                         "ratio": it["ratio"], **{k: it[k] for k in fields[4:12]}, "url": it["url"]})
    contact_sheet(saved, a.out / "contact_sheet.jpg")
    print(f"\nSaved {len(selected)} vertical business cards -> {a.out}")


if __name__ == "__main__":
    main()
