"""Search Pinterest for SQUARE (1:1) chibi Avenger stickers, one search per character,
rank them by style similarity to the reference images in refs/chibi_avenger/ using the
local SigLIP model, and download the best N images for each character.

Output: downloads/chibi_avenger/<character>/chibi_<character>_XX.<ext> + report CSV.

Examples:
    python download_pinterest_chibi_avenger.py                       # all characters, 20 each
    python download_pinterest_chibi_avenger.py --characters iron_man thor --count 10
    python download_pinterest_chibi_avenger.py --list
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
REF_DIR = ROOT / "refs" / "chibi_avenger"

# key -> (display name used in queries/prompts, visual hint for the AI prompt)
CHARACTERS: Dict[str, Dict[str, str]] = {
    "iron_man": {"name": "Iron Man", "hint": "red and gold armor suit with glowing arc reactor"},
    "captain_america": {"name": "Captain America", "hint": "blue helmet with letter A and round star shield"},
    "thor": {"name": "Thor", "hint": "long blond hair, red cape and hammer Mjolnir"},
    "hulk": {"name": "Hulk", "hint": "big green muscular body and purple shorts"},
    "black_widow": {"name": "Black Widow", "hint": "red hair woman in black catsuit"},
    "hawkeye": {"name": "Hawkeye", "hint": "archer in purple and black suit with bow and arrows"},
    "spider_man": {"name": "Spider-Man", "hint": "red and blue suit with spider web pattern and mask"},
    "doctor_strange": {"name": "Doctor Strange", "hint": "sorcerer with blue robe, red cloak and goatee"},
    "black_panther": {"name": "Black Panther", "hint": "black panther suit with cat ears mask and silver details"},
    "captain_marvel": {"name": "Captain Marvel", "hint": "woman in red and blue suit with gold star"},
    "scarlet_witch": {"name": "Scarlet Witch", "hint": "woman in red outfit with red tiara and magic"},
    "ant_man": {"name": "Ant-Man", "hint": "red and black suit with round helmet"},
    "vision": {"name": "Vision", "hint": "red skin android with green and yellow cape and gem on forehead"},
    "falcon": {"name": "Falcon", "hint": "man with mechanical wings and goggles"},
    "winter_soldier": {"name": "Winter Soldier", "hint": "long dark hair man with metal arm and red star"},
    "groot": {"name": "Groot", "hint": "small cute tree creature with wooden body"},
}

QUERY_TEMPLATES = [
    "chibi {name}",
    "cute chibi {name} sticker",
    "kawaii baby {name} cartoon",
]

STYLE_POSITIVE = [
    "a cute chibi cartoon sticker of a superhero with big head, big round eyes and small body",
    "kawaii baby superhero illustration with thick outline on white or transparent background",
    "adorable chibi marvel avenger character clipart, full body, simple clean background",
]
STYLE_NEGATIVE = [
    "a real photo of a person, cosplay, or movie still",
    "a photo of a plastic toy, funko pop figure, or lego",
    "a collage, grid of many stickers, or character sheet with many characters",
    "text, typography, quote, watermark, or poster with title",
    "realistic detailed comic book art or dark gritty painting",
]


def search_square_pins(
    query: str,
    max_candidates: int,
    tolerance: float,
    min_side: int,
    pages: int = 8,
) -> List[Dict[str, Any]]:
    """Paginate the Pinterest search API and keep only (near) square pins."""
    try:
        session, api_headers, source_url = create_pinterest_session(query)
    except Exception as exc:  # network / blocked
        print(f"  ! Could not open Pinterest session for '{query}': {exc}")
        return []
    endpoint = "https://www.pinterest.com/resource/BaseSearchResource/get/"
    out: List[Dict[str, Any]] = []
    bookmarks: List[str] = []

    for _ in range(pages):
        options: Dict[str, Any] = {"query": query, "scope": "pins", "auto_correction_disabled": False}
        if bookmarks:
            options["bookmarks"] = bookmarks
        params = {"source_url": source_url, "data": json.dumps({"options": options, "context": {}})}
        try:
            resp = session.get(endpoint, headers=api_headers, params=params, timeout=20)
        except requests.RequestException:
            break
        if resp.status_code != 200:
            break
        res_resp = resp.json().get("resource_response", {})
        results = res_resp.get("data", {}).get("results", []) or []
        if not results:
            break

        for item in results:
            images = item.get("images") or {}
            orig = images.get("orig") or images.get("736x") or {}
            url, w, h = orig.get("url"), orig.get("width") or 0, orig.get("height") or 0
            if not url or min(w, h) < min_side:
                continue
            if abs(h / max(w, 1) - 1.0) > tolerance:
                continue
            out.append({"pin_id": str(item.get("id", "")), "url": url, "width": int(w), "height": int(h)})

        if len(out) >= max_candidates:
            break
        bm = res_resp.get("bookmark")
        if not bm or bm == "-end-":
            break
        bookmarks = [bm]
        time.sleep(0.35)
    return out


def to_rgb_on_white(img: Image.Image) -> Image.Image:
    """Flatten transparency onto white (transparent stickers would otherwise become black)."""
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")


def dhash(img: Image.Image, size: int = 8) -> int:
    small = np.asarray(img.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def fetch(candidate: Dict[str, Any], tolerance: float, min_side: int) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(candidate["url"], headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200 or not resp.content:
            return None
        img = Image.open(io.BytesIO(resp.content))
        img.load()
        w, h = img.size
        if min(w, h) < min_side or abs(h / max(w, 1) - 1.0) > tolerance:
            return None
        rgb = to_rgb_on_white(img)
        return {**candidate, "width": w, "height": h, "raw_bytes": resp.content,
                "src_img": img, "pil_img": rgb, "hash": dhash(rgb)}
    except Exception:
        return None


def make_square_bytes(item: Dict[str, Any]) -> (bytes, str, int):
    """Return file bytes guaranteed to be exactly 1:1 (center-crop if off by a few px)."""
    url_ext = Path(urllib.parse.urlparse(item["url"]).path).suffix.lower()
    ext = url_ext if url_ext in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    w, h = item["width"], item["height"]
    if w == h:
        return item["raw_bytes"], ext, w
    img: Image.Image = item["src_img"]
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    sq = img.crop((left, top, left + side, top + side))
    buf = io.BytesIO()
    if sq.mode in ("RGBA", "LA", "P"):
        sq.convert("RGBA").save(buf, format="PNG")
        ext = ".png"
    else:
        sq.convert("RGB").save(buf, format="JPEG", quality=95)
        ext = ".jpg"
    return buf.getvalue(), ext, side


class StyleScorer:
    def __init__(self, model_name: str, ref_paths: List[Path]):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading local AI model '{model_name}' on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

        self.style_pos = self._text(STYLE_POSITIVE).mean(0, keepdim=True)
        self.style_pos = F.normalize(self.style_pos, dim=-1)
        self.style_neg = self._text(STYLE_NEGATIVE)

        self.char_keys = list(CHARACTERS.keys())
        self.char_emb = self._text(
            [f"a cute chibi cartoon of {c['name']}, {c['hint']}" for c in CHARACTERS.values()]
        )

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

    def score(self, items: List[Dict[str, Any]], char_key: str, batch: int = 16) -> None:
        ci = self.char_keys.index(char_key)
        for s in range(0, len(items), batch):
            chunk = items[s : s + batch]
            emb = self._images([x["pil_img"] for x in chunk])
            ref_sims = emb @ self.ref_emb.T
            ref_sim = 0.5 * ref_sims.mean(-1) + 0.5 * ref_sims.max(-1).values
            style_margin = (emb @ self.style_pos.T).squeeze(-1) - (emb @ self.style_neg.T).max(-1).values
            char_sims = emb @ self.char_emb.T
            target = char_sims[:, ci]
            others = char_sims.clone()
            others[:, ci] = -1.0
            char_margin = target - others.max(-1).values
            for it, r, sm, cm, t in zip(chunk, ref_sim.tolist(), style_margin.tolist(),
                                        char_margin.tolist(), target.tolist()):
                it["ref_sim"] = round(r, 4)
                it["style_margin"] = round(sm, 4)
                it["char_sim"] = round(t, 4)
                it["char_margin"] = round(cm, 4)
                # Style similarity to the user's references is weighted highest.
                it["total_score"] = round(0.55 * r + 0.25 * sm + 0.20 * cm, 4)


def process_character(key: str, args, scorer: StyleScorer, seen_urls: set) -> int:
    info = CHARACTERS[key]
    print(f"\n=== {info['name']} ===")
    candidates: List[Dict[str, Any]] = []
    for tpl in QUERY_TEMPLATES:
        q = tpl.format(name=info["name"])
        found = search_square_pins(q, args.max_candidates, args.tolerance, args.min_side)
        new = [c for c in found if c["url"] not in seen_urls and c["url"] not in {x["url"] for x in candidates}]
        candidates.extend(new)
        print(f"  '{q}': +{len(new)} square candidates (total {len(candidates)})")

    if not candidates:
        print("  No square candidates found.")
        return 0

    with ThreadPoolExecutor(max_workers=12) as pool:
        items = [r for r in pool.map(lambda c: fetch(c, args.tolerance, args.min_side), candidates) if r]
    print(f"  Downloaded & verified 1:1: {len(items)}")
    if not items:
        return 0

    scorer.score(items, key)
    # Must look like the right character and like a chibi sticker (not photo/toy/collage).
    good = [x for x in items if x["char_margin"] > -0.005 and x["style_margin"] > -0.02]
    if len(good) < args.count:
        rest = sorted([x for x in items if x not in good], key=lambda x: x["total_score"], reverse=True)
        good += rest[: args.count - len(good)]
    good.sort(key=lambda x: x["total_score"], reverse=True)

    selected: List[Dict[str, Any]] = []
    for it in good:  # drop near-duplicates (same pin re-uploaded)
        if any(bin(it["hash"] ^ s["hash"]).count("1") <= 6 for s in selected):
            continue
        selected.append(it)
        if len(selected) >= args.count:
            break

    out_dir = args.out / key
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"chibi_{key}_*"):
        old.unlink()
    with (out_dir / "download_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["filename", "pin_id", "size", "ref_sim", "style_margin", "char_sim",
                  "char_margin", "total_score", "url"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for i, it in enumerate(selected, 1):
            data, ext, side = make_square_bytes(it)
            name = f"chibi_{key}_{i:02d}{ext}"
            (out_dir / name).write_bytes(data)
            seen_urls.add(it["url"])
            wr.writerow({"filename": name, "pin_id": it["pin_id"], "size": f"{side}x{side}",
                         **{k: it[k] for k in fields[3:8]}, "url": it["url"]})
    print(f"  Saved {len(selected)} images -> {out_dir}")
    return len(selected)


def main() -> None:
    p = argparse.ArgumentParser(description="Download 1:1 chibi Avenger images per character from Pinterest.")
    p.add_argument("--characters", nargs="*", default=None, help="Character keys (default: all). See --list.")
    p.add_argument("--list", action="store_true", help="List available character keys and exit.")
    p.add_argument("--count", type=int, default=20, help="Images to download per character.")
    p.add_argument("--out", type=Path, default=ROOT / "downloads" / "chibi_avenger")
    p.add_argument("--ref", type=Path, nargs="*", default=None, help="Style reference images.")
    p.add_argument("--model", default="google/siglip-base-patch16-384")
    p.add_argument("--max-candidates", type=int, default=120, help="Max square pins per query.")
    p.add_argument("--tolerance", type=float, default=0.03,
                   help="Allowed |h/w - 1| (images are center-cropped to exact 1:1 when saved).")
    p.add_argument("--min-side", type=int, default=300, help="Minimum width/height in px.")
    args = p.parse_args()

    if args.list:
        for k, v in CHARACTERS.items():
            print(f"{k:18s} {v['name']}")
        return

    keys = args.characters or list(CHARACTERS.keys())
    bad = [k for k in keys if k not in CHARACTERS]
    if bad:
        raise SystemExit(f"Unknown character(s): {bad}. Use --list.")

    ref_paths = args.ref or sorted(REF_DIR.glob("*.*"))
    scorer = StyleScorer(args.model, ref_paths)
    seen_urls: set = set()
    summary = {k: process_character(k, args, scorer, seen_urls) for k in keys}

    print("\n=== Summary ===")
    for k, n in summary.items():
        print(f"  {CHARACTERS[k]['name']:16s} {n:3d} images")
    print(f"Output folder: {args.out}")


if __name__ == "__main__":
    main()
