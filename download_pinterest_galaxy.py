"""Search Pinterest for vertical galaxy backgrounds, filter for moderate-detail clean
nebula/starry scenes using local SigLIP AI + OpenCV complexity scoring (no API key),
and download 30 random qualified wallpapers.
"""

import argparse
import csv
import io
import json
import os
import random
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoModel, AutoProcessor

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ImageFile.LOAD_TRUNCATED_IMAGES = True

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

THEMES: Dict[str, Dict[str, Any]] = {
    "galaxy": {
        "query": "background galaxy",
        "prefix": "galaxy",
        "out_subdir": "",
        "min_edge_density": 0.012,
        "positive_prompts": [
            "a clean vertical phone wallpaper of a glowing space nebula, galaxy clouds, and stars",
            "a dark starry night sky with soft cosmic nebula clouds and scattered stars",
            "minimalist deep space cosmos background with purple or blue nebula dust",
        ],
        "negative_prompts": [
            "text quotes, typography, watermark, logo, or phone lockscreen clock UI",
            "a busy cluttered collage, grid of photos, or messy dense pattern",
            "anime character, cartoon drawing, astronaut person, or sci-fi spaceship battle",
            "daytime nature landscape, city skyline, car, or human portrait",
        ],
    },
    "flower": {
        "query": "aesthetic flower wallpaper",
        "prefix": "flower",
        "out_subdir": "flower_wallpaper",
        "min_edge_density": 0.006,
        "positive_prompts": [
            "a clean vertical phone wallpaper of soft pastel flowers, cherry blossoms, or minimalist floral pattern",
            "aesthetic floral phone background with soft bokeh, gentle lighting, and clean negative space",
            "delicate macro flower photography or soft botanical illustration wallpaper",
        ],
        "negative_prompts": [
            "text quotes, typography, watermark, logo, calendar, or phone lockscreen clock UI",
            "a busy cluttered collage, grid of photos, or messy dense dark jungle",
            "human portrait, face, hands holding bouquet, wedding dress, or indoor room furniture",
            "product advertisement, perfume bottle, vase on table, or price tag",
        ],
        "default_refs": [
            Path(__file__).resolve().parent / "refs" / "flower" / f"ref_{i:02d}.jpg"
            for i in range(1, 6)
        ],
    },
    "sky_cloud": {
        "query": "pastel sky cloud aesthetic wallpaper",
        "prefix": "sky_cloud",
        "out_subdir": "sky_cloud",
        "min_edge_density": 0.0,
        "positive_prompts": [
            "a clean vertical phone wallpaper of soft pastel sky and dreamy fluffy clouds",
            "aesthetic pastel pink, blue, and purple watercolor clouds in the sky with tiny stars",
            "dreamy sunset clouds phone background with soft gradient sky",
        ],
        "negative_prompts": [
            "text quotes, typography, watermark, logo, calendar, or phone lockscreen clock UI",
            "a busy cluttered collage, grid of photos, or dark stormy rain clouds",
            "human portrait, airplane wing window, city street traffic, or indoor room",
            "product advertisement, cartoon meme, or screenshot with icons",
        ],
        "default_refs": [
            Path(__file__).resolve().parent / "refs" / "sky_cloud" / f"ref_{i:02d}.jpg"
            for i in range(1, 6)
        ],
    },
    "cartoon": {
        "query": "cute kawaii cartoon aesthetic phone wallpaper",
        "prefix": "cartoon",
        "out_subdir": "cartoon",
        "min_edge_density": 0.010,
        "positive_prompts": [
            "a clean vertical phone wallpaper of cute kawaii cartoon animals, kitten or bunny, in pastel sky or flower meadow",
            "soft watercolor kawaii illustration wallpaper with cute cat or bunny and clean negative space",
            "aesthetic cute pastel cartoon character phone background with clouds and stars",
        ],
        "negative_prompts": [
            "text quotes, speech bubble text, comic strip panels, watermark, logo, or phone lockscreen clock UI",
            "a busy cluttered sticker collage, grid of icons, or messy crowded scene",
            "scary monster, horror, realistic photo, human portrait, or dark violent anime battle",
            "product advertisement, calendar widget, or screenshot with app icons",
        ],
        "default_refs": [
            Path(__file__).resolve().parent / "refs" / "cartoon" / f"ref_{i:02d}.jpg"
            for i in range(1, 5)
        ],
    },
}

POSITIVE_PROMPTS = THEMES["galaxy"]["positive_prompts"]
NEGATIVE_PROMPTS = THEMES["galaxy"]["negative_prompts"]


def create_pinterest_session(query: str) -> Tuple[requests.Session, Dict[str, str], str]:
    """Initialize a Pinterest web session and extract appVersion + CSRF token."""
    session = requests.Session()
    base_headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
    }
    encoded_q = urllib.parse.quote(query)
    search_url = f"https://www.pinterest.com/search/pins/?q={encoded_q}"
    resp = session.get(search_url, headers=base_headers, timeout=20)
    resp.raise_for_status()

    app_version = "1"
    match = re.search(
        r'<script id="__PWS_DATA__" type="application/json">(.*?)</script>',
        resp.text,
    )
    if match:
        try:
            pws_data = json.loads(match.group(1))
            app_version = pws_data.get("appVersion", "1")
        except json.JSONDecodeError:
            pass

    api_headers = {
        **base_headers,
        "Accept": "application/json, text/javascript, */*, q=0.01",
        "X-Requested-With": "XMLHttpRequest",
        "X-APP-VERSION": app_version,
        "X-CSRFToken": session.cookies.get("csrftoken", ""),
        "X-Pinterest-AppState": "active",
        "X-Pinterest-PWS-Handler": "www/search/[scope].js",
        "X-Pinterest-Source-Url": f"/search/pins/?q={encoded_q}",
        "Referer": search_url,
    }
    return session, api_headers, f"/search/pins/?q={encoded_q}"


def search_vertical_pins(
    query: str,
    max_candidates: int = 220,
    min_aspect_ratio: float = 1.35,
    min_width: int = 450,
    min_height: int = 800,
) -> List[Dict[str, Any]]:
    """Paginate Pinterest search API and collect vertical pin image metadata."""
    session, api_headers, source_url = create_pinterest_session(query)
    endpoint = "https://www.pinterest.com/resource/BaseSearchResource/get/"

    candidates: List[Dict[str, Any]] = []
    seen_urls = set()
    bookmarks: List[str] = []

    for page in range(1, 20):
        options: Dict[str, Any] = {
            "query": query,
            "scope": "pins",
            "auto_correction_disabled": False,
        }
        if bookmarks:
            options["bookmarks"] = bookmarks

        payload = {"options": options, "context": {}}
        params = {"source_url": source_url, "data": json.dumps(payload)}

        resp = session.get(endpoint, headers=api_headers, params=params, timeout=20)
        if resp.status_code != 200:
            print(f"Pinterest API stopped at page {page} (HTTP {resp.status_code}).")
            break

        data = resp.json()
        res_resp = data.get("resource_response", {})
        results = res_resp.get("data", {}).get("results", [])
        if not results:
            break

        for item in results:
            images = item.get("images") or {}
            orig = images.get("orig") or images.get("736x") or {}
            url = orig.get("url")
            width = orig.get("width") or 0
            height = orig.get("height") or 0
            if not url or url in seen_urls:
                continue
            if width < min_width or height < min_height:
                continue
            if (height / max(width, 1)) < min_aspect_ratio:
                continue

            seen_urls.add(url)
            candidates.append(
                {
                    "pin_id": str(item.get("id", "")),
                    "url": url,
                    "width": int(width),
                    "height": int(height),
                    "aspect_ratio": round(height / width, 3),
                }
            )

        print(f"Page {page}: collected {len(candidates)} vertical candidates...")
        if len(candidates) >= max_candidates:
            break

        next_bookmark = res_resp.get("bookmark")
        if not next_bookmark or next_bookmark == "-end-":
            break
        bookmarks = [next_bookmark]
        time.sleep(0.35)

    return candidates[:max_candidates]


def compute_complexity_metrics(pil_img: Image.Image) -> Dict[str, float]:
    """Measure edge density and gradient magnitude to score 'moderate detail, not cluttered'."""
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    resized = cv2.resize(bgr, (384, 680), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mean = float(np.mean(np.hypot(sobelx, sobely)))

    # Reference galaxy images sit around edge_density ~ 0.055-0.066 and grad_mean ~ 30-35.
    # Penalize both overly flat images (<0.015) and overly busy/cluttered ones (>0.15).
    edge_score = float(np.exp(-((edge_density - 0.06) ** 2) / (2 * 0.045 ** 2)))
    grad_score = float(np.exp(-((grad_mean - 32.0) ** 2) / (2 * 20.0 ** 2)))
    moderate_score = 0.6 * edge_score + 0.4 * grad_score

    return {
        "edge_density": round(edge_density, 4),
        "grad_mean": round(grad_mean, 2),
        "moderate_score": round(moderate_score, 4),
    }


def fetch_candidate_image(
    candidate: Dict[str, Any],
    min_aspect_ratio: float,
    min_edge_density: float = 0.012,
) -> Optional[Dict[str, Any]]:
    """Download a candidate image into memory and compute its visual complexity metrics."""
    url = str(candidate["url"])
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        if resp.status_code != 200 or not resp.content:
            return None

        with Image.open(io.BytesIO(resp.content)) as img:
            rgb_img = img.convert("RGB")
            w, h = rgb_img.size
            if w < 450 or h < 800 or (h / max(w, 1)) < min_aspect_ratio:
                return None

            metrics = compute_complexity_metrics(rgb_img)
            # Hard filter: skip blank/flat or overly chaotic/cluttered images
            if metrics["edge_density"] < min_edge_density or metrics["edge_density"] > 0.16:
                return None
            if metrics["grad_mean"] > 68.0:
                return None

            ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
                ext = ".jpg"

            return {
                **candidate,
                "width": w,
                "height": h,
                "aspect_ratio": round(h / w, 3),
                "ext": ext,
                "raw_bytes": resp.content,
                "pil_img": rgb_img,
                **metrics,
            }
    except Exception:
        return None


def score_with_siglip(
    items: List[Dict[str, Any]],
    model_name: str,
    ref_paths: List[Path],
    positive_prompts: Optional[List[str]] = None,
    negative_prompts: Optional[List[str]] = None,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """Score images using local SigLIP model (positive vs negative prompts + optional refs)."""
    pos_prompts: List[str] = list(positive_prompts or POSITIVE_PROMPTS)
    neg_prompts: List[str] = list(negative_prompts or NEGATIVE_PROMPTS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading local AI model '{model_name}' on {device}...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    with torch.no_grad():
        pos_inputs = processor(
            text=pos_prompts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
        pos_emb = F.normalize(model.get_text_features(**pos_inputs), dim=-1)
        pos_vec = F.normalize(pos_emb.mean(dim=0, keepdim=True), dim=-1)

        neg_inputs = processor(
            text=neg_prompts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)
        neg_emb = F.normalize(model.get_text_features(**neg_inputs), dim=-1)

        ref_emb = None
        valid_refs = [p for p in ref_paths if p.is_file()]
        if valid_refs:
            ref_imgs = [Image.open(p).convert("RGB") for p in valid_refs]
            ref_inputs = processor(images=ref_imgs, return_tensors="pt").to(device)
            ref_emb = F.normalize(model.get_image_features(**ref_inputs), dim=-1)
            print(f"Using {len(valid_refs)} reference image(s) for style matching.")

        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            imgs = [x["pil_img"] for x in batch]
            img_inputs = processor(images=imgs, return_tensors="pt").to(device)
            img_emb = F.normalize(model.get_image_features(**img_inputs), dim=-1)

            pos_sim = (img_emb @ pos_vec.T).squeeze(-1).cpu().tolist()
            neg_max = (img_emb @ neg_emb.T).max(dim=-1).values.cpu().tolist()
            if ref_emb is not None:
                ref_sims = img_emb @ ref_emb.T
                ref_sim = (0.5 * ref_sims.mean(dim=-1) + 0.5 * ref_sims.max(dim=-1).values).cpu().tolist()
            else:
                ref_sim = [0.0] * len(batch)

            for item, ps, ns, rs in zip(batch, pos_sim, neg_max, ref_sim):
                ai_margin = ps - ns
                # Combined quality score: AI theme match + moderate-detail preference (+ ref style)
                if ref_emb is not None:
                    total_score = (
                        0.40 * ai_margin
                        + 0.35 * rs
                        + 0.25 * float(item["moderate_score"])
                    )
                else:
                    total_score = 0.60 * ai_margin + 0.40 * float(item["moderate_score"])

                item["pos_sim"] = round(float(ps), 4)
                item["neg_max"] = round(float(ns), 4)
                item["ref_sim"] = round(float(rs), 4)
                item["ai_margin"] = round(float(ai_margin), 4)
                item["total_score"] = round(float(total_score), 4)

    return items


def main(default_theme: str = "galaxy") -> None:
    parser = argparse.ArgumentParser(
        description="Search Pinterest for vertical wallpapers and download 30 moderate-detail images."
    )
    parser.add_argument(
        "--theme",
        type=str,
        choices=sorted(THEMES.keys()),
        default=default_theme,
        help="Theme preset (galaxy or flower).",
    )
    parser.add_argument("--query", type=str, default=None, help="Pinterest search query.")
    parser.add_argument("--count", type=int, default=30, help="Number of images to download.")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder for downloaded images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="google/siglip-base-patch16-384",
        help="Local Hugging Face vision-language model.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=220,
        help="Maximum vertical Pinterest pins to scan before filtering.",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=1.35,
        help="Minimum height/width aspect ratio for vertical images.",
    )
    parser.add_argument(
        "--ref",
        type=Path,
        nargs="*",
        default=None,
        help="Optional reference image path(s) to match style.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    args = parser.parse_args()

    theme_cfg = THEMES[args.theme]
    query = args.query or str(theme_cfg["query"])
    prefix = str(theme_cfg["prefix"])
    out_subdir = str(theme_cfg["out_subdir"])
    out_dir = args.out or (
        Path(__file__).resolve().parent / "downloads" / out_subdir
        if out_subdir
        else Path(__file__).resolve().parent / "downloads"
    )
    ref_paths = args.ref if args.ref is not None else list(theme_cfg.get("default_refs", []))
    min_edge_density = float(theme_cfg["min_edge_density"])

    if args.seed is not None:
        random.seed(args.seed)

    print(f"Searching Pinterest for vertical images: '{query}' (theme={args.theme})...")
    candidates = search_vertical_pins(
        query=query,
        max_candidates=args.max_candidates,
        min_aspect_ratio=args.min_ratio,
    )
    if not candidates:
        print("No vertical candidates found on Pinterest.")
        return

    print(f"Downloading & checking complexity for {len(candidates)} candidates...")
    valid_items: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [
            pool.submit(fetch_candidate_image, c, args.min_ratio, min_edge_density)
            for c in candidates
        ]
        for fut in as_completed(futures):
            res = fut.result()
            if res is not None:
                valid_items.append(res)

    print(f"Passed vertical + moderate-detail pre-filter: {len(valid_items)} images.")
    if not valid_items:
        print("No images passed the pre-filter.")
        return

    scored = score_with_siglip(
        valid_items,
        model_name=args.model,
        ref_paths=ref_paths,
        positive_prompts=theme_cfg["positive_prompts"],
        negative_prompts=theme_cfg["negative_prompts"],
    )

    # Keep images where AI agrees it matches the clean theme (not cluttered/text/off-topic)
    qualified = [x for x in scored if float(x["ai_margin"]) > 0.0 and float(x["pos_sim"]) > 0.05]
    if len(qualified) < args.count:
        qualified = sorted(scored, key=lambda x: float(x["total_score"]), reverse=True)
    else:
        # Take top pool (up to 2.5x requested count) then randomly pick `count`
        qualified.sort(key=lambda x: float(x["total_score"]), reverse=True)
        qualified = qualified[: max(args.count, int(args.count * 2.5))]

    selected = random.sample(qualified, k=min(args.count, len(qualified)))
    selected.sort(key=lambda x: float(x["total_score"]), reverse=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "download_report.csv"

    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "pin_id",
                "width",
                "height",
                "aspect_ratio",
                "edge_density",
                "grad_mean",
                "moderate_score",
                "pos_sim",
                "neg_max",
                "ref_sim",
                "total_score",
                "url",
            ],
        )
        writer.writeheader()

        for idx, item in enumerate(selected, start=1):
            filename = f"{prefix}_{idx:02d}{item['ext']}"
            out_file = out_dir / filename
            out_file.write_bytes(item["raw_bytes"])  # type: ignore[arg-type]
            writer.writerow(
                {
                    "filename": filename,
                    "pin_id": item["pin_id"],
                    "width": item["width"],
                    "height": item["height"],
                    "aspect_ratio": item["aspect_ratio"],
                    "edge_density": item["edge_density"],
                    "grad_mean": item["grad_mean"],
                    "moderate_score": item["moderate_score"],
                    "pos_sim": item["pos_sim"],
                    "neg_max": item["neg_max"],
                    "ref_sim": item["ref_sim"],
                    "total_score": item["total_score"],
                    "url": item["url"],
                }
            )

    print(f"\nDone! Downloaded {len(selected)} clean vertical {args.theme} images to: {out_dir}")
    print(f"Metadata report saved to: {report_path}")


if __name__ == "__main__":
    main()
