"""Traverse the first 3 subfolders in a parent directory (e.g. Cute_Kawaii, Flowers_Plants, Sky_Cloud),
recognize each image using local SigLIP AI (google/siglip-base-patch16-384),
assign an accurate 2-word English subject name, and export an Excel workbook in the parent directory.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

IMAGE_EXTS = {".webp", ".jpg", ".jpeg", ".png", ".bmp"}

# Rich 2-word English subject labels per folder for SigLIP zero-shot recognition.
CANDIDATE_LABELS: Dict[str, List[str]] = {
    "Cute_Kawaii": [
        "Plush Toys", "Blue Stitch", "Polar Bear", "Winter Bear", "Pool Puppies",
        "Meadow Cat", "Totoro Rain", "Black Cat", "Glowing Heart", "Lavender Cat",
        "Cloud Friends", "Dino Picnic", "Lake Bunnies", "Tree Cat", "Pastel Rainbow",
        "Twilight Bunny", "Starry Cats", "Planet Mobile", "Sunset Desk", "Kawaii Pattern",
        "Sunset Bear", "Cozy Bedroom", "Tulip Bunny", "Sunset Friends", "Moonlight Bunny",
        "Sky Sprites", "Window Cat", "Pastel Cats", "Autumn Friends", "Lake Reflection",
        "Cartoon Pattern", "Beach Bear", "Puppy Stack", "Picnic Van", "Emoji Clouds",
        "Heart Bunny", "Sanrio Friends", "Reading Girl", "Cute Hamster", "Shiba Inu",
    ],
    "Flowers_Plants": [
        "White Chrysanthemum", "Pink Cosmos", "Floating Petals", "Purple Blossom", "Green Leaves",
        "Pressed Florals", "Pastel Daisies", "Pink Sakura", "Embroidery Flowers", "Flower Shadow",
        "White Blossoms", "Blue Pansies", "Sunset Cosmos", "Floral Frame", "Tiny Daisies",
        "Pink Lilies", "Cloud Blossoms", "Sunset Meadow", "Pink Tulips", "Purple Petals",
        "Botanical Art", "White Lilies", "Sunlight Tulips", "Floral Grid", "Lace Florals",
        "Cherry Petals", "Minimalist Florals", "Shadow Roses", "Orange Poppy", "Flower Bouquet",
        "Translucent Petals", "Blue Daisies", "Purple Bouquet", "Mixed Bouquet", "Blue Daisy",
        "Yellow Sunflower", "Purple Lavender", "Monstera Leaf", "Potted Cactus", "Lotus Flower",
    ],
    "Sky_Cloud": [
        "Pastel Gradient", "Watercolor Clouds", "Starry Mist", "City Sunset", "Layered Clouds",
        "Forest Sunrise", "Twilight Clouds", "Dusk Clouds", "Butterfly Sunset", "Crescent Clouds",
        "Starry Clouds", "Doodle Sky", "Planet Clouds", "Night Clouds", "Moonlit Sky",
        "Pastel Stars", "Bear Clouds", "Rainbow Halo", "Golden Sunlight", "Blue Galaxy",
        "Peach Clouds", "Pink Horizon", "Dreamy Valley", "Moonlight Butterflies", "Sunset Sea",
        "Star Frosting", "Clear Sky", "Violet Clouds", "Blue Cumulus", "Sunbeam Clouds",
        "Starry Meadow", "Radiant Sky", "Aurora Clouds", "Evening Clouds", "Golden Hour",
    ],
}

FALLBACK_LABELS: List[str] = [
    "Cute Character", "Floral Pattern", "Pastel Clouds", "Sunset Sky", "Green Leaves",
    "Pink Flowers", "Starry Night", "Aesthetic Scene",
]


class SigLIPRecognizer:
    """Zero-shot image recognizer using local SigLIP (safetensors)."""

    def __init__(self, model_name: str = "google/siglip-base-patch16-384") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading '{model_name}' on {self.device}...")
        self.proc = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def classify_folder(
        self, files: List[Path], folder_name: str, batch_size: int = 16
    ) -> List[Tuple[str, str]]:
        labels = CANDIDATE_LABELS.get(folder_name, FALLBACK_LABELS)
        prompts = [f"a vertical wallpaper or illustration of {lbl.lower()}" for lbl in labels]
        txt_in = self.proc(
            text=prompts, padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        txt_emb = F.normalize(self.model.get_text_features(**txt_in), dim=-1)

        results: List[Tuple[str, str]] = []
        for s in range(0, len(files), batch_size):
            chunk = files[s : s + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in chunk]
            img_in = self.proc(images=imgs, return_tensors="pt").to(self.device)
            img_emb = F.normalize(self.model.get_image_features(**img_in), dim=-1)
            sims = img_emb @ txt_emb.T
            best_idxs = sims.argmax(dim=-1).tolist()
            for p, idx in zip(chunk, best_idxs):
                results.append((p.name, labels[idx]))
        return results


def export_excel(rows_by_folder: Dict[str, List[Tuple[str, str]]], out_xlsx: Path) -> None:
    wb = openpyxl.Workbook()
    default_ws = wb.active

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=11)

    def style_sheet(ws, headers: List[str], data: List[Tuple]) -> None:
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row in data:
            ws.append(list(row))
        for r in range(2, ws.max_row + 1):
            for c in range(1, len(headers) + 1):
                ws.cell(row=r, column=c).font = body_font
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = max(14, min(max_len + 4, 55))
        ws.freeze_panes = "A2"

    all_rows: List[Tuple[str, str, str]] = []
    for folder_name, items in rows_by_folder.items():
        ws = wb.create_sheet(title=folder_name[:31])
        style_sheet(ws, ["Tên ảnh", "Chủ đề ảnh (2 từ tiếng Anh)"], items)
        for img_name, theme in items:
            all_rows.append((folder_name, img_name, theme))

    ws_all = wb.create_sheet(title="All_Summary", index=0)
    style_sheet(ws_all, ["Thư mục", "Tên ảnh", "Chủ đề ảnh (2 từ tiếng Anh)"], all_rows)

    wb.remove(default_ws)
    wb.save(out_xlsx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize images in first 3 folders and export Excel.")
    parser.add_argument(
        "--parent",
        type=Path,
        default=Path(r"D:\AND-Beauty Camera 4\background\done"),
        help="Parent directory containing the target folders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Excel path (default: <parent>/image_themes.xlsx).",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    parent = args.parent
    subdirs = sorted([d for d in parent.iterdir() if d.is_dir()], key=lambda p: p.name.lower())[:3]
    print("Target folders (first 3):", [d.name for d in subdirs])

    recognizer = SigLIPRecognizer()
    rows_by_folder: Dict[str, List[Tuple[str, str]]] = {}

    for folder in subdirs:
        files = sorted([f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
        print(f"\nProcessing '{folder.name}' ({len(files)} images)...")
        rows = recognizer.classify_folder(files, folder.name, batch_size=args.batch_size)
        rows_by_folder[folder.name] = rows
        for name, theme in rows:
            print(f"  {name} -> {theme}")

    out_xlsx = args.out or (parent / "image_themes.xlsx")
    export_excel(rows_by_folder, out_xlsx)
    print(f"\nExported Excel -> {out_xlsx}")


if __name__ == "__main__":
    main()
