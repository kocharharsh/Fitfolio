import time
import sys
import os
from PIL import Image
sys.path.insert(0, os.path.abspath("ml"))
from src.colors import dominant_colors
from src.background import RembgRemover

remover = RembgRemover(model_name="silueta")

test_images = [
    ("Emerald Wrap Dress", "women/01_emerald_green_silk_wrap_dress.jpg"),
    ("Terracotta Trousers", "women/04_terracotta_wide_leg_linen_trousers.jpg"),
    ("Stone Beige Trench Coat", "women/05_stone_beige_classic_trench_coat.jpg"),
    ("Camel Cashmere Overcoat", "men/07_camel_cashmere_overcoat.jpg"),
    ("Rust Orange Turtleneck", "men/17_rust_orange_cable_knit_turtleneck.jpg"),
    ("Royal Blue Silk Scarf", "women/42_royal_blue_gold_printed_silk_scarf.jpg"),
]

print("=" * 115)
print(f"{'GARMENT':<24} | {'RAW (DOMINATED)':<28} | {'HEURISTIC (LAST VER)':<28} | {'REMBG NEURAL REMOVER':<28}")
print("=" * 115)

for title, path in test_images:
    if not os.path.exists(path):
        continue
    img = Image.open(path)

    # 1. Raw
    raw = dominant_colors(img, ignore_background=False)
    raw_str = ", ".join([f"{c['name']} ({round(c['share']*100)}%)" for c in raw])

    # 2. Heuristic (last version)
    t0 = time.time()
    heur = dominant_colors(img, ignore_background=True)
    t_heur = (time.time() - t0) * 1000
    heur_str = ", ".join([f"{c['name']} ({round(c['share']*100)}%)" for c in heur])

    # 3. Rembg (neural)
    t0 = time.time()
    cutout = remover.remove(img)
    rem_cols = dominant_colors(cutout, ignore_background=False)
    t_rem = (time.time() - t0) * 1000
    rem_str = ", ".join([f"{c['name']} ({round(c['share']*100)}%)" for c in rem_cols])

    print(f"{title:<24} | {raw_str:<28} | {heur_str:<28} | {rem_str:<28}")
    print(f"   --> Latency: Heuristic = {t_heur:6.1f} ms  |  Rembg Neural = {t_rem:6.1f} ms  (Speedup: {t_rem/max(0.1, t_heur):.1f}x)")
print("=" * 115)
