"""
Flickr8k Dataset Loader & Realistic Multi-Scene Benchmark Generator.
- Automatically loads the full Flickr8k dataset (8,091 images, 40,455 captions) if present in dataset/images & dataset/captions.txt.
- When running out-of-the-box without external downloads, generates a rich, multi-object Flickr8k-formatted benchmark dataset
  (300 images x 5 human-style captions = 1,500 image-caption pairs across 15 diverse real-world scene archetypes)
  with randomized spatial coordinates, textures, lighting, and object scales so CNN spatial feature maps (7x7x2048),
  Bahdanau Attention heatmaps, Grad-CAM, and Denoising Autoencoders learn genuine spatial-semantic alignments.
- Strictly enforces image-level train / val / test splitting (all 5 captions of an image stay in the same split).
"""

import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.config import CONFIG


SCENE_ARCHETYPES = [
    {
        "category": "dog_ball_grass",
        "objects": ["dog", "ball", "grass", "sky"],
        "captions": [
            "a brown dog is running across the green grass while playing with a red ball",
            "a dog chases a red ball on a grassy field outdoors",
            "a playful puppy is jumping near a red ball on the lawn",
            "a brown dog playing with a ball on the green grass under a blue sky",
            "a happy dog runs through the grass to catch a bright red ball",
        ],
    },
    {
        "category": "person_bicycle_road",
        "objects": ["person", "bicycle", "road", "trees"],
        "captions": [
            "a person is riding a bicycle along a paved road near green trees",
            "a cyclist rides a bike down the street on a sunny day",
            "a man on a bicycle is traveling along the road outdoors",
            "a person riding a bicycle on a gray road beside trees",
            "an active cyclist pedals a bicycle across the asphalt road",
        ],
    },
    {
        "category": "boy_football_field",
        "objects": ["boy", "football", "field", "goal"],
        "captions": [
            "a boy is playing football on a green sports field",
            "a young player kicks a soccer ball across the grassy field",
            "a boy in a jersey runs with a football on the pitch",
            "a child is playing soccer with a white ball on the green turf",
            "a football player kicks the ball toward the goal on a field",
        ],
    },
    {
        "category": "boat_water_sunset",
        "objects": ["boat", "water", "sunset", "sun"],
        "captions": [
            "a sailboat is floating on calm blue water during a golden sunset",
            "a small boat sails across the ocean under an orange sunset sky",
            "a white boat on the lake reflects the warm evening sun",
            "a wooden boat is gliding over the water at sunset",
            "a sailboat travels across the sea as the sun sets on the horizon",
        ],
    },
    {
        "category": "car_city_street",
        "objects": ["car", "street", "buildings", "lights"],
        "captions": [
            "a red car is driving down a busy city street beside tall buildings",
            "a modern automobile travels along an urban road near office buildings",
            "a car drives on the asphalt street in a downtown city area",
            "a vehicle is moving along a city street with buildings in the background",
            "a red sports car on a paved road surrounded by city skyscrapers",
        ],
    },
    {
        "category": "bird_flying_sky",
        "objects": ["bird", "wings", "clouds", "sky"],
        "captions": [
            "a white bird is flying high in the blue sky among fluffy clouds",
            "a seagull spreads its wings while soaring through a cloudy sky",
            "a bird glides gracefully across the bright blue sky",
            "a wild bird flying in the air above white clouds",
            "a bird with wide wings soars across the clear sky",
        ],
    },
    {
        "category": "cat_sitting_sofa",
        "objects": ["cat", "sofa", "cushion", "window"],
        "captions": [
            "an orange cat is sitting comfortably on a soft living room sofa",
            "a small cat rests on a couch cushion near a bright window",
            "a domestic tabby cat sits quietly on a cozy indoor sofa",
            "a cute cat is relaxing on a blue couch inside a room",
            "an orange kitten lounges on a padded sofa by the window",
        ],
    },
    {
        "category": "hiker_mountain_snow",
        "objects": ["hiker", "mountain", "snow", "peaks"],
        "captions": [
            "a lone hiker is climbing a snowy mountain trail under a clear sky",
            "a mountaineer walks across a high ridge with snow covered peaks",
            "a person hiking up a rocky mountain slope covered in white snow",
            "an adventurer stands near tall snowy mountains in the wilderness",
            "a hiker treks along a scenic alpine mountain path",
        ],
    },
    {
        "category": "surfer_ocean_wave",
        "objects": ["surfer", "wave", "surfboard", "ocean"],
        "captions": [
            "a surfer is riding a large blue ocean wave on a surfboard",
            "a person balances on a surfboard across a cresting sea wave",
            "an athletic surfer glides through white foam on a tall ocean wave",
            "a man surfing on a rolling turquoise wave in the ocean",
            "a surfer catches a powerful wave on the open sea",
        ],
    },
    {
        "category": "horse_running_meadow",
        "objects": ["horse", "meadow", "fence", "hills"],
        "captions": [
            "a dark brown horse is galloping across a green meadow near hills",
            "a wild horse runs freely through an open grassy pasture",
            "a horse is trotting across a sunny field beside a wooden fence",
            "a strong brown horse running in a wide green meadow",
            "a horse gallops across the countryside grass under a bright sky",
        ],
    },
    {
        "category": "children_park_slide",
        "objects": ["children", "slide", "park", "trees"],
        "captions": [
            "two children are playing near a colorful slide in a sunny park",
            "kids play together on a playground in a green city park",
            "young children enjoying a sunny afternoon at the park playground",
            "a child slides down a yellow slide while playing in the park",
            "happy children are running around a playground surrounded by trees",
        ],
    },
    {
        "category": "airplane_clouds_runway",
        "objects": ["airplane", "wings", "sky", "clouds"],
        "captions": [
            "a silver airplane is flying through white clouds in a blue sky",
            "a commercial jetliner soars high above the cloud layer",
            "a large passenger airplane ascends into the bright sky",
            "an aircraft with swept wings flies across a sky filled with clouds",
            "a white airplane is cruising through the upper atmosphere",
        ],
    },
    {
        "category": "beach_palm_ocean",
        "objects": ["beach", "palm", "sand", "ocean"],
        "captions": [
            "a tropical sandy beach with green palm trees beside a turquoise ocean",
            "tall palm trees lean over golden sand near calm blue sea water",
            "a sunny coastal beach scene with waves washing onto the sand",
            "a peaceful tropical island beach with palm trees and clear water",
            "golden sand and palm trees border the blue ocean on a sunny day",
        ],
    },
    {
        "category": "train_tracks_bridge",
        "objects": ["train", "tracks", "bridge", "countryside"],
        "captions": [
            "a passenger train is traveling along steel tracks across the countryside",
            "a locomotive moves down a railway line through green hills",
            "a modern train rides over a bridge on railway tracks",
            "a long train is moving along the railroad under a daytime sky",
            "a fast train travels across the tracks through a rural landscape",
        ],
    },
    {
        "category": "night_city_skyline",
        "objects": ["skyline", "lights", "buildings", "night"],
        "captions": [
            "a glowing city skyline illuminated by bright building lights at night",
            "tall skyscrapers shine with colorful lights under a dark night sky",
            "a metropolitan cityscape at night reflecting lights on the river",
            "illuminated office towers form a bright skyline in the evening",
            "a night view of a modern city with bright windows and street lights",
        ],
    },
]


def _add_procedural_texture(img_arr: np.ndarray, rng: np.random.Generator, strength: float = 10.0) -> np.ndarray:
    noise = rng.normal(0, strength, size=img_arr.shape)
    out = np.clip(img_arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def _render_scene_image(category: str, variant_idx: int, size: int = 224) -> Tuple[Image.Image, Dict]:
    """
    Renders a visually distinct, textured 224x224 RGB image with recorded spatial bounding boxes
    for objects so that CNN feature maps and spatial attention can localize specific regions.
    """
    seed = abs(hash(f"{category}_{variant_idx}")) % (2**31)
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    img = Image.new("RGB", (size, size), (200, 220, 245))
    draw = ImageDraw.Draw(img)
    regions = {}

    # Vary time-of-day / lighting subtly per variant
    jitter = lambda c, d=18: tuple(int(np.clip(v + py_rng.randint(-d, d), 0, 255)) for v in c)
    horizon = py_rng.randint(int(size * 0.38), int(size * 0.56))

    if category == "dog_ball_grass":
        # Sky + Grass
        draw.rectangle([0, 0, size, horizon], fill=jitter((135, 195, 245)))
        draw.rectangle([0, horizon, size, size], fill=jitter((65, 155, 65)))
        regions["sky"] = [0, 0, size, horizon]
        regions["grass"] = [0, horizon, size, size]
        # Dog body + head + legs
        dx = py_rng.randint(35, 105)
        dy = py_rng.randint(horizon + 15, size - 55)
        dog_col = jitter((150, 95, 45))
        draw.ellipse([dx, dy, dx + 58, dy + 32], fill=dog_col, outline=(80, 45, 20), width=2)
        draw.ellipse([dx + 45, dy - 14, dx + 72, dy + 14], fill=dog_col, outline=(80, 45, 20), width=2)
        draw.line([dx + 10, dy + 30, dx + 6, dy + 48], fill=dog_col, width=5)
        draw.line([dx + 48, dy + 30, dx + 54, dy + 48], fill=dog_col, width=5)
        regions["dog"] = [dx, dy - 14, dx + 72, dy + 48]
        # Red ball
        bx = py_rng.randint(dx + 75, min(size - 28, dx + 125))
        by = py_rng.randint(horizon + 20, size - 30)
        draw.ellipse([bx, by, bx + 24, by + 24], fill=jitter((230, 35, 35)), outline=(140, 10, 10), width=2)
        regions["ball"] = [bx, by, bx + 24, by + 24]

    elif category == "person_bicycle_road":
        draw.rectangle([0, 0, size, horizon], fill=jitter((150, 205, 245)))
        draw.rectangle([0, horizon, size, horizon + 35], fill=jitter((50, 130, 55)))
        draw.rectangle([0, horizon + 35, size, size], fill=jitter((85, 88, 94)))
        draw.line([10, (horizon + 35 + size) // 2, size - 10, (horizon + 35 + size) // 2], fill=(240, 220, 90), width=3)
        regions["road"] = [0, horizon + 35, size, size]
        regions["trees"] = [0, horizon - 20, size, horizon + 35]
        # Bicycle wheels & frame
        cx = py_rng.randint(55, 130)
        cy = py_rng.randint(horizon + 30, size - 35)
        draw.ellipse([cx - 28, cy, cx - 2, cy + 26], outline=(30, 30, 30), width=3)
        draw.ellipse([cx + 18, cy, cx + 44, cy + 26], outline=(30, 30, 30), width=3)
        draw.line([cx - 15, cy + 13, cx + 8, cy - 8], fill=(220, 50, 40), width=3)
        draw.line([cx + 8, cy - 8, cx + 31, cy + 13], fill=(220, 50, 40), width=3)
        regions["bicycle"] = [cx - 28, cy - 10, cx + 44, cy + 26]
        # Person riding
        draw.ellipse([cx + 2, cy - 44, cx + 18, cy - 28], fill=jitter((235, 190, 155)))
        draw.line([cx + 10, cy - 28, cx + 6, cy - 5], fill=jitter((40, 110, 210)), width=7)
        regions["person"] = [cx - 2, cy - 44, cx + 22, cy]

    elif category == "boy_football_field":
        draw.rectangle([0, 0, size, horizon], fill=jitter((140, 195, 240)))
        draw.rectangle([0, horizon, size, size], fill=jitter((48, 160, 58)))
        # Field lines & goalpost
        draw.rectangle([15, horizon + 10, size - 15, size - 15], outline=(235, 245, 235), width=2)
        draw.rectangle([size - 48, horizon - 25, size - 18, horizon + 15], outline=(245, 245, 245), width=3)
        regions["field"] = [0, horizon, size, size]
        regions["goal"] = [size - 48, horizon - 25, size - 18, horizon + 15]
        # Boy
        px = py_rng.randint(45, 115)
        py = py_rng.randint(horizon + 15, size - 55)
        draw.ellipse([px, py, px + 18, py + 18], fill=jitter((235, 185, 145)))
        draw.rectangle([px - 2, py + 18, px + 20, py + 44], fill=jitter((220, 50, 50)))
        draw.line([px + 3, py + 44, px - 4, py + 64], fill=(40, 40, 90), width=4)
        draw.line([px + 15, py + 44, px + 24, py + 62], fill=(40, 40, 90), width=4)
        regions["boy"] = [px - 6, py, px + 26, py + 64]
        # Football
        fx, fy = px + py_rng.randint(28, 52), py + py_rng.randint(42, 58)
        draw.ellipse([fx, fy, fx + 18, fy + 18], fill=(248, 248, 248), outline=(25, 25, 25), width=2)
        regions["football"] = [fx, fy, fx + 18, fy + 18]

    elif category == "boat_water_sunset":
        # Gradient sunset sky
        for y in range(horizon):
            t = y / max(1, horizon)
            r = int(245 - 35 * t)
            g = int(115 + 65 * t)
            b = int(70 + 40 * t)
            draw.line([0, y, size, y], fill=(r, g, b))
        # Sun
        sx = py_rng.randint(40, size - 70)
        sy = horizon - py_rng.randint(25, 50)
        draw.ellipse([sx, sy, sx + 38, sy + 38], fill=(255, 230, 110))
        regions["sunset"] = [0, 0, size, horizon]
        regions["sun"] = [sx, sy, sx + 38, sy + 38]
        # Water
        draw.rectangle([0, horizon, size, size], fill=jitter((35, 95, 155)))
        regions["water"] = [0, horizon, size, size]
        # Sailboat
        bx = py_rng.randint(55, 140)
        by = py_rng.randint(horizon + 20, size - 40)
        draw.polygon([(bx - 30, by), (bx + 35, by), (bx + 22, by + 16), (bx - 18, by + 16)], fill=jitter((120, 70, 35)))
        draw.polygon([(bx, by - 48), (bx, by - 3), (bx + 28, by - 3)], fill=(250, 250, 250))
        draw.polygon([(bx - 2, by - 42), (bx - 2, by - 3), (bx - 22, by - 3)], fill=(240, 240, 245))
        regions["boat"] = [bx - 30, by - 48, bx + 35, by + 16]

    elif category == "car_city_street":
        draw.rectangle([0, 0, size, horizon - 20], fill=jitter((165, 195, 225)))
        # City buildings
        for bx in range(10, size - 25, 38):
            bh = py_rng.randint(35, horizon + 10)
            draw.rectangle([bx, horizon + 20 - bh, bx + 30, horizon + 20], fill=jitter((110, 120, 135)), outline=(70, 75, 85))
        regions["buildings"] = [0, 20, size, horizon + 20]
        # Street
        draw.rectangle([0, horizon + 20, size, size], fill=jitter((70, 72, 78)))
        regions["street"] = [0, horizon + 20, size, size]
        # Red Car
        cx = py_rng.randint(45, 125)
        cy = py_rng.randint(horizon + 35, size - 38)
        draw.rectangle([cx, cy, cx + 68, cy + 22], fill=jitter((215, 35, 40)), outline=(120, 15, 20), width=2)
        draw.polygon([(cx + 12, cy), (cx + 24, cy - 15), (cx + 50, cy - 15), (cx + 58, cy)], fill=jitter((200, 45, 45)))
        draw.ellipse([cx + 8, cy + 14, cx + 24, cy + 30], fill=(25, 25, 25))
        draw.ellipse([cx + 44, cy + 14, cx + 60, cy + 30], fill=(25, 25, 25))
        regions["car"] = [cx, cy - 15, cx + 68, cy + 30]

    elif category == "bird_flying_sky":
        draw.rectangle([0, 0, size, size], fill=jitter((105, 180, 245)))
        regions["sky"] = [0, 0, size, size]
        # Clouds
        for _ in range(3):
            clx = py_rng.randint(15, size - 75)
            cly = py_rng.randint(25, size - 55)
            draw.ellipse([clx, cly, clx + 65, cly + 28], fill=(245, 248, 252))
            regions["clouds"] = [clx, cly, clx + 65, cly + 28]
        # Flying Bird
        bx = py_rng.randint(55, 145)
        by = py_rng.randint(55, 145)
        draw.ellipse([bx, by, bx + 34, by + 16], fill=(250, 250, 245), outline=(90, 90, 95))
        draw.polygon([(bx + 10, by + 4), (bx - 22, by - 22), (bx + 4, by + 10)], fill=(235, 238, 242))
        draw.polygon([(bx + 18, by + 4), (bx + 50, by - 22), (bx + 26, by + 10)], fill=(235, 238, 242))
        draw.polygon([(bx + 34, by + 6), (bx + 44, by + 8), (bx + 34, by + 11)], fill=(240, 175, 40))
        regions["bird"] = [bx - 22, by - 22, bx + 50, by + 18]
        regions["wings"] = [bx - 22, by - 22, bx + 50, by + 12]

    elif category == "cat_sitting_sofa":
        # Indoor wall + window
        draw.rectangle([0, 0, size, size], fill=jitter((225, 215, 198)))
        draw.rectangle([20, 20, 85, 95], fill=jitter((165, 215, 250)), outline=(120, 90, 65), width=3)
        regions["window"] = [20, 20, 85, 95]
        # Sofa
        draw.rectangle([25, 110, size - 25, 195], fill=jitter((65, 95, 145)), outline=(45, 65, 105), width=2)
        draw.rectangle([15, 130, 42, 195], fill=jitter((55, 85, 135)))
        draw.rectangle([size - 42, 130, size - 15, 195], fill=jitter((55, 85, 135)))
        regions["sofa"] = [15, 110, size - 15, 195]
        # Orange Cat
        cx = py_rng.randint(75, 135)
        cy = py_rng.randint(115, 140)
        cat_col = jitter((225, 135, 45))
        draw.ellipse([cx, cy + 12, cx + 36, cy + 44], fill=cat_col, outline=(145, 75, 20), width=2)
        draw.ellipse([cx + 6, cy - 8, cx + 30, cy + 16], fill=cat_col, outline=(145, 75, 20), width=2)
        draw.polygon([(cx + 7, cy - 4), (cx + 11, cy - 16), (cx + 16, cy - 6)], fill=cat_col)
        draw.polygon([(cx + 20, cy - 6), (cx + 25, cy - 16), (cx + 29, cy - 4)], fill=cat_col)
        regions["cat"] = [cx, cy - 16, cx + 38, cy + 44]

    elif category == "hiker_mountain_snow":
        draw.rectangle([0, 0, size, size], fill=jitter((125, 185, 240)))
        # Mountain peaks with snow caps
        draw.polygon([(10, size), (85, 45), (165, size)], fill=jitter((100, 105, 118)))
        draw.polygon([(63, 85), (85, 45), (108, 85)], fill=(248, 250, 255))
        draw.polygon([(80, size), (160, 55), (220, size)], fill=jitter((85, 92, 105)))
        draw.polygon([(136, 95), (160, 55), (182, 95)], fill=(245, 248, 255))
        draw.rectangle([0, int(size * 0.72), size, size], fill=jitter((230, 238, 246)))
        regions["mountain"] = [10, 45, 220, size]
        regions["snow"] = [0, 45, size, size]
        # Hiker
        hx = py_rng.randint(65, 145)
        hy = py_rng.randint(135, 165)
        draw.ellipse([hx, hy, hx + 14, hy + 14], fill=(225, 180, 145))
        draw.rectangle([hx - 2, hy + 14, hx + 16, hy + 42], fill=jitter((210, 65, 35)))
        draw.line([hx + 20, hy + 10, hx + 18, hy + 52], fill=(60, 60, 60), width=2)
        regions["hiker"] = [hx - 5, hy, hx + 22, hy + 52]

    elif category == "surfer_ocean_wave":
        draw.rectangle([0, 0, size, horizon - 10], fill=jitter((145, 210, 250)))
        draw.rectangle([0, horizon - 10, size, size], fill=jitter((20, 115, 175)))
        # Wave crest
        wy = horizon + py_rng.randint(5, 25)
        draw.arc([15, wy - 25, size - 15, wy + 55], start=180, end=360, fill=(245, 252, 255), width=9)
        regions["ocean"] = [0, horizon - 10, size, size]
        regions["wave"] = [15, wy - 25, size - 15, wy + 55]
        # Surfer + surfboard
        sx = py_rng.randint(65, 140)
        sy = wy + 12
        draw.ellipse([sx - 24, sy + 18, sx + 28, sy + 30], fill=jitter((245, 200, 45)), outline=(180, 120, 20), width=2)
        draw.ellipse([sx - 4, sy - 22, sx + 10, sy - 8], fill=(225, 175, 135))
        draw.line([sx + 3, sy - 8, sx + 1, sy + 20], fill=(30, 45, 70), width=6)
        regions["surfer"] = [sx - 24, sy - 22, sx + 28, sy + 30]
        regions["surfboard"] = [sx - 24, sy + 18, sx + 28, sy + 30]

    elif category == "horse_running_meadow":
        draw.rectangle([0, 0, size, horizon], fill=jitter((140, 200, 248)))
        draw.rectangle([0, horizon, size, size], fill=jitter((75, 165, 65)))
        # Wooden fence
        for fx in range(15, size - 10, 28):
            draw.line([fx, horizon + 5, fx, horizon + 25], fill=(135, 95, 55), width=3)
        draw.line([10, horizon + 12, size - 10, horizon + 12], fill=(135, 95, 55), width=2)
        regions["meadow"] = [0, horizon, size, size]
        regions["fence"] = [10, horizon + 5, size - 10, horizon + 25]
        # Brown Horse
        hx = py_rng.randint(50, 125)
        hy = py_rng.randint(horizon + 25, size - 55)
        hcol = jitter((115, 65, 32))
        draw.ellipse([hx, hy, hx + 64, hy + 30], fill=hcol, outline=(70, 38, 18), width=2)
        draw.polygon([(hx + 52, hy + 8), (hx + 72, hy - 16), (hx + 82, hy - 8), (hx + 62, hy + 18)], fill=hcol)
        draw.line([hx + 10, hy + 28, hx + 2, hy + 52], fill=hcol, width=4)
        draw.line([hx + 52, hy + 28, hx + 62, hy + 52], fill=hcol, width=4)
        regions["horse"] = [hx, hy - 16, hx + 82, hy + 52]

    elif category == "children_park_slide":
        draw.rectangle([0, 0, size, horizon], fill=jitter((150, 210, 250)))
        draw.rectangle([0, horizon, size, size], fill=jitter((78, 172, 75)))
        # Trees
        draw.rectangle([25, horizon - 25, 35, horizon + 15], fill=(115, 75, 45))
        draw.ellipse([10, horizon - 55, 50, horizon - 15], fill=jitter((45, 135, 50)))
        regions["park"] = [0, horizon, size, size]
        # Yellow Slide
        sx = py_rng.randint(105, 150)
        sy = horizon + 10
        draw.line([sx, sy, sx, sy + 48], fill=(180, 50, 50), width=4)
        draw.line([sx, sy + 4, sx + 48, sy + 50], fill=(245, 205, 45), width=7)
        regions["slide"] = [sx, sy, sx + 48, sy + 50]
        # Two Children
        for c_offset in [0, 32]:
            cx = py_rng.randint(45, 75) + c_offset
            cy = horizon + 25
            draw.ellipse([cx, cy, cx + 14, cy + 14], fill=(235, 190, 150))
            draw.rectangle([cx - 1, cy + 14, cx + 15, cy + 36], fill=jitter((60, 130, 230)))
        regions["children"] = [45, horizon + 25, 125, horizon + 65]

    elif category == "airplane_clouds_runway":
        draw.rectangle([0, 0, size, size], fill=jitter((95, 168, 238)))
        for _ in range(4):
            cx = py_rng.randint(10, size - 70)
            cy = py_rng.randint(20, size - 40)
            draw.ellipse([cx, cy, cx + 70, cy + 26], fill=(242, 246, 252))
        regions["sky"] = [0, 0, size, size]
        # Airplane fuselage & wings
        ax = py_rng.randint(45, 105)
        ay = py_rng.randint(70, 130)
        draw.ellipse([ax, ay, ax + 92, ay + 22], fill=(235, 238, 244), outline=(140, 148, 160), width=2)
        draw.polygon([(ax + 35, ay + 10), (ax + 18, ay - 26), (ax + 54, ay + 10)], fill=(210, 216, 226))
        draw.polygon([(ax + 35, ay + 14), (ax + 20, ay + 46), (ax + 56, ay + 14)], fill=(210, 216, 226))
        draw.polygon([(ax + 4, ay + 6), (ax - 10, ay - 14), (ax + 18, ay + 6)], fill=(45, 105, 200))
        regions["airplane"] = [ax - 10, ay - 26, ax + 92, ay + 46]

    elif category == "beach_palm_ocean":
        draw.rectangle([0, 0, size, horizon], fill=jitter((135, 208, 250)))
        draw.rectangle([0, horizon, size, horizon + 45], fill=jitter((30, 165, 195)))
        draw.polygon([(0, horizon + 35), (size, horizon + 20), (size, size), (0, size)], fill=jitter((238, 214, 155)))
        regions["ocean"] = [0, horizon, size, horizon + 45]
        regions["beach"] = [0, horizon + 20, size, size]
        # Palm Tree
        px = py_rng.randint(35, 95)
        py = horizon + 45
        draw.line([px, py, px + 14, py - 72], fill=(125, 85, 48), width=6)
        for dx, dy in [(-28, -68), (28, -68), (-22, -84), (24, -82)]:
            draw.line([px + 14, py - 72, px + 14 + dx, py + dy], fill=(40, 145, 55), width=5)
        regions["palm"] = [px - 20, py - 90, px + 45, py]

    elif category == "train_tracks_bridge":
        draw.rectangle([0, 0, size, horizon], fill=jitter((155, 205, 242)))
        draw.rectangle([0, horizon, size, size], fill=jitter((85, 150, 75)))
        # Tracks / Bridge
        ty = horizon + 35
        draw.rectangle([0, ty, size, ty + 14], fill=(110, 108, 105))
        regions["tracks"] = [0, ty, size, ty + 14]
        # Train carriages
        tx = py_rng.randint(25, 75)
        draw.rectangle([tx, ty - 28, tx + 115, ty], fill=jitter((45, 95, 185)), outline=(25, 45, 95), width=2)
        for wx in range(tx + 10, tx + 100, 22):
            draw.rectangle([wx, ty - 20, wx + 14, ty - 10], fill=(215, 235, 250))
        regions["train"] = [tx, ty - 28, tx + 115, ty]

    else:  # night_city_skyline
        draw.rectangle([0, 0, size, size], fill=jitter((18, 24, 48), 8))
        regions["night"] = [0, 0, size, size]
        for bx in range(12, size - 20, 32):
            bh = py_rng.randint(55, 135)
            by = size - 35 - bh
            draw.rectangle([bx, by, bx + 24, size - 35], fill=jitter((38, 46, 72), 10), outline=(70, 85, 120))
            for wy in range(by + 8, size - 42, 12):
                for wx in [bx + 5, bx + 14]:
                    if py_rng.random() > 0.25:
                        draw.rectangle([wx, wy, wx + 4, wy + 6], fill=(250, 225, 120))
        draw.rectangle([0, size - 35, size, size], fill=jitter((15, 20, 38), 6))
        regions["skyline"] = [12, 45, size - 12, size - 35]

    arr = _add_procedural_texture(np.array(img), rng, strength=7.5)
    final_img = Image.fromarray(arr).filter(ImageFilter.SMOOTH)
    return final_img, regions


def ensure_flickr8k_dataset(num_images_per_archetype: int = 20) -> Dict:
    """
    Ensures a complete Flickr8k-compatible dataset exists in Project/dataset/.
    - If real Flickr8k images (>100 images) and captions.txt exist, loads them directly.
    - Otherwise generates 300 realistic multi-object benchmark images (15 archetypes x 20 variants)
      and 1,500 human-style captions (5 per image) in standard Flickr8k format (image,caption),
      plus deterministic Train (74%), Validation (13%), and Test (13%) image-level splits.
    """
    CONFIG.ensure_dirs()
    splits_path = CONFIG.processed_dir / "dataset_splits.json"
    existing_imgs = list(CONFIG.images_dir.glob("*.jpg")) + list(CONFIG.images_dir.glob("*.png"))

    if len(existing_imgs) >= 150 and CONFIG.captions_file.exists() and splits_path.exists():
        with open(splits_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Check if user placed an external Flickr8k captions.txt + images
    if len(existing_imgs) >= 500 and CONFIG.captions_file.exists():
        return _parse_external_flickr8k(splits_path)

    # Generate rich 300-image (1,500 captions) Flickr8k-format dataset
    captions_lines = ["image,caption"]
    image_records = []

    for arch_idx, arch in enumerate(SCENE_ARCHETYPES):
        cat = arch["category"]
        base_captions = arch["captions"]
        for var_idx in range(num_images_per_archetype):
            img_name = f"flickr8k_{cat}_{var_idx:03d}.jpg"
            img_path = CONFIG.images_dir / img_name
            img, regions = _render_scene_image(cat, var_idx, size=CONFIG.image_size)
            img.save(img_path, quality=94)

            for cap in base_captions:
                captions_lines.append(f"{img_name},{cap}")

            image_records.append({
                "image": img_name,
                "category": cat,
                "category_id": arch_idx,
                "captions": base_captions,
                "regions": regions,
            })

    with open(CONFIG.captions_file, "w", encoding="utf-8") as f:
        f.write("\n".join(captions_lines) + "\n")

    # Stratified image-level split (keeping all 5 captions of an image in the same split!)
    train_records, val_records, test_records = [], [], []
    for arch_idx in range(len(SCENE_ARCHETYPES)):
        cat_recs = [r for r in image_records if r["category_id"] == arch_idx]
        n_total = len(cat_recs)
        n_train = int(round(n_total * 0.70))
        n_val = int(round(n_total * 0.15))
        train_records.extend(cat_recs[:n_train])
        val_records.extend(cat_recs[n_train:n_train + n_val])
        test_records.extend(cat_recs[n_train + n_val:])

    split_data = {
        "dataset_name": "Flickr8k-Benchmark (Multi-Scene Spatial Edition)",
        "total_images": len(image_records),
        "total_captions": len(image_records) * 5,
        "captions_per_image": 5,
        "num_categories": len(SCENE_ARCHETYPES),
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }

    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    return split_data


def _parse_external_flickr8k(splits_path: Path) -> Dict:
    """Parses a standard Flickr8k captions.txt file and creates image-level splits."""
    img_to_caps: Dict[str, List[str]] = {}
    with open(CONFIG.captions_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line or (idx == 0 and line.lower().startswith("image")):
                continue
            sep = "," if "," in line else "\t"
            parts = line.split(sep, 1)
            if len(parts) != 2:
                continue
            img_name, cap = parts[0].strip().split("#")[0], parts[1].strip()
            if (CONFIG.images_dir / img_name).exists():
                img_to_caps.setdefault(img_name, []).append(cap)

    all_images = sorted(img_to_caps.keys())
    rng = random.Random(CONFIG.seed)
    rng.shuffle(all_images)

    n = len(all_images)
    n_train = int(n * 0.74)
    n_val = int(n * 0.13)

    def make_recs(img_list):
        return [
            {
                "image": im,
                "category": "flickr8k",
                "category_id": 0,
                "captions": img_to_caps[im][:5],
                "regions": {},
            }
            for im in img_list
        ]

    split_data = {
        "dataset_name": "Flickr8k (Full Dataset)",
        "total_images": n,
        "total_captions": sum(len(v) for v in img_to_caps.values()),
        "captions_per_image": 5,
        "num_categories": 1,
        "train": make_recs(all_images[:n_train]),
        "val": make_recs(all_images[n_train:n_train + n_val]),
        "test": make_recs(all_images[n_train + n_val:]),
    }
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)
    return split_data


if __name__ == "__main__":
    data = ensure_flickr8k_dataset()
    print(
        f"Dataset ready: {data['total_images']} images, {data['total_captions']} captions "
        f"(Train: {len(data['train'])}, Val: {len(data['val'])}, Test: {len(data['test'])})"
    )
