import json
import cv2
import os
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import nearest_points
import matplotlib.pyplot as plt

OUTPUT_DIR = "fouling_multi_output_steps"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_annotations(json_path, image_name):
    with open(json_path, "r") as f:
        data = json.load(f)

    for item in data:
        if item["filename"].endswith(image_name):
            wire_poly = None
            part_poly = None
            for ann in item["annotations"]:
                pts = [(p["x"], p["y"]) for p in ann["coordinates"][0]]
                if ann["label"] == "wire":
                    wire_poly = Polygon(pts)
                elif ann["label"] == "part":
                    part_poly = Polygon(pts)
            return wire_poly, part_poly

    raise ValueError(f"No annotations found for {image_name}")

def draw_step(image, wire_poly, part_poly, p_wire, p_part, dist, out_path):
    img = image.copy()

    def draw_poly(poly, color):
        pts = np.array(poly.exterior.coords, np.int32)
        cv2.polylines(img, [pts], True, color, 2)

    draw_poly(wire_poly, (0,0,255))
    draw_poly(part_poly, (0,255,0))

    pw = (int(p_wire.x), int(p_wire.y))
    pp = (int(p_part.x), int(p_part.y))

    cv2.circle(img, pw, 6, (255,0,0), -1)
    cv2.circle(img, pp, 6, (255,0,0), -1)
    cv2.line(img, pw, pp, (255,0,0), 2)

    cv2.putText(img, f"Min Dist = {dist:.2f} px", (30,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imwrite(out_path, img)

def process_view(image_path, json_path, view_id):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    wire_poly, part_poly = load_annotations(json_path, os.path.basename(image_path))

    # Compute exact closest points
    p_wire, p_part = nearest_points(wire_poly, part_poly)
    min_dist = p_wire.distance(p_part)

    # Save overlay
    out_img = os.path.join(OUTPUT_DIR, f"view_{view_id}_distance.png")
    draw_step(img, wire_poly, part_poly, p_wire, p_part, min_dist, out_img)

    print(f"View {view_id} minimum distance = {min_dist:.3f} pixels")
    return min_dist, p_wire, p_part

# ---- MAIN ----

img1 = "fouling_multi_view/image1.png"
img2 = "fouling_multi_view/image2.png"
json_file = "fouling_multi_view/annotations (1).json"

d1, p1w, p1p = process_view(img1, json_file, view_id=1)
d2, p2w, p2p = process_view(img2, json_file, view_id=2)

final_distance = min(d1, d2)

print("\n==============================")
print(f"FINAL TRUE MIN DISTANCE = {final_distance:.3f} pixels")
print("==============================")

# Optional fouling check
THRESHOLD_PX = 10.0
if final_distance < THRESHOLD_PX:
    print("FOULING FOUND")
else:
    print("CLEARANCE OK")
