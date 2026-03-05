import cv2
import numpy as np
from skimage.morphology import skeletonize
from math import acos, degrees

def load_polygon(txt_path, w, h):
    with open(txt_path) as f:
        data = f.readline().strip().split()
    pts = np.array(data[1:], dtype=np.float32).reshape(-1, 2)
    pts[:, 0] *= w
    pts[:, 1] *= h
    return pts.astype(np.int32)

def angle(p1, p2, p3):
    v1 = p1 - p2
    v2 = p3 - p2
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-6)
    return degrees(acos(np.clip(cosang, -1, 1)))

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

image = cv2.imread("test/1rgb_0000.jpg")
h, w = image.shape[:2]

poly = load_polygon("test/1rgb_0000.txt", w, h)

mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [poly], 255)

skeleton = skeletonize(mask // 255).astype(np.uint8)
ys, xs = np.where(skeleton > 0)
points = np.column_stack([xs, ys])

output = image.copy()
candidates = []

for i in range(5, len(points) - 5):
    p1, p2, p3 = points[i-5], points[i], points[i+5]
    ang = angle(p1, p2, p3)

    if ang < 90:
        print(ang)
        x, y = int(p2[0]), int(p2[1])
        box = [x-30, y-30, x+30, y+30]
        candidates.append((box, ang))

final_boxes = []

while candidates:
    base_box, base_ang = candidates.pop(0)
    overlaps = [(base_box, base_ang)]
    remaining = []

    for box, ang in candidates:
        if iou(base_box, box) > 0:
            overlaps.append((box, ang))
        else:
            remaining.append((box, ang))

    best_box, best_ang = min(overlaps, key=lambda x: x[1])
    final_boxes.append((best_box, best_ang))
    candidates = remaining

for box, ang in final_boxes:
    x1, y1, x2, y2 = box
    cv2.rectangle(output, (x1, y1), (x2, y2), (0,0,255), 2)
    cv2.putText(output, f"{ang:.2f}", (x1, y1-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

cv2.imwrite("result3.png", output)
print("Saved: kinking_defect_result.png")
