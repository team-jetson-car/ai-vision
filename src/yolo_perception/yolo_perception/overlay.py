from dataclasses import dataclass

import cv2


SIGNAL_NAMES = {
    "traffic_light_red": "RED",
    "traffic_light_yellow": "YELLOW",
    "traffic_light_green": "GREEN",
}


@dataclass(frozen=True)
class OverlayBox:
    bounds: tuple[float, float, float, float]
    name: str
    confidence: float
    distance_m: float | None

    @property
    def label(self):
        name = SIGNAL_NAMES.get(self.name, self.name.upper())
        distance = "" if self.distance_m is None else f" | {self.distance_m:.1f} m"
        return f"{name} {self.confidence:.2f}{distance}"


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def iou(a, b):
    overlap = intersection(a, b)
    union = intersection(a, a) + intersection(b, b) - overlap
    return overlap / union if union else 0.0


def select_overlay_boxes(boxes):
    visible = []
    signals = []
    for box in sorted(boxes, key=lambda item: item.confidence, reverse=True):
        if box.name in SIGNAL_NAMES:
            if any(other.name != box.name and iou(box.bounds, other.bounds) >= 0.5
                   for other in signals):
                continue
            signals.append(box)
        visible.append(box)
    return visible


def draw_overlay(frame, boxes):
    annotated = frame.copy()
    visible = select_overlay_boxes(boxes)
    height, width = annotated.shape[:2]
    occupied = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for box in visible:
        x1, y1, x2, y2 = map(round, box.bounds)
        color = {
            "RED": (65, 75, 255),
            "YELLOW": (40, 225, 255),
            "GREEN": (75, 220, 75),
        }.get(SIGNAL_NAMES.get(box.name), (255, 200, 70))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    for box in visible:
        x1, y1, x2, y2 = map(round, box.bounds)
        label = box.label
        scale = 0.5
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        if tw + 8 > width:
            scale *= max(1, width - 8) / max(1, tw)
            (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        w, h = tw + 8, th + baseline + 6
        x = min(max(x1, 0), max(0, width - w))
        candidates = []
        for offset in range(len(occupied) + 1):
            for y in (y1 - 2 - (offset + 1) * h, y2 + 2 + offset * h):
                if 0 <= y <= height - h:
                    candidates.append((x, y, x + w, y + h))
        if not candidates:
            y = min(max(0, y1), max(0, height - h))
            candidates.append((x, y, x + w, y + h))
        rect = min(candidates, key=lambda r: sum(intersection(r, old) for old in occupied))
        occupied.append(rect)
        left, top, right, bottom = rect
        cv2.rectangle(annotated, (left, top), (right, bottom), (24, 24, 24), -1)
        cv2.putText(annotated, label, (left + 4, top + th + 3), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return annotated
