
import csv
import os
from collections import Counter, deque

import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "resources/videos/restaurant_demo.mp4"
OUTPUT_PATH = "outputs/output.mp4"
SHOW = True
MODEL = "yolo26n-post.pt"
CONF = 0.25
OCCUPY_SEC = 2.0
FREE_SEC = 3.0
WINDOW_SEC = 2.0
STILL_SEC = 1.0
MOVE_PX = 60
IMGSZ = 960
CSV_PATH = "visits.csv"

TABLES = {
    "T1": [(82,383),(286,406),(230,710),(9,682),(81,384)],
    "T2": [(251,10),(423,8),(343,367),(133,283),(249,7)],
    "T3": [(495,18),(660,9),(634,319),(478,307),(496,20)],
    "T4": [(729,7),(852,3),(836,339),(723,331),(729,5)],
    "T5": [(952,20),(1091,14),(1089,336),(947,348),(951,19)],
    "T6": [(471,325),(760,342),(750,525),(450,503),(471,325)],
    "T7": [(445,515),(772,539),(758,711),(459,704),(444,513)],
    "T8": [(945,363),(1240,342),(1247,482),(969,522),(940,361)],
    "T9": [(950,549),(1249,544),(1265,714),(968,710),(946,548)],
}

L_SH, R_SH = 5,6
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11,12,13,14,15,16


def seated_vote(box, kpts, kconf, min_conf=0.4):
    """
    One-frame vote: True = seated, False = standing/walking, None = unknown.

    Best signal (measured on the demo clip): thigh length (hip->knee, vertical)
    divided by torso length (shoulder->hip).
        seated ~ 0.0 - 0.25     standing / walking ~ 0.6 - 0.9
    Bounding-box aspect ratio is NOT reliable from a high camera (seated people are ~2.0 tall), so it is only a fallback when no knees are visible.
    """

    def ymean(ids):
        ys = [kpts[i][1] for i in ids if kconf[i] > min_conf]
        return float(np.mean(ys)) if ys else None

    sh, hip = ymean((L_SH, R_SH)), ymean((L_HIP, R_HIP))
    knee, ank = ymean((L_KNEE, R_KNEE)), ymean((L_ANKLE, R_ANKLE))

    if sh is not None and hip is not None and hip - sh > 8:
        torso = hip - sh
        if knee is not None:
            return (knee - hip) / torso < 0.45
        if ank is not None:
            return (ank - hip) / torso < 1.2

    x1,y1,x2,y2 = box
    aspect = (y2 - y1) / max(1.0, (x2 - x1))
    return True if aspect < 1.6 else None


def dedup(boxes, confs, iou_thr=0.7):
    """
    Return the indices of boxes to keep: drops near identical boxes of the same person (IoU above iou_thr), keeping the one with the highest confidence.
    """

    order = np.argsort(-confs)
    keep = []

    for i in order:
        ok = True
        for j in keep:
            ix1, iy1 = max(boxes[i][0], boxes[j][0]), max(boxes[i][1], boxes[j][1])
            ix2, iy2 = min(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            a = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            bb = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])

            if inter / max(1e-6, a + bb - inter) > iou_thr:
                ok = False
                break

        if ok:
            keep.append(i)

    return keep


class TableState:

    def __init__(self, name, polygon, fps, occupy_s, free_s, window_s):
        self.name = name
        self.poly = np.array(polygon, np.int32)
        self.occupy_f = int(occupy_s * fps)
        self.free_f = int(free_s * fps)
        self.hist = deque(maxlen=max(3, int(window_s * fps)))
        self.occupied = False
        self.guests = 0
        self.pos_run = 0
        self.neg_run = 0
        self.start_frame = None
        self.peak = 0

    def contains(self, pt):
        """True if the point (x,y) is inside (or on the edge of) the table zone"""
        return cv2.pointPolygonTest(self.poly, (float(pt[0]), float(pt[1])), False) >= 0

    def update(self, raw_count, frame_idx):
        """
        Feed this table's seated-people count for the current frame.
        returns (table, start_frame, end_frame, peak_guests) when a party leaves, else None.
        """

        self.hist.append(raw_count)
        freq = Counter(self.hist)
        need = 0.35 * len(self.hist)
        stable = max((v for v, n in freq.items() if n >= need),
                     default=freq.most_common(1)[0][0])

        finished = None

        if raw_count > 0:
            self.pos_run += 1
            self.neg_run = 0
        else:
            self.neg_run += 1
            self.pos_run = 0

        if not self.occupied and self.pos_run >= self.occupy_f:
            self.occupied = True
            self.start_frame = frame_idx - self.pos_run
            self.peak = 0

        elif self.occupied and self.neg_run >= self.free_f:
            finished = (self.name, self.start_frame, frame_idx - self.neg_run, self.peak)
            self.occupied, self.guests, self.start_frame = False, 0, None

        if self.occupied:
            self.guests = max(stable, 1)
            self.peak = max(self.peak, self.guests)

        return finished


def fmt(seconds):
    """Seconds -> MM:SS text."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    if not cap.isOpened():
        raise SystemExit(f"Cannot read video: {VIDEO_PATH}")

    W,H = int(cap.get(3)), int(cap.get(4))

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))

    model = YOLO(MODEL)
    tables = [TableState(n,p, fps, OCCUPY_SEC,FREE_SEC, WINDOW_SEC) for n, p in TABLES.items()]

    visits = []
    trails = {}
    vote_hist = {}
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        res = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=CONF,
            iou=0.4,
            imgsz=IMGSZ,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        people = []

        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else list(range(len(boxes)))
            kp = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kp.shape[:2])

            for n in dedup(boxes, confs):
                b,i,k,c = boxes[n], ids[n], kp[n], kc[n]
                center = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

                votes = vote_hist.setdefault(i, deque(maxlen=int(STILL_SEC * fps)))
                v = seated_vote(b,k,c)

                if v is not None:
                    votes.append(v)

                seated_pose = (sum(votes) / len(votes) > 0.5) if votes else False

                trail = trails.setdefault(i, deque(maxlen=int(STILL_SEC * fps)))
                trail.append(center)

                moving = np.hypot(center[0] - trail[0][0], center[1] - trail[0][1]) > MOVE_PX
                ignored = (not seated_pose) or moving

                people.append((center, ignored, b, i))

        for t in tables:
            seated = [p for p in people if not p[1] and t.contains(p[0])]
            done = t.update(len(seated), frame_idx)

            if done:
                name, sf, ef, peak = done
                visits.append((name, round(sf / fps, 1), round(ef / fps, 1), round((ef - sf) / fps, 1), peak))

        for center, standing, b, i in people:
            col = (0,165,255) if standing else (255,200,0)

            cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)

            cv2.putText(
                frame,
                f"{'ignored' if standing else 'seated'} #{i}",
                (int(b[0]), int(b[1]) - 8),
                0,
                0.5,
                col,
                2
            )

        for t in tables:
            col = (0,0,255) if t.occupied else (0,200,0)

            cv2.polylines(frame, [t.poly], True, col, 2)

            x,y = t.poly[0]
            label = f"{t.name} FREE"

            if t.occupied:
                label = f"{t.name} {t.guests} guest{'s' if t.guests != 1 else ''} {fmt((frame_idx - t.start_frame) / fps)}"

            (tw,th), _ = cv2.getTextSize(label, 0, 0.6, 2)
            cv2.rectangle(frame, (x,y - th - 8), (x + tw + 6, y), col, -1)
            cv2.putText(frame, label, (x + 3, y - 5), 0, 0.6, (255,255,255), 2)

        occ = sum(t.occupied for t in tables)
        guests = sum(t.guests for t in tables)

        cv2.rectangle(frame, (0,0), (430, 34), (0,0,0), -1)

        cv2.putText(
            frame,
            f"Occupied {occ}/{len(tables)} Guests {guests} t={fmt(frame_idx / fps)}",
            (8,24),
            0,
            0.7,
            (255,255,255),
            2
        )

        writer.write(frame)

        if SHOW:
            cv2.imshow("restaurant", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(CSV_PATH, "w", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(["table", "start_s", "end_s", "duration_s", "max_guests"])
        csv_writer.writerows(visits)
    print(f"Done -> {OUTPUT_PATH}, {CSV_PATH}")
    for v in visits:
        print(" visit:", v)


if __name__ == "__main__":
    main()
