
import json
import cv2
import numpy as np

VIDEO_PATH = "resources/videos/restaurant-demo-2.mp4"
OUTPUT_JSON = "tables.json"


def grab_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise SystemExit(f"Cannot read video: {video_path}")

    return frame


def main():
    frame = grab_frame(VIDEO_PATH)
    tables = {}
    current = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))

    win = "pick tables"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        view = frame.copy()

        for name, pts in tables.items():
            cv2.polylines(
                view, [np.array(pts, np.int32)],
                True, (0, 255, 0), 2
            )
            cv2.putText(
                view, name, pts[0],
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 0), 2
            )

        for p in current:
            cv2.circle(view, p, 4, (0, 0, 255), -1)

        if len(current) > 1:
            cv2.polylines(
                view, [np.array(current, np.int32)],
                False, (0, 0, 255), 2
            )

        cv2.putText(
            view,
            f"Table T{len(tables)+1}: click corners | ENTER=finish | U=undo | ESC=save & quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF

        if k == 13 and len(current) >= 3:
            tables[f"T{len(tables)+1}"] = list(current)
            current.clear()

        elif k in (ord("u"), ord("U")):
            if current:
                current.pop()
            elif tables:
                tables.popitem()

        elif k in (27, ord("q"), ord("Q")):
            break

    cv2.destroyAllWindows()

    if current:
        print(f"Discarded {len(current)} unfinished corner(s).")

    if not tables:
        raise SystemExit("No tables were drawn. Nothing saved.")

    with open(OUTPUT_JSON, "w") as f:
        json.dump(
            {k: [list(map(int, p)) for p in v]
             for k, v in tables.items()},
            f,
            indent=2
        )

    print(f"Saved {len(tables)} tables -> {OUTPUT_JSON}\n")

    print("TABLES = {")
    for name, pts in tables.items():
        print(
            f'    "{name}": '
            f'[{",".join(f"({x},{y})" for x, y in pts)}],'
        )
    print("}")


if __name__ == "__main__":
    main()
