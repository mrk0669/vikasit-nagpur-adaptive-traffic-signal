"""
One-time setup helper: click points on the first frame of your video to get
pixel coordinates for (a) the 4 lane ROI polygons and (b) the two reference
points used for speed calibration -- instead of guessing numbers by hand.

Run locally (needs a display -- this won't work over SSH/headless):

    python detection/calibrate_rois.py path/to/intersection.mp4

Controls:
    - Left-click to add a point to the current polygon.
    - Press 'n' to finish the current lane polygon and start the next one
      (does this 4 times, for lanes 1-4).
    - After 4 lane polygons, click 2 more points for speed calibration --
      these should be two points a KNOWN real-world distance apart (e.g. the
      two edges of a lane, typically ~3m, or two lane-marking dashes).
    - Press 'q' at any time to quit early.

Prints out a `DEFAULT_LANE_POLYGONS`-shaped dict and a
`calibrate_meters_per_pixel(...)` call ready to paste into lane_detector.py.
"""

import sys

import cv2

lane_polygons = {1: [], 2: [], 3: [], 4: []}
calibration_points = []
current_lane = 1
MAX_LANES = 4


def _on_click(event, x, y, flags, param):
    global current_lane
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if current_lane <= MAX_LANES:
        lane_polygons[current_lane].append((x, y))
        print(f"Lane {current_lane}: added point ({x}, {y})")
    elif len(calibration_points) < 2:
        calibration_points.append((x, y))
        print(f"Calibration point {len(calibration_points)}: ({x}, {y})")


def main(video_path: str) -> None:
    global current_lane
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Could not read a frame from {video_path!r}")
    cap.release()

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", _on_click)

    print("Click points for lane 1's polygon, then press 'n'. Repeat for lanes 2-4,")
    print("then click 2 calibration points. Press 'q' to quit early.\n")

    while True:
        display = frame.copy()
        for lid, pts in lane_polygons.items():
            for pt in pts:
                cv2.circle(display, pt, 4, (0, 255, 0), -1)
            if len(pts) >= 2:
                cv2.polylines(display, [cv2_points(pts)], isClosed=(lid < current_lane), color=(0, 255, 0), thickness=2)
        for pt in calibration_points:
            cv2.circle(display, pt, 5, (0, 0, 255), -1)

        cv2.imshow("calibrate", display)
        key = cv2.waitKey(20) & 0xFF
        if key == ord('n') and current_lane <= MAX_LANES:
            print(f"Lane {current_lane} done: {lane_polygons[current_lane]}")
            current_lane += 1
            if current_lane > MAX_LANES:
                print("\nNow click 2 calibration points (known real-world distance apart).")
        elif key == ord('q'):
            break
        if current_lane > MAX_LANES and len(calibration_points) == 2:
            break

    cv2.destroyAllWindows()

    print("\n--- Paste into detection/lane_detector.py ---\n")
    print("DEFAULT_LANE_POLYGONS = {")
    for lid, pts in lane_polygons.items():
        print(f"    {lid}: {pts},")
    print("}")
    if len(calibration_points) == 2:
        (x1, y1), (x2, y2) = calibration_points
        pixel_dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        print(f"\n# pixel distance between your 2 calibration points: {pixel_dist:.1f}px")
        print("# meters_per_pixel = calibrate_meters_per_pixel(pixel_distance=%.1f, real_world_meters=<measure this>)" % pixel_dist)


def cv2_points(pts):
    import numpy as np
    return np.array(pts, dtype=int)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detection/calibrate_rois.py <path_to_video>")
        sys.exit(1)
    main(sys.argv[1])
