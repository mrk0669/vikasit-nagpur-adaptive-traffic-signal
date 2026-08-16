"""
Per-video lane ROI configs, eyeballed against each sample video's actual
frame (not the generic placeholder in lane_detector.py's
DEFAULT_LANE_POLYGONS). Import the one matching whichever clip you're
testing with, rather than hand-guessing coordinates again.

Regenerate/refine any of these properly with detection/calibrate_rois.py
once you're running on a machine with a display.
"""

# sample_videos/intersection_daytime_60s.mp4
# Static aerial daylight shot, real 4-way signalized intersection with
# crosswalks. 1280x720, ~24fps, 60s. Best demo candidate so far.
# Lane 1 (left) is partly tree-occluded -- intentionally left as-is, it's a
# realistic edge case worth mentioning in the pitch rather than a bug to hide.
INTERSECTION_DAYTIME_60S = {
    1: [(0, 330), (460, 330), (460, 470), (0, 470)],       # left road, entering rightward
    2: [(480, 0), (760, 0), (760, 260), (480, 260)],         # top road, entering downward
    3: [(840, 150), (1280, 150), (1280, 620), (840, 620)],  # right road, entering leftward -- busiest lane, most cars visible
    4: [(480, 470), (820, 470), (820, 720), (480, 720)],     # bottom road, entering upward
}

# sample_videos/intersection_sample.mp4
# Night, 6s, fast-moving traffic -- code smoke-test clip only, not for the
# final demo (see README_INTEGRATION.md / WRITEUP.md for why). Uses the
# generic DEFAULT_LANE_POLYGONS from lane_detector.py as-is since it's a
# similar 1280x720 "+"-shaped layout.
