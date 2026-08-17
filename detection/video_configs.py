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

# sample_videos/intersection_busy_street.mp4
# THE CURRENT RECOMMENDED DEMO VIDEO -- read why in WRITEUP.md's "Expected
# accuracy / performance" section, but the short version: intersection_daytime_60s.mp4
# is shot from a straight-down "nadir" drone angle, and empirically, NO
# COCO-pretrained YOLO variant (nano through medium, tested up to imgsz=1920)
# detects real moving traffic in it at all -- every "detection" turned out to
# be the same static object flickering between wrong class labels frame after
# frame, confirmed by checking box coordinates were identical across frames
# seconds apart. This clip is a moderately-elevated, oblique (~30-45 degree)
# CCTV-style angle instead -- much closer to what these models actually saw
# in COCO's training data -- and detects real, moving, varied-position
# vehicles correctly. 1280x720, 30fps, ~13s (loops automatically).
#
# One honest note: this is one wide multi-lane road with traffic queued at a
# crosswalk (Manhattan, per the "W 42 St" sign visible in-frame), not a
# classic 4-way perpendicular intersection like intersection_daytime_60s.mp4
# was. The 4 "lanes" here are 4 monitored zones across that road's width,
# not 4 cardinal approach directions -- a fair, working stand-in for the demo
# since the signal-timing logic only ever consumes per-region vehicle
# density, and doesn't care whether that region represents a literal
# compass-direction approach.
BUSY_STREET_NYC = {
    1: [(430, 0), (680, 0), (680, 340), (430, 340)],
    2: [(680, 0), (900, 0), (900, 340), (680, 340)],
    3: [(900, 0), (1090, 0), (1090, 340), (900, 340)],
    4: [(1090, 0), (1280, 0), (1280, 340), (1090, 340)],
}
