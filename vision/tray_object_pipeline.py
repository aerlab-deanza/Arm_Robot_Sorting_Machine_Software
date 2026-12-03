"""Find the black tray in a camera picture and the colored caps on it.

Runs on the PC: camera frame -> find the tray -> steady and lock its outline ->
straighten it -> find red, blue and purple caps -> steady the
boxes -> report each cap's color and position as a fraction of the
tray (u across, v down, 0-1).

The steps live in three files next to this one:
    camera.py - open a USB camera or a network stream.
    tray.py   - find, steady, lock and straighten the tray.
    caps.py   - find caps by color, and steady their boxes.
This file shows the live windows and prints the results. With --no-gui it opens
no windows and prints one JSON line per frame instead.

Example:
    python vision/tray_object_pipeline.py --camera-index 0
    python vision/tray_object_pipeline.py --camera-index 0 --no-gui
"""

import argparse
import json
from pathlib import Path
import sys
import time

# Works both as a script (python vision/tray_object_pipeline.py) and when
# imported as vision.tray_object_pipeline. camera must load first: it sets the
# FFmpeg options before OpenCV loads.
try:
    from .camera import lock_camera_settings, open_capture
    from .color_calibration import load_colors
    from .robot_coordinates import TrayToRobot
    from .tray import (  # noqa: F401  (re-exported so old imports keep working)
        TrayLock, TrayOutlineSmoother, find_tray_corners, find_tray_corners_any_light, order_corners,
        straighten_tray, tray_moved,
    )
    from .caps import (  # noqa: F401  (re-exported so old imports keep working)
        ObjectTracker, find_objects, make_color_masks, min_cap_brightness,
    )
except ImportError:
    from camera import lock_camera_settings, open_capture
    from color_calibration import load_colors
    from robot_coordinates import TrayToRobot
    from tray import (  # noqa: F401
        TrayLock, TrayOutlineSmoother, find_tray_corners, find_tray_corners_any_light, order_corners,
        straighten_tray, tray_moved,
    )
    from caps import (  # noqa: F401
        ObjectTracker, find_objects, make_color_masks, min_cap_brightness,
    )

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def arrange_preview_windows():
    """Place the six debug windows in a two-column grid on the main screen.

    Uses the Windows screen size when available, otherwise assumes
    1280 x 720.
    """
    names = (
        "Camera / tray localization",
        "Tray threshold",
        "Tray mask",
        "Image restricted to tray",
        "Rectified tray / detected objects",
        "Colored-object mask",
    )
    try:
        import ctypes
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        screen_height = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, ImportError, OSError):
        screen_width, screen_height = 1280, 720

    cell_width = max(320, (screen_width - 30) // 2)
    # Leave room for Windows title bars and display scaling so the bottom row
    # stays on screen.
    cell_height = max(220, (screen_height - 160) // 3)
    for index, name in enumerate(names):
        row, column = divmod(index, 2)
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, cell_width, cell_height)
        cv2.moveWindow(
            name,
            10 + column * (cell_width + 10),
            10 + row * (cell_height + 25),
        )


class FrameResult:
    """What one camera frame produced, ready to show on screen.

    Attributes:
        overview: Camera image with the tray outline and status text drawn on it.
        dark_pixel_mask: Black-and-white tray threshold from find_tray_corners().
        tray_found: True if a tray outline was used for this frame.
        tray_state: "settling" (first-sighting wait), "not_found", "finding"
            (outline found, not locked yet) or "locked".
        tray_mask: Black-and-white picture, white inside the tray outline, or
            None when there is no tray.
        tray_only: Camera image with everything outside the tray outline
            blacked out, or None when there is no tray.
        detection_view: Straightened tray with boxes and labels drawn on it, or
            None when there is no tray.
        color_mask: All color masks in one black-and-white image (white = a cap
            color), or None when there is no tray.
        objects: Steady caps from ObjectTracker (dicts with ``color``, ``u``,
            ``v``, ``center_x``, ``center_y``, ``box``, ``area``). Empty when
            there is no tray.
    """

    def __init__(self, overview, dark_pixel_mask, tray_found=False, tray_mask=None,
                 tray_only=None, detection_view=None, color_mask=None, objects=None,
                 tray_state="not_found", straight_tray=None):
        """Store the pictures and caps of one frame.

        Args:
            overview: Camera image with outline and status text drawn on it.
            dark_pixel_mask: Black-and-white tray threshold.
            tray_found: True if a tray outline was used.
            tray_mask: White inside the tray outline, or None.
            tray_only: Camera image outside the tray blacked out, or None.
            detection_view: Straightened tray with boxes drawn, or None.
            color_mask: Combined color mask, or None.
            objects: Steady caps, or None for no caps.
            tray_state: "settling", "not_found", "finding" or "locked".
        """
        self.straight_tray = straight_tray
        self.overview = overview
        self.dark_pixel_mask = dark_pixel_mask
        self.tray_found = tray_found
        self.tray_state = tray_state
        self.tray_mask = tray_mask
        self.tray_only = tray_only
        self.detection_view = detection_view
        self.color_mask = color_mask
        self.objects = objects if objects is not None else []


class TrayCapPipeline:
    """The whole vision pipeline for one camera, one frame at a time.

    It keeps what must be remembered between frames (the steady tray outline,
    the tray lock, the cap tracker, the settle timer). It does not read the
    camera or open windows, so tests can feed it drawn pictures.

    Attributes:
        args: Settings from parse_args().
        tray_smoother: TrayOutlineSmoother for the tray corners.
        tray_lock: TrayLock that freezes the outline once it is steady.
        object_tracker: ObjectTracker that steadies the cap boxes.
        settle_until: Time (seconds) when the first-sighting wait ends, or None.
        last_tray_check: Time (seconds) of the last tray search, or None.
        last_dark_pixel_mask: Tray threshold from the last tray search.
    """

    def __init__(self, args):
        """Create a pipeline that has not seen a tray yet.

        Args:
            args: Settings from parse_args().
        """
        self.args = args
        self.tray_smoother = TrayOutlineSmoother()
        self.tray_lock = TrayLock()
        self.object_tracker = ObjectTracker()
        self.settle_until = None
        self.last_tray_check = None
        self.last_dark_pixel_mask = None
        self.last_dark_limit = args.tray_max_value

    def reset_tray(self):
        """Forget the locked outline and search for the tray again."""
        self.tray_lock.unlock()
        self.tray_smoother = TrayOutlineSmoother()
        self.object_tracker.reset()

    def process_frame(self, frame, now):
        """Run every step on one camera frame.

        Args:
            frame: Camera image, BGR.
            now: Current time in seconds (time.monotonic()). Passed in so
                tests can control the clock.

        Returns:
            A FrameResult with the pictures to show and the steady caps.
        """
        args = self.args
        # While the outline is locked, look for the tray only every
        # locked_check_seconds. That is enough to notice a moved tray.
        search_tray = (
            not self.tray_lock.locked or self.last_tray_check is None or
            now - self.last_tray_check >= args.locked_check_seconds
        )
        if search_tray:
            # Any hue (black has no stable hue), no lower limit on saturation or
            # brightness. Under strong light the brightness limit is raised.
            detected_corners, dark_pixel_mask, self.last_dark_limit = find_tray_corners_any_light(
                frame,
                args.tray_max_saturation,
                args.tray_max_value,
                args.tray_max_value_highest,
                args.tray_min_area_ratio,
                args.close_kernel,
                region=args.tray_region,
            )
            self.last_tray_check = now
            self.last_dark_pixel_mask = dark_pixel_mask
        else:
            detected_corners = None
            dark_pixel_mask = self.last_dark_pixel_mask
        overview = frame.copy()
        if args.tray_region is not None:
            frame_h, frame_w = frame.shape[:2]
            region = args.tray_region
            cv2.rectangle(
                overview, (int(region[0] * frame_w), int(region[1] * frame_h)),
                (int(region[2] * frame_w), int(region[3] * frame_h)), (0, 200, 255), 1,
            )

        # First sighting: wait a moment before trusting the tray.
        if (self.tray_smoother.outline is None and not self.tray_lock.locked and
                detected_corners is not None and
                self.settle_until is None and args.tray_settle_seconds > 0):
            self.settle_until = now + args.tray_settle_seconds
            print(
                "Tray candidate found. Localizing the tray; confirming in {:.2f} seconds."
                .format(args.tray_settle_seconds),
                flush=True,
            )
        if self.settle_until is not None:
            remaining = self.settle_until - now
            if remaining > 0:
                if detected_corners is not None:
                    cv2.polylines(
                        overview, [detected_corners.astype(np.int32)], True,
                        (0, 255, 255), 2,
                    )
                cv2.putText(
                    overview, "LOCALIZE TRAY - {:.2f}s".format(remaining),
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2,
                )
                return FrameResult(overview, dark_pixel_mask, tray_state="settling")
            self.settle_until = None

        smoothed_corners = None
        if search_tray:
            smoothed_corners = self.tray_smoother.update(detected_corners, frame.shape)
        # Once steady for lock_seconds the outline locks, so glare can't move it.
        tray_corners, moved_corners = self.tray_lock.update(
            smoothed_corners, detected_corners, frame.shape, now
        )
        if moved_corners is not None:
            self.tray_smoother.outline = moved_corners.copy()
            self.object_tracker.reset()
            print("Tray moved: following it, will lock again when steady.", flush=True)
        if tray_corners is None:
            self.object_tracker.reset()
            cv2.putText(
                overview, "TRAY NOT FOUND", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
            )
            return FrameResult(overview, dark_pixel_mask, tray_state="not_found")

        outline_color = (255, 255, 0) if self.tray_lock.locked else (0, 255, 0)
        cv2.polylines(overview, [tray_corners.astype(np.int32)], True, outline_color, 3)
        if self.tray_lock.locked:
            status = "TRAY LOCKED (r = find again)"
        else:
            wait = self.tray_lock.seconds_to_lock(now)
            status = "FINDING TRAY" + ("" if wait is None else " - locks in {:.2f}s".format(wait))
        cv2.putText(
            overview, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, outline_color, 2,
        )

        tray_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(tray_mask, tray_corners.astype(np.int32), 255)
        tray_only = cv2.bitwise_and(frame, frame, mask=tray_mask)

        straight_tray, _ = straighten_tray(frame, tray_corners)
        masks, tray_brightness, cap_min_brightness = make_color_masks(
            straight_tray, args.object_min_saturation, args.object_min_value,
            color_ranges=getattr(args, "color_ranges", None),
        )
        detections = find_objects(
            straight_tray, masks, args.object_min_area_ratio, args.object_max_aspect,
            args.object_edge_margin,
        )
        # Boxes, centers and the printout use the steady objects.
        objects = self.object_tracker.update(detections)

        # Draw on an enlarged copy, so the text is crisp even when the tray
        # picture is small. The detection itself ran on the original.
        zoom = float(np.clip(MIN_VIEW_SIDE / min(straight_tray.shape[:2]), 1.0, 8.0))
        if zoom > 1.0:
            detection_view = cv2.resize(straight_tray, None, fx=zoom, fy=zoom,
                                        interpolation=cv2.INTER_CUBIC)
        else:
            detection_view = straight_tray.copy()
        view_height = detection_view.shape[0]
        cv2.putText(
            detection_view, "objects: {}".format(len(objects)), (8, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
        )
        # Show the brightness numbers, to debug false colors on the tray.
        cv2.putText(
            detection_view,
            "tray brightness {}  cap needs > {}".format(
                tray_brightness, cap_min_brightness
            ),
            (8, view_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 255, 255), 1,
        )
        # Font sizes are kept between a readable minimum and a maximum that
        # can't cover the other caps. Bigger pictures get bigger limits.
        size_factor = min(detection_view.shape[:2]) / MIN_VIEW_SIDE
        placed_labels = []
        for obj in objects:
            x, y, box_w, box_h = (int(round(value * zoom)) for value in obj["box"])
            # Everything drawn on a cap grows and shrinks with its box.
            thickness = 1 if min(box_w, box_h) < 50 else 2
            cv2.rectangle(detection_view, (x, y), (x + box_w, y + box_h), (0, 255, 0), thickness)
            cv2.circle(detection_view, (int(obj["center_x"] * zoom), int(obj["center_y"] * zoom)),
                       max(2, min(box_w, box_h) // 10), (255, 0, 0), -1)
            # The label follows the cap, so it shows the live position (u, v).
            text = "{} ({:.2f}, {:.2f})".format(obj["color"], obj["u"], obj["v"])
            font_scale = label_scale(text, box_w, size_factor)
            label_thickness = 1 if font_scale < 0.65 * size_factor else 2
            (text_width, text_height), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_thickness)
            text_x, text_y = place_label((x, y, box_w, box_h), (text_width, text_height, baseline),
                                         placed_labels, detection_view.shape)
            placed_labels.append((text_x, text_y - text_height, text_width, text_height + baseline))
            cv2.putText(
                detection_view, text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), label_thickness,
            )
        color_mask = np.zeros(straight_tray.shape[:2], dtype=np.uint8)
        for mask in masks.values():
            color_mask = cv2.bitwise_or(color_mask, mask)
        return FrameResult(overview, dark_pixel_mask, True, tray_mask, tray_only,
                           detection_view, color_mask, objects,
                           tray_state="locked" if self.tray_lock.locked else "finding",
                           straight_tray=straight_tray)


# The picture with the boxes is enlarged until its smaller side is at least this many
# pixels, so the text drawn on it is crisp.
MIN_VIEW_SIDE = 360


# Smallest and biggest font size for a cap's label, on a picture whose shorter
# side is MIN_VIEW_SIDE. Smaller is hard to read; bigger covers other caps.
LABEL_MIN_SCALE = 0.5
LABEL_MAX_SCALE = 0.8


def label_scale(text, box_width, size_factor=1.0):
    """Pick a font size so a label is about 1.6 times as wide as its box.

    Args:
        text: The label text.
        box_width: Width of the cap's box, in pixels.
        size_factor: How much bigger the picture is than ``MIN_VIEW_SIDE``
            on its shorter side. The limits grow with it.

    Returns:
        The OpenCV font scale, between ``LABEL_MIN_SCALE`` and
        ``LABEL_MAX_SCALE`` (times ``size_factor``).
    """
    (width_at_one, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
    return float(np.clip(1.6 * box_width / width_at_one,
                         LABEL_MIN_SCALE * size_factor, LABEL_MAX_SCALE * size_factor))


def place_label(box, text_size, taken, picture_shape):
    """Find a spot for a label where it doesn't cover another label.

    Tries above the box first, then below it, then inside its top edge. If
    every spot is taken, the label goes above the box anyway.

    Args:
        box: The cap's box ``(x, y, width, height)`` in pixels.
        text_size: ``(width, height, baseline)`` from cv2.getTextSize().
        taken: Rectangles ``(x, y, width, height)`` of labels already drawn.
        picture_shape: Shape of the picture the label is drawn on.

    Returns:
        ``(x, y)`` for cv2.putText (y is the text's baseline).
    """
    x, y, box_w, box_h = box
    text_w, text_h, baseline = text_size
    height, width = picture_shape[:2]
    left = max(0, min(x, width - text_w - 4))
    tries = (y - 6, y + box_h + text_h + 6, y + text_h + 4)
    spots = []
    for text_y in tries:
        text_y = max(text_h + 2, min(text_y, height - baseline - 2))
        spots.append((left, text_y))
        top = text_y - text_h
        clear = all(left + text_w <= ox or ox + ow <= left or top + text_h + baseline <= oy or oy + oh <= top
                    for ox, oy, ow, oh in taken)
        if clear:
            return left, text_y
    return spots[0]


def show_results(frame, result):
    """Show a FrameResult in the six preview windows.

    Without a tray, the tray windows are cleared so they don't keep
    showing an old frame.

    Args:
        frame: Camera image, BGR; only its size is used for the blank views.
        result: FrameResult from TrayCapPipeline.process_frame().
    """
    tray_mask = result.tray_mask
    if tray_mask is None:
        tray_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    tray_only = result.tray_only
    if tray_only is None:
        tray_only = np.zeros_like(frame)
    detection_view = result.detection_view
    if detection_view is None:
        detection_view = np.zeros_like(frame)
    color_mask = result.color_mask
    if color_mask is None:
        color_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.imshow("Camera / tray localization", result.overview)
    cv2.imshow("Tray threshold", result.dark_pixel_mask)
    cv2.imshow("Tray mask", tray_mask)
    cv2.imshow("Image restricted to tray", tray_only)
    cv2.imshow("Rectified tray / detected objects", detection_view)
    cv2.imshow("Colored-object mask", color_mask)


def tray_region(text):
    """Read a ``--tray-region`` value such as ``0.05,0.3,0.95,0.95``.

    Args:
        text: Four numbers between 0 and 1, separated by commas: left, top,
            right, bottom.

    Returns:
        A tuple of four floats ``(left, top, right, bottom)``.

    Raises:
        argparse.ArgumentTypeError: If the text is not four numbers that make
            a rectangle with left < right and top < bottom.
    """
    try:
        left, top, right, bottom = [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            "use four numbers: left,top,right,bottom (for example 0.05,0.3,0.95,0.95)"
        )
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise argparse.ArgumentTypeError("need 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    return left, top, right, bottom


def cap_fields(obj, robot_mapping=None):
    """Serialize a tracked cap. Project unrounded coordinates when calibrated."""
    color = obj["color"]
    fields = {
        "color": color if color in ("red", "blue", "purple") else "unknown",
        "u": round(obj["u"], 3),
        "v": round(obj["v"], 3),
        "center_x": round(obj["center_x"], 1),
        "center_y": round(obj["center_y"], 1),
        "box": [int(value) for value in obj["box"]],
        "area": int(round(obj["area"])),
    }
    if robot_mapping is not None:
        x, y = robot_mapping.point_mm(obj["u"], obj["v"])
        fields.update(robot_x_mm=round(x, 3), robot_y_mm=round(y, 3))
    return fields


def result_to_json(frame_number, time_ms, result, robot_mapping=None):
    """Turn a FrameResult into a JSON line with the tray state and tracked caps."""
    return json.dumps({
        "frame": frame_number,
        "time_ms": time_ms,
        "tray": result.tray_state,
        "caps": [cap_fields(obj, robot_mapping) for obj in result.objects],
    })


def parse_args(argv=None):
    """Read the command-line flags.

    Args:
        argv: List of flags, or None to read them from the command line.

    Returns:
        The settings (argparse.Namespace).
    """
    parser = argparse.ArgumentParser(
        description="Detect colored objects inside a dynamically located black tray."
    )
    parser.add_argument("--url", default="rtsp://192.168.0.25:554")
    parser.add_argument(
        "--camera-index", type=int,
        help="Camera index (on this setup: 0=USB camera, 1=laptop camera)",
    )
    parser.add_argument("--transport", choices=("auto", "tcp", "udp"), default="auto")
    # Black has no stable hue, and next to a very bright object (a white board)
    # the camera can make the black tray look dark blue and quite colorful. So
    # the tray is found by brightness only. In HSV, "value" means brightness (0-255).
    parser.add_argument("--tray-max-saturation", type=int, default=255,
                        help="Highest saturation counted as tray (default 255 = any)")
    parser.add_argument("--tray-region", type=tray_region, default=None,
                        help="Search for the tray only inside this part of the picture, "
                             "as fractions: left,top,right,bottom (for example "
                             "0.05,0.3,0.95,0.95). Ignores the floor, chairs and people")
    parser.add_argument("--tray-max-value", type=int, default=85,
                        help="Brightest brightness counted as tray (0-255)")
    parser.add_argument("--tray-max-value-highest", type=int, default=145,
                        help="Under strong light the black tray looks grey. Then the "
                             "brightness limit is raised step by step, up to this, until "
                             "the tray is found cleanly. Set it to --tray-max-value to "
                             "turn this off")
    parser.add_argument("--tray-min-area-ratio", type=float, default=0.04,
                        help="Smallest tray, as a fraction of the frame area")
    parser.add_argument("--tray-settle-seconds", type=float, default=0.5,
                        help="Wait after first tray detection before confirming it")
    parser.add_argument("--close-kernel", type=int, default=9,
                        help="Size in pixels used to fill small gaps in the tray mask")
    parser.add_argument("--locked-check-seconds", type=float, default=0.2,
                        help="While the tray is locked, look for it only this often "
                             "(seconds). Saves time; still notices a moved tray")
    parser.add_argument("--no-gui", action="store_true",
                        help="Open no windows. Print one JSON line per frame to "
                             "stdout (messages go to stderr). Stop with Ctrl+C")
    parser.add_argument("--object-min-saturation", type=int, default=70,
                        help="Lowest saturation for purple (red and blue have their own)")
    parser.add_argument("--object-min-value", type=int, default=45,
                        help="Lowest brightness for any cap pixel (0-255)")
    parser.add_argument("--object-min-area-ratio", type=float, default=0.0005,
                        help="Smallest cap, as a fraction of the tray image area")
    parser.add_argument("--object-max-aspect", type=float, default=1.9,
                        help="Reject elongated color blobs (default: 1.9)")
    parser.add_argument("--object-edge-margin", type=float, default=0.04,
                        help="Ignore objects whose center is this close to the tray's edge, "
                             "as a fraction of the tray (default 0.04; 0 = keep all). "
                             "Glare shows up at the edges")
    parser.add_argument("--lock-camera", action="store_true",
                        help="USB camera only: freeze automatic white balance and exposure "
                             "after a short warm-up, so the picture stops changing color")
    parser.add_argument("--colors-file", type=Path, help="use measured HSV ranges from this JSON")
    parser.add_argument("--robot-calibration", type=Path, help="JSON with surveyed tray corners in mm")
    parser.add_argument("--log-file", type=Path, help="append one JSON record per tracked cap per frame")
    parser.add_argument("--snapshot", type=Path, help="press s in a preview to save the raw top-down tray")
    args = parser.parse_args(argv)
    try:
        args.color_ranges = load_colors(args.colors_file) if args.colors_file else None
        args.robot_mapping = TrayToRobot.load(args.robot_calibration) if args.robot_calibration else None
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return args


def main():
    """Run the live pipeline: read frames, find the tray and caps, show them.

    Keys in a preview window: ``q`` quits, ``r`` forgets the locked tray
    outline and finds the tray again. Once per second, one JSON line (see
    result_to_json) is printed with the tray state and the steady caps.

    With ``--no-gui`` no windows open. Each frame prints one JSON line (see
    result_to_json) to stdout, and every other message goes to stderr, so
    another program can read stdout. Stop with Ctrl+C.

    Raises:
        SystemExit: If the video can't be opened or frames stop arriving.
    """
    args = parse_args()
    json_out = None
    source = args.camera_index if args.camera_index is not None else args.url
    video = open_capture(source, args.transport)
    log = None
    try:
        if args.log_file is not None:
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            log = args.log_file.open("a", encoding="utf-8", buffering=1)
        if args.no_gui:
            json_out = sys.stdout
            sys.stdout = sys.stderr
        run_capture(video, args, json_out, log)
    finally:
        video.release()
        if log is not None:
            log.close()
        if json_out is not None:
            sys.stdout = json_out
        elif not args.no_gui:
            cv2.destroyAllWindows()


def run_capture(video, args, json_out, log):
    if args.lock_camera:
        if args.camera_index is not None:
            print("Camera settings: {}".format(lock_camera_settings(video)), flush=True)
        else:
            print("--lock-camera works only with a USB camera (--camera-index).", flush=True)
    print("Reading {}. {}".format(
        args.camera_index if args.camera_index is not None else args.url,
        "Press Ctrl+C to quit." if args.no_gui else "Press q in a preview window to quit.",
    ))
    if not args.no_gui:
        arrange_preview_windows()
    pipeline = TrayCapPipeline(args)
    last_report = 0.0
    failures = 0
    frame_number = 0

    try:
        while True:
            ok, frame = video.read()
            if not ok:
                failures += 1
                if failures >= 2:
                    raise SystemExit(
                        "Video opened, but frames stopped arriving. Check the camera or VLC relay."
                    )
                continue
            failures = 0

            frame_number += 1
            now = time.monotonic()
            time_ms = int(time.time() * 1000)
            result = pipeline.process_frame(frame, now)

            if log is not None:
                for obj in result.objects:
                    record = {"frame": frame_number, "time_ms": time_ms,
                              **cap_fields(obj, args.robot_mapping)}
                    log.write(json.dumps(record) + "\n")
            if args.no_gui:
                json_out.write(result_to_json(frame_number, time_ms, result, args.robot_mapping) + "\n")
                json_out.flush()
                continue

            show_results(frame, result)
            if result.tray_found and now - last_report >= 1.0:
                print(result_to_json(frame_number, time_ms, result, args.robot_mapping))
                last_report = now

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                pipeline.reset_tray()
                print("Re-finding the tray (r pressed).", flush=True)
            if key == ord("s") and args.snapshot is not None and result.straight_tray is not None:
                if not cv2.imwrite(str(args.snapshot), result.straight_tray):
                    raise SystemExit(f"Could not save tray snapshot to {args.snapshot}")
                print(f"Saved tray snapshot to {args.snapshot}", flush=True)
    except KeyboardInterrupt:
        pass   # Ctrl+C is the normal way to stop with --no-gui


if __name__ == "__main__":
    main()
