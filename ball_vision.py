#!/usr/bin/env python3
"""
ball_vision.py -- camera -> colored-ball detection for the PuppyPi fly-brain project.

What it does each frame:
  1. grabs the newest camera frame (capture runs in its own thread, so we never
     process stale frames from the driver's buffer)
  2. shrinks it to 320x240, blurs a little, converts BGR -> HSV
  3. for each color (blue, green): threshold in HSV -> clean the mask ->
     find blobs -> keep the best one -> decide whether it is round
  4. reports, per color: found?, is it a circle?, where (x,y in -1..1),
     how big, and how much of that color is in the LEFT vs RIGHT half
     (the left/right numbers are what will later drive the two "antennae")

Usage:
  python3 ball_vision.py                     # camera 0, headless, prints results
  python3 ball_vision.py --show              # with a preview window (laptop / desktop)
  python3 ball_vision.py --tune blue         # sliders to calibrate the blue HSV range
  python3 ball_vision.py --source video.mp4  # run on a recorded video instead
  python3 ball_vision.py --ros-topic /usb_cam/image_raw   # frames from ROS (camera owned by usb_cam)
  python3 ball_vision.py --ros-topic /usb_cam/image_raw --stream 8090
                                             # ...and watch it at http://192.168.50.2:8090

Live calibration:
  The --stream page has sliders / number boxes for H, S, V min & max of each color
  and the minimum blob area. Changes apply instantly; "Save to file" writes them to
  hsv_config.json (or --config PATH), which is loaded automatically on every start.
  --tune <color> (laptop, OpenCV window) also saves to the same file when you quit.

CSV logging (one row per processed frame; one run = one trial):
  python3 ball_vision.py --ros-topic /usb_cam/image_raw --duration 10 --csv \
      --trial-id 001 --actual-color Blue --actual-shape Ball \
      --actual-distance-cm 50 --actual-position Left --lighting Normal
  -> logs/trial_001_<date>_<time>.csv   (or give a path: --csv my_run.csv)

  Column definitions (pixel values are at the 320x240 processing resolution):
    time_s              seconds since the first processed frame
    processing_time_ms  duration of detect() only
    loop_time_ms        whole iteration: detect + console + stream + preview
    frame_interval_ms   time between this frame and the previous processed one
    fps                 smoothed processing rate (exponential average of 1/interval)
    <c>_x, <c>_y        blob centre, -1..+1 (x: left..right, y: top..bottom)
    <c>_r               enclosing-circle radius / frame width;  <c>_r_px in pixels
    <c>_L, <c>_R        fraction of the left / right image half covered by the color
    <c>_area_px         all color pixels in the mask; <c>_blob_area_px = chosen blob only
    <c>_area_frac       blob area / frame area
    <c>_circularity     convex-hull 4*pi*A/P^2 (circle ~1, square ~0.785)
    <c>_fill            blob area / enclosing-circle area (circle ~1, square ~0.64)
    Empty cells = nothing of that color found (so x is never a fake "0 = centre").

Reuse from other code:
  from ball_vision import BallDetector
  results, small, masks = BallDetector().detect(frame)
  results["blue"].is_circle, results["blue"].left, ...
"""

import argparse
import json
import math
import os
import platform
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# HSV ranges. OpenCV hue runs 0..179 (not 0..359). Tune these with --tune <color>,
# because the right values depend heavily on your lights and your camera.
COLORS = {
    "blue":  {"lower": [100, 120, 50], "upper": [130, 255, 255], "bgr": (255, 80, 0)},
    "green": {"lower": [40, 80, 50],   "upper": [85, 255, 255],  "bgr": (0, 200, 0)},
}

PROC_W, PROC_H = 320, 240   # processing resolution (small = fast)
MIN_AREA_FRAC = 0.001       # ignore blobs smaller than 0.1% of the frame
CIRC_MIN = 0.85             # convex-hull circularity: circle ~1.0, square ~0.785
FILL_MIN = 0.70             # blob area / enclosing-circle area: circle ~1.0, square ~0.64

# ---------------------------------------------------------------------------
# Live-tunable configuration (HSV ranges + min blob area)
#   - changed live from the browser page (--stream) or the --tune sliders
#   - saved to / loaded from a JSON file (--config, default hsv_config.json)
# ---------------------------------------------------------------------------

CONFIG_LOCK = threading.Lock()
SETTINGS = {"min_area_frac": MIN_AREA_FRAC}
DEFAULT_CONFIG = {
    "colors": {n: {"lower": list(c["lower"]), "upper": list(c["upper"])} for n, c in COLORS.items()},
    "min_area_frac": MIN_AREA_FRAC,
}
HSV_TOP = (179, 255, 255)


def get_config():
    with CONFIG_LOCK:
        return {
            "colors": {n: {"lower": list(c["lower"]), "upper": list(c["upper"])}
                       for n, c in COLORS.items()},
            "min_area_frac": SETTINGS["min_area_frac"],
        }


def apply_config(cfg):
    """Validate + clamp, then apply. Unknown colors/keys are ignored."""
    with CONFIG_LOCK:
        for name, c in (cfg.get("colors") or {}).items():
            if name not in COLORS:
                continue
            for side in ("lower", "upper"):
                vals = c.get(side)
                if isinstance(vals, (list, tuple)) and len(vals) == 3:
                    COLORS[name][side] = [max(0, min(top, int(v))) for v, top in zip(vals, HSV_TOP)]
        if "min_area_frac" in cfg:
            SETTINGS["min_area_frac"] = max(0.0, min(0.05, float(cfg["min_area_frac"])))


def save_config(path):
    with open(path, "w") as f:
        json.dump(get_config(), f, indent=2)


def load_config(path):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        apply_config(json.load(f))
    return True


def hsv_range_str(name):
    with CONFIG_LOCK:
        lo, hi = COLORS[name]["lower"], COLORS[name]["upper"]
    return f"H{lo[0]}-{hi[0]} S{lo[1]}-{hi[1]} V{lo[2]}-{hi[2]}"


@dataclass
class Detection:
    color: str
    found: bool = False
    is_circle: bool = False
    x: float = 0.0            # -1 = far left, +1 = far right
    y: float = 0.0            # -1 = top, +1 = bottom
    radius: float = 0.0       # enclosing-circle radius as a fraction of frame width
    area: float = 0.0         # blob area as a fraction of the frame
    circularity: float = 0.0
    fill: float = 0.0
    left: float = 0.0         # fraction of the LEFT half covered by this color
    right: float = 0.0        # fraction of the RIGHT half covered by this color
    mask_px: int = 0          # all pixels of this color in the mask (at PROC_W x PROC_H)
    blob_area_px: float = 0.0 # area of the chosen blob only (at PROC_W x PROC_H)
    radius_px: float = 0.0    # enclosing-circle radius in pixels (at PROC_W x PROC_H)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

class BallDetector:
    def __init__(self, colors=COLORS):
        self.colors = colors
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def mask(self, hsv, lower, upper):
        m = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)   # remove speckles
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel)  # fill small holes (glare)
        return m

    def detect(self, frame):
        small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)

        # snapshot the live settings once per frame (they may change from the web page)
        with CONFIG_LOCK:
            ranges = {n: (list(c["lower"]), list(c["upper"])) for n, c in self.colors.items()}
            min_area_frac = SETTINGS["min_area_frac"]

        frame_area = PROC_W * PROC_H
        half = PROC_W // 2
        half_area = frame_area / 2
        results, masks = {}, {}

        for name, (lower, upper) in ranges.items():
            m = self.mask(hsv, lower, upper)
            masks[name] = m
            d = Detection(name)
            n_left = cv2.countNonZero(m[:, :half])
            n_right = cv2.countNonZero(m[:, half:])
            d.left = n_left / half_area
            d.right = n_right / half_area
            d.mask_px = n_left + n_right

            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best, best_score = None, 0.0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area_frac * frame_area:
                    continue
                # Circularity on the convex hull: robust to jagged mask edges
                # and to a bite taken out by a glare spot on the ball's edge.
                hull = cv2.convexHull(cnt)
                h_area = cv2.contourArea(hull)
                h_per = cv2.arcLength(hull, True)
                if h_per == 0:
                    continue
                circ = 4 * math.pi * h_area / (h_per * h_per)
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                fill = area / (math.pi * r * r) if r > 0 else 0.0
                # prefer big AND round blobs
                score = area * (0.5 + min(circ, 1.0))
                if score > best_score:
                    best_score = score
                    best = (area, circ, fill, cx, cy, r)

            if best:
                area, circ, fill, cx, cy, r = best
                d.found = True
                d.circularity, d.fill = circ, fill
                d.is_circle = circ >= CIRC_MIN and fill >= FILL_MIN
                d.x = cx / PROC_W * 2 - 1
                d.y = cy / PROC_H * 2 - 1
                d.radius = r / PROC_W
                d.radius_px = r
                d.area = area / frame_area
                d.blob_area_px = area
            results[name] = d

        return results, small, masks


# ---------------------------------------------------------------------------
# Camera (threaded: always hands out the newest frame)
# ---------------------------------------------------------------------------

class Camera:
    def __init__(self, source, width, height, fps):
        if isinstance(source, int):
            system = platform.system()
            backend = {"Linux": cv2.CAP_V4L2, "Windows": cv2.CAP_DSHOW}.get(system, cv2.CAP_ANY)
            self.cap = cv2.VideoCapture(source, backend)
            # MJPG lets most USB cameras reach 30/60 fps; raw YUYV often can't.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.is_file = False
        else:
            self.cap = cv2.VideoCapture(source)
            self.is_file = True
            self.file_dt = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or fps)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera/source {source!r}. If the ROS camera node is "
                "running it may be holding the device -- stop it, or check `ls /dev/video*`."
            )

        self.frame, self.seq = None, 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def describe(self):
        w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        f = self.cap.get(cv2.CAP_PROP_FPS)
        return f"{int(w)}x{int(h)} @ {f:.0f} fps (driver-reported)"

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:          # end of video
                    self.running = False
                    break
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame = f
                self.seq += 1
            if self.is_file:
                time.sleep(self.file_dt)  # play files at their real speed

    def read(self, last_seq, timeout=2.0):
        """Block until a frame newer than last_seq arrives. Returns (frame, seq)."""
        t0 = time.time()
        while True:
            with self.lock:
                if self.seq != last_seq and self.frame is not None:
                    return self.frame, self.seq
            if not self.running or time.time() - t0 > timeout:
                return None, last_seq
            time.sleep(0.001)

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


class RosCamera:
    """Same interface as Camera, but takes frames from a ROS 1 image topic.

    Use this when a ROS camera node (e.g. usb_cam) already owns /dev/video0.
    Works with sensor_msgs/Image (topic like /usb_cam/image_raw) and
    sensor_msgs/CompressedImage (topic ending in /compressed).
    """

    def __init__(self, topic):
        import rospy
        from sensor_msgs.msg import CompressedImage, Image

        self.rospy = rospy
        self.topic = topic
        self.compressed = topic.rstrip("/").endswith("compressed")
        self.frame, self.seq, self.info = None, 0, "waiting for first frame"
        self.lock = threading.Lock()
        if not rospy.core.is_initialized():   # another script (e.g. the controller) may own the node
            rospy.init_node("ball_vision", anonymous=True, disable_signals=True)
        rospy.Subscriber(topic, CompressedImage if self.compressed else Image,
                         self._callback, queue_size=1, buff_size=2 ** 24)

    @property
    def running(self):
        return not self.rospy.is_shutdown()

    def _to_bgr(self, msg):
        if self.compressed:
            return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        enc = msg.encoding.lower()
        buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        if enc in ("bgr8", "rgb8"):
            img = buf[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
            return img if enc == "bgr8" else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if enc in ("mono8", "8uc1"):
            return cv2.cvtColor(buf[:, : msg.width], cv2.COLOR_GRAY2BGR)
        if enc in ("yuyv", "yuv422_yuy2"):
            img = buf[:, : msg.width * 2].reshape(msg.height, msg.width, 2)
            return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
        if enc in ("uyvy", "yuv422"):
            img = buf[:, : msg.width * 2].reshape(msg.height, msg.width, 2)
            return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_UYVY)
        raise ValueError(f"unsupported image encoding: {msg.encoding}")

    def _callback(self, msg):
        try:
            f = self._to_bgr(msg)
        except Exception as e:  # report once per bad frame, keep running
            print("frame conversion failed:", e)
            return
        if f is None:
            return
        with self.lock:
            self.frame = f
            self.seq += 1
            self.info = f"{f.shape[1]}x{f.shape[0]} from ROS topic {self.topic}"

    def describe(self):
        return f"ROS topic {self.topic}"

    def read(self, last_seq, timeout=5.0):
        t0 = time.time()
        while True:
            with self.lock:
                if self.seq != last_seq and self.frame is not None:
                    return self.frame, self.seq
            if not self.running or time.time() - t0 > timeout:
                if self.seq == 0:
                    print(f"no frames received on {self.topic} -- check `rostopic list`")
                return None, last_seq
            time.sleep(0.001)

    def release(self):
        self.rospy.signal_shutdown("ball_vision done")


# ---------------------------------------------------------------------------
# CSV logging -- one row per processed frame, trial ground truth on every row
# ---------------------------------------------------------------------------

TRIAL_COLUMNS = ["trial_id", "actual_color", "actual_shape", "actual_distance_cm",
                 "actual_position", "lighting_condition", "stream_enabled"]

FRAME_COLUMNS = ["timestamp", "time_s", "frame_id", "fps", "processing_time_ms",
                 "loop_time_ms", "frame_interval_ms"]

# Per-color columns. "area_px" = whole color mask; "blob_area_px" = the chosen blob only.
COLOR_FIELDS = ["detected", "type", "x", "y", "r", "r_px", "L", "R",
                "area_px", "blob_area_px", "area_frac", "circularity", "fill"]


class CsvLogger:
    def __init__(self, path, trial, colors, flush_every=30):
        import csv
        import os

        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        self.path = path
        self.trial = [trial[c] for c in TRIAL_COLUMNS]
        self.colors = list(colors)
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        header = TRIAL_COLUMNS + FRAME_COLUMNS + [
            f"{c}_{f}" for c in self.colors for f in COLOR_FIELDS]
        # thresholds in force for each frame (they can change live during a run)
        header += [f"{c}_hsv_range" for c in self.colors] + ["min_area_frac"]
        self.writer.writerow(header)
        self.rows = 0
        self.flush_every = flush_every

    @staticmethod
    def _color_cells(d):
        # When nothing is found, position/size/shape are left EMPTY (not 0):
        # x = 0 would wrongly mean "centred". L, R and area_px stay valid either way.
        found = d.found
        def v(val, nd=4):
            return round(val, nd) if found else ""
        return [
            int(found),
            ("BALL" if d.is_circle else "blob") if found else "none",
            v(d.x), v(d.y), v(d.radius, 5), v(d.radius_px, 2),
            round(d.left, 5), round(d.right, 5),
            d.mask_px, v(d.blob_area_px, 1), v(d.area, 5),
            v(d.circularity), v(d.fill),
        ]

    def log(self, timestamp, time_s, frame_id, fps, proc_ms, loop_ms, interval_ms, results):
        row = self.trial + [
            round(timestamp, 3), round(time_s, 4), frame_id, round(fps, 2),
            round(proc_ms, 3), round(loop_ms, 3),
            round(interval_ms, 3) if interval_ms is not None else "",
        ]
        for c in self.colors:
            row += self._color_cells(results[c])
        row += [hsv_range_str(c) for c in self.colors]
        with CONFIG_LOCK:
            row.append(SETTINGS["min_area_frac"])
        self.writer.writerow(row)
        self.rows += 1
        if self.rows % self.flush_every == 0:
            self.file.flush()

    def close(self):
        self.file.flush()
        self.file.close()


def default_csv_path(trial_id):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tid = trial_id if trial_id else "notrial"
    return f"logs/trial_{tid}_{stamp}.csv"


# ---------------------------------------------------------------------------
# Browser stream (MJPEG over HTTP) -- watch the robot's view from the laptop
# ---------------------------------------------------------------------------

CALIBRATION_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ball_vision</title>
<style>
 body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif;display:flex;flex-wrap:wrap;
      gap:16px;padding:12px;justify-content:center;align-items:flex-start}
 img{max-width:100%;height:auto;border:1px solid #333;border-radius:6px}
 #panel{width:360px;max-width:100%}
 fieldset{border:1px solid #333;border-radius:8px;margin:0 0 12px;padding:8px 12px}
 legend{padding:0 6px;font-weight:600;text-transform:capitalize}
 .row{display:grid;grid-template-columns:52px 1fr 56px;align-items:center;gap:8px;margin:3px 0}
 input[type=range]{width:100%}
 input[type=number]{width:56px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px;padding:2px 4px}
 .bar{height:10px;border-radius:3px;margin:4px 0 6px;border:1px solid #333}
 button{background:#2a2a2a;color:#ddd;border:1px solid #555;border-radius:6px;padding:6px 10px;cursor:pointer;margin:0 6px 6px 0}
 button:hover{background:#383838}
 small{color:#999}
 #status{color:#8c8;min-height:1.3em;margin-top:4px}
</style></head><body>
<img src="/stream" alt="camera view">
<div id="panel">
 <div id="colors"></div>
 <fieldset><legend>detection</legend>
  <div class="row"><span>min area</span><input type="range" id="ma_r" min="0" max="2" step="0.01">
   <input type="number" id="ma_n" min="0" max="5" step="0.01"></div>
  <small>Smallest blob counted, in % of the frame. Lower = farther (smaller) balls are detected,
  but more background noise gets through.</small>
 </fieldset>
 <button onclick="act('/save')">Save to file</button>
 <button onclick="act('/reload')">Reload saved</button>
 <button onclick="act('/defaults')">Defaults</button>
 <div id="status"></div>
 <small>Changes apply instantly. "Save" writes them to the config file, which is loaded
 automatically the next time the script starts.</small>
</div>
<script>
const CH = ["H","S","V"], TOP = [179,255,255];
let cfg = null, timer = null;
const $ = id => document.getElementById(id);
function status(t){ $("status").textContent = t; }

// hue bar preview: OpenCV hue 0..179 -> CSS hue 0..358
function bar(c){
  const h0 = c.lower[0]*2, h1 = c.upper[0]*2;
  return `linear-gradient(90deg, hsl(${h0},90%,50%), hsl(${(h0+h1)/2},90%,50%), hsl(${h1},90%,50%))`;
}

function build(){
  const box = $("colors"); box.innerHTML = "";
  for (const [name, c] of Object.entries(cfg.colors)){
    const fs = document.createElement("fieldset");
    fs.innerHTML = `<legend>${name}</legend><div class="bar"></div>`;
    const barEl = fs.querySelector(".bar"); barEl.style.background = bar(c);
    CH.forEach((ch, i) => ["lower","upper"].forEach(side => {
      const row = document.createElement("div"); row.className = "row";
      row.innerHTML = `<span>${ch} ${side==="lower"?"min":"max"}</span>
        <input type="range" min="0" max="${TOP[i]}"><input type="number" min="0" max="${TOP[i]}">`;
      const [r, n] = row.querySelectorAll("input");
      r.value = n.value = c[side][i];
      const set = v => {
        v = Math.max(0, Math.min(TOP[i], parseInt(v) || 0));
        r.value = n.value = v; c[side][i] = v;
        barEl.style.background = bar(c);
        push();
      };
      r.oninput = e => set(e.target.value);
      n.onchange = e => set(e.target.value);
      fs.appendChild(row);
    }));
    box.appendChild(fs);
  }
  const pct = +(cfg.min_area_frac*100).toFixed(2);
  $("ma_r").value = $("ma_n").value = pct;
}

function setMinArea(v){
  v = Math.max(0, Math.min(5, parseFloat(v) || 0));
  $("ma_r").value = $("ma_n").value = v; cfg.min_area_frac = v/100; push();
}
$("ma_r").oninput = e => setMinArea(e.target.value);
$("ma_n").onchange = e => setMinArea(e.target.value);

function push(){                       // debounce: send at most ~15x per second
  clearTimeout(timer);
  timer = setTimeout(async () => {
    try{
      const r = await fetch("/config", {method:"POST", headers:{"Content-Type":"application/json"},
                                        body: JSON.stringify(cfg)});
      cfg = await r.json(); status("applied");
    }catch(e){ status("could not reach the robot: " + e); }
  }, 60);
}

async function act(url){
  try{
    const r = await fetch(url, {method:"POST"}); const j = await r.json();
    if (j.config){ cfg = j.config; build(); }
    status(j.message || "done");
  }catch(e){ status("failed: " + e); }
}

fetch("/config").then(r => r.json()).then(j => { cfg = j; build(); })
  .catch(e => status("could not load config: " + e));
</script></body></html>
"""


class MjpegStreamer:
    PAGE = CALIBRATION_PAGE.encode()

    def __init__(self, port, config_path="hsv_config.json"):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.jpeg = None
        self.cond = threading.Condition()
        self.config_path = config_path
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def _json(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                try:
                    if self.path == "/config":
                        n = int(self.headers.get("Content-Length", 0))
                        apply_config(json.loads(self.rfile.read(n) or b"{}"))
                        self._json(get_config())
                    elif self.path == "/save":
                        save_config(streamer.config_path)
                        print(f"[web] saved config to {streamer.config_path}")
                        self._json({"message": f"saved to {streamer.config_path}"})
                    elif self.path == "/reload":
                        ok = load_config(streamer.config_path)
                        msg = (f"reloaded {streamer.config_path}" if ok
                               else f"{streamer.config_path} not found (nothing saved yet)")
                        self._json({"message": msg, "config": get_config()})
                    elif self.path == "/defaults":
                        apply_config(DEFAULT_CONFIG)
                        self._json({"message": "defaults applied (not saved)", "config": get_config()})
                    else:
                        self.send_error(404)
                except Exception as e:
                    self._json({"message": f"error: {e}"}, 400)

            def do_GET(self):
                if self.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(streamer.PAGE)
                elif self.path == "/config":
                    self._json(get_config())
                elif self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while True:
                            with streamer.cond:
                                streamer.cond.wait(timeout=1.0)
                                jpg = streamer.jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                             b"Content-Length: " + str(len(jpg)).encode() +
                                             b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_error(404)

            def log_message(self, *args):  # keep the console clean
                pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def publish(self, img, quality=75):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()

    def close(self):
        self.server.shutdown()


def stream_view(small, results, masks, colors, fps):
    """Annotated camera view on top, the two color masks side by side below."""
    top = draw(small, results, colors, fps)                       # 640x480
    tiles = []
    for name in colors:
        tile = cv2.cvtColor(masks[name], cv2.COLOR_GRAY2BGR)      # 320x240
        cv2.putText(tile, f"{name} mask", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, colors[name]["bgr"], 1, cv2.LINE_AA)
        tiles.append(tile)
    bottom = np.hstack(tiles)
    if bottom.shape[1] != top.shape[1]:
        bottom = cv2.resize(bottom, (top.shape[1], int(bottom.shape[0] * top.shape[1] / bottom.shape[1])))
    return np.vstack([top, bottom])


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def draw(small, results, colors, fps):
    out = small.copy()
    cv2.line(out, (PROC_W // 2, 0), (PROC_W // 2, PROC_H), (200, 200, 200), 1)
    for name, d in results.items():
        if not d.found:
            continue
        cx = int((d.x + 1) / 2 * PROC_W)
        cy = int((d.y + 1) / 2 * PROC_H)
        r = int(d.radius * PROC_W)
        bgr = colors[name]["bgr"]
        cv2.circle(out, (cx, cy), r, bgr, 2 if d.is_circle else 1)
        label = f"{name} {'BALL' if d.is_circle else 'blob'} c={d.circularity:.2f}"
        cv2.putText(out, label, (max(cx - r, 2), max(cy - r - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, bgr, 1, cv2.LINE_AA)
    cv2.putText(out, f"{fps:4.1f} fps", (4, PROC_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.resize(out, (PROC_W * 2, PROC_H * 2), interpolation=cv2.INTER_NEAREST)


def summary(results, fps):
    parts = [f"{fps:5.1f} fps"]
    for name, d in results.items():
        if d.found:
            kind = "BALL" if d.is_circle else "blob"
            parts.append(f"{name}: {kind} x={d.x:+.2f} r={d.radius:.3f} "
                         f"L={d.left:.3f} R={d.right:.3f}")
        else:
            parts.append(f"{name}: --")
    return " | ".join(parts)


def setup_tuner(color):
    c = COLORS[color]
    cv2.namedWindow("tune")
    for i, ch in enumerate("HSV"):
        top = 179 if ch == "H" else 255
        cv2.createTrackbar(f"{ch} min", "tune", c["lower"][i], top, lambda v: None)
        cv2.createTrackbar(f"{ch} max", "tune", c["upper"][i], top, lambda v: None)


def read_tuner(color):
    lower = [cv2.getTrackbarPos(f"{ch} min", "tune") for ch in "HSV"]
    upper = [cv2.getTrackbarPos(f"{ch} max", "tune") for ch in "HSV"]
    apply_config({"colors": {color: {"lower": lower, "upper": upper}}})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Blue/green ball detection")
    ap.add_argument("--source", default="0", help="camera index, or a video file path")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30, help="requested camera fps (30 or 60)")
    ap.add_argument("--ros-topic", help="read frames from a ROS image topic instead of the device, "
                                        "e.g. /usb_cam/image_raw or /usb_cam/image_raw/compressed")
    ap.add_argument("--show", action="store_true", help="show a preview window")
    ap.add_argument("--tune", choices=list(COLORS), help="HSV sliders for one color")
    ap.add_argument("--print-hz", type=float, default=5.0, help="console updates per second")
    ap.add_argument("--stream", type=int, metavar="PORT",
                    help="serve the annotated view to a browser, e.g. --stream 8090 "
                         "then open http://<pi-ip>:8090")
    ap.add_argument("--duration", type=float, metavar="SEC",
                    help="stop automatically after this many seconds (good for timed trials)")
    ap.add_argument("--config", default="hsv_config.json", metavar="PATH",
                    help="HSV/min-area config file: loaded at start if it exists, written by the "
                         "web page's Save button and at the end of --tune (default: hsv_config.json)")

    log = ap.add_argument_group("CSV logging / trial ground truth")
    log.add_argument("--csv", nargs="?", const="auto", metavar="PATH",
                     help="log every frame to a CSV. With no PATH: logs/trial_<id>_<time>.csv")
    log.add_argument("--trial-id", default="", help="e.g. 001")
    log.add_argument("--actual-color", default="", help="e.g. Blue, Green, Both, None")
    log.add_argument("--actual-shape", default="", help="e.g. Ball, Square, None")
    log.add_argument("--actual-distance-cm", type=float, help="ball-to-camera distance, e.g. 50")
    log.add_argument("--actual-position", type=str.capitalize, default="",
                     choices=["", "Left", "Centre", "Right"])
    log.add_argument("--lighting", type=str.capitalize, default="",
                     choices=["", "Normal", "Bright", "Dim"])
    args = ap.parse_args()

    if args.ros_topic:
        cam = RosCamera(args.ros_topic)
    else:
        source = int(args.source) if args.source.isdigit() else args.source
        cam = Camera(source, args.width, args.height, args.fps)
    print("camera:", cam.describe())

    if load_config(args.config):
        print(f"loaded config from {args.config}: "
              + ", ".join(f"{n} {hsv_range_str(n)}" for n in COLORS))
    else:
        print(f"no {args.config} found, using built-in defaults")

    detector = BallDetector()
    streamer = None
    if args.stream:
        streamer = MjpegStreamer(args.stream, args.config)
        print(f"streaming + calibration page on http://<this-machine-ip>:{args.stream}  "
              f"(e.g. http://192.168.50.2:{args.stream})")
    show = args.show or args.tune is not None
    if args.tune:
        setup_tuner(args.tune)

    logger = None
    if args.csv:
        path = default_csv_path(args.trial_id) if args.csv == "auto" else args.csv
        trial = {
            "trial_id": args.trial_id,
            "actual_color": args.actual_color,
            "actual_shape": args.actual_shape,
            "actual_distance_cm": "" if args.actual_distance_cm is None else args.actual_distance_cm,
            "actual_position": args.actual_position,
            "lighting_condition": args.lighting,
            "stream_enabled": int(bool(args.stream)),
        }
        logger = CsvLogger(path, trial, COLORS)
        print(f"logging to {path}")

    seq, fps, frame_id = 0, 0.0, 0
    t_start = t_prev = None
    t_print = 0.0
    try:
        while True:
            frame, seq = cam.read(seq)
            if frame is None:
                print("no more frames")
                break

            t_frame = time.perf_counter()            # when this frame reached us
            if t_start is None:
                t_start = t_frame
            interval_ms = (t_frame - t_prev) * 1000 if t_prev is not None else None
            t_prev = t_frame
            if interval_ms:
                inst = 1000.0 / interval_ms
                fps = 0.9 * fps + 0.1 * inst if fps else inst   # smoothed fps

            if args.tune:
                read_tuner(args.tune)
            t0 = time.perf_counter()
            results, small, masks = detector.detect(frame)
            proc_ms = (time.perf_counter() - t0) * 1000

            now = time.time()
            if now - t_print >= 1.0 / args.print_hz:
                print(summary(results, fps))
                t_print = now

            if streamer:
                streamer.publish(stream_view(small, results, masks, COLORS, fps))

            quit_key = False
            if show:
                cv2.imshow("ball_vision", draw(small, results, COLORS, fps))
                if args.tune:
                    cv2.imshow("tune", cv2.resize(masks[args.tune], (PROC_W * 2, PROC_H * 2)))
                quit_key = cv2.waitKey(1) & 0xFF in (ord("q"), 27)

            loop_ms = (time.perf_counter() - t_frame) * 1000
            if logger:
                logger.log(now, t_frame - t_start, frame_id, fps, proc_ms, loop_ms,
                           interval_ms, results)
            frame_id += 1

            if quit_key:
                break
            if args.duration and t_frame - t_start >= args.duration:
                print(f"duration of {args.duration:g} s reached")
                break
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        if streamer:
            streamer.close()
        if logger:
            logger.close()
            print(f"saved {logger.rows} rows to {logger.path}")
        if show:
            cv2.destroyAllWindows()
        if args.tune:
            save_config(args.config)
            print(f"\n{args.tune}: {hsv_range_str(args.tune)}  -> saved to {args.config}")


if __name__ == "__main__":
    main()
