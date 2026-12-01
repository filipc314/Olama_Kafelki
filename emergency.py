import base64
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parent
OLLAMA_PORT = 11437
VISION_MODEL = "qwen3-vl:2b-instruct"
REVIEW_CLASSES = {"emergency vehicle", "car", "truck", "bus", "motorcycle", "three-wheeler"}
WINDOW = 9


def ollama_request(path, payload=None, timeout=180):
    connection = HTTPConnection("127.0.0.1", OLLAMA_PORT, timeout=timeout)
    try:
        connection.request(
            "GET" if payload is None else "POST", path,
            None if payload is None else json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"Ollama: {data.get('error', response.status)}")
        return data
    finally:
        connection.close()


@contextmanager
def local_ollama():
    local_binary = ROOT / ".ollama" / "bin" / "ollama"
    binary = str(local_binary) if local_binary.is_file() else shutil.which("ollama")
    if not binary:
        raise RuntimeError("Brakuje Ollama. Instrukcja instalacji jest w README.md.")
    env = {
        **os.environ,
        "OLLAMA_HOST": f"127.0.0.1:{OLLAMA_PORT}",
        "OLLAMA_MODELS": str(ROOT / "models" / "ollama"),
        "OLLAMA_NO_CLOUD": "1",
    }
    with TemporaryFile() as logs, subprocess.Popen(
        [binary, "serve"], env=env, stdout=logs, stderr=subprocess.STDOUT,
    ) as server:
        try:
            for _ in range(60):
                if server.poll() is not None:
                    logs.seek(0)
                    raise RuntimeError(f"Ollama nie wystartowała. {logs.read().decode(errors='replace')[-1000:]}")
                try:
                    ollama_request("/api/tags", timeout=1)
                    break
                except (OSError, HTTPException):
                    time.sleep(0.25)
            else:
                raise RuntimeError("Ollama nie odpowiada na lokalnym porcie 11437.")
            if server.poll() is not None:
                raise RuntimeError("Lokalny port Ollama jest zajęty.")
            try:
                ollama_request("/api/show", {"model": VISION_MODEL}, timeout=15)
            except RuntimeError as error:
                raise RuntimeError(f"Brakuje lokalnego modelu {VISION_MODEL}. Zobacz README.md.") from error
            yield
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()


@contextmanager
def local_classifier():
    with ExitStack() as resources:
        started = False

        def classify(cv2, samples):
            nonlocal started
            if not started:
                resources.enter_context(local_ollama())
                started = True
            return classify_vehicle(cv2, samples)

        yield classify


@dataclass
class Sample:
    frame: int
    box: tuple[int, int, int, int]
    label: str
    confidence: float
    crop: np.ndarray


@dataclass
class Track:
    last_frame: int
    box: tuple[int, int, int, int]
    samples: list[Sample] = field(default_factory=list)
    vehicle: str = "unclear"
    marked_until: int = -1


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


def make_crop(cv2, frame, box):
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    margin_x = round((x2 - x1) * 0.12)
    margin_y = round((y2 - y1) * 0.18)
    crop = frame[max(0, y1 - margin_y):min(height, y2 + margin_y),
                 max(0, x1 - margin_x):min(width, x2 + margin_x)]
    scale = min(224 / crop.shape[1], 144 / crop.shape[0])
    return cv2.resize(
        crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )


def classify_vehicle(cv2, samples):
    sample = max(samples, key=lambda s: (s.box[2] - s.box[0]) * (s.box[3] - s.box[1]))
    height, width = sample.crop.shape[:2]
    crop = sample.crop[height // 9:height - height // 9, width // 11:width - width // 11]
    ok, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Nie udało się zakodować wycinka dla Ollama.")
    states = ["yes", "no", "unclear"]
    schema = {
        "type": "object",
        "properties": {"emergency_vehicle": {"type": "string", "enum": states}},
        "required": ["emergency_vehicle"],
    }
    prompt = (
        "Classify only the vehicle in the center of the image. Is it visibly a police vehicle, ambulance, "
        "or fire engine? Answer yes only if the target itself has identifiable emergency markings, "
        "recognizable emergency-response equipment, or a visibly mounted emergency lightbar. "
        "Ignore all nearby vehicles, reflected lights and body color alone. "
        "Return no for an ordinary car, van, truck or bus. Return unclear if too small or blurred to tell. "
        'Return JSON with one key "emergency_vehicle" and a value of yes, no, or unclear.'
    )
    response = ollama_request("/api/chat", {
        "model": VISION_MODEL, "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 128},
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(jpeg).decode("ascii")]}],
    })
    try:
        verdict = json.loads(response["message"]["content"])["emergency_vehicle"]
        if verdict in states:
            return verdict
    except (KeyError, TypeError, ValueError):
        pass
    print("Ollama nie zwróciła poprawnej klasyfikacji pojazdu.", flush=True)
    return "unclear"


def flashing_interval(cv2, samples, faint_blue=False):
    width, height = 168, 112
    size = (width, height)
    images = [cv2.resize(sample.crop, size) for sample in samples]
    reference = cv2.cvtColor(images[len(images) // 2], cv2.COLOR_BGR2GRAY)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.0005)
    signal_maps = []
    observed_indices = []
    blue_thresholds = (175, 18, 9) if faint_blue else (200, 38, 18)
    for index, image in enumerate(images):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        try:
            similarity, transform = cv2.findTransformECC(
                reference, gray, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, criteria,
            )
        except cv2.error:
            continue
        if similarity < 0.65:
            continue
        aligned = cv2.warpAffine(
            image, transform, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        blue, green, red = [channel.astype(np.int16) for channel in cv2.split(aligned)]
        hue = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)[:, :, 0]
        colors = []
        for primary, other, hue_matches, brightness, green_gap, color_gap in (
            (blue, red, (hue >= 88) & (hue <= 150), *blue_thresholds),
            (red, blue, (hue <= 8) | (hue >= 170), 210, 38, 18),
        ):
            # Local brightness and color dominance suppress dark markings and amber indicators.
            bright = (
                hue_matches & (primary >= brightness)
                & (primary - green >= green_gap) & (primary - other >= color_gap)
            )
            strength = np.where(bright, primary - green, 0).astype(np.float32)
            local = cv2.boxFilter(strength, -1, (11, 11), normalize=False)
            colors.append(local[5:height - 12:4, 9:width - 9:4])
        signal_maps.append(colors)
        observed_indices.append(index)
    if len(signal_maps) < 3:
        return None

    # Look for repeated changes at a fixed location on the aligned vehicle.
    signal = np.asarray(signal_maps)
    minimum = signal.min(axis=0)
    peak = signal.max(axis=0)
    amplitude = peak - minimum
    # Blue LEDs can occupy very few pixels after resizing, especially through a windshield.
    on_floor = np.array([217 if faint_blue else 500, 500])[:, None, None]
    minimum_amplitude = np.array([280 if faint_blue else 650, 650])[:, None, None]
    minimum_peak = np.array([350 if faint_blue else 800, 800])[:, None, None]
    on = (signal > minimum + amplitude * 0.55) & (signal > on_floor)
    changes = np.count_nonzero(on[1:] != on[:-1], axis=0)
    repeated = (changes >= 2) & (amplitude >= minimum_amplitude) & (peak >= minimum_peak)
    if np.count_nonzero(repeated) < 2:
        return None
    strongest = np.unravel_index(np.argmax(np.where(repeated, amplitude, 0)), amplitude.shape)
    states = on[(slice(None), *strongest)]
    transitions = np.flatnonzero(states[1:] != states[:-1])
    return observed_indices[transitions[0]], observed_indices[transitions[-1] + 1]


def review_track(cv2, track, marks, stride, review_all, classify):
    samples = track.samples
    if len(samples) < 3:
        return
    if sum(s.box[2] - s.box[0] >= 24 and s.box[3] - s.box[1] >= 18 for s in samples) < 3:
        return
    emergency_scores = [s.confidence for s in samples if s.label == "emergency vehicle"]
    if any(score >= 0.8 for score in emergency_scores) or sum(score >= 0.65 for score in emergency_scores) >= 2:
        track.vehicle = "yes"
    commercial = sum(s.label in {"truck", "bus"} for s in samples) >= 2
    ambiguous = bool(emergency_scores) or commercial or np.median([s.confidence for s in samples]) < 0.70
    if track.vehicle != "yes" and not (review_all or ambiguous):
        return
    if track.vehicle == "no" and not emergency_scores:
        return

    interval = flashing_interval(
        cv2, samples, faint_blue=track.vehicle == "yes" or bool(emergency_scores) or commercial,
    )
    if interval is None:
        return
    if track.vehicle != "yes":
        track.vehicle = classify(cv2, samples)
    if track.vehicle != "yes":
        return
    start, end = interval
    confirmed = samples[start:end + 1]
    for left, right in zip(confirmed, confirmed[1:]):
        gap = right.frame - left.frame
        stop = right.frame if gap <= 2 * stride else left.frame + 1
        for frame in range(max(left.frame, track.marked_until + 1), stop):
            fraction = (frame - left.frame) / gap
            box = tuple(round(a + (b - a) * fraction) for a, b in zip(left.box, right.box))
            marks[frame].append(box)
    if confirmed[-1].frame > track.marked_until:
        marks[confirmed[-1].frame].append(confirmed[-1].box)
        track.marked_until = confirmed[-1].frame


def find_flashing_vehicles(cv2, source, fps, detections_for_frame, review_all, classify):
    stride = max(1, round(fps / 9))
    marks = defaultdict(list)
    tracks = []
    capture = cv2.VideoCapture(str(source))
    print("Szukam pojazdów i porównuję lampy w kolejnych klatkach.", flush=True)
    try:
        frame_index = -1
        while capture.grab():
            frame_index += 1
            if frame_index % stride:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            active = []
            for track in tracks:
                if frame_index - track.last_frame <= 2 * stride:
                    active.append(track)
                elif track.samples:
                    review_track(cv2, track, marks, stride, review_all, classify)
            tracks = active
            candidates = []
            detections = sorted(
                detections_for_frame(frame),
                key=lambda detection: (detection[1] == "emergency vehicle", detection[2]),
                reverse=True,
            )
            for box, label, score in detections:
                if label in REVIEW_CLASSES and all(overlap(box, d[0]) < 0.7 for d in candidates):
                    candidates.append((box, label, score))
            unmatched = tracks.copy()
            for box, label, score in candidates:
                track = max(unmatched, key=lambda t: overlap(box, t.box), default=None)
                if track is None or overlap(box, track.box) < 0.25:
                    track = Track(frame_index, box)
                    tracks.append(track)
                else:
                    unmatched.remove(track)
                track.last_frame, track.box = frame_index, box
                track.samples.append(Sample(frame_index, box, label, score, make_crop(cv2, frame, box)))
                if len(track.samples) == WINDOW:
                    review_track(cv2, track, marks, stride, review_all, classify)
                    track.samples[:] = track.samples[-2:]
            if frame_index % (stride * 90) == 0:
                print(f"Analiza obrazu · {frame_index / fps:.0f} s filmu", flush=True)
        for track in tracks:
            if track.samples:
                review_track(cv2, track, marks, stride, review_all, classify)
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Błąd połączenia z lokalną Ollamą. {error}") from error
    finally:
        capture.release()
    return marks
