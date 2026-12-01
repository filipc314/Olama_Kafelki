import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "mayaku-m-det-street-fp16.mlpackage"
VEHICLES = {
    "bicycle", "bus", "car", "construction vehicle", "e-scooter",
    "emergency vehicle", "motorcycle", "three-wheeler", "trailer", "train", "truck",
}


def vehicle_detections(predictor, frame, confidence):
    detections = predictor(frame, conf=confidence)
    height, width = frame.shape[:2]
    names = predictor.class_names
    for box, score, label in zip(detections.boxes, detections.scores, detections.labels):
        name = names[int(label)]
        if name not in VEHICLES:
            continue
        x1, y1, x2, y2 = (round(float(value)) for value in box)
        x1, x2 = (min(max(x, 0), width - 1) for x in (x1, x2))
        y1, y2 = (min(max(y, 0), height - 1) for y in (y1, y2))
        if x1 >= x2 or y1 >= y2:
            continue
        yield (x1, y1, x2, y2), name, float(score)


def draw_box(cv2, frame, box, caption, color):
    x1, y1, x2, y2 = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(caption, font, 0.55, 1)
    text_y = max(y1 - baseline - 3, text_height + 3)
    text_x = min(x1, max(0, frame.shape[1] - text_width - 8))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(
        frame, (text_x, text_y - text_height - 3),
        (text_x + text_width + 7, text_y + baseline + 2), color, -1,
    )
    cv2.putText(frame, caption, (text_x + 3, text_y), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def process_video(cv2, predictor, source, output, confidence, emergency_mode=False, review_all=False):
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Nie można odczytać obrazu lub FPS z pliku {source}")
        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        height, width = frame.shape[:2]
        audio_input = ["-i", str(source)]
        audio_output = ["-map", "1:a:0?", "-c:a", "aac"]
        marks = None
        if emergency_mode:
            from emergency import find_flashing_vehicles, local_classifier

            with local_classifier() as classify:
                marks = find_flashing_vehicles(
                    cv2, source, fps,
                    lambda image: vehicle_detections(predictor, image, confidence),
                    review_all, classify,
                )
            audio_input = audio_output = []
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            *audio_input, "-map", "0:v:0", *audio_output,
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".mayaku-", dir=output.parent) as temp_dir:
            temporary_output = Path(temp_dir) / "wynik.mp4"
            with subprocess.Popen([*command, str(temporary_output)], stdin=subprocess.PIPE) as encoder:
                try:
                    frames = vehicle_frames = 0
                    while ok:
                        if marks is None:
                            boxes = [(box, f"{name} {score:.0%}", (72, 220, 80))
                                     for box, name, score in vehicle_detections(predictor, frame, confidence)]
                        else:
                            boxes = [(box, "EMERGENCY | FLASHING LIGHTS", (0, 165, 255))
                                     for box in marks.get(frames, [])]
                        for box, caption, color in boxes:
                            draw_box(cv2, frame, box, caption, color)
                        vehicle_frames += bool(boxes)
                        encoder.stdin.write(frame.tobytes())
                        frames += 1
                        if frames == 1 or frames % 100 == 0:
                            total = f"/{frame_total}" if frame_total else ""
                            print(f"Przetworzono {frames}{total} klatek", flush=True)
                        ok, frame = capture.read()
                except BaseException:
                    if encoder.poll() is None:
                        encoder.terminate()
                    raise
                finally:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg nie zapisał filmu wynikowego.")
            output.hardlink_to(temporary_output)
        return frames, vehicle_frames
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description="Wykryj pojazdy w MP4 z Mayaku Medium.")
    parser.add_argument("film", type=Path, help="wejściowy plik MP4")
    parser.add_argument("-o", "--output", type=Path, help="ścieżka do nowego pliku MP4")
    parser.add_argument("--conf", type=float, default=0.4, help="próg detekcji od 0 do 1 (domyślnie 0.4)")
    parser.add_argument("--emergency", action="store_true", help="oznacz pojazdy ratunkowe z migającymi lampami")
    parser.add_argument("--review-all", action="store_true", help="w trybie --emergency sprawdzaj też pewne detekcje zwykłych aut")
    args = parser.parse_args()

    source = args.film.expanduser().resolve()
    suffix = "emergency" if args.emergency else "pojazdy"
    output = args.output or ROOT / "wyniki" / f"{source.stem}_{suffix}.mp4"
    output = output.expanduser().resolve()
    if source.suffix.lower() != ".mp4" or not source.is_file():
        parser.error(f"Podaj istniejący plik MP4. Otrzymano {source}")
    if output.suffix.lower() != ".mp4" or output.exists():
        parser.error(f"Podaj ścieżkę do nowego pliku MP4. Otrzymano {output}")
    if not 0 < args.conf <= 1:
        parser.error("--conf musi być większe od 0 i nie większe niż 1")
    if args.review_all and not args.emergency:
        parser.error("--review-all wymaga --emergency")
    if not shutil.which("ffmpeg"):
        parser.error("Brakuje FFmpeg. Na macOS zainstaluj go poleceniem brew install ffmpeg.")
    if not MODEL.is_dir():
        parser.error(f"Brakuje modelu w {MODEL}. Instrukcja pobrania jest w README.md.")

    try:
        import cv2
        from mayaku import from_pretrained

        print(f"Mayaku Medium Core ML · {source.name}", flush=True)
        predictor = from_pretrained(MODEL)
        frames, vehicle_frames = process_video(cv2, predictor, source, output, args.conf, args.emergency, args.review_all)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Błąd: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Przerwano przetwarzanie.", file=sys.stderr)
        return 130
    print(f"Zapisano {output}")
    label = "pojazdem ratunkowym z migającymi lampami" if args.emergency else "pojazdem"
    print(f"Klatki z oznaczonym {label}: {vehicle_frames}/{frames}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
