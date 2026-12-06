# See.ai

A small command-line tool that finds objects in an image, a webcam feed or
a video file with a pre-trained YOLOv8 model (Ultralytics), draws a labelled
box around each one, and prints the class, confidence and box coordinates.

The default model, `yolov8n.pt`, is the smallest YOLOv8 ("nano"), trained on
the 80 COCO classes. Ultralytics downloads it the first time you run the
tool. A larger model (`yolov8s.pt`, `yolov8m.pt`…) is more accurate but
slower; pass it with `-m`.

`TODO(you):` add a screenshot, and say why you picked YOLOv8n.

## Features

- **Image detection** — detect and annotate objects in any image file
- **Live camera detection** — real-time object detection from a webcam or video file
- **Configurable** — choose your YOLO model and confidence threshold

## Setup

Python 3.10 or newer (the code uses `int | str` type hints).

```bash
pip install -r requirements.txt
```

## Usage

### Detect objects in an image

```bash
python main.py image path/to/image.jpg
```

Save the annotated result instead of displaying it:

```bash
python main.py image path/to/image.jpg -o output.jpg
```

### Real-time detection from a camera

```bash
python main.py camera
```

Use a specific camera index or video file:

```bash
python main.py camera -s 1
python main.py camera -s path/to/video.mp4
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `-m`, `--model` | YOLO model to use | `yolov8n.pt` |
| `-c`, `--confidence` | Minimum detection confidence | `0.5` |
| `-o`, `--output` | Save annotated image to path (image mode) | — |
| `-s`, `--source` | Camera index or video path (camera mode) | `0` |

## Project Structure

```
See.ai/
├── main.py              # CLI entry point
├── src/
│   ├── detector.py      # YOLOv8 object detector
│   ├── camera.py        # Video capture wrapper
│   └── utils.py         # Image I/O and helpers
├── tests/
│   ├── test_detector.py
│   └── test_utils.py
├── requirements.txt
└── .gitignore
```

## How it works

1. `Detector.detect` runs the model with `conf=` set to your threshold
   (default **0.5**), so weaker detections are dropped by Ultralytics itself.
2. Each box comes back as corner coordinates (`xyxy`), a confidence and a
   class index, which is turned into a name with `model.names`.
3. `detect_and_annotate` draws a green box, and a filled green label above
   it, on a copy of the frame.
4. Camera mode runs this on every frame until the stream ends or you press `q`.

## Running Tests

```bash
pip install pytest
pytest
```

The tests load `yolov8n.pt`, so the first run needs internet access to
download it. They check the output types on a blank image, not detection
quality.

## Known limits

- No accuracy or speed measurements yet. `TODO(you):` if you measured FPS on
  your laptop, add it here with the hardware.
- A box at the very top of the image puts its label above the frame, where
  it cannot be seen.
- `resize_image` in `src/utils.py` is not used by the app.
- Every frame is processed at full resolution, one at a time; there is no
  frame skipping for slower machines.

`TODO(you):` if you used AI coding assistants on this, add the line "Built with help from AI coding assistants."
