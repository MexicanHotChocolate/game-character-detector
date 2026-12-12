# Game character detector (YOLOv8 nano)

A small computer vision model that finds characters in video game screenshots. I trained it on my own CPU, because support for AI training on my Intel Battlemage graphics card was rough.

This repo has the trained model, an OpenVINO version for Intel hardware, the training graphs and the raw training log.

![Summary of the training run](graphs/summary.png)

## Results

| Tested on | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Validation set | 1,150 | 82.8% | 80.7% | 83.9% | 59.8% |
| Only clips never seen in training | 460 | 81.3% | 74.6% | **78.3%** | 48.5% |

The second row is the more honest one. Many validation images come from the same video clips as the training images, so I also scored the model on clips it had never seen.

mAP50 measures how well the model finds the right objects and puts a box in the right place. 100% is perfect.

## Training

| | |
|---|---|
| Base model | YOLOv8 nano, pretrained |
| Training images | 4,129 |
| Images with no character in them | 724, so it learns what to ignore |
| Image size | 640 |
| Epochs | 239 of 300, stopped early once it quit improving |
| Hardware | CPU only |
| Time | 37.6 hours |
| Classes | `teammate`, `player` |

My earlier run was YOLO11 nano for 50 epochs. It reached 79.5% mAP50 in 7.6 hours.

![Loss and accuracy for every epoch](graphs/training-curves.png)

## OpenVINO version

My graphics card was no help for training, but it runs the finished model really well. I converted the model to OpenVINO, Intel's format for running AI models, and timed it on my PC.

| Running on | Time per image | Images per second |
|---|---|---|
| PyTorch, CPU | 34.6 ms | 29 |
| OpenVINO, CPU | 13.6 ms | 73 |
| OpenVINO, Intel Arc B570 | **3.1 ms** | **318** |

That is about 11 times faster on the graphics card than where I started. Accuracy drops by about one point: 82.6% mAP50 on the validation set and 77.5% on clips never seen in training.

Times are the median of 200 images at 640 size, one at a time. They cover preparing the image, running the model and reading the result, but not loading the file from disk. The CPU is a Ryzen 9 7900X.

## Graphs

| File | What it shows |
|---|---|
| [training-curves.png](graphs/training-curves.png) | Loss and accuracy for every epoch |
| [precision-recall.png](graphs/precision-recall.png) | How many it finds against how often it is right |
| [f1-confidence.png](graphs/f1-confidence.png) | The best confidence setting |
| [confusion-matrix.png](graphs/confusion-matrix.png) | What it gets right and wrong |
| [training-log.csv](graphs/training-log.csv) | The raw numbers |

## Use it

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("game-character-detector.pt")
model.predict("screenshot.png", conf=0.5, save=True)
```

For the OpenVINO version:

```bash
pip install ultralytics openvino
```

```python
from ultralytics import YOLO

model = YOLO("game-character-detector_openvino_model", task="detect")
model.predict("screenshot.png", conf=0.5, device="intel:gpu")  # or "intel:cpu"
```

## What I would do next

- Split the data by video clip, so no clip is in both training and validation
- Add more images of far away and partly hidden characters

## Credits and license

- Dataset: open source, from [Roboflow Universe](https://universe.roboflow.com/aimbot-no9il/rivals-jbljn), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I renamed the classes. The images are not included here.
- I also labeled a small number of images myself (under 100) while experimenting.
- Trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). This repo uses the same license, AGPL-3.0.
