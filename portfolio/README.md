# Project walkthrough

Read these in order. Each notebook explains the decisions and shows the saved results of the real runs.

| Notebook | Question it answers |
|---|---|
| [1. Dataset analysis](01_dataset_analysis.ipynb) | What is in the data, and what will be hard? |
| [2. EfficientDet D1](02_efficientdet_d1_baseline.ipynb) | How good is the baseline, and why does it miss cyclists? |
| [3. SSD MobileNet V2](03_ssd_mobilenet_v2_fpnlite.ipynb) | What does a light, fast detector give up? |
| [4. Faster R-CNN and comparison](04_faster_rcnn_resnet50.ipynb) | Does a two-stage detector help, and which model wins? |
| [5. Deployment and video](05_deployment_and_video.ipynb) | How does the selected model behave when deployed? |
| [6. Cyclists](06_cyclists.ipynb) | Does oversampling help, and what does the deployed model find? |
| [7. YOLO benchmark](07_yolo_benchmark.ipynb) | How far does a current single-stage detector get? |

Street images come from the [Waymo Open Dataset](https://waymo.com/open/) and remain subject to
[its terms](https://waymo.com/open/terms/).
