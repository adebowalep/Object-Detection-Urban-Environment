<!-- source: 2_run_inference/2_deploy_model.ipynb -->
# Urban object detection 5: deployment and detection video

The selected model is served from a SageMaker real-time endpoint, run over a sequence of street frames, turned
into an annotated video, and then removed so that nothing keeps billing.

## Environment

<!-- cell: 39ee3c39 quiet -->

<!-- cell: 0c4fce36 -->

<!-- cell: 7aa754db -->

<!-- cell: e99500c6 quiet -->

## Choosing the model artifact

The artifact is read from the recorded selection and checked against a completed training job.

<!-- cell: 60a8b9eb -->

<!-- cell: b0b939f7 -->

## Deploying the endpoint

Deployment needs explicit confirmation, because the endpoint is billed from creation until deletion.

<!-- cell: dd742450 -->

<!-- cell: e62a07e3 -->

## Running inference on the frames

<!-- cell: 6b0f7a33 -->

<!-- cell: 57eb5207 -->

<!-- cell: f4238ad8 -->

Only detections above the score threshold are drawn. A higher threshold gives fewer false positives but can
hide weak detections, so counts at several thresholds are saved as well.

<!-- cell: 404eaa51 -->

<!-- cell: 1e181110 -->

## Example detections

<!-- cell: cd00a016 -->

<!-- cell: 19521947 -->

## Detection video

<!-- cell: 325bf117 -->

## Cyclist score check

<!-- cell: 934433be-99b6-4187-8917-77c162ab6ea8 -->

## Cleanup

The endpoint, its configuration and the model resource are deleted, and the deletion is verified.

<!-- cell: 3a81a2dc -->

<!-- cell: 8041e3de -->

## Deployment results

| Measure | Value |
|---|---|
| Endpoint | one ml.g4dn.xlarge, InService after 5.0 minutes |
| Frames processed | 100 |
| Request latency, median / 95th percentile | 436 ms / 471 ms (round trip, including JSON encoding) |
| Video written | AVI and MP4, 100 frames, 640 x 640, 10 frames per second |
| Cleanup | endpoint, configuration and model deleted and verified |

Boxes drawn or counted across all frames, by score threshold. These are counts on unlabelled frames, **not an
accuracy measurement**.

| Threshold | Vehicle | Pedestrian | Cyclist |
|---|---|---|---|
| 0.3 | 1,305 | 1,646 | 0 |
| 0.4 | 1,094 | 1,281 | 0 |
| 0.5 | 929 | 1,015 | 0 |
| 0.6 (drawn) | 800 | 821 | 0 |

**Cyclists were not detected.** No cyclist box reached a score of 0.3 in any frame. This is consistent with the
model's low cyclist AP (0.0267), but the frames are unlabelled, so how many cyclists they show has not been
measured here.

| Highest cyclist score in a frame, at least | 0.01 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| Frames (of 100) | 56 | 31 | 10 | 1 |

The single highest cyclist score was 0.23 ([details](../outputs/cyclist_scores.json)).

**What the video shows.** In a sample of 17 frames, no one riding a bicycle was visible. At the start a person
stands with a bicycle and is boxed as a pedestrian. A threshold low enough to draw cyclists would therefore
risk showing false detections, so it was not lowered.

![Endpoint reaching InService](../evidence/screenshots/E09_notebook_endpoint_inservice.png)

![Cleanup verified](../evidence/screenshots/E13_notebook_cleanup_verified.png)

## What would come next

Repeating cyclist images was tried afterwards and did not help; see [the cyclist follow-up](06_cyclists.ipynb),
which also shows the deployed model on frames with cyclists. Not yet run: more distinct cyclist data, a
feature-pyramid version of Faster R-CNN or a higher input resolution, and longer training.

