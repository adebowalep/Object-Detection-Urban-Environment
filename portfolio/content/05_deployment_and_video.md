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

## Cleanup

The endpoint, its configuration and the model resource are deleted, and the deletion is verified.

<!-- cell: 3a81a2dc -->

<!-- cell: 8041e3de -->
