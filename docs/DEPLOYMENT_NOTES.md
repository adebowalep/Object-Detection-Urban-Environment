# Deployment notes

- Resources: `Model`, `EndpointConfig`, `Endpoint`, all with the same generated name, one `ml.g4dn.xlarge`.
- Request: `{"instances": [<640x640x3 RGB uint8 as nested lists>]}`. Response: `predictions[0]` with
  `detection_boxes` (normalized ymin, xmin, ymax, xmax), `detection_classes`, `detection_scores`.
- Classes: 1 vehicle, 2 pedestrian, 4 cyclist. Id 3 is unused and filtered out.
- Serving container is TensorFlow 2.13 to match training; the starter used 2.8.
- Billing runs from creation until deletion. The notebook refuses to create a second endpoint.

## If a class never appears in the video

Check `outputs/detection_summary.json`, which counts boxes at 0.3 to 0.6.

1. If the class appears below 0.6, you may set `SCORE_THRESHOLD` lower (for example 0.4), rerun from
   the detection loop, and **state the threshold in the write-up**. Check the boxes are plausible.
2. If it does not appear at any useful threshold, check that model's per-class AP. The honest fix is
   more training (a new, billed job) or deploying the model with the better cyclist AP and explaining why.

Never draw or edit detections by hand.
