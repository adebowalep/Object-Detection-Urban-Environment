# Plan: a small custom cyclist dataset (later project)

Status: **plan only, not started.** Decision point: after the resolution and schedule experiments
(`configs/experiments/`), because their results change what the dataset is for.

## Why

The cyclist analysis ([reports/CYCLIST_FAILURE_ANALYSIS.md](../reports/CYCLIST_FAILURE_ANALYSIS.md)) rests on 42
validation cyclists from only 4 driving segments, and 214 training cyclists from 22. Two weaknesses follow, and a
new dataset addresses them differently:

| Use | What it fixes | Cost | Certainty it helps |
|---|---|---|---|
| **A. Independent test set** (never trained on) | Evaluation: far narrower uncertainty, and a check that results hold outside Waymo's segments | labelling only, no cloud spend | high |
| **B. Extra training data** | Too few distinct cyclist scenes (hypothesis; oversampling the same scenes failed) | labelling plus one or two training runs (about 0.3 to 3 USD) | uncertain: different cameras may not transfer to the Waymo validation set |

Do A first. B only if A shows that models fail on new scenes and the resolution experiments do not explain it.

## Targets

| Item | Target | Reason |
|---|---|---|
| Distinct scenes | 30 or more (a scene = one place and time; frames from one video count as one) | frames from one scene are not independent |
| Cyclist boxes | about 200 or more | with 200 boxes a 20% rate has a 95% interval of about plus or minus 5.5 points, against about plus or minus 12 now |
| Negatives | 30 to 50 images with no cyclist but pedestrians, bikes parked, scooters | needed to measure false positives, which the current files cannot |
| Total images | 300 to 500 | |

Vary: daylight and dusk, distance (near and far), road type, bike lane versus shared road, riders alone and in groups,
partial occlusion, e-scooters and motorbikes as look-alikes.

## Collection

- Your own photos or video frames, or openly licensed images whose licence permits this use; record the licence
  per image. No images scraped from sources that forbid it.
- Pull frames from video at least 2 seconds apart and keep at most 5 per scene.
- Prefer a camera setup close to a car-mounted view (forward-facing, street level) so that the domain is comparable to
  the Waymo frames; also keep a few phone-height views, tagged as such.
- Record per image: `image_id`, `scene_id`, date, location type (not exact coordinates), camera, lighting, source,
  licence.

## Labelling

- Tool: CVAT or LabelImg, exported as COCO JSON. The repository's scorer needs boxes in pixel coordinates and the
  class ids 1, 2, 4 (vehicle, pedestrian, cyclist); only cyclists are required, but label pedestrians and vehicles too
  if you want comparable false-positive counts.
- **Definition of cyclist: first read how the Waymo dataset defines it and use the same box convention** (rider and
  bicycle in one box or not). If the convention differs, scores between the two sets are not comparable. This has not
  been checked yet.
- Speed-up: pre-label with the YOLO26-medium weights, then correct by hand. Correct all boxes, including the ones the
  model missed; do not only delete wrong boxes, or the labels inherit the model's blind spots and the test set favours
  that model.
- Flags per box: `occluded` (partly hidden), `truncated` (cut by the image edge), `small` (under 32 px high).
- Quality: a second pass over 10% of images, count disagreements, fix the guideline, repeat if more than 5% differ.
- Estimated effort: 5 to 10 hours for 300 to 500 images with pre-labelling (a guess, to be replaced by a measurement on
  the first 50 images).

## Splits and rules

1. **Test set:** whole scenes, frozen once labelled, never used for training, tuning or choosing thresholds.
2. **Training additions (use B):** different scenes from the test set; never the same scene on both sides.
3. The Waymo validation set stays as it is. Report the three results separately: Waymo validation, custom test, and
   Waymo plus custom training on both.
4. Report cyclist results with intervals that account for scenes (bootstrap over scenes, not over boxes).

## Where it lives

- **Not committed:** the images (privacy and licence). Commit only a manifest (`image_id`, `scene_id`, checksum,
  flags, licence), the labelling guideline, and the evaluation results.
- Faces and number plates: blur before sharing anywhere, or keep the images private.
- A model trained on both the custom and Waymo data is still covered by the Waymo terms ([NOTICE.md](../NOTICE.md)).
- Do not put personal information (names, home locations) in file names, tags or metadata.

## Steps

1. Read Waymo's cyclist definition; write a one-page labelling guideline.
2. Collect and label 50 images; measure the time per image and revise the targets.
3. Finish the test set (use A); score the five existing models with `urban_detection.yolo.evaluate` and the TF
   weights on a CPU. No cloud spend.
4. Decide on use B from the results; if yes, add training scenes and run one YOLO job with `--seed 0` against the
   matched baseline.
5. Record everything with `urban_detection.experiment_record.new_record` and add a report to `reports/`.

## Open questions

- Which camera and which cities you can sample from.
- Whether you are willing to blur faces if the images are ever published.
- The Waymo box convention for cyclists.
