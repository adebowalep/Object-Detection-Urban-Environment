#!/usr/bin/env python3
"""Charts for reports/CYCLIST_FAILURE_ANALYSIS.md, drawn from the saved artifacts only (no dataset images)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from urban_detection import failure_analysis as fa  # noqa: E402

TITLES = {'efficientdet_d1': 'EfficientDet D1', 'faster_rcnn_resnet50': 'Faster R-CNN',
          'faster_rcnn_resnet50_cyclist': 'Faster R-CNN, cyclists oversampled', 'ssd_mobilenet_v2_fpnlite': 'SSD MobileNet V2'}


def main():
    data = fa.assemble()
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    balance = data['class_balance']['train']['share_of_objects']
    ax.bar(list(balance), [v * 100 for v in balance.values()], color=['#3b6ea5', '#d98e04', '#b23a48'])
    ax.set_yscale('log')
    ax.set_ylim(top=200)
    ax.set_ylabel('share of training objects (%, log scale)')
    ax.set_title('Class balance (train)')
    for i, (name, share) in enumerate(balance.items()):
        ax.text(i, share * 100 * 1.15, f'{share * 100:.2f}%', ha='center')

    ax = axes[1]
    for key, points in data['ap_by_checkpoint'].items():
        ax.plot([p['checkpoint'] for p in points], [p['cyclist'] for p in points], marker='o', label=TITLES[key])
    ax.set_xticks(range(1, 6))
    ax.set_xlabel('checkpoint index (last = final model); EfficientDet and SSD stay at 0')
    ax.set_ylabel('cyclist AP (validation)')
    ax.set_title('Cyclist AP at each checkpoint')
    ax.legend(fontsize=8)

    ax = axes[2]
    labels, found, ci_low, ci_high = [], [], [], []
    for model in ('faster_rcnn_resnet50', 'faster_rcnn_resnet50_cyclist'):
        for split in ('val', 'train'):
            entry = data['score_recall'][model][split]
            k, n = entry['count_at_0.6'], entry['labelled_boxes']
            low, high = fa.wilson_interval(k, n)
            labels.append(f"{'oversampled' if model.endswith('cyclist') else 'baseline'}\n{'unseen' if split == 'val' else 'trained on'}")
            found.append(k / n)
            ci_low.append(k / n - low)
            ci_high.append(high - k / n)
    ax.bar(labels, found, yerr=[ci_low, ci_high], capsize=4, color=['#3b6ea5', '#9db8d6', '#3b6ea5', '#9db8d6'])
    ax.set_ylabel('labelled cyclists with a prediction scoring at least 0.6')
    ax.set_title('Faster R-CNN: seen versus unseen cyclists\n(raw scores; 95% Wilson interval)')
    figure.tight_layout()
    target = ROOT / 'reports' / 'figures' / 'cyclist_analysis.png'
    figure.savefig(target, dpi=130)
    print(f'Wrote {target}')


if __name__ == '__main__':
    main()
