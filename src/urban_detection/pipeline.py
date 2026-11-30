"""Read and check TF Object Detection pipeline.config files before spending money."""
import re

from . import CATEGORY_INDEX

_TOKEN = re.compile(r'#[^\n]*|"[^"]*"|\'[^\']*\'|[{}\[\]:,;]|[^\s{}\[\]:,;#"\']+')


def parse(text: str) -> dict:
    """Parse protobuf text format into {key: [values]}. Nested messages are dicts."""
    tokens = [t for t in _TOKEN.findall(text) if not t.startswith('#')]
    pos = 0

    def message(closing):
        nonlocal pos
        result = {}
        while pos < len(tokens):
            token = tokens[pos]
            pos += 1
            if token == closing:
                return result
            if token in (',', ';'):
                continue
            key = token
            if pos < len(tokens) and tokens[pos] == ':':
                pos += 1
            if pos >= len(tokens):
                break
            value = tokens[pos]
            pos += 1
            if value == '{':
                result.setdefault(key, []).append(message('}'))
            elif value == '[':
                while pos < len(tokens) and tokens[pos] != ']':
                    if tokens[pos] != ',':
                        result.setdefault(key, []).append(tokens[pos].strip('"\''))
                    pos += 1
                pos += 1
            else:
                result.setdefault(key, []).append(value.strip('"\''))
        if closing is not None:
            raise ValueError('Unbalanced braces in pipeline config')
        return result

    return message(None)


def get(node: dict, path: str):
    """First value at a dotted path, e.g. get(cfg, 'train_config.batch_size')."""
    for key in path.split('.'):
        node = node[key][0]
    return node


def summarize(text: str) -> dict:
    """The settings that go into the experiment tables."""
    cfg = parse(text)
    model = get(cfg, 'model')
    meta = next(iter(model))
    train = get(cfg, 'train_config')
    optimizer = get(train, 'optimizer')
    opt_name = next(k for k in optimizer if k.endswith('_optimizer'))
    schedule = get(optimizer, f'{opt_name}.learning_rate')
    schedule_name = next(iter(schedule))
    lr = get(schedule, schedule_name)
    return {
        'meta_architecture': meta,
        'feature_extractor': get(model, f'{meta}.feature_extractor.type'),
        'num_classes': int(get(model, f'{meta}.num_classes')),
        'batch_size': int(get(train, 'batch_size')),
        'num_steps': int(get(train, 'num_steps')),
        'optimizer': opt_name,
        'lr_schedule': schedule_name,
        'learning_rate_base': float(get(lr, 'learning_rate_base')),
        'total_steps': int(get(lr, 'total_steps')),
        'warmup_steps': int(get(lr, 'warmup_steps')),
        'warmup_learning_rate': float(get(lr, 'warmup_learning_rate')),
        'augmentations': [next(iter(o)) for o in train.get('data_augmentation_options', [])],
        'fine_tune_checkpoint': get(train, 'fine_tune_checkpoint'),
        'fine_tune_checkpoint_type': get(train, 'fine_tune_checkpoint_type'),
        'metrics_set': get(cfg, 'eval_config.metrics_set'),
        'train_input_path': get(cfg, 'train_input_reader.tf_record_input_reader.input_path'),
        'eval_input_path': get(cfg, 'eval_input_reader.tf_record_input_reader.input_path'),
    }


def validate(text: str, num_train_steps: int, label_ids=tuple(CATEGORY_INDEX)) -> list:
    """Return a list of problems. An empty list means the config is consistent."""
    s = summarize(text)
    problems = []
    if s['num_classes'] < max(label_ids):
        problems.append(
            f"num_classes is {s['num_classes']} but the label map uses id {max(label_ids)}; "
            'objects with a larger id are silently ignored in training')
    if s['num_steps'] != num_train_steps:
        problems.append(f"num_steps {s['num_steps']} != num_train_steps {num_train_steps}")
    if s['total_steps'] != num_train_steps:
        problems.append(f"LR schedule total_steps {s['total_steps']} != num_train_steps {num_train_steps}")
    if s['warmup_steps'] >= num_train_steps:
        problems.append('training would never leave the learning rate warmup')
    if s['warmup_learning_rate'] > s['learning_rate_base']:
        problems.append('warmup_learning_rate is larger than learning_rate_base')
    if s['fine_tune_checkpoint'] != 'checkpoint/ckpt-0':
        problems.append("fine_tune_checkpoint must be 'checkpoint/ckpt-0'")
    if s['fine_tune_checkpoint_type'] != 'detection':
        problems.append("fine_tune_checkpoint_type must be 'detection' for a COCO checkpoint")
    if s['metrics_set'] != 'coco_detection_metrics':
        problems.append('metrics_set must be coco_detection_metrics so that all models are comparable')
    if '/data/train/' not in s['train_input_path']:
        problems.append('train_input_reader does not read the train channel')
    if '/data/val/' not in s['eval_input_path']:
        problems.append('eval_input_reader does not read the val channel')
    return problems
