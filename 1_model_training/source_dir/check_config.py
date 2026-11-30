"""Free pre-flight check, run inside the training image on the notebook instance:
parse pipeline.config, build the model and run one forward pass."""
import sys

import tensorflow as tf
from object_detection.builders import model_builder
from object_detection.utils import config_util

configs = config_util.get_configs_from_pipeline_file(sys.argv[1])
model = model_builder.build(configs['model'], is_training=False)
image, shapes = model.preprocess(tf.zeros([1, 640, 640, 3]))
outputs = model.predict(image, shapes)
detections = model.postprocess(outputs, shapes)
assert tf.io.gfile.exists('checkpoint/ckpt-0.index'), 'pretrained checkpoint is missing'
reader = tf.train.load_checkpoint('checkpoint/ckpt-0')
print(f'Checkpoint variables: {len(reader.get_variable_to_shape_map())}')
print('Config OK:', {k: tuple(v.shape) for k, v in detections.items() if hasattr(v, 'shape')})
