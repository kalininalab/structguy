"""--eval_dataset: the evaluation dataset as held-out data of the HPO.

learn.load_eval_dataset prepares the evaluation samples like a prediction: the columns of the matrix are those of the
raw feature matrix of the training samples, categorical features carry the training codes, a feature the evaluation
dataset lacks is a column of missing values and samples without a measurement are left out. The processing settings
of the training run are handed to the evaluation config. sampleSpace.put_matrix_to_object_store stores the matrix in
row batches together with the targets and the protein vector, in the layout the external memory training reads.

Only the Config of the evaluation project file and createTrainingSet are stubbed.

Run with: python tests/test_eval_dataset.py
"""
import logging
import os
import sys
import types

import numpy as np
import ray

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from structguy import learn, sampleSpace
from structguy.sampleSpace import SampleSpace

failures = []


def check(label, got, want):
    if got == want:
        print(f'  ok   {label}')
    else:
        print(f'  FAIL {label}\n        got  {got!r}\n        want {want!r}')
        failures.append(label)


def as_list(values):
    return [None if np.isnan(v) else float(v) for v in values]


def make_samples(feature_specs, rows):
    """feature_specs: [(name, type)], rows: [((prot, aac), target, {feature: value})]"""
    samples = SampleSpace()
    for name, f_type in feature_specs:
        samples.addFeature(name, f_type, group='structural')
    samples.ensure_feature_columns()
    block = np.full((len(rows), len(samples.feat_pos_dict)), np.nan)
    for row_nr, (_, _, values) in enumerate(rows):
        for name, value in values.items():
            feature = samples.features[name]
            if feature.f_type == 'categorical':
                value = samples.encode_categories(feature, np.array([value], dtype=object))[0]
            block[row_nr, samples.feat_pos_dict[name]] = value
    meta = [(sample_id, target, 1, '') for sample_id, target, _ in rows]
    samples.add_parsed_rows(meta, block, np.arange(block.shape[1], dtype=np.int64))
    return samples


logger = logging.getLogger('test')

# Training samples: their column order is not the alphabetical one
training = make_samples(
    [('surface_value', 'real'), ('location', 'categorical'), ('conservation', 'real')],
    [
        (('T1', 'A1G'), 0.5, {'surface_value': 0.2, 'location': 'Core', 'conservation': 1.0}),
        (('T1', 'A2G'), 0.1, {'surface_value': 0.9, 'location': 'Surface', 'conservation': 0.3}),
    ],
)

# Evaluation samples: a categorical encoding of their own (Surface first), an unseen category, no conservation column,
# a feature the training set does not have, and two samples without a usable measurement
evaluation = make_samples(
    [('location', 'categorical'), ('surface_value', 'real'), ('extra_feature', 'real')],
    [
        (('E1|function_type=Stability', 'M1A'), 1.5, {'location': 'Surface', 'surface_value': 0.4, 'extra_feature': 7.0}),
        (('E1|function_type=Stability', 'M2A'), None, {'location': 'Core', 'surface_value': 0.6}),
        (('E1|function_type=Stability', 'M3A'), -2.0, {'location': 'Core', 'surface_value': 0.7}),
        (('E2|function_type=Activity', 'K5R'), float('nan'), {'location': 'Core', 'surface_value': 0.1}),
        (('E2|function_type=Activity', 'K6R'), 0.25, {'location': 'Interface', 'surface_value': 0.3}),
    ],
)

training_config = types.SimpleNamespace(
    eval_dataset_path='/nonexistent/eval.structguy_project.conf', logger=logger, logfile=None, verbosity=1, proc_n=4,
    ablation=False, no_evo=True, filterStructuralFeatures=False, impute_missing_values=False,
)

created_configs = []
create_calls = []


def fake_config(path):
    eval_config = types.SimpleNamespace(
        path=path, target_values='#scaled_effect', regression=True, dataset_name='test_eval',
        logger=None, logfile='eval.log', verbosity=5, proc_n=99, ablation=True, no_evo=False,
        filterStructuralFeatures=True, impute_missing_values=True, overwrite=True, predict_mode=False,
    )
    created_configs.append(eval_config)
    return eval_config


def fake_create_training_set(config, external_impute=None, for_prediction=False, combination_names=None, **kwargs):
    create_calls.append((external_impute, for_prediction, combination_names))
    return evaluation


learn.Config = fake_config
learn.featureGenerator.createTrainingSet = fake_create_training_set

print('evaluation samples in the columns and codes of the training set')
matrix, targets, sample_ids = learn.load_eval_dataset(training_config, training)
eval_config = created_configs[0]
check('config of the evaluation project file', eval_config.path, training_config.eval_dataset_path)
check('processing settings of the training run',
      [eval_config.verbosity, eval_config.proc_n, eval_config.ablation, eval_config.no_evo, eval_config.filterStructuralFeatures, eval_config.impute_missing_values],
      [1, 4, False, True, False, False])
check('no overwrite, prediction mode', [eval_config.overwrite, eval_config.predict_mode], [False, True])
check('prepared for prediction, no imputation, no combination features', create_calls, [(None, True, [])])
check('samples with a measurement', sample_ids,
      [('E1|function_type=Stability', 'M1A'), ('E1|function_type=Stability', 'M3A'), ('E2|function_type=Activity', 'K6R')])
check('their targets', list(targets), [1.5, -2.0, 0.25])
check('matrix shape: the columns of the training matrix', matrix.shape, (3, len(training.feat_pos_dict)))
col = training.feat_pos_dict
check('numeric feature in its training column', as_list(matrix[:, col['surface_value']]), [0.4, 0.7, 0.3])
training_codes = training.features['location'].category_map
check('categorical feature in training codes, unseen category missing', as_list(matrix[:, col['location']]),
      [float(training_codes['Surface']), float(training_codes['Core']), None])
check('feature the evaluation dataset lacks: missing', as_list(matrix[:, col['conservation']]), [None, None, None])

print('a dataset without measurements is refused')
no_targets = make_samples([('surface_value', 'real')], [(('E3', 'A1G'), None, {'surface_value': 0.5})])
learn.featureGenerator.createTrainingSet = lambda *args, **kwargs: no_targets
try:
    learn.load_eval_dataset(training_config, training)
    check('ValueError raised', False, True)
except ValueError:
    check('ValueError raised', True, True)

print('the held-out data in the object store')
ray.init(num_cpus=1, include_dashboard=False, log_to_driver=False)
try:
    # Tiny GPU: three rows per batch
    sampleSpace.get_gpu_memory = lambda: [3 / 600]
    store_config = types.SimpleNamespace(vram_limit=1.0, threads_per_gpu=1, logger=logger)
    big_matrix = np.arange(8 * 2, dtype=np.float64).reshape(8, 2)
    big_targets = np.linspace(0.0, 0.7, 8)
    prot_vec = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    file_paths, prot_vec_ref = sampleSpace.put_matrix_to_object_store(big_matrix, big_targets, prot_vec, store_config)
    x_batches = [ray.get(x_ref) for x_ref, _ in file_paths]
    y_batches = [ray.get(y_ref) for _, y_ref in file_paths]
    check('several batches', len(file_paths) > 1, True)
    check('float32 batches', {batch.dtype.name for batch in x_batches}, {'float32'})
    check('rows in order', np.concatenate(x_batches).tolist(), big_matrix.astype(np.float32).tolist())
    check('targets in order', np.concatenate(y_batches).tolist(), big_targets.tolist())
    check('protein vector', ray.get(prot_vec_ref).tolist(), prot_vec.tolist())
finally:
    ray.shutdown()

if failures:
    print(f'\n{len(failures)} failures')
    sys.exit(1)
print('\nall ok')
