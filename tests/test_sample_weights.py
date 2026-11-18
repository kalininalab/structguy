"""Do the sample weights reach xgboost on the external memory path, and in the right row order?

The weights are cut per batch by support_classes.Iterator, which does not see the chunk boundaries,
so the risk is a silent misalignment: weights that belong to other rows train just as quietly as
correct ones. This builds an ExtMemQuantileDMatrix over two chunks with known weights and reads them
back out of the matrix, also with a batch size that splits the chunks further.

    python tests/test_sample_weights.py
"""

import os
import shutil
import sys
import tempfile

import numpy
import ray
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structguy.support_classes import Iterator  # noqa: E402

failures = []


def check(condition, message):
    if not condition:
        failures.append(message)
        print(f'FAIL: {message}')
    else:
        print(f'ok: {message}')


work = tempfile.mkdtemp(prefix = 'weight_test_')
start = os.getcwd()
ray.init(num_cpus = 2, include_dashboard = False, log_to_driver = False)
try:
    os.chdir(work)
    rows, cols = 40, 3
    rng = numpy.random.default_rng(0)
    X = rng.normal(size = (rows, cols)).astype(numpy.float32)
    y = rng.normal(size = rows).astype(numpy.float32)
    # a weight no two rows share, so a shifted or reordered vector cannot pass
    weights = (1.0 + numpy.arange(rows)).astype(numpy.float32)

    extra = ray.put((['f0', 'f1', 'f2'], ['q', 'q', 'q'], [0, 1, 2]))
    chunks = []
    for i, part in enumerate([slice(0, 25), slice(25, 40)]):
        x_path, y_path = os.path.join(work, f'X{i}.npy'), os.path.join(work, f'y{i}.npy')
        numpy.save(x_path, X[part])
        numpy.save(y_path, y[part])
        chunks.append((x_path, y_path, extra))

    # one batch per chunk
    it = Iterator(file_paths = chunks, device = 'cpu', max_batch_bytes = None, weights = weights)
    matrix = xgb.ExtMemQuantileDMatrix(it, enable_categorical = True)
    got = numpy.asarray(matrix.get_weight())
    check(matrix.num_row() == rows, f'every row is in the matrix: {matrix.num_row()}')
    check(got.shape == weights.shape and numpy.allclose(got, weights),
          f'the weights arrive in row order: {got[:4]} ... {got[-2:]}')

    # several batches per chunk: 3 columns of float32 = 12 bytes per row, so ~7 rows per batch
    it_small = Iterator(file_paths = chunks, device = 'cpu', max_batch_bytes = 84, weights = weights)
    matrix_small = xgb.ExtMemQuantileDMatrix(it_small, enable_categorical = True)
    got_small = numpy.asarray(matrix_small.get_weight())
    check(it_small.n_batches > len(chunks), f'the chunks were split into more batches: {it_small.n_batches}')
    check(got_small.shape == weights.shape and numpy.allclose(got_small, weights),
          'the weights stay aligned when a chunk is split over several batches')

    # without weights nothing is passed, and the matrix says so
    it_none = Iterator(file_paths = chunks, device = 'cpu', max_batch_bytes = None, weights = None)
    matrix_none = xgb.ExtMemQuantileDMatrix(it_none, enable_categorical = True)
    check(len(numpy.asarray(matrix_none.get_weight())) == 0,
          'without a weight vector the matrix carries no weights')

    # and the weights change what is learned
    params = {'objective': 'reg:squarederror', 'max_depth': 2, 'device': 'cpu'}
    plain = xgb.train(params, matrix_none, num_boost_round = 5).predict(matrix_none)
    heavy = xgb.train(params, matrix, num_boost_round = 5).predict(matrix)
    check(not numpy.allclose(plain, heavy), 'a weighted fit differs from an unweighted one')
finally:
    os.chdir(start)
    ray.shutdown()
    shutil.rmtree(work, ignore_errors = True)

print('FAILED' if failures else 'all checks passed', len(failures))
sys.exit(1 if failures else 0)
