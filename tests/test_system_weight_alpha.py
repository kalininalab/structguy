"""system_weight_alpha: per-system sample weighting as a hyperparameter.

A (similarity system, function type) unit gets total weight proportional to its sample count ** alpha,
scaled so every function type keeps the total weight its sample count gives it. alpha 1.0 is plain
per-sample weighting, i.e. no reweighting, and is the default.

The one property everything else depends on: these matrices are put into the object store ONCE, before
the first HPO round, so the stored object must be the alpha-independent BASIS (unit size, type index)
and the weights must be derived per fit. A test that only checked sample_weight_vector would miss that,
which is exactly how the earlier type_sample_counts bug survived its unit test.

1. the basis: one row per sample, the unit size and type index of its protein.
2. the weights: alpha 1.0 is None (the untouched no-weighting path), alpha < 1 flattens the systems.
3. function type totals are preserved at every alpha - the property that separates this from arm C.
4. the measured numbers of goldstandard_strict_v5_3_df are reproduced (weights 0.61..10.2 at 0.75,
   0.35..71.6 at 0.50), if the dataset is processed.
5. the hyperparameter is declared, defaults to 1.0 and is read from a hyperparameter file.

    python tests/test_system_weight_alpha.py
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from structguy import sampleSpace

failures = []


def check(label, condition, detail = ''):
    if condition:
        print(f'  ok   {label}')
    else:
        print(f'  FAIL {label}' + (f'\n        {detail}' if detail else ''))
        failures.append(label)


class StubConfig:
    def __init__(self):
        self.verbosity = 0
        self.system_weight_alpha = 1.0
        self.sample_weight_file = None
        self.sample_weight_map = None
        self.hyperOptimization = 'threeDim'
        self.hpo_do_sample_weighting = True
        self.regression = True
        self.proc_n = 4
        self.mmseqs_path = 'mmseqs'
        self.mmseqs_tmp_folder = None
        self.path_to_sequence_fasta = None
        import logging
        self.logger = logging.getLogger('system_weight_alpha_test')
        self.logger.addHandler(logging.NullHandler())


print('\n--- 1. the basis')
# two unrelated systems of one protein each, plus a third protein identical to the first
with tempfile.TemporaryDirectory() as tmp:
    fasta = f'{tmp}/seqs.fasta'
    features = f'{tmp}/set.features.tsv'
    open(features, 'w').write('x\n')
    open(f'{tmp}/set.input_measurements.tsv', 'w').write(
        'Input Protein ID\tPrimary Protein ID\tFunction Type\tProtein Tags\tVariant\tTags\n'
        + ''.join(f'e\tBIG\tBinding\t\tA{i}C\t\n' for i in range(6))
        + ''.join(f'e\tBIG_TWIN\tBinding\t\tA{i}C\t\n' for i in range(4))
        + ''.join(f'e\tSMALL\tBinding\t\tA{i}C\t\n' for i in range(2))
        + ''.join(f'e\tSTAB\tStability\t\tA{i}C\t\n' for i in range(5)))
    # BIG and BIG_TWIN share a sequence, so they are ONE system; SMALL and STAB are their own
    open(fasta, 'w').write('>BIG\nMKVLAAGIVGLGTVGSGVVRIL\n>BIG_TWIN\nMKVLAAGIVGLGTVGSGVVRIL\n'
                           '>SMALL\nWWYYWWCCPPHHWWYYQQNNEE\n>STAB\nDDEEKKRRDDEEKKRRDDEEKK\n')
    config = StubConfig()
    config.path_to_sequence_fasta = fasta
    config.path_structural_feature_table = features

    sample_ids = ([('BIG', f'A{i}C') for i in range(6)] + [('BIG_TWIN', f'A{i}C') for i in range(4)]
                  + [('SMALL', f'A{i}C') for i in range(2)] + [('STAB', f'A{i}C') for i in range(5)])
    basis = sampleSpace.system_weight_basis(config, sample_ids)
    check('a basis row per sample', basis is not None and basis.shape == (17, 2),
          f'{None if basis is None else basis.shape}')
    check('BIG and BIG_TWIN share one system of 10 Binding samples',
          basis[0, 0] == 10 and basis[6, 0] == 10, f'{basis[0,0]} {basis[6,0]}')
    check('SMALL is its own system of 2', basis[10, 0] == 2, f'{basis[10,0]}')
    check('STAB is its own system of 5', basis[12, 0] == 5, f'{basis[12,0]}')
    check('Binding and Stability get different type indices', basis[0, 1] != basis[12, 1],
          f'{basis[0,1]} {basis[12,1]}')

    print('\n--- 2. basis to weights')
    config.system_weight_alpha = 1.0
    check('alpha 1.0 returns None, the untouched no-weighting path',
          sampleSpace.system_weights_from_basis(config, basis) is None)

    config.system_weight_alpha = 0.0
    w0 = sampleSpace.system_weights_from_basis(config, basis)
    binding = basis[:, 1] == basis[0, 1]
    big_total = w0[0] * 10
    small_total = w0[10] * 2
    check('alpha 0.0 gives the two Binding systems equal TOTAL weight',
          math.isclose(big_total, small_total, rel_tol = 1e-5), f'{big_total} vs {small_total}')
    check('and the small system is weighted up per sample', w0[10] > w0[0], f'{w0[10]} vs {w0[0]}')

    config.system_weight_alpha = 0.5
    w5 = sampleSpace.system_weights_from_basis(config, basis)
    check('alpha 0.5 sits between 1.0 and 0.0', w0[10] > w5[10] > 1.0, f'{w0[10]} {w5[10]}')

    print('\n--- 3. function type totals are preserved')
    for alpha in (0.0, 0.25, 0.5, 0.75):
        config.system_weight_alpha = alpha
        w = sampleSpace.system_weights_from_basis(config, basis)
        for label, selected, n in (('Binding', binding, 12), ('Stability', ~binding, 5)):
            check(f'alpha {alpha}: {label} keeps its total weight {n}',
                  math.isclose(float(w[selected].sum()), n, rel_tol = 1e-4),
                  f'{float(w[selected].sum())} != {n}')

print('\n--- 4. the real dataset, if it is processed')
BASE = ('/wibicomfs/STBS/alex/StructGuy_evaluation/datasets/Goldstandard/Output/'
        'goldstandard_strict_v5_3_df_mutant_models/goldstandard_strict_v5_3_df')
measurements = f'{BASE}/goldstandard_strict_v5_3_df_deep.input_measurements.tsv'
sequences = f'{BASE}/goldstandard_strict_v5_3_df_deep.protein_sequences.fasta'
if os.path.isfile(measurements) and os.path.isfile(sequences):
    import csv
    config = StubConfig()
    config.proc_n = 16
    config.path_to_sequence_fasta = sequences
    config.path_structural_feature_table = f'{BASE}/goldstandard_strict_v5_3_df_deep.features.tsv'
    import collections
    rows = []
    types_of = collections.defaultdict(set)
    with open(measurements) as f:
        for row in csv.DictReader(f, delimiter = '\t'):
            rows.append((row['Primary Protein ID'], row['Function Type'], row['Variant']))
            types_of[row['Primary Protein ID']].add(row['Function Type'])
    # exactly what measurements.function_type_protein_id does: only a protein measured under several
    # types carries its type in the sample id, and the pipeline feeds those ids, not the raw rows
    sample_ids = [((f'{protein}|function_type={function_type}' if len(types_of[protein]) > 1 else protein),
                   variant) for protein, function_type, variant in rows]
    basis = sampleSpace.system_weight_basis(config, sample_ids)
    check('a basis for every measurement', basis is not None and len(basis) == len(sample_ids),
          f'{None if basis is None else len(basis)} of {len(sample_ids)}')
    for alpha, low, high in ((0.75, 0.61, 10.2), (0.50, 0.35, 71.6)):
        config.system_weight_alpha = alpha
        w = sampleSpace.system_weights_from_basis(config, basis)
        print(f'  alpha {alpha}: weights {w.min():.3f} .. {w.max():.1f}, mean {w.mean():.3f}')
        check(f'alpha {alpha} reproduces the measured weight range',
              abs(float(w.min()) - low) < 0.02 and abs(float(w.max()) - high) < 0.5,
              f'{w.min():.3f}..{w.max():.1f} against {low}..{high}')
        check(f'alpha {alpha} keeps the mean weight at 1', abs(float(w.mean()) - 1.0) < 1e-3,
              f'{w.mean()}')
else:
    print('  skipped, goldstandard_strict_v5_3_df is not processed')

print('\n--- 5. the hyperparameter itself')
here = os.path.dirname(os.path.abspath(__file__))
util_source = open(f'{here}/../structguy/util.py').read()
hpo_source = open(f'{here}/../structguy/hyperParameterOptimization.py').read()
support_source = open(f'{here}/../structguy/support_classes.py').read()
check('the default is 1.0', 'self.system_weight_alpha = 1.0' in util_source)
check('it is in the hyperparameter name list', '"system_weight_alpha",' in util_source)
check('a hyperparameter file sets it', "if opt == 'system_weight_alpha':" in util_source)
check('bounds are declared and stay above full balance',
      'self.system_weight_alpha_half_step = [0.25,1.]' in util_source)
check('the HPO declares it as a searchable Parameter',
      "parameters['system_weight_alpha'] = Parameter('system_weight_alpha', 'real'," in hpo_source)
sites = support_source.count('from structguy.sampleSpace import system_weights_from_basis')
check('both training matrix paths resolve the basis per fit (extmem and in-memory)', sites == 2,
      f'{sites} call sites')
check('the basis is only resolved where an (n, 2) array says it is one',
      support_source.count('weight_vec.ndim == 2') == 2,
      f"{support_source.count('weight_vec.ndim == 2')} guards")

print('\nFAILED' if failures else '\nall checks passed', len(failures))
sys.exit(1 if failures else 0)
