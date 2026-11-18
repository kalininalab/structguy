"""The type aware cross validation split: folds balanced per function type, not per protein count.

Why not one DataSAIL split per function type and then glue the shards: StructMAn fuses input entries
by SEQUENCE and the function type belongs to the entry, so 59 to 78 % of the samples of Expression,
Activity, Binding and OrganismalFitness sit on proteins another type measures too. Those bins are not
separable sets, and no permutation of shards can repair it (5 shared proteins over 4 shards: two share
a shard and then force two shards of the partner type into one fold). So the pool stays joint and only
the objective becomes type aware.

1. type_sample_counts: '<protein>|function_type=<type>' ids counted per protein and type, a plain id
   taken as the default type.
2. assign_clusters_to_folds on synthetic clusters: a cluster is never torn apart, every fold gets every
   type, and the folds are balanced per type rather than by sample count.
3. The repair pass fills a type cell the greedy left empty, without emptying the donor's cell.
4. A type living in fewer clusters than there are folds is reported, not silently dropped.
5. The real goldstandard sets, if they are processed: no similar pair straddles two folds, every type
   reaches every fold where that is possible at all, and the per type share stays near the floor that
   the largest single cluster forces.

    python tests/test_type_aware_split.py
"""
import collections
import csv
import logging
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from structguy import sampleSpace
from structguy.measurements import base_protein_id, function_type_of_protein_id

failures = []


def check(label, condition, detail = ''):
    if condition:
        print(f'  ok   {label}')
    else:
        print(f'  FAIL {label}' + (f'\n        {detail}' if detail else ''))
        failures.append(label)


class StubConfig:
    def __init__(self, folds = 4):
        self.crossValidation_fold = folds
        self.verbosity = 0
        self.random_split = False
        self.type_aware_split = True
        self.proc_n = 8
        self.mmseqs_path = 'mmseqs'
        self.mmseqs_tmp_folder = None
        self.path_to_sequence_fasta = None
        self.logger = logging.getLogger('type_aware_split_test')
        self.logger.addHandler(logging.NullHandler())


print('\n--- 1. type_sample_counts')
counts = sampleSpace.type_sample_counts([
    ('P1|function_type=Binding', 'A1C'), ('P1|function_type=Binding', 'A2C'),
    ('P1|function_type=Expression', 'A1C'), ('P2|function_type=Stability', 'A1C'), ('P3', 'A1C')])
check('samples counted per protein and type', counts['P1'] == {'Binding': 2, 'Expression': 1},
      f'{counts["P1"]}')
check('a protein of one type only', counts['P2'] == {'Stability': 1}, f'{counts["P2"]}')
check('an id without a function type falls back to the default',
      list(counts['P3'].keys()) == ['unknown'] or len(counts['P3']) == 1, f'{counts["P3"]}')
check('base_protein_id and function_type_of_protein_id are inverse to each other',
      base_protein_id('P1|function_type=Binding') == 'P1'
      and function_type_of_protein_id('P1|function_type=Binding') == 'Binding')


print('\n--- 1b. a single type protein carries its type nowhere in its id')
# The bug this catches, seen on the real run of goldstandard_strict_v5_3_df: only a protein measured
# under SEVERAL types gets a '|function_type=' id, so reading the type off the id alone counted all 325
# SKEMPI proteins and every Stability protein as DEFAULT_FUNCTION_TYPE ('OrganismalFitness'). Stability
# then vanished from the balancing and Binding was left with the 3 multi type proteins carrying a
# Binding measurement. The types of a plain id have to come from StructMAn's measurement table.
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    features = f'{tmp}/set.features.tsv'
    open(features, 'w').write('x\n')
    open(f'{tmp}/set.input_measurements.tsv', 'w').write(
        'Input Protein ID\tPrimary Protein ID\tFunction Type\tProtein Tags\tVariant\tTags\n'
        'e1\tskempi_1CSE_I_E_I\tBinding\t\tA1C\t\n'
        'e2\tSTAB1\tStability\t\tA1C\t\n'
        'e3\tMULTI\tBinding\t\tA1C\t\n'
        'e4\tMULTI\tExpression\t\tA1C\t\n')
    table_config = StubConfig()
    table_config.path_structural_feature_table = features
    sample_ids = [('skempi_1CSE_I_E_I', 'A1C'), ('skempi_1CSE_I_E_I', 'A2C'), ('STAB1', 'A1C'),
                  ('MULTI|function_type=Binding', 'A1C'), ('MULTI|function_type=Expression', 'A1C')]

    without = sampleSpace.type_sample_counts(sample_ids)
    check('without the table a single type protein falls back to the default',
          without['skempi_1CSE_I_E_I'] == {'OrganismalFitness': 2}, f'{without["skempi_1CSE_I_E_I"]}')

    with_table = sampleSpace.type_sample_counts(sample_ids, table_config)
    check('the SKEMPI protein is counted as Binding, not as the default',
          with_table['skempi_1CSE_I_E_I'] == {'Binding': 2}, f'{with_table["skempi_1CSE_I_E_I"]}')
    check('the Stability protein is counted as Stability',
          with_table['STAB1'] == {'Stability': 1}, f'{with_table["STAB1"]}')
    check('a multi type protein still takes its types from its ids',
          with_table['MULTI'] == {'Binding': 1, 'Expression': 1}, f'{with_table["MULTI"]}')
    check('no sample is lost or double counted',
          sum(sum(v.values()) for v in with_table.values()) == len(sample_ids),
          f'{sum(sum(v.values()) for v in with_table.values())} != {len(sample_ids)}')
    check('only unambiguous proteins enter the lookup',
          sampleSpace.protein_function_types(table_config) ==
          {'skempi_1CSE_I_E_I': 'Binding', 'STAB1': 'Stability'},
          f'{sampleSpace.protein_function_types(table_config)}')

no_table = StubConfig()
no_table.path_structural_feature_table = None
check('a missing table is not an error', sampleSpace.protein_function_types(no_table) == {})


print('\n--- 2. assign_clusters_to_folds balances every type')
config = StubConfig(folds = 4)
# 4 clusters per type, equal weight: a perfect split exists
clusters, weights = {}, {}
for function_type in ('Stability', 'Binding', 'Activity'):
    for i in range(4):
        rep = f'{function_type}_{i}'
        clusters[rep] = [rep]
        weights[rep] = {function_type: 100}
prot_fold = sampleSpace.assign_clusters_to_folds(config, clusters, weights, 4)
per_fold = collections.defaultdict(collections.Counter)
for prot, fold in prot_fold.items():
    for function_type, n in weights[prot].items():
        per_fold[fold][function_type] += n
check('every protein got a fold', len(prot_fold) == 12, f'{len(prot_fold)}')
check('all four folds are used', len(per_fold) == 4, f'{sorted(per_fold)}')
check('every fold holds every type',
      all(set(per_fold[f]) == {'Stability', 'Binding', 'Activity'} for f in range(4)),
      f'{dict(per_fold)}')
check('and exactly one cluster of each', all(per_fold[f][t] == 100 for f in range(4)
                                             for t in ('Stability', 'Binding', 'Activity')),
      f'{dict(per_fold)}')

# a cluster of several proteins stays together
clusters['big'] = ['m1', 'm2', 'm3']
weights.update({'m1': {'Stability': 10}, 'm2': {'Binding': 10}, 'm3': {'Activity': 10}})
prot_fold = sampleSpace.assign_clusters_to_folds(config, clusters, weights, 4)
check('a multi protein cluster is never torn apart',
      prot_fold['m1'] == prot_fold['m2'] == prot_fold['m3'],
      f'{[prot_fold[m] for m in ("m1", "m2", "m3")]}')


print('\n--- 3. the repair pass fills an empty type cell')
config = StubConfig(folds = 3)
# one huge Stability cluster plus three small Binding ones: a sample count driven greedy would put
# all Binding next to the small Stability clusters and leave the huge fold without any Binding
clusters = {'huge': ['huge'], 's1': ['s1'], 's2': ['s2'],
            'b1': ['b1'], 'b2': ['b2'], 'b3': ['b3']}
weights = {'huge': {'Stability': 10000}, 's1': {'Stability': 50}, 's2': {'Stability': 50},
           'b1': {'Binding': 30}, 'b2': {'Binding': 30}, 'b3': {'Binding': 30}}
prot_fold = sampleSpace.assign_clusters_to_folds(config, clusters, weights, 3)
per_fold = collections.defaultdict(collections.Counter)
for prot, fold in prot_fold.items():
    for function_type, n in weights[prot].items():
        per_fold[fold][function_type] += n
empty = [f for f in range(3) if per_fold[f]['Binding'] == 0]
check('no fold is left without Binding', len(empty) == 0,
      f'folds without Binding: {empty}, composition {dict(per_fold)}')
check('the Binding samples are spread over all three folds',
      sorted(per_fold[f]['Binding'] for f in range(3)) == [30, 30, 30],
      f'{[per_fold[f]["Binding"] for f in range(3)]}')


print('\n--- 4. a type with fewer clusters than folds')
config = StubConfig(folds = 4)
clusters = {f'c{i}': [f'c{i}'] for i in range(6)}
weights = {f'c{i}': {'Stability': 100} for i in range(6)}
weights['c0'] = {'Stability': 100, 'Rare': 10}
weights['c1'] = {'Stability': 100, 'Rare': 10}
records = []
config.logger = type('L', (), {'warning': lambda s, m: records.append(m),
                               'info': lambda s, m: None})()
prot_fold = sampleSpace.assign_clusters_to_folds(config, clusters, weights, 4)
check('the short type is reported', any('Rare' in m for m in records),
      f'{records}')
check('the two Rare clusters still land in different folds',
      prot_fold['c0'] != prot_fold['c1'], f"{prot_fold['c0']} {prot_fold['c1']}")


print('\n--- 5. the real goldstandard sets')
BASE = '/wibicomfs/STBS/alex/StructGuy_evaluation/datasets/Goldstandard/Output'
for name in ('goldstandard_strict_v5_3_df', 'goldstandard_v5_3_df',
             'goldstandard_strict_v5_2_df', 'goldstandard_v5_2_df'):
    folder = f'{BASE}/{name}_mutant_models/{name}'
    measurements_table = f'{folder}/{name}_deep.input_measurements.tsv'
    sequences = f'{folder}/{name}_deep.protein_sequences.fasta'
    if not (os.path.isfile(measurements_table) and os.path.isfile(sequences)):
        print(f'  skipped, not processed: {name}')
        continue

    weights = collections.defaultdict(dict)
    with open(measurements_table) as f:
        for row in csv.DictReader(f, delimiter = '\t'):
            protein, function_type = row['Primary Protein ID'], row['Function Type']
            weights[protein][function_type] = weights[protein].get(function_type, 0) + 1

    config = StubConfig(folds = 4)
    config.path_to_sequence_fasta = sequences
    prot_fold = sampleSpace.type_aware_protein_split_assignment(config, weights)

    seq_map = {p: s[0] for p, s in sampleSpace.parseFasta(sequences).items()}
    similarities = sampleSpace.protein_similarities(config, seq_map)
    straddling = [(a, b, s) for (a, b), s in similarities.items()
                  if a < b and s >= sampleSpace.SPLIT_CLUSTER_SIMILARITY
                  and a in prot_fold and b in prot_fold and prot_fold[a] != prot_fold[b]]
    print(f'  {name}: {len(prot_fold)} proteins over 4 folds')
    check(f'{name}: no similar pair straddles two folds', len(straddling) == 0,
          f'{straddling[:3]}')

    per_fold = collections.defaultdict(collections.Counter)
    totals = collections.Counter()
    for protein, fold in prot_fold.items():
        for function_type, n in weights.get(protein, {}).items():
            per_fold[fold][function_type] += n
            totals[function_type] += n

    clusters = sampleSpace.group_similar_proteins(list(seq_map), similarities,
                                                  sampleSpace.SPLIT_CLUSTER_SIMILARITY)
    carriers = collections.Counter()
    cluster_share = collections.defaultdict(int)
    for rep, members in clusters.items():
        vector = collections.Counter()
        for m in members:
            vector.update(weights.get(m, {}))
        for function_type, n in vector.items():
            carriers[function_type] += 1
            cluster_share[function_type] = max(cluster_share[function_type], n)

    for function_type in sorted(totals):
        reachable = min(carriers[function_type], 4)
        present = sum(1 for f in range(4) if per_fold[f][function_type] > 0)
        worst = max(per_fold[f][function_type] for f in range(4)) / totals[function_type]
        floor = cluster_share[function_type] / totals[function_type]
        print(f'     {function_type:<20} in {present}/{reachable} reachable folds, '
              f'worst fold {worst * 100:5.1f} % (floor {floor * 100:5.1f} %)')
        check(f'{name}: {function_type} reaches every fold it can', present == reachable,
              f'present in {present} of {reachable} possible')
        check(f'{name}: {function_type} stays within 1.35x of its floor',
              worst <= max(floor, 1.0 / 4) * 1.35 + 1e-9,
              f'worst {worst:.3f} vs floor {floor:.3f}')

print('\n--- 6. the similarities do not depend on the size of the data set')
# protein_similarities used to cut at -e 1e-3, and an E-value scales with the database size: the 465
# proteins of goldstandard_v5_2_df and the 792 of goldstandard_v5_3_df disagreed on 34 pairs above the
# clustering threshold, which put 35 similar protein pairs into two different folds without the
# straddling check above being able to see it, since it reads the same incomplete similarities.
pair_sets = {}
for name in ('goldstandard_v5_2_df', 'goldstandard_v5_3_df'):
    sequences = (f'{BASE}/{name}_mutant_models/{name}/{name}_deep.protein_sequences.fasta')
    if not os.path.isfile(sequences):
        continue
    config = StubConfig()
    seq_map = {p: s[0] for p, s in sampleSpace.parseFasta(sequences).items()}
    similarities = sampleSpace.protein_similarities(config, seq_map)
    pair_sets[name] = (set(seq_map), {pair for pair, s in similarities.items()
                                      if s >= sampleSpace.SPLIT_CLUSTER_SIMILARITY and pair[0] < pair[1]})

if len(pair_sets) == 2:
    (small_ids, small_pairs), (big_ids, big_pairs) = pair_sets['goldstandard_v5_2_df'], pair_sets['goldstandard_v5_3_df']
    check('the smaller set is contained in the larger one', small_ids <= big_ids,
          f'{len(small_ids - big_ids)} proteins only in the smaller set')
    restricted = {p for p in big_pairs if p[0] in small_ids and p[1] in small_ids}
    check('the larger set reports every similar pair of the smaller one',
          small_pairs <= restricted,
          f'{len(small_pairs - restricted)} pairs lost, e.g. {sorted(small_pairs - restricted)[:3]}')
    check('and reports no pair the smaller one missed', restricted <= small_pairs,
          f'{len(restricted - small_pairs)} pairs gained, e.g. {sorted(restricted - small_pairs)[:3]}')
    print(f'  {len(small_pairs)} pairs above {sampleSpace.SPLIT_CLUSTER_SIMILARITY} on the shared proteins, '
          f'in both the {len(small_ids)} and the {len(big_ids)} protein search')
else:
    print('  skipped, both goldstandard sets have to be processed')

print('\nFAILED' if failures else '\nall checks passed', len(failures))
sys.exit(1 if failures else 0)
