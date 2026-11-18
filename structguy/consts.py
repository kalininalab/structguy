import re

FEAT_NAME_SYNONYMS = {
    'WT Amino Acid' : 'Wildtype AA',
    'Mut Amino Acid': 'Mutant AA',
    'Structure Location' : 'Structure location',
    'Mainchain Location' : 'Mainchain location',
    'Sidechain Location' : 'Sidechain location'
}

# Feature table columns that are no features: StructMAn's full interaction description of a position is a category per
# combination of interactions (about 15,000 in the Goldstandard), most of them unseen in other datasets, so a model
# learns it like a position id. Its content is in simple_class and the interaction profile features.
EXCLUDED_FEATURES = ('structural_classification',)
# Also the copies of an interacting position ('IP<k> <feature>') and the one-hot columns ('oh_[IP<k> ]<feature>...')
_EXCLUDED_FEATURE_PREFIX = re.compile(r'^(oh_)?(IP\d+ )?')


def is_excluded_feature(feat_name):
    match = _EXCLUDED_FEATURE_PREFIX.match(feat_name)
    base = feat_name[match.end():]
    if match.group(1):
        return base.startswith(EXCLUDED_FEATURES)
    return base in EXCLUDED_FEATURES


n_of_unifref_splits = 240

refseq_datasets = ['ref50','ref90']

feature_categories = [
    'evolutionary',
    'intra contacts',
    'solvent access',
    'RIN centrality',
    'amino acid properties',
    'PPI contacts',
    'structural conservation',
    'geometric',
    'non-PPI contacts',
    'flexibility',
    'function type',
    'protein attributes',
    'structural classification',
    # The positional features of a position's ranked interacting positions ('IP<k> <feature>'
    # columns of StructMAn's expanded feature table, --local_features).
    'interacting positions',
    # StructMAn's comparisons of a wildtype and a mutant structure (structman.lib.mutant_models):
    # '<builder>: <term>' (FoldX ddG terms), '<analyzer>: <column>' (rin_delta, SO3LR) and
    # 'wildtype: <property>' (how reliable the wildtype the comparison was made on is).
    'mutant model',
]
INTERACTING_POSITIONS_CATEGORY = feature_categories.index('interacting positions')
MUTANT_MODEL_CATEGORY = feature_categories.index('mutant model')
MUTANT_MODEL_FEATURE_PREFIXES = ('foldx: ', 'modeller: ', 'mpnn: ', 'rin_delta: ', 'so3lr: ', 'wildtype: ')

structural_feature_sub_categories = [
    'Tertiary',
    'Interaction',
    'Structural conservation',
    'Aggregation'
]

evolutionary_sub_categories = [
    'statistical close',
    'statistical distant',
    'gemme close',
    'gemme distant'
]

aa_sub_categories = [
    'physico-chemical',
    'AA ID',
    'statistical'
]

feat_name_category_dict = {
    'chain_dist' : (5, 1),
    'phi' : (7, 0),
    'psi' : (7, 0),
    'tco' : (7, 0),
    'kappa' : (7, 0),
    'alpha' : (7, 0),
    'modres' : (7, 3),
    'dna_dist' : (8, 1),
    'ion_dist' : (8, 1),
    'b_factor' : (9, 0),
    # B-factor (pLDDT in AlphaFold models) of the mutated residue in the mutant model benchmark tables
    'site b_factor' : (9, 0),
    'metal_dist' : (8, 1),
    'oh_simple_class_Protein interaction' : (5, 3),
    'Blosum62' : (4, 2),
    'Chemical distance' : (4, 0),
    'KD mean' : (4, 0),
    'Protein Size' : (4, 1),
    'Relative Sequence Position' : (4, 1),
    'Sequence Position Number' : (4, 1),
    'Volume mean' : (4, 0),
    'Mutant AA' : (4, 1),
    'Wildtype AA' : (4, 1),
    'simple_class' : (12, 3),
    'rin_class' : (12, 3),
    'rin_simple_class' : (12, 3),
    'structural_classification' : (12, 3),
    'ssa' : (7, 0),
    'intra_link' : (7, 0),
    'inter_link' : (7, 0),
    'link_length': (7, 0),
    'Degree': (3, 3),
    'WeightSum': (3, 3)
}