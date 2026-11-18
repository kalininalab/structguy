import io
import os
import sys
import numpy as np
import math
import random
import ray
import time
import pickle
import copy
import contextlib
import subprocess
import tempfile
from collections import deque
import zstd


from scipy import stats

from datasail.sail import datasail

from structguy.sequence_util import parseFromFasta, parseFasta
from structguy.base_classes import Feature, possible_na_values
from structguy.support_classes import CrossValidationSlice
from structguy.util import get_gpu_memory, Config
from structguy.prefiltering import detectBiasedFeaturesByMeanCorrelation
from structguy.class_utils import get_feat_matrix_from_ids, get_feat_matrix, get_raw_feat_matrix_from_sample_ids
from structguy.feature_correlation import compute_feature_correlations
from structguy.feature_interactions import parse_combination_name, combine
from structguy.measurements import (DEFAULT_FUNCTION_TYPE, FUNCTION_TYPE_PROTEIN_SEPARATOR, base_protein_id,
                                    function_type_of_protein_id, input_measurement_table_path)

from structman.base_utils.base_utils import pack, unpack, Slotted_obj

MAX_PACKED_MATRIX_BYTES = 2**31


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Reads pickles written under numpy 2.x, which reference numpy._core.* instead of numpy.core.*"""
    def find_class(self, module, name):
        if module == 'numpy._core' or module.startswith('numpy._core.'):
            try:
                return super().find_class(module, name)
            except (ModuleNotFoundError, AttributeError):
                module = 'numpy.core' + module[len('numpy._core'):]
        return super().find_class(module, name)


def load_samples_dump(path):
    """Loads a SampleSpace.dump file, which is either packed or (for large feature matrices) a pickle."""
    with open(path, 'rb') as f:
        if f.peek(1)[:1] == b'\x80':
            return _NumpyCompatUnpickler(f).load()
        packed = f.read()
    try:
        return unpack(packed)
    except zstd.Error:
        return _NumpyCompatUnpickler(io.BytesIO(packed)).load()


class Sample(Slotted_obj):
    __slots__ = ['sample_id', 'targetValue', 'nr', 'amount_of_structures', 'tags']
    def __init__(self,sample_id = None, nr = None):
        self.sample_id = sample_id
        self.targetValue = None
        self.nr = nr
        self.amount_of_structures = 0
        self.tags = ''

    def addTargetValue(self,value):
        self.targetValue = value


def format_feature_rows(block: np.ndarray, metas: list[tuple], spec: tuple) -> tuple[str, dict[str, str]]:
    """The lines of SampleSpace.write for a block of feature matrix rows (in the column order of the file).

    metas holds (u_ac, aac, target value string, tags, amount of structures string) per row, spec is
    (int_cols, {col: category_backmap} of the categorical columns, class_col). Returns the text of the
    feature table and the texts of the per class tables.
    """
    int_cols, cat_backmaps, class_col = spec
    # Python floats and ints, so str() formats them like the values of the old dict based writer
    values = block.astype(object)
    if int_cols:
        sub = block[:, int_cols]
        with np.errstate(invalid='ignore'):
            integral = ~np.isnan(sub) & (sub == np.floor(sub))
        int_values = values[:, int_cols]
        int_values[integral] = np.where(integral, sub, 0).astype(np.int64).astype(object)[integral]
        values[:, int_cols] = int_values
    for j, backmap in cat_backmaps.items():
        values[:, j] = ['None' if v != v else str(backmap[int(v)]) for v in block[:, j].tolist()]

    lines = []
    class_lines: dict[str, list[str]] = {}
    for (u_ac, aac, target_value_str, tags, amount_str), row in zip(metas, values.tolist()):
        feature_str = '\t'.join(map(str, row))
        if 'nan' in feature_str:
            # Missing values are written as None; twice, as adjacent cells share their tab
            feature_str = f'\t{feature_str}\t'.replace('\tnan\t', '\tNone\t').replace('\tnan\t', '\tNone\t')[1:-1]
        lines.append('\n%s\t%s\t%s\t%s\t%s\t%s' % (u_ac, aac, target_value_str, tags, amount_str, feature_str))

        if class_col is None:
            continue
        class_name = row[class_col]
        if class_name == 'None':
            continue
        class_lines.setdefault(class_name, []).append('\n%s\t%s\t%s\t%s' % (u_ac, aac, target_value_str, feature_str))
    return ''.join(lines), {class_name: ''.join(c_lines) for class_name, c_lines in class_lines.items()}


@ray.remote
def remote_format_feature_rows(block, metas, spec):
    return format_feature_rows(block, metas, spec)


@ray.remote(max_calls = 1)
def calc_gdm_submatrix(store,i):
    targets, sample_ids, bin_size, config = store
    a = i*bin_size
    b = min([(i+1)*bin_size,len(targets)])
    geometric_distance_map = {}
    for pos_1 in range(a,b):
        tv_1 = targets[pos_1]
        for pos_2,tv_2 in enumerate(targets):
            if pos_1 == pos_2:
                geometric_distance_map[(sample_ids[pos_1],sample_ids[pos_2])] = 0.
                continue
            geometric_distance = abs(tv_1-tv_2)**config.geometric_exponent
            geometric_distance_map[(sample_ids[pos_1],sample_ids[pos_2])] = geometric_distance
    return geometric_distance_map


def splitDataSet(config, sample_id_list: list[tuple[str, str]], specific_id=None, protein_wise=False, debug=0, skip_protein = None, ignore_samples = None):
    split_rate = config.split_rate
    total_size = len(sample_id_list)
    test_size = max([1,int(total_size*split_rate)])
    train_size = total_size-test_size

    test_ids = []
    train_ids = []

    if not protein_wise:
        #simple random split
        if specific_id is None:
            test_nrs = set(np.random.choice(total_size,test_size,replace=False))
            for nr, sample_id in enumerate(sample_id_list):
                
                if nr in test_nrs:
                    test_ids.append(sample_id)
                else:
                    train_ids.append(sample_id)
        else:
            for sample_id in sample_id_list:
                if sample_id in specific_id:
                    test_ids.append(sample_id)
                else:
                    train_ids.append(sample_id)

        if debug >= 1:
            config.logger.info(f'Train size: {train_size}, Test size: {test_size}')
    else:
        # Protein-nested split. The function type samples of a protein (measurements.function_type_protein_id) are
        # the same protein: they always end up on the same side.
        test_proteins = set()
        test_set_sum = 0
        if specific_id is None:
            protein_sizes = {}
            for u_ac,aac in sample_id_list:
                u_ac = base_protein_id(u_ac)
                if u_ac not in protein_sizes:
                    protein_sizes[u_ac] = 1
                else:
                    protein_sizes[u_ac] += 1
            while test_set_sum < (test_size - test_size*split_rate):
                random_protein = random.choice(list(protein_sizes.keys()))
                if random_protein not in test_proteins:
                    test_proteins.add(random_protein)
                    test_set_sum += protein_sizes[random_protein]

        else:
            test_proteins = set(base_protein_id(prot_id) for prot_id in specific_id)
        if skip_protein is not None:
            skip_protein = base_protein_id(skip_protein)

        for (u_ac,aac) in sample_id_list:
            if skip_protein is not None and base_protein_id(u_ac) == skip_protein:
                continue
            if ignore_samples is not None and (u_ac, aac) in ignore_samples:
                continue

            if base_protein_id(u_ac) in test_proteins:
                test_ids.append((u_ac,aac))
            else:
                train_ids.append((u_ac,aac))

        #print 'Protein Id based sample splitting:\nTest set Ids: ',test_proteins,'\nTestset size: ',test_set_sum
        if debug >= 1:
            config.logger.info(f'Train size: {train_size}, Test size: {test_size}')
    if len(test_ids) == 0:
        if ignore_samples is not None:
            ignored_prots = set()
            for (prot_id, aac) in ignore_samples:
                ignored_prots.add(prot_id)
        else:
            ignored_prots = None
        config.logger.info(f'Splitted into empty test set: {specific_id}, {ignored_prots}')
    return test_ids, train_ids

class SampleSpace(Slotted_obj):
    __slots__ = [
        'samples', 'features', 'feature_matrix_dict',
        'raw_feature_matrix', 'sample_nr', 'feature_names',
        'feat_pos_dict', 'sample_pos_dict', 'vector_store',
        'current_vector',
        'geometric_distance_map', 'current_geometric_exponent', 'sequence_map',
        'impute_map', 'feat_corr_matrix', 'feat_stats'
    ]

    slot_mask = [
        True, True, False,
        True, True, True,
        True, True, False,
        False,
        False, False, False,
        False, True, True
    ]
    def __init__(self, config=None):
        for att in self.__slots__:
            self.__setattr__(att, None)
        self.samples = {}
        self.features: dict[str, Feature] = {}
        self.feature_matrix_dict = {}
        self.raw_feature_matrix: np.ndarray = np.array([])
        self.sample_nr = 0
        self.feature_names = []
        self.feat_pos_dict = {}
        self.sample_pos_dict = {}

        self.vector_store = {}
        self.current_vector = None

        self.geometric_distance_map = {}
        self.current_geometric_exponent = None

        if config is not None:
            if config.addBias:
                self.addFeature('Protein bias','real',group='amino acid property',default_value='0.5')
            seq_map , _ = parseFromFasta(config.path_to_sequence_fasta)
            self.sequence_map = seq_map
        else:
            self.sequence_map = None
        self.impute_map = {}

    # Pickling (ray.put, dump of large matrices) sends the same slots as structman's pack, the ones on in slot_mask
    def __getstate__(self):
        return {att: getattr(self, att, None) for att, active in zip(self.__slots__, self.slot_mask) if active}

    def __setstate__(self, state):
        for att in self.__slots__:
            setattr(self, att, state.get(att))

    def fuse_samples(self, other_samples):
        if self.sequence_map is not None and other_samples.sequence_map is not None:
            self.sequence_map.update(other_samples.sequence_map)
        if self.feature_matrix_dict is not None or other_samples.feature_matrix_dict is not None:
            self.matrix_to_dict()
            other_samples.matrix_to_dict()
            self.samples.update(other_samples.samples)
            self.features.update(other_samples.features)
            self.feature_matrix_dict.update(other_samples.feature_matrix_dict)
            self.fillDefaultValues()
            self.feature_names = list(self.features.keys())
            self.transform_matrix_dict()
            return

        for feat_name, feat in other_samples.features.items():
            if feat_name not in self.features:
                self.features[feat_name] = copy.deepcopy(feat)
                if feat.f_type == 'categorical':
                    self.features[feat_name].category_map = {}
                    self.features[feat_name].category_counter = 0
                    self.features[feat_name].category_backmap = {}
                self.feature_names.append(feat_name)
        self.ensure_feature_columns()

        # The rows of other_samples in the column layout of self, categorical codes translated into the maps of self
        other_ids = list(other_samples.samples.keys())
        other_rows = [other_samples.sample_pos_dict[sample_id] for sample_id in other_ids]
        other_matrix = other_samples.raw_feature_matrix[other_rows]
        block = np.empty((len(other_ids), len(self.feat_pos_dict)), dtype=np.float64)
        block[:] = self.default_value_vector(list(self.feat_pos_dict.keys()))
        file_cols = []
        for feat_name, other_pos in other_samples.feat_pos_dict.items():
            col = self.feat_pos_dict[feat_name]
            values = other_matrix[:, other_pos]
            other_feat = other_samples.features[feat_name]
            if other_feat.f_type == 'categorical':
                decoded = np.array([other_feat.category_backmap.get(int(v)) if v == v else None for v in values.tolist()], dtype=object)
                self.features[feat_name].set_categorical()
                values = self.encode_categories(self.features[feat_name], decoded)
            block[:, col] = values
            file_cols.append(col)

        sample_meta = [
            (sample_id, sample.targetValue, sample.amount_of_structures, sample.tags)
            for sample_id, sample in ((sample_id, other_samples.samples[sample_id]) for sample_id in other_ids)
        ]
        self.add_parsed_rows(sample_meta, block, np.array(sorted(file_cols), dtype=np.int64))

    def addFeature(self,name,f_type,group=None,default_value=None,mutation_specific=False):
        feat = Feature(name = name, f_type = f_type,group=group,default_value=default_value,mutation_specific=mutation_specific)
        self.features[name] = feat
        self.feature_names.append(name)

    def default_value_vector(self, feat_names: list[str]) -> np.ndarray:
        """The default value of every given feature, as a row of the feature matrix."""
        defaults = np.full(len(feat_names), np.nan, dtype=np.float64)
        for j, feat_name in enumerate(feat_names):
            feat = self.features.get(feat_name)
            if feat is None or feat.default is None:
                continue
            if feat.f_type == 'categorical':
                defaults[j] = feat.encode(feat.default)
            else:
                try:
                    defaults[j] = float(feat.default)
                except (TypeError, ValueError):
                    pass
        return defaults

    def encode_categories(self, feat: Feature, values: np.ndarray) -> np.ndarray:
        """Encodes raw categorical values (strings, missing values as NA string or None) to the codes of the feature.

        New categories get codes in the order of their first appearance and a missing value is a category of its own,
        as in addValue.
        """
        strings = np.array(['\x00None' if value is None or value in possible_na_values else str(value) for value in values.tolist()], dtype=str)
        uniques, first_index, inverse = np.unique(strings, return_index=True, return_inverse=True)
        unique_codes = np.empty(len(uniques), dtype=np.float64)
        for u in np.argsort(first_index):
            value = None if uniques[u] == '\x00None' else str(uniques[u])
            unique_codes[u] = feat.encode(value)
        return unique_codes[inverse.reshape(-1)]

    def ensure_feature_columns(self):
        """Gives every feature a column in raw_feature_matrix, new columns are filled with the feature defaults."""
        if self.feat_pos_dict is None:
            self.feat_pos_dict = {}
        if self.sample_pos_dict is None:
            self.sample_pos_dict = {}
        n_rows = len(self.sample_pos_dict)
        if self.raw_feature_matrix is None or self.raw_feature_matrix.ndim != 2:
            self.raw_feature_matrix = np.empty((n_rows, 0), dtype=np.float64)
        missing = [feat_name for feat_name in self.feature_names if feat_name not in self.feat_pos_dict]
        if len(missing) == 0:
            return
        new_columns = np.empty((n_rows, len(missing)), dtype=np.float64)
        new_columns[:] = self.default_value_vector(missing)
        if self.raw_feature_matrix.shape[1] == 0:
            self.raw_feature_matrix = new_columns
        else:
            self.raw_feature_matrix = np.hstack([self.raw_feature_matrix, new_columns])
        for feat_name in missing:
            self.feat_pos_dict[feat_name] = len(self.feat_pos_dict)

    def add_parsed_rows(self, sample_meta: list[tuple], block: np.ndarray, file_cols: np.ndarray):
        """Adds parsed samples, block holds their rows in the column layout of feat_pos_dict.

        A sample that is already present gets the values of the columns file_cols overwritten, like addValue does.
        """
        self.feature_matrix_dict = None
        new_rows = []
        for i, (sample_id, target_value, amount_of_structures, tags) in enumerate(sample_meta):
            if sample_id in self.sample_pos_dict:
                self.raw_feature_matrix[self.sample_pos_dict[sample_id], file_cols] = block[i, file_cols]
                sample = self.samples[sample_id]
            else:
                self.sample_pos_dict[sample_id] = len(self.sample_pos_dict)
                new_rows.append(i)
                sample = Sample(sample_id, self.sample_nr)
                self.sample_nr += 1
                self.samples[sample_id] = sample
            sample.addTargetValue(target_value)
            sample.amount_of_structures = amount_of_structures
            sample.tags = tags

        if len(new_rows) == len(sample_meta) and self.raw_feature_matrix.shape[0] == 0:
            self.raw_feature_matrix = np.ascontiguousarray(block)
        elif len(new_rows) > 0:
            self.raw_feature_matrix = np.vstack([self.raw_feature_matrix, block[new_rows]])

    def matrix_to_dict(self):
        """Converts the feature matrix back to feature_matrix_dict, for the code paths that need it (fusePositions, addValue)."""
        if self.feature_matrix_dict is not None:
            return
        feat_items = list(self.feat_pos_dict.items())
        self.feature_matrix_dict = {}
        for sample_id in self.samples:
            row = self.raw_feature_matrix[self.sample_pos_dict[sample_id]].tolist()
            sample_dict = {}
            for feat_name, pos in feat_items:
                value = row[pos]
                if value != value:
                    value = None
                elif self.features[feat_name].f_type in ('categorical', 'integer', 'binary') and value.is_integer():
                    value = int(value)
                sample_dict[feat_name] = value
            self.feature_matrix_dict[sample_id] = sample_dict
        self.raw_feature_matrix = np.array([])
        self.feat_pos_dict = {}
        self.sample_pos_dict = {}

    def compact_matrix_rows(self):
        """Removes the rows of samples that were deleted from self.samples."""
        if len(self.sample_pos_dict) == len(self.samples):
            return
        keep_rows = [self.sample_pos_dict[sample_id] for sample_id in self.samples]
        self.raw_feature_matrix = self.raw_feature_matrix[keep_rows]
        self.sample_pos_dict = {sample_id: pos for pos, sample_id in enumerate(self.samples)}

    def quantitative_columns(self):
        """(feat_name, column) of all non-categorical features in the feature matrix."""
        return [
            (feat_name, self.feat_pos_dict[feat_name]) for feat_name, feat in self.features.items()
            if feat.f_type != 'categorical' and feat_name in self.feat_pos_dict
        ]

    def removeFeature(self, feat_name):
        del self.features[feat_name]
        self.feature_names.remove(feat_name)

    def removeFeatures(self, feat_names):
        """Removes the features with their columns of the feature matrix (or their entries of feature_matrix_dict)."""
        feat_names = set(feat_names) & set(self.features)
        if not feat_names:
            return
        for feat_name in feat_names:
            del self.features[feat_name]
        self.feature_names = [feat_name for feat_name in self.feature_names if feat_name not in feat_names]
        if self.feature_matrix_dict is not None:
            for sample_dict in self.feature_matrix_dict.values():
                for feat_name in feat_names:
                    sample_dict.pop(feat_name, None)
        else:
            self.transform_matrix_dict(exclude_feats=feat_names)


    def print_feat_types(self, config):
        for featname in self.features:
            config.logger.info(f'{featname} - {self.features[featname].f_type}')

    def print_stats(self, config):
        prot_ids = set()
        for sample_id in self.samples:
            prot_id, aac = sample_id
            prot_ids.add(prot_id)

        config.logger.info(f'State of samples object: Proteins: {len(prot_ids)}, Samples: {len(self.samples)}, Features: {len(self.feature_names)}')

    def oneHotify(self,feat_name, config):
        if config.verbosity >= 4:
            config.logger.info(f'oneHotify of {feat_name}')
        feat = self.features[feat_name]
        f_type = feat.f_type
        if not f_type == 'categorical':
            config.logger.info('Warning: Cannot oneHotify non-categorical features')
            return
        if config.verbosity >= 4:
            config.logger.info(f'{feat.category_map=}')
        for category in feat.category_map:
            oh_name = 'oh_%s_%s' % (feat_name,category)
            self.addFeature(oh_name,'binary',group=feat.group,default_value=0)

        for sample_id in self.feature_matrix_dict:
            cat_value = self.feature_matrix_dict[sample_id][feat_name]
            category = feat.category_backmap[cat_value]
            oh_name = 'oh_%s_%s' % (feat_name,category)
            self.addValue(sample_id,1,oh_name)
            if config.verbosity >= 5:
                config.logger.info(f'Converting {feat_name=} of {sample_id=}: {cat_value=} {category=}')

    def oneHotifyAll(self, config):
        config.logger.info('Convert all categorical features to 1-hot encodings')
        del_list = []
        for feat_name in self.features:
            if self.features[feat_name].f_type == 'categorical':
                del_list.append(feat_name)
        for feat_name in del_list:
            self.oneHotify(feat_name, config)
            del self.features[feat_name]
            for sample_id in self.feature_matrix_dict:
                del self.feature_matrix_dict[sample_id][feat_name]

        self.feature_names = list(self.features.keys())
        self.fillDefaultValues()

    def encode_cat_feats(self):
        for feat_name in self.features:
            if self.features[feat_name].f_type == 'categorical':
                feat = self.features[feat_name]
                for sample_id in self.feature_matrix_dict:
                    cat_value = self.feature_matrix_dict[sample_id][feat_name]
                    category = feat.category_backmap[cat_value]

    def draw_subsamples(self, n_of_subsamples: int = 50_000):
        sample_list: list[tuple[str, str]] = list(self.samples.keys())
        if n_of_subsamples >= len(self.samples):
            return sample_list
        subsamples = random.sample(sample_list, n_of_subsamples)
        return subsamples

    def add_combination_features(self, names: list[str], config=None) -> int:
        """Adds the combination features (comb||<op>||<feature a>||<feature b>) that are missing as matrix columns.

        Pairs with an unknown or categorical feature are skipped. Returns the number of added features.
        """
        if self.feature_matrix_dict is not None:
            self.transform_matrix_dict(config=config)
        new_columns = []
        for name in dict.fromkeys(names):
            if name in self.features:
                continue
            parsed = parse_combination_name(name)
            if parsed is None:
                continue
            op, feat_a, feat_b = parsed
            if feat_a not in self.feat_pos_dict or feat_b not in self.feat_pos_dict:
                if config is not None and config.verbosity >= 2:
                    config.logger.info(f'Combination feature {name} skipped: a feature of the pair is not in the feature matrix')
                continue
            if self.features[feat_a].f_type == 'categorical' or self.features[feat_b].f_type == 'categorical':
                if config is not None and config.verbosity >= 2:
                    config.logger.info(f'Combination feature {name} skipped: categorical features are not combined')
                continue
            column = combine(op, self.raw_feature_matrix[:, self.feat_pos_dict[feat_a]], self.raw_feature_matrix[:, self.feat_pos_dict[feat_b]])
            new_columns.append((name, column, self.features[feat_a].group))
        if not new_columns:
            return 0
        self.raw_feature_matrix = np.hstack([self.raw_feature_matrix, np.column_stack([column for _, column, _ in new_columns])])
        for name, _, group in new_columns:
            self.addFeature(name, 'real', group=group)
            self.feat_pos_dict[name] = len(self.feat_pos_dict)
        if config is not None and config.verbosity >= 1:
            config.logger.info(f'Added {len(new_columns)} combination features, feature matrix: {self.raw_feature_matrix.shape}')
        return len(new_columns)

    def ensure_feat_corr_matrix(self, config):
        """Computes the feature correlations if missing: prediction runs and fused support samples skip them."""
        if self.feat_corr_matrix is None:
            self.transform_matrix_dict(config=config)
            self.calc_subsamples_feat_corr_matrix(config)

    def calc_subsamples_feat_corr_matrix(self, config, n_of_subsamples = 50_000) -> np.ndarray:
        """Returns a float32 array of shape (n_feats, n_feats, 6) holding (corr, cov_a, cov_b, cov_both, tv_corr_a, tv_corr_b) per feature pair."""
        subsamples = self.draw_subsamples(n_of_subsamples=n_of_subsamples)
        feat_matrix, cat_vec = get_feat_matrix_from_ids(
            self.feat_pos_dict,
            self.features,
            self.sample_pos_dict,
            self.raw_feature_matrix,
            subsamples,
            self.feature_names)
        # float dtype turns None into NaN; an object array would be unpickled as a full copy in every worker
        feat_matrix = np.ascontiguousarray(np.array(feat_matrix, dtype=np.float64).transpose())
        tv_vector = np.array([self.samples[sample_id].targetValue for sample_id in subsamples], dtype=np.float64)

        feat_corr_matrix, feat_stats = compute_feature_correlations(feat_matrix, tv_vector, config)
        del feat_matrix

        self.feat_stats = {feat_name: feat_stats[feat_nr] for feat_nr, feat_name in enumerate(self.feature_names)}
        self.feat_corr_matrix = feat_corr_matrix

        config.logger.info(f'{len(self.feat_stats)=} {len(self.feat_corr_matrix)=} {len(self.feature_names)}')
        return feat_corr_matrix

    def external_impute(self, external_impute):
        if self.feature_matrix_dict is None:
            for feat_name, col in self.quantitative_columns():
                column = self.raw_feature_matrix[:, col]
                column[np.isnan(column)] = external_impute.get(feat_name, 0.)
            return
        for feat_name in self.features:
            feat = self.features[feat_name]
            if feat.f_type == 'categorical':
                continue
            if feat_name in external_impute:
                impute_value = external_impute[feat_name]
            else:
                impute_value = 0.
            for sample_id in self.feature_matrix_dict:
                if feat_name not in self.feature_matrix_dict[sample_id]:
                    self.feature_matrix_dict[sample_id][feat_name] = impute_value
                elif self.feature_matrix_dict[sample_id][feat_name] is None:
                    self.feature_matrix_dict[sample_id][feat_name] = impute_value

    def get_bounds(self, feat_name):
        if self.feature_matrix_dict is None:
            column = self.raw_feature_matrix[:, self.feat_pos_dict[feat_name]]
            if np.isnan(column).all():
                return None, None
            return float(np.nanmin(column)), float(np.nanmax(column))
        min_value = None
        max_value = None
        for sample_id in self.feature_matrix_dict:
            value = self.feature_matrix_dict[sample_id][feat_name]
            if value is None:
                continue
            if min_value is None:
                min_value = value
            elif value < min_value:
                min_value = value
            if max_value is None:
                max_value = value
            elif value > max_value:
                max_value = value
        return min_value, max_value

    def impute_all(self):
        if self.feature_matrix_dict is None:
            for feat_name, col in self.quantitative_columns():
                min_val, max_val = self.get_bounds(feat_name)
                if min_val is not None:
                    impute_value = min_val - abs(max_val - min_val)
                else:
                    impute_value = 0
                self.impute_map[feat_name] = impute_value
                column = self.raw_feature_matrix[:, col]
                column[np.isnan(column)] = impute_value
            return
        for feat_name in self.features:
            feat = self.features[feat_name]
            if feat.f_type == 'categorical':
                continue
            #config.logger.info(feat_name)
            min_val, max_val = self.get_bounds(feat_name)
            if min_val is not None:
                impute_value = min_val - abs(max_val - min_val)
            else:
                impute_value = 0
            self.impute_map[feat_name] = impute_value
            for sample_id in self.feature_matrix_dict:
                if feat_name not in self.feature_matrix_dict[sample_id]:
                    self.feature_matrix_dict[sample_id][feat_name] = impute_value
                elif self.feature_matrix_dict[sample_id][feat_name] is None:
                    self.feature_matrix_dict[sample_id][feat_name] = impute_value

    def dump_impute_map(self, outfile):
        with open(outfile, 'wb') as output:
            pickle.dump(self.impute_map, output, pickle.HIGHEST_PROTOCOL)

    def fusePositions(self):
        self.matrix_to_dict()
        pos_map = {}
        for sample_id in self.samples:
            (u_ac,aac) = sample_id
            target_value = self.samples[sample_id].targetValue
            aac_base = aac[:-1]
            if (u_ac,aac_base) not in pos_map:
                pos_map[(u_ac,aac_base)] = [1,aac[-1]]#['all neutral',aac[-1]]
            if target_value < 0.25:
                pos_map[(u_ac,aac_base)][0] = 0#'possibly damaging'

        self.samples = {}
        self.sample_nr = 0
        new_feat_names = []
        del_feat_names = []
        done = False
        for sample_id in pos_map:
            u_ac,aac_base = sample_id
            new_target,example_mut_aa = pos_map[sample_id]
            for feat_name in self.features:
                feat = self.features[feat_name]
                if not feat.mutation_specific:

                    value = self.feature_matrix_dict[(u_ac,'%s%s' % (aac_base,example_mut_aa))][feat_name]
                    self.addValue(sample_id,value,feat_name)
                    if not done:
                        new_feat_names.append(feat_name)
                elif not done:
                    del_feat_names.append(feat_name)
            done = True
            self.addTargetValue(sample_id,new_target)
        self.feature_names = new_feat_names
        for feat_name in del_feat_names:
            del self.features[feat_name]
        self.cleanFeatureValues()    

    def removeSamples(self,del_list):
        for sample_id in del_list:
            del self.samples[sample_id]
        self.cleanFeatureValues()

    def cleanFeatureValues(self):
        if self.feature_matrix_dict is None:
            self.compact_matrix_rows()
            return
        del_values = []
        for sample_id in self.feature_matrix_dict:
            if sample_id not in self.samples:
                del_values.append(sample_id)
        for sample_id in del_values:
            del self.feature_matrix_dict[sample_id]
        return

    def removeFeaturesByType(self, feat_type, config):
        config.logger.info('Remove features of type: ',feat_type)
        del_list = []
        for feat_name in self.features:
            feat = self.features[feat_name]
            if feat.group == feat_type:
                del_list.append(feat_name)
        for feat_name in del_list:
            del self.features[feat_name]
        self.feature_names = list(self.features.keys())
        return

    def set_feature_values(self, sample_ids: list[tuple], feat_name: str, values: list, config=None):
        """Sets values of one feature in the feature matrix, as addValue does value-wise for feature_matrix_dict.

        Samples that are not in the sample space are skipped: the matrix has no row for them.
        """
        if self.feature_matrix_dict is not None:
            for sample_id, value in zip(sample_ids, values):
                self.addValue(sample_id, value, feat_name, config=config)
            return
        if feat_name not in self.feat_pos_dict:
            self.ensure_feature_columns()
        feat = self.features[feat_name]
        rows = []
        kept_values = []
        n_unknown = 0
        for sample_id, value in zip(sample_ids, values):
            pos = self.sample_pos_dict.get(sample_id)
            if pos is None:
                n_unknown += 1
                continue
            rows.append(pos)
            kept_values.append(value)
        if n_unknown > 0 and config is not None:
            config.logger.info(f'set_feature_values: {n_unknown} values of {feat_name} for samples without a matrix row were skipped')
        if feat.f_type == 'categorical':
            column = [feat.encode(value) for value in kept_values]
        else:
            column = [np.nan if value is None else value for value in kept_values]
        self.raw_feature_matrix[np.array(rows, dtype=np.int64), self.feat_pos_dict[feat_name]] = np.array(column, dtype=np.float64)

    def addValue(self,sample_id,value,feat_name, config = None):
        if self.feature_matrix_dict is None:
            self.set_feature_values([sample_id], feat_name, [value], config=config)
            return
        if sample_id not in self.samples:
            self.samples[sample_id] = Sample(sample_id,self.sample_nr)
            self.sample_nr += 1
            self.feature_matrix_dict[sample_id] = {}
            if config is not None:
                config.logger.info(f'Added new sample: {sample_id=} {self.sample_nr=}')
        if not self.features[feat_name].f_type == 'categorical':
            self.feature_matrix_dict[sample_id][feat_name] = value
        else:
            if value not in self.features[feat_name].category_map:
                self.features[feat_name].category_map[value] = self.features[feat_name].category_counter
                self.features[feat_name].category_backmap[self.features[feat_name].category_counter] = value
                self.features[feat_name].category_counter += 1
            self.feature_matrix_dict[sample_id][feat_name] = self.features[feat_name].category_map[value]


    def addTargetValue(self,sample_id,value):
        self.samples[sample_id].addTargetValue(value)

    def targetTransformation(self,config):
        config.binary_thresh = math.sqrt(config.binary_thresh)
        for sample_id in self.samples:
            val = self.samples[sample_id].targetValue
            if val < 0.:
                val = 0.
            self.samples[sample_id].targetValue = math.sqrt(val)

    def fillDefaultValues(self):
        if self.feature_matrix_dict is None:
            self.ensure_feature_columns()
            return
        for sample_id in self.samples:
            for feat_name in self.features:
                if feat_name not in self.feature_matrix_dict[sample_id]:
                    self.feature_matrix_dict[sample_id][feat_name] = self.features[feat_name].default

    def dump(self, outfile):
        bu_slotmask = self.deactivate_slot_mask()
        try:
            # msgpack cannot hold bytes objects over 4 GiB, which a large feature matrix becomes in pack
            packed = None
            if getattr(self.raw_feature_matrix, 'nbytes', 0) < MAX_PACKED_MATRIX_BYTES:
                try:
                    packed = pack(self)
                except ValueError:
                    packed = None
            with open(outfile, 'wb') as f:
                if packed is not None:
                    f.write(packed)
                else:
                    pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            self.reactivate_slot_mask(bu_slotmask)

    def write(self, outfile, block_size: int = 1000):
        if self.feature_matrix_dict is not None:
            self.write_from_dict(outfile)
            return

        self.ensure_feature_columns()
        feature_names = list(self.features.keys())
        cols = [self.feat_pos_dict[feature_name] for feature_name in feature_names]
        header = 'Uniprot Ac\tAAC\tTarget value\tTags\tAmount of mapped structures\t%s' % '\t'.join(feature_names)

        int_cols = [j for j, feature_name in enumerate(feature_names) if self.features[feature_name].f_type in ('integer', 'binary')]
        cat_cols = [j for j, feature_name in enumerate(feature_names) if self.features[feature_name].f_type == 'categorical']
        class_col = feature_names.index('RIN-based simple classification') if 'RIN-based simple classification' in feature_names else None

        sample_ids = list(self.samples.keys())
        class_files = {}
        if class_col is not None:
            base_name, file_type = outfile.rsplit('.', 1)
            if not os.path.isdir(base_name):
                os.mkdir(base_name)

        spec = (int_cols, {j: self.features[feature_names[j]].category_backmap for j in cat_cols}, class_col)
        parallel = ray.is_initialized()
        if parallel:
            # Small blocks, so the blocks in flight stay small next to the feature matrix
            block_size = min(block_size, 250)
            window = max(1, int(ray.cluster_resources().get('CPU', 1)))
            spec_store = ray.put(spec)

        def block_args(start):
            block_ids = sample_ids[start:start + block_size]
            block = self.raw_feature_matrix[[self.sample_pos_dict[sample_id] for sample_id in block_ids]][:, cols]
            metas = []
            for sample_id in block_ids:
                sample = self.samples[sample_id]
                metas.append((*sample_id, str(sample.targetValue), sample.tags, str(sample.amount_of_structures)))
            return block, metas

        with open(outfile, 'w') as f:
            f.write(header)

            def write_formatted(text, class_texts):
                f.write(text)
                for class_name, class_text in class_texts.items():
                    if class_name not in class_files:
                        class_files[class_name] = open('%s_%s.%s' % (base_name, class_name, file_type), 'w')
                        class_files[class_name].write(header)
                    class_files[class_name].write(class_text)

            in_flight = deque()
            for start in range(0, len(sample_ids), block_size):
                block, metas = block_args(start)
                if not parallel:
                    write_formatted(*format_feature_rows(block, metas, spec))
                    continue
                # In file order: the oldest block is written first
                if len(in_flight) >= window:
                    write_formatted(*ray.get(in_flight.popleft()))
                in_flight.append(remote_format_feature_rows.remote(block, metas, spec_store))
            while in_flight:
                write_formatted(*ray.get(in_flight.popleft()))

        for class_file in class_files.values():
            class_file.close()

    def write_from_dict(self, outfile):

        self.fillDefaultValues()
        class_out_lines = {}

        feature_names = list(self.features.keys())

        header = 'Uniprot Ac\tAAC\tTarget value\tTags\tAmount of mapped structures\t%s' % '\t'.join(feature_names)
        outlines = [header]

        for pos,feature_name in enumerate(feature_names):
            if feature_name == 'RIN-based simple classification':
                class_pos = pos

        for sample_id in self.samples:
            class_name = None
            u_ac,aac = sample_id
            target_value_str = str(self.samples[sample_id].targetValue)

            feature_vector = []
            for feature_name in feature_names:
                feat = self.features[feature_name]
                feature_value = self.feature_matrix_dict[sample_id][feature_name]
                feature_vector.append(feat.string_convert(feature_value))
                if feature_name == 'RIN-based simple classification':
                    class_name = feat.category_backmap[feature_value]
            outlines.append('%s\t%s\t%s\t%s\t%s\t%s' % (u_ac,aac,target_value_str,self.samples[sample_id].tags,str(self.samples[sample_id].amount_of_structures),'\t'.join(feature_vector)))

            if class_name is None:
                continue
            if class_name not in class_out_lines:
                class_out_lines[class_name] = [header]
            class_out_lines[class_name].append('%s\t%s\t%s\t%s' % (u_ac,aac,target_value_str,'\t'.join(feature_vector)))


        f = open(outfile,'w')
        f.write('\n'.join(outlines))
        f.close()

        if len(class_out_lines) > 0:
            base_name,file_type = outfile.rsplit('.',1)
            if not os.path.isdir(base_name):
                os.mkdir(base_name)

            for class_name in class_out_lines:
                class_outfile = '%s_%s.%s' % (base_name,class_name,file_type)
                f = open(class_outfile,'w')
                f.write('\n'.join(class_out_lines[class_name]))
                f.close()

    def write_feature_coverage_matrix(self, outfile, config: Config):
        prot_wise_feature_coverage = {'total':{}}
        feat_name_list = list(self.features.keys())

        sample_id_list = list(self.samples.keys())

        if self.feature_matrix_dict is None:
            # [non-missing, zeros, total] per protein and feature, counted on the row blocks of each protein
            prot_rows = {}
            for sample_id in sample_id_list:
                prot_rows.setdefault(sample_id[0], []).append(self.sample_pos_dict[sample_id])
            present = [(j, self.feat_pos_dict[feat_name]) for j, feat_name in enumerate(feat_name_list) if feat_name in self.feat_pos_dict]
            present_j = np.array([j for j, _ in present], dtype=np.int64)
            present_cols = np.array([col for _, col in present], dtype=np.int64)
            total_counts = np.zeros((len(feat_name_list), 3), dtype=np.int64)
            for prot_id, rows in prot_rows.items():
                counts = np.zeros((len(feat_name_list), 3), dtype=np.int64)
                if len(present_cols) > 0:
                    block = self.raw_feature_matrix[np.ix_(rows, present_cols)]
                    counts[present_j, 0] = (~np.isnan(block)).sum(axis=0)
                    counts[present_j, 1] = (block == 0).sum(axis=0)
                counts[:, 2] = len(rows)
                total_counts += counts
                prot_wise_feature_coverage[prot_id] = {feat_name: counts[j].tolist() for j, feat_name in enumerate(feat_name_list)}
            prot_wise_feature_coverage['total'] = {feat_name: total_counts[j].tolist() for j, feat_name in enumerate(feat_name_list)}
            feat_iter = []
        else:
            feat_iter = self.features

        for feat_name in feat_iter:
            val_list = self.get_feature_value_vector(sample_id_list, feat_name)
            for index, sample_id in enumerate(sample_id_list):
                prot_id ,aac = sample_id

                if prot_id not in prot_wise_feature_coverage:
                    prot_wise_feature_coverage[prot_id] = {}
                
                if feat_name not in prot_wise_feature_coverage[prot_id]:
                    prot_wise_feature_coverage[prot_id][feat_name] = [0, 0, 0]

                if feat_name not in prot_wise_feature_coverage['total']:
                    prot_wise_feature_coverage['total'][feat_name] = [0, 0, 0]

                if val_list is not None:
                    if val_list[index] is not None and not np.isnan(val_list[index]):
                        prot_wise_feature_coverage[prot_id][feat_name][0] += 1
                        prot_wise_feature_coverage['total'][feat_name][0] += 1
                    if val_list[index] == 0:
                        prot_wise_feature_coverage[prot_id][feat_name][1] += 1
                        prot_wise_feature_coverage['total'][feat_name][1] += 1
                prot_wise_feature_coverage[prot_id][feat_name][2] += 1
                prot_wise_feature_coverage['total'][feat_name][2] += 1
            
        # Features dropped from the matrix (e.g. by the initial correlation filter) still appear in
        # self.features but have no column, so their counts are all 0; that is not low coverage.
        if self.feat_pos_dict is None:
            not_in_matrix = set()
        else:
            not_in_matrix = {feat_name for feat_name in prot_wise_feature_coverage['total'] if feat_name not in self.feat_pos_dict}
        if len(not_in_matrix) > 0:
            config.logger.info(
                f'Feature coverage: {len(not_in_matrix)} features are not in the feature matrix (e.g. removed by the correlation filter) '
                f'and are skipped in the low coverage / high zero checks; their coverage columns in {outfile} read 0'
            )
            if config.verbosity >= 4:
                config.logger.info(f'Features not in the feature matrix: {sorted(not_in_matrix)}')

        for feat_name in prot_wise_feature_coverage['total']:
            if feat_name in not_in_matrix:
                continue
            n_non_nulls, n_zeros, total_n = prot_wise_feature_coverage['total'][feat_name]
            cov = n_non_nulls/total_n
            zero_cov = n_zeros/total_n
            if cov < 0.2:
                config.logger.info(f'Low coverage feature: {feat_name} {cov=} {zero_cov=} {n_non_nulls=}')
            if zero_cov > 0.8:
                config.logger.info(f'High zero features: {feat_name} {cov=} {zero_cov=}')

        prot_id_list = list(prot_wise_feature_coverage.keys())
        
        header_words = ['']
        for feat_name in feat_name_list:
            header_words.append(f'{feat_name} cov')
            header_words.append(f'{feat_name} zeros')
            header_words.append(f'{feat_name} total')
        header = '\t'.join(header_words) + '\n'
        outlines = [header]
        for prot_id in prot_id_list:
            words = [prot_id]
            for feat_name in feat_name_list:
                cov = prot_wise_feature_coverage[prot_id][feat_name][0] / prot_wise_feature_coverage[prot_id][feat_name][2]
                prot_wise_feature_coverage[prot_id][feat_name][0] = cov
                zeros = prot_wise_feature_coverage[prot_id][feat_name][1] / prot_wise_feature_coverage[prot_id][feat_name][2]
                prot_wise_feature_coverage[prot_id][feat_name][1] = zeros
                words.append(str(cov))
                words.append(str(zeros))
                words.append(str(prot_wise_feature_coverage[prot_id][feat_name][2]))

            outlines.append('\t'.join(words) + '\n')

        f = open(outfile, 'w')
        f.write(''.join(outlines))
        f.close()

        return prot_wise_feature_coverage
    
    def select_bad_prots(self, prot_wise_feature_coverage, config):
        filter_criteria = {
            'gemme_Ind' : (0.5, 0.5),
        }

        prots_to_remove = []
        for prot_id in prot_wise_feature_coverage:
            for feat_name in prot_wise_feature_coverage[prot_id]:
                if feat_name not in filter_criteria:
                    continue
                cov, zeros, _ = prot_wise_feature_coverage[prot_id][feat_name]

                cov_lower_bound, zeros_upper_bound = filter_criteria[feat_name]

                if cov < cov_lower_bound or zeros > zeros_upper_bound:
                    prots_to_remove.append(prot_id)
        config.logger.info(f'Removing {prots_to_remove} from samples object')
        self.remove_samples_by_prot_ids_after_matrix_transform(prots_to_remove)

    def remove_samples_by_prot_ids_after_matrix_transform(self, prots_to_remove):
        prots_to_remove = set(prots_to_remove)
        samples_to_remove = [sample_id for sample_id in self.samples if sample_id[0] in prots_to_remove]
        for sample_id in samples_to_remove:
            del self.samples[sample_id]
        self.compact_matrix_rows()

    def transform_matrix_dict(self, exclude_feats = None, config= None):
        if self.feature_matrix_dict is None:
            # Already a matrix: only drop the excluded feature columns
            if self.raw_feature_matrix.dtype == object:
                self.raw_feature_matrix = np.array(self.raw_feature_matrix, dtype=np.float64)
            kept_feats = [feat_name for feat_name in self.feat_pos_dict if exclude_feats is None or feat_name not in exclude_feats]
            if len(kept_feats) < len(self.feat_pos_dict):
                kept_cols = [self.feat_pos_dict[feat_name] for feat_name in kept_feats]
                self.raw_feature_matrix = np.ascontiguousarray(self.raw_feature_matrix[:, kept_cols])
                self.feat_pos_dict = {feat_name: pos for pos, feat_name in enumerate(kept_feats)}
            if config is not None and config.verbosity >= 1:
                config.logger.info(f'Feature matrix: {self.raw_feature_matrix.shape}, {len(self.feat_pos_dict)} features')
            return

        raw_feature_matrix = []
        fixed_feat_names = []
        feature_matrix_dict = self.feature_matrix_dict

        self.feat_pos_dict = {}
        self.sample_pos_dict = {}

        for sample_pos, sample_id in enumerate(feature_matrix_dict):
            self.sample_pos_dict[sample_id] = sample_pos
            raw_feature_matrix.append([])
            if sample_pos == 0:
                #print(f'{sample_id=} {feature_matrix_dict[sample_id]=}')
                for feat_name in feature_matrix_dict[sample_id]:
                    if exclude_feats is not None:
                        if feat_name in exclude_feats:
                            continue
                    self.feat_pos_dict[feat_name] = len(self.feat_pos_dict)

                    if config is not None and config.verbosity >= 4:
                        config.logger.info(f'Setting {feat_name=} to feat_pos_dict')

                    fixed_feat_names.append(feat_name)
            for feat_name in fixed_feat_names:
                try:
                    raw_feature_matrix[sample_pos].append(feature_matrix_dict[sample_id][feat_name])
                except KeyError:
                    raw_feature_matrix[sample_pos].append(0.)
        # None becomes NaN
        self.raw_feature_matrix = np.array(raw_feature_matrix, dtype=np.float64)
        self.feature_matrix_dict = None


    def get_feature_value(self, sample_id, feat_name):
        try:
            feat_value = self.raw_feature_matrix[self.sample_pos_dict[sample_id]][self.feat_pos_dict[feat_name]]
        except KeyError:
            feat_value = None
        # NaN is the missing value of the matrix
        if feat_value is not None and feat_value != feat_value:
            feat_value = None
        return feat_value

    def get_feature_value_vector(self, sample_ids, feat_name):
        try:
            feature_id = self.feat_pos_dict[feat_name]
        except KeyError as err:
            print(f'Error in get_feature_value_vector: {err=}')
            return None
        sample_positions = [self.sample_pos_dict[sample_id] for sample_id in sample_ids]
        values = self.raw_feature_matrix[sample_positions, feature_id].tolist()
        return [None if value is None or value != value else value for value in values]

    def get_feat_matrix_from_feat_names(self, feat_names : list[str], config, get_feat_id_dict = False):
        feat_id_vec = []
        if get_feat_id_dict:
            feat_id_dict = {}
        for feat_id, feat_name in enumerate(feat_names):
            if get_feat_id_dict:
                feat_id_dict[feat_name] = feat_id
            try:
                feat_id_vec.append(self.feat_pos_dict[feat_name])
            except KeyError:
                if config.verbosity >= 3:
                    config.logger.warning(f'In get_feat_matrix_from_feat_names: {feat_name} not in feat_pos_dict')
                if feat_name[0:3] == 'oh_':
                    feat_id_vec.append(-1)
                else:
                    feat_id_vec.append(None)
            except TypeError:
                config.logger.warning(f'{self.feat_pos_dict[:100]=}')

        sample_pos_vec = list(range(len(self.raw_feature_matrix)))
        if get_feat_id_dict:
            return get_feat_matrix(self.raw_feature_matrix, feat_id_vec, sample_pos_vec), feat_id_vec, feat_id_dict
        return get_feat_matrix(self.raw_feature_matrix, feat_id_vec, sample_pos_vec), feat_id_vec

    def get_skewed_feat_matrices_from_ids(self, sample_ids, feat_names, thresh):
        feat_id_vec = []
        for feat_name in feat_names:
            feat_id_vec.append(self.feat_pos_dict[feat_name])

        sample_pos_vec_l = []
        sample_pos_vec_r = []
        for sample_id in sample_ids:
            target_value = self.samples[sample_id].targetValue
            if target_value < thresh:
                try:
                    sample_pos_vec_l.append(self.sample_pos_dict[sample_id])
                except KeyError:
                    sample_pos_vec_l.append(None)
            else:
                try:
                    sample_pos_vec_r.append(self.sample_pos_dict[sample_id])
                except KeyError:
                    sample_pos_vec_r.append(None)

        return get_feat_matrix(self.raw_feature_matrix, feat_id_vec, sample_pos_vec_l), get_feat_matrix(self.raw_feature_matrix, feat_id_vec, sample_pos_vec_r)

    def setGeometricDistanceMap(self,config):
        if self.geometric_distance_map is not None and self.current_geometric_exponent == config.geometric_exponent:
            return
        t0 = time.time()
        config.logger.info('Start of GDM calculation with gexp:', config.geometric_exponent)
        self.geometric_distance_map = {}
        bin_size = len(self.samples) // config.proc_n
        if len(self.samples) % config.proc_n != 0:
            bin_size += 1
        targets = [self.samples[sample_id].targetValue for sample_id in self.samples]
        sample_ids = list(self.samples.keys())
        store = ray.put((targets,sample_ids,bin_size,config))

        t1 = time.time()
        config.logger.info('GDM store created, time:',t1-t0)

        block_ids = []

        for i in range(config.proc_n):
            block_ids.append(calc_gdm_submatrix.remote(store,i))

        block_results = ray.get(block_ids)

        t2 = time.time()
        config.logger.info('GDM submatrices calculated, time:',t2-t1)

        for submatrix in block_results:
            self.geometric_distance_map.update(submatrix)

        self.current_geometric_exponent = config.geometric_exponent

        t3 = time.time()
        config.logger.info('GDM calculation complete, time:',t3-t2)

    def detectOutliers(self,config):
        N = len(self.samples)
        if N==0:
            raise Exception('Called detectOutliers with empty samples object')
        num_of_bins = int(math.log10(N)*4)

        min_bin_size = int(math.log10(N))

        lower_bin_thresh = float('inf')
        upper_bin_thresh = -float('inf')
        for sample_id in self.samples:
            tv = self.samples[sample_id].targetValue
            if tv > upper_bin_thresh:
                upper_bin_thresh = tv
            if tv < lower_bin_thresh:
                lower_bin_thresh = tv

        bin_size = (upper_bin_thresh - lower_bin_thresh)/num_of_bins
        bins = {}
        for sample_id in self.samples:
            tv = self.samples[sample_id].targetValue
            bin_lower = int((tv-lower_bin_thresh)//bin_size)
            if bin_lower not in bins:
                bins[bin_lower] = []
            bins[bin_lower].append(sample_id)

        deletion_list = []
        for bin_lower in bins:
            if len(bins[bin_lower]) <= min_bin_size:
                for sample_id in bins[bin_lower]:
                    if config.verbosity >= 3 or len(deletion_list) < 10:
                        config.logger.info(f'Outlier detection: {sample_id=} {self.samples[sample_id].targetValue=}')
                    deletion_list.append(sample_id)
        config.logger.info(f'Outlier detection removed {len(deletion_list)} of {N} samples')
        self.removeSamples(deletion_list)

    def printPureMixedProportion(self,config):
        pure_map = {}
        mixed_map = set()
        prot_set = set()
        target_value_map = {}
        for (u_ac,aac) in self.samples:
            prot_set.add(u_ac)
            targetValue = self.samples[(u_ac,aac)].targetValue
            if targetValue not in target_value_map:
                target_value_map[targetValue] = 0
            target_value_map[targetValue] += 1
            if u_ac in mixed_map:
                continue
            if u_ac not in pure_map:
                pure_map[u_ac] = targetValue
            else:
                if targetValue == pure_map[u_ac]:
                    continue
                else:
                    mixed_map.add(u_ac)
                    del pure_map[u_ac]

        n_prot = len(prot_set)

        if n_prot == 0:
            return

        ppr = len(pure_map)/n_prot
        mpr = len(mixed_map)/n_prot
        if not config.regression:
            config.logger.info(f'# of Proteins: {n_prot}, # of Variants: {len(self.samples)}, target value balance: {target_value_map}')
        else:
            config.logger.info(f'# of Proteins: {n_prot}, # of Variants: {len(self.samples)}')
        config.logger.info(f'Pure protein proportion: {ppr}, Mixed protein proportion: {mpr}')
        return

    def undoBalancing(self,config):
        for sample_id in self.filtered_samples:
            self.samples[sample_id].testtrain = 'train'
        self.calcVectors(config)
        return

    def getVectors(self,config,forceCalc=False):
        if self.test_feature_matrix is None or forceCalc:
            self.calcVectors(config)
        return self.test_feature_matrix,self.test_targets,self.train_feature_matrix,self.train_targets

    def get_test_data_for_feature_list(self, extern_feature_list: list[str], config, extern_features: dict[str, Feature]):
        """The feature matrix of the model's features (extern_feature_list), with the categorical features re-encoded
        to the codes of the model (extern_features).

        A category the model has not seen in training becomes a missing value, so the trees take their default
        direction for it: a new code beyond the trained ones sends it down arbitrary branches. extern_features is not
        changed.
        """
        test_feature_matrix, feat_id_vec, feat_id_dict = self.get_feat_matrix_from_feat_names(extern_feature_list, config, get_feat_id_dict=True)
        test_targets = []
        sample_id_list = []
        for sample_id in self.samples:
            sample_id_list.append(sample_id)
            test_targets.append(self.samples[sample_id].targetValue)

        cat_vec = []
        for feat_name in extern_feature_list:
            # A feature the table does not have any more (consts.EXCLUDED_FEATURES) is a column of missing values
            feature = self.features.get(feat_name, extern_features[feat_name])
            if feature.f_type != 'categorical':
                cat_vec.append('q')
                continue
            cat_vec.append('c')
            feat_id = feat_id_dict[feat_name]
            codes = np.asarray(test_feature_matrix[:, feat_id], dtype=np.float64)
            model_map = extern_features[feat_name].category_map or {}
            new_codes = np.full(len(codes), np.nan)
            n_unseen = 0
            for code in np.unique(codes):
                rows = np.isnan(codes) if np.isnan(code) else codes == code
                decoded_value = None if np.isnan(code) else feature.category_backmap[int(code)]
                if decoded_value in model_map:
                    new_codes[rows] = model_map[decoded_value]
                else:
                    n_unseen += int(rows.sum())
            test_feature_matrix[:, feat_id] = new_codes
            if n_unseen > 0 and config.verbosity >= 1:
                config.logger.info(f'{feat_name}: {n_unseen} of {len(codes)} samples have a category the model was not trained with, they are treated as missing')

        return test_feature_matrix, test_targets, sample_id_list, feat_id_vec, cat_vec

    def filterSamplesByMappedStructures(self,config):
        del_list = []
        for sample_id in self.samples:
            if self.samples[sample_id].amount_of_structures is None:
                self.samples[sample_id].amount_of_structures = 0
            if self.samples[sample_id].amount_of_structures < config.structure_threshold:
                del_list.append(sample_id)
        config.logger.info('Filtered ',len(del_list),' samples in the structure filtering')
        self.removeSamples(del_list)

    def standardFilter(self, config, filter_synon = False):
        del_list = []
        num_tv_viol = 0
        num_ff = 0
        num_tf = 0
        num_pf = 0
        num_sf = 0
        N = len(self.samples)
        for sample_id in self.samples:
            sample = self.samples[sample_id]
            u_ac, aac = sample_id

            if filter_synon:
                if aac[0] == aac[-1]:
                    del_list.append(sample_id)
                    num_sf += 1
                    continue

            for tag in sample.tags.split(','):
                if tag in config.tag_filter:
                    del_list.append(sample_id)
                    num_tf += 1
                    break

            if u_ac in config.protein_filter:
                del_list.append(sample_id)
                num_pf += 1
                continue

            if ((sample.targetValue is None or sample.targetValue == 'None') and not config.predict_mode) or sample.targetValue != sample.targetValue or sample.targetValue in config.targetFilter:
                if sample.targetValue in config.target_translator:
                    sample.targetValue = config.target_translator[sample.targetValue]
                else:
                    del_list.append(sample_id)
                    num_tv_viol += 1
                    continue
                
            
        config.logger.info(f'Filtered {len(del_list)} of {N} samples in the standard filtering')
        config.logger.info(f'{num_tv_viol} due to target value violation')
        config.logger.info(f'{num_ff} due to feature filter')
        config.logger.info(f'{num_tf} due to tag filter')
        config.logger.info(f'{num_pf} due to protein filter')
        config.logger.info(f'{num_sf} due to synonoumus filter')
        self.removeSamples(del_list)

    def adjustParameterRanges(self,config):
        if config.tvmb_rank_half_step[-1] == 'max':
            config.tvmb_rank_half_step[-1] = len(self.feature_names) -1
        if config.tvpmb_rank_half_step[-1] == 'max':
            config.tvpmb_rank_half_step[-1] = len(self.feature_names) -1
        if config.confusion_rank_threshold_bounds[-1] == 'max':
            config.confusion_rank_threshold_bounds[-1] = len(self.feature_names) -1
        return


cv_slots = ['slices', 'slice_ids', 'cv_counter', 'isSlice', 'slice_slices']

class CrossValidation(Slotted_obj):
    __slots__ = cv_slots
    def __init__(self):
        self.slices = {}
        self.slice_ids = []
        self.cv_counter = 0
        self.isSlice = False
        self.slice_slices = None

    def getCurrentSlice(self):
        return self.slices[self.slice_ids[self.cv_counter]]

    def getNextSlice(self, config):
        self.cv_counter += 1
        if self.cv_counter >= len(self.slice_ids):
            config.logger.error('ERROR: cv_counter out of bounds')
            return None
        return ray.get(self.slices[self.slice_ids[self.cv_counter]])

    def reset(self):
        self.cv_counter = 0

    def reset_confusion_maps(self):
        for slice_id in self.slices:
            self.slices[slice_id].reset_confusion_maps()

    def serialize(self):
        l = []
        for slot in self.__slots__:
            l.append(self.__getattribute__(slot))
        return l

class Tag_nested_cv(CrossValidation):
    def __init__(self, sampleSpace, config):
        super().__init__()

        """
        if config.tag_based_crossValidation != None:
            if self.tag_based_crossValidation_counter == len(config.tag_based_crossValidation):
                return None
            test_tag = config.tag_based_crossValidation[self.tag_based_crossValidation_counter]
            self.tag_based_crossValidation_counter += 1
            if print_out:
                config.logger.info('Tag-based crossvailidation, test tag: ',test_tag)
            for sample_id in self.samples:
                sample = self.samples[sample_id]
                tags = sample.tags
                test_sample = False
                for tag in tags.split(','):
                    if tag == test_tag:
                        test_sample = True

                if test_sample:
                    self.samples[sample_id].testtrain = 'test'
                else:
                    self.samples[sample_id].testtrain = 'train'

            if config.balanceSubsampling != None:
                self.balanceSubSampleTrainSet(config)

            self.calcVectors(config,print_out=print_out,vector_store_id=test_tag)

            return self.getVectors(config),[]
        """

class FullSlice(CrossValidation):
    def __init__(self, sampleSpace, config, internal_cv = None, train_equal_test = False):
        super().__init__()

        if config.verbosity >= 1:
            config.logger.info(f'Init of FullSlice: {internal_cv is None} {train_equal_test}')
        
        self.slice_ids.append(0)

        full_slice_obj = CrossValidationSlice(train_ids = list(sampleSpace.samples.keys()), raw_feature_names = sampleSpace.feature_names, sample_dict = sampleSpace.samples, config = config, train_equal_test = train_equal_test)

        if internal_cv is not None:
            full_slice_obj.slice_slices = []
            for slice_id in internal_cv.slices:
                if config.verbosity >= 1:
                    config.logger.info(f'Adding a slice_slice to the FullSlice: {slice_id}')
                full_slice_obj.slice_slices.append(internal_cv.slices[slice_id])

        self.slices[0] = full_slice_obj

class X_fold_cv(CrossValidation):
    def __init__(self, sampleSpace, config):
        super().__init__()
        # Per protein: its function type samples go into the same slice
        prot_map = {}
        for (u_ac,aac) in sampleSpace.samples:
            u_ac = base_protein_id(u_ac)
            if u_ac not in prot_map:
                prot_map[u_ac] = 0
            prot_map[u_ac] += 1

        self.prot_map = prot_map
        self.prots = list(prot_map.keys())

        self.cross_slice_size = len(sampleSpace.samples)/config.crossValidation_fold

        self.sample_ids = list(sampleSpace.samples.keys())
        self.tag_based_separation_done = False

        self.tag_based_crossValidation_counter = 0

        n_of_assigned_prots = 0
        n_of_assigned_samples = 0

        for cv_counter in range(config.crossValidation_fold):
            self.slice_ids.append(cv_counter)
            test_prots = set()
            slice_size = 0
            test_samples = set()
            while slice_size < self.cross_slice_size:

                if config.prot_based_separation:
                    if n_of_assigned_prots == len(self.prots):
                        break
                    test_prot = self.prots[n_of_assigned_prots]
                    prot_size = self.prot_map[test_prot]
                    new_slice_size = slice_size + prot_size

                    if abs(new_slice_size-self.cross_slice_size) > abs(slice_size-self.cross_slice_size):
                        break
                    slice_size = new_slice_size
                    test_prots.add(test_prot)
                    n_of_assigned_prots += 1
                else:
                    if n_of_assigned_samples == len(self.sample_ids):
                        break
                    test_samples.add(self.sample_ids[n_of_assigned_samples])
                    n_of_assigned_samples += 1
                    slice_size += 1
            config.logger.info(f'Next crossvalidation slice, size: {slice_size}')

            if config.prot_based_separation:
                test_ids, train_ids = splitDataSet(config, sampleSpace.samples, specific_id=test_prots, protein_wise=True)
            else:
                test_ids, train_ids = splitDataSet(config, sampleSpace.samples, specific_id=test_samples, protein_wise=False)

            cv_slice = CrossValidationSlice(test_ids = test_ids, train_ids = train_ids, raw_feature_names = sampleSpace.feature_names, sample_dict = sampleSpace.samples, config = config)
            self.slices[cv_counter] = cv_slice

@ray.remote(max_calls = 1)
def init_lopo_slice(store, test_prots, train_prots, cv_counter = None, protein_wise=True):
    config, sample_dict, raw_feature_names, sample_list = store

    test_ids, train_ids = splitDataSet(config, sample_list, specific_id=test_prots, protein_wise=protein_wise)

    if cv_counter is None:
        for name in test_prots:
            break
    else:
        name = cv_counter

    if config.verbosity >= 2:
        config.logger.info(f'Init LOPO slice: {name}: Test set size: {len(test_ids)}, Train set size: {len(train_ids)}')

    cv_slice = CrossValidationSlice(test_ids = test_ids, train_ids = train_ids, raw_feature_names = raw_feature_names, sample_dict = sample_dict, config = config, name = name, train_prots = train_prots, test_prots = test_prots)
    if config.verbosity >= 5:
        #config.logger.info(f'Features of slice {cv_slice.name}:\n{cv_slice.features}')
        cv_slice.featureSanityCheck()
    
    return (name, cv_slice)
    #return (name, cv_slice)

class LOPO(CrossValidation):
    def __init__(self, sampleSpace: SampleSpace, config):
        t0 = time.time()
        config.logger.info('-- LOPO initialization --')
        super().__init__()
        # Per protein: its function type samples are left out together
        prots = set([])
        for (u_ac,aac) in sampleSpace.samples:
            prots.add(base_protein_id(u_ac))

        self.prots = list(prots)

        init_ids = []

        config.logger.info(f'Put sample space into store: {prots}')

        store = ray.put((config, sampleSpace.samples, sampleSpace.feature_names, prots))

        t1 = time.time()
        config.logger.info('Start paralell slice init, with number of processes:',config.proc_n,',time:',t1-t0)

        for prot in self.prots:
            init_ids.append(init_lopo_slice.remote(store, set([prot])))

        init_results = ray.get(init_ids)

        t2 = time.time()
        config.logger.info('Paralell slice init finished, time:',t2-t1)

        for prot, cv_slice in init_results:
            self.slices[prot] = unpack(cv_slice)
            self.slice_ids.append(prot)

def write_weight_map(weight_map, outfile):
    lines = []
    for prot_id in weight_map:
        lines.append(f'{prot_id}\t{weight_map[prot_id]}\n')
    f = open(outfile,'w')
    f.write(''.join(lines))
    f.close()

def parse_splits(filepath):
    f = open(filepath, 'r')
    lines = f.readlines()
    f.close()

    test_id_dict = {}
    for line in lines:
        words = line[:-1].split('\t')
        dms_id = words[0]
        aac = words[1]
        test_bin = int(words[2])

        if test_bin not in test_id_dict:
            test_id_dict[test_bin] = set()
        test_id_dict[test_bin].add((dms_id, aac))

    return test_id_dict

class Given_split(CrossValidation):
    __slots__ = cv_slots
    def __init__(self, samplespace, config):
        super().__init__()
        
        test_id_dict = parse_splits(config.path_to_splits_file)
        for slice_id in test_id_dict:
            test_ids = test_id_dict[slice_id]
            train_ids = []
            for sample_id in samplespace.samples:
                if sample_id not in test_ids:
                    train_ids.append(sample_id)
            cv_slice = CrossValidationSlice(test_ids = test_ids, train_ids = train_ids, sample_dict= samplespace.samples, raw_feature_names = samplespace.feature_names, config = config)
            self.slices[slice_id] = cv_slice
            self.slice_ids.append(slice_id)

            slice_slices = []
            for sub_slice_id in test_id_dict:
                if sub_slice_id == slice_id:
                    continue
                sub_slice_test_ids = test_ids | test_id_dict[sub_slice_id]
                train_ids = []
                for sample_id in samplespace.samples:
                    if sample_id not in sub_slice_test_ids:
                        train_ids.append(sample_id)
                cv_slice_slice = CrossValidationSlice(test_ids = test_id_dict[sub_slice_id], train_ids = train_ids, raw_feature_names = samplespace.feature_names, sample_dict = samplespace.samples, config = config, name = f'{cv_slice.name}_subslice_{sub_slice_id}')
                slice_slices.append(cv_slice_slice)

            cv_slice.slice_slices = slice_slices
            self.slice_slices[slice_id] = slice_slices

# Proteins at least this similar (identity x coverage of the shorter sequence) always end up in the same fold,
# like a domain and a longer construct that contains it
DATASAIL_GROUP_SIMILARITY = 0.9
# Similarities for which the fold similarity log counts the proteins and pairs that reach them
FOLD_SIMILARITY_LEVELS = (0.35, 0.5, 0.9)
# The type aware split builds its folds from clusters of proteins connected by at least this similarity.
# A cluster is never torn apart, so no pair reaching it can straddle two folds: that leakage guarantee is
# structural here, not an objective the solver trades against balance.
SPLIT_CLUSTER_SIMILARITY = 0.3
# The greedy below optimises balance only and leaves the presence of every type in every fold to the
# repair pass. Biasing the greedy towards empty cells as well was measurably worse on both goldstandard
# sets (worst share over the unavoidable floor: factor 1.34 with such a bonus, 1.11 without, at zero empty
# cells either way), because it pulls large clusters into folds they then overshoot.


def protein_function_types(config) -> dict[str, str]:
    """{protein: function type} from StructMAn's input measurement table, for the proteins measured
    under exactly one type. Empty when the table is not next to the feature table.

    This is needed because only a protein measured under SEVERAL types gets a
    '<protein>|function_type=<type>' sample id: a single type protein keeps its plain id and carries
    its type nowhere in the id, so reading the type off the id alone makes every single type protein
    look like DEFAULT_FUNCTION_TYPE.
    """
    path = input_measurement_table_path(config)
    if path is None:
        return {}
    types_of: dict[str, set[str]] = {}
    try:
        with open(path) as f:
            header = f.readline().rstrip('\n').split('\t')
            try:
                protein_column = header.index('Primary Protein ID')
                type_column = header.index('Function Type')
            except ValueError:
                return {}
            for line in f:
                words = line.rstrip('\n').split('\t')
                if len(words) > max(protein_column, type_column):
                    types_of.setdefault(words[protein_column], set()).add(words[type_column])
    except OSError:
        return {}
    return {protein: next(iter(types)) for protein, types in types_of.items() if len(types) == 1}


def type_sample_counts(sample_ids, config = None) -> dict[str, dict[str, int]]:
    """{protein: {function type: number of its samples}}.

    A sample protein id of the form '<protein>|function_type=<type>'
    (measurements.function_type_protein_id) names its type itself; those exist only for a protein
    measured under several types. For a plain id the type comes from StructMAn's measurement table via
    config, and only DEFAULT_FUNCTION_TYPE when that is unavailable.

    Passing no config was the original behaviour and is wrong for every single type protein: on
    goldstandard_strict_v5_3_df it counted all 325 SKEMPI proteins and all Stability proteins as
    OrganismalFitness, leaving Stability out of the balancing altogether and Binding with the 3
    multi type proteins that happen to carry a Binding measurement.
    """
    single_type_of = protein_function_types(config) if config is not None else {}
    counts: dict[str, dict[str, int]] = {}
    for sample_id in sample_ids:
        protein_id = sample_id[0] if isinstance(sample_id, tuple) else sample_id
        protein = base_protein_id(protein_id)
        if FUNCTION_TYPE_PROTEIN_SEPARATOR in protein_id:
            function_type = function_type_of_protein_id(protein_id)
        else:
            function_type = single_type_of.get(protein, DEFAULT_FUNCTION_TYPE)
        per_type = counts.setdefault(protein, {})
        per_type[function_type] = per_type.get(function_type, 0) + 1
    return counts


def assign_clusters_to_folds(config, clusters: dict[str, list[str]],
                             counts_of: dict[str, dict[str, int]], folds: int) -> dict[str, int]:
    """Distributes similarity clusters over folds, balancing every function type at once.

    Each cluster carries a vector of per type sample counts instead of one number, and goes, largest
    cluster first, to the fold where the marginal squared deviation from every type's target grows least.
    Afterwards a repair pass moves the smallest suitable cluster into any (fold, type) cell that is still
    empty, which is what guarantees that every fold can score every function type.

    Returns {protein: fold}. Why this replaces a scalar weight: with one number per cluster the solver
    balances protein or sample counts only, and a fold can end up without a single Binding or Activity
    protein, which makes the per function type cross validation scores of that fold meaningless.
    """
    cluster_counts = {}
    totals: dict[str, int] = {}
    for rep, members in clusters.items():
        vector: dict[str, int] = {}
        for member in members:
            for function_type, n in counts_of.get(member, {}).items():
                vector[function_type] = vector.get(function_type, 0) + n
                totals[function_type] = totals.get(function_type, 0) + n
        cluster_counts[rep] = vector

    types = sorted(totals)
    if len(types) == 0:
        return {}
    target = {function_type: totals[function_type] / folds for function_type in types}

    # A type living in fewer clusters than there are folds cannot reach every fold, however it is assigned
    carriers = {function_type: sum(1 for vector in cluster_counts.values() if vector.get(function_type, 0) > 0)
                for function_type in types}
    short = {function_type: n for function_type, n in carriers.items() if n < folds}
    if len(short) > 0:
        config.logger.warning(
            'Type aware split: these function types live in fewer clusters than there are folds, so some '
            f'fold must stay empty for them: {short} ({folds} folds)')

    order = sorted(cluster_counts, key = lambda rep: -sum(cluster_counts[rep].values()))
    fold_counts = [{function_type: 0 for function_type in types} for _ in range(folds)]
    fold_of_cluster: dict[str, int] = {}

    for rep in order:
        vector = cluster_counts[rep]
        best_fold, best_cost = 0, None
        for fold in range(folds):
            cost = 0.0
            for function_type in types:
                if target[function_type] <= 0:
                    continue
                # The MARGINAL squared deviation from this type's target, not the absolute load: a fold
                # already heavy with another type must not repel a type it holds none of, which is what
                # concentrated Stability in two folds while its own clusters were spread thinly.
                have = fold_counts[fold][function_type] - target[function_type]
                after = have + vector.get(function_type, 0)
                cost += (after * after - have * have) / (target[function_type] * target[function_type])
            if best_cost is None or cost < best_cost:
                best_fold, best_cost = fold, cost
        for function_type, n in vector.items():
            fold_counts[best_fold][function_type] += n
        fold_of_cluster[rep] = best_fold

    _repair_empty_type_cells(config, types, carriers, folds, cluster_counts, fold_counts, fold_of_cluster)

    prot_fold = {}
    for rep, members in clusters.items():
        for prot_id in members:
            prot_fold[prot_id] = fold_of_cluster[rep]

    _log_type_composition(config, types, totals, folds, fold_counts, cluster_counts)
    return prot_fold


def _repair_empty_type_cells(config, types, carriers, folds, cluster_counts, fold_counts, fold_of_cluster):
    """Moves the smallest suitable cluster into every (fold, function type) cell that is still empty.

    A donor fold has to keep at least one cluster of that type itself, so a repair never trades one empty
    cell for another. Types that cannot reach every fold (carriers < folds) are skipped.
    """
    for function_type in types:
        if carriers[function_type] < folds:
            continue
        for fold in range(folds):
            if fold_counts[fold][function_type] > 0:
                continue
            donors = {}
            for rep, vector in cluster_counts.items():
                if vector.get(function_type, 0) > 0:
                    donors.setdefault(fold_of_cluster[rep], []).append(rep)
            candidates = [rep for source, reps in donors.items() if len(reps) > 1 for rep in reps]
            if len(candidates) == 0:
                continue
            # the smallest cluster, so the move disturbs the balance of the other types as little as possible
            moved = min(candidates, key = lambda rep: sum(cluster_counts[rep].values()))
            source = fold_of_cluster[moved]
            for name, n in cluster_counts[moved].items():
                fold_counts[source][name] -= n
                fold_counts[fold][name] += n
            fold_of_cluster[moved] = fold
            config.logger.info(f'Type aware split: moved cluster {moved} from fold {source} to fold {fold}, '
                               f'which held no {function_type} sample')


def _log_type_composition(config, types, totals, folds, fold_counts, cluster_counts):
    config.logger.info(f'Type aware split over {len(cluster_counts)} clusters at a similarity of '
                       f'{SPLIT_CLUSTER_SIMILARITY}, {folds} folds:')
    header = ' '.join(f'{function_type[:13]:>14}' for function_type in types)
    config.logger.info(f'{"fold":<6}{header}{"total":>12}')
    for fold in range(folds):
        row = ' '.join(f'{fold_counts[fold][function_type]:>14}' for function_type in types)
        config.logger.info(f'{fold:<6}{row}{sum(fold_counts[fold].values()):>12}')
    config.logger.info(f'{"ideal":<6}' + ' '.join(f'{totals[t] // folds:>14}' for t in types))
    for function_type in types:
        if totals[function_type] == 0:
            continue
        worst = max(fold_counts[fold][function_type] for fold in range(folds)) / totals[function_type]
        # the largest single cluster of a type is a share no assignment can go below
        floor = max(vector.get(function_type, 0) for vector in cluster_counts.values()) / totals[function_type]
        empty = sum(1 for fold in range(folds) if fold_counts[fold][function_type] == 0)
        config.logger.info(f'   {function_type:<22} worst fold {worst * 100:5.1f} %, '
                           f'unavoidable floor {floor * 100:5.1f} %, {empty} empty folds')


def protein_similarities(config, seq_map: dict[str, str]) -> dict[tuple[str, str], float]:
    """All against all MMseqs2 search of the proteins.

    Returns (protein a, protein b) -> sequence identity x coverage of the shorter sequence of the best hit, for both orders.
    A domain contained in a longer protein gets a similarity of 1, which the MMseqs2 clustering of DataSAIL misses,
    since its coverage criterion holds for both sequences.
    """
    similarities = {}
    tmp_parent = config.mmseqs_tmp_folder if config.mmseqs_tmp_folder and os.path.isdir(config.mmseqs_tmp_folder) else None
    with tempfile.TemporaryDirectory(dir = tmp_parent) as tmp_folder:
        fasta = f'{tmp_folder}/proteins.fasta'
        hits_file = f'{tmp_folder}/hits.m8'
        with open(fasta, 'w') as f:
            f.write(''.join(f'>{prot_id}\n{seq}\n' for prot_id, seq in seq_map.items()))
        # The identity x coverage threshold of the caller decides, so the search itself must not drop a
        # borderline hit. An E-value cut does exactly that, and it scales with the database size, so
        # growing the data set silently loses pairs: at -e 1e-3 the goldstandard going from 465 to 792
        # proteins lost 34 pairs above 0.3 identity, 35 of the resulting protein pairs ending up in two
        # different cross validation folds. The pair set saturates at -e 1000 (identical to -e 1e5) and
        # is then independent of the database size, for 0.2 s more on 792 proteins. --max-seqs likewise
        # has to stay above the number of proteins, or the prefilter truncates a large set's hit lists.
        subprocess.run([config.mmseqs_path or 'mmseqs', 'easy-search', fasta, fasta, hits_file, f'{tmp_folder}/tmp',
                        '-s', '7.5', '-e', '1000', '--max-seqs', str(max(300, 2 * len(seq_map))),
                        '--threads', str(config.proc_n),
                        '--format-output', 'query,target,fident,qcov,tcov,qlen,tlen'],
                       check = True, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        with open(hits_file, 'r') as f:
            lines = f.readlines()

    for line in lines:
        query, target, fident, qcov, tcov, qlen, tlen = line.rstrip('\n').split('\t')
        if query == target:
            continue
        coverage = float(qcov) if int(qlen) <= int(tlen) else float(tcov)
        similarity = float(fident) * coverage
        for pair in ((query, target), (target, query)):
            if similarity > similarities.get(pair, 0.):
                similarities[pair] = similarity
    return similarities


def group_similar_proteins(prot_ids: list[str], similarities: dict[tuple[str, str], float], threshold: float) -> dict[str, list[str]]:
    """Groups of proteins connected by similarities of at least threshold, keyed by their first member."""
    parent = {prot_id: prot_id for prot_id in prot_ids}

    def find(prot_id):
        while parent[prot_id] != prot_id:
            parent[prot_id] = parent[parent[prot_id]]
            prot_id = parent[prot_id]
        return prot_id

    for (prot_a, prot_b), similarity in similarities.items():
        if similarity >= threshold and prot_a in parent and prot_b in parent:
            root_a, root_b = find(prot_a), find(prot_b)
            if root_a != root_b:
                parent[max(root_a, root_b)] = min(root_a, root_b)

    groups = {}
    for prot_id in sorted(prot_ids):
        groups.setdefault(find(prot_id), []).append(prot_id)
    return groups


def log_fold_similarities(config, prot_fold: dict[str, int], similarities: dict[tuple[str, str], float]) -> None:
    """Logs how similar the proteins of each fold are to the proteins of the other folds."""
    n_folds = config.crossValidation_fold
    best_other_fold = {prot_id: (0., None) for prot_id in prot_fold}
    pair_counts = {}
    pair_max = {}
    cross_pairs = []
    for (prot_a, prot_b), similarity in similarities.items():
        if prot_a not in prot_fold or prot_b not in prot_fold or prot_fold[prot_a] == prot_fold[prot_b]:
            continue
        if similarity > best_other_fold[prot_a][0]:
            best_other_fold[prot_a] = (similarity, prot_b)
        # Each pair once, the similarity is symmetric
        if prot_a > prot_b:
            continue
        fold_pair = tuple(sorted((prot_fold[prot_a], prot_fold[prot_b])))
        pair_max[fold_pair] = max(pair_max.get(fold_pair, 0.), similarity)
        for level in FOLD_SIMILARITY_LEVELS:
            if similarity >= level:
                pair_counts[(fold_pair, level)] = pair_counts.get((fold_pair, level), 0) + 1
        if similarity >= FOLD_SIMILARITY_LEVELS[0]:
            cross_pairs.append((similarity, prot_a, prot_b))

    level_names = ', '.join(f'>= {level}' for level in FOLD_SIMILARITY_LEVELS)
    lines = [f'Fold similarities (sequence identity x coverage of the shorter sequence, MMseqs2) of {len(prot_fold)} proteins in {n_folds} folds:',
             f'  Per fold: proteins, of them with a protein of another fold at similarity {level_names}, max similarity to another fold']
    for fold in range(n_folds):
        members = [prot_id for prot_id in prot_fold if prot_fold[prot_id] == fold]
        counts = '/'.join(str(sum(1 for prot_id in members if best_other_fold[prot_id][0] >= level)) for level in FOLD_SIMILARITY_LEVELS)
        max_similarity = max((best_other_fold[prot_id][0] for prot_id in members), default = 0.)
        lines.append(f'  Fold {fold}: {len(members)} proteins, {counts}, max {max_similarity:.2f}')
    lines.append(f'  Per pair of folds: protein pairs at similarity {level_names}, max similarity')
    for fold_a in range(n_folds):
        for fold_b in range(fold_a + 1, n_folds):
            counts = '/'.join(str(pair_counts.get(((fold_a, fold_b), level), 0)) for level in FOLD_SIMILARITY_LEVELS)
            lines.append(f'  Folds {fold_a}-{fold_b}: {counts}, max {pair_max.get((fold_a, fold_b), 0.):.2f}')
    if len(cross_pairs) > 0:
        lines.append(f'  Protein pairs in different folds at similarity >= {FOLD_SIMILARITY_LEVELS[0]}:')
        for similarity, prot_a, prot_b in sorted(cross_pairs, reverse = True):
            lines.append(f'    {similarity:.2f} {prot_a} (fold {prot_fold[prot_a]}) ~ {prot_b} (fold {prot_fold[prot_b]})')
    config.logger.info('\n'.join(lines))


def get_datasail_protein_split_assignment(config, type_weights: dict[str, dict[str, int]] | None = None) -> dict[str, int]:
    # Sequence-identity aware clustering of the proteins in config.path_to_sequence_fasta into
    # config.crossValidation_fold folds, so that similar/related proteins don't end up split
    # across folds (which DataSAIL_cv itself relies on for the xgboost cross validation).
    # DataSAIL gets the similarities of protein_similarities, with groups of near identical proteins
    # (DATASAIL_GROUP_SIMILARITY) as one weighted entity, whose fold all its members get.
    #
    # With type_weights ({protein: {function type: samples}}) and config.type_aware_split, the fold
    # assignment is made here instead (type_aware_protein_split_assignment): DataSAIL balances one
    # number per entity, which lets a fold come out without a single sample of a function type.
    if type_weights is not None and getattr(config, 'type_aware_split', False) and not config.random_split:
        return type_aware_protein_split_assignment(config, type_weights)

    datasail_test_size = 100 // config.crossValidation_fold
    splits = [datasail_test_size] * config.crossValidation_fold
    names = [f'split_{x}' for x in range(config.crossValidation_fold)]

    eps = 0.05
    if config.random_split:
        technique = ['R']
    else:
        technique = ['C1e']

    seq_map = {prot_id: seqs[0] for prot_id, seqs in parseFasta(config.path_to_sequence_fasta).items()}
    similarities = protein_similarities(config, seq_map)

    if config.random_split:
        groups = {prot_id: [prot_id] for prot_id in seq_map}
    else:
        groups = group_similar_proteins(list(seq_map.keys()), similarities, DATASAIL_GROUP_SIMILARITY)
    group_of = {member: rep for rep, members in groups.items() for member in members}

    reps = list(groups.keys())
    rep_index = {rep: i for i, rep in enumerate(reps)}
    sim_matrix = np.identity(len(reps))
    for (prot_a, prot_b), similarity in similarities.items():
        i, j = rep_index[group_of[prot_a]], rep_index[group_of[prot_b]]
        if i != j and similarity > sim_matrix[i, j]:
            sim_matrix[i, j] = similarity
            sim_matrix[j, i] = similarity

    e_data = {rep: seq_map[rep] for rep in reps}
    e_weights = {rep: len(groups[rep]) for rep in reps}
    if config.verbosity >= 2:
        merged = [members for members in groups.values() if len(members) > 1]
        config.logger.info(f'DataSAIL input: {len(seq_map)} proteins as {len(reps)} entities, '
                           f'groups of proteins with a similarity >= {DATASAIL_GROUP_SIMILARITY}: {merged}')

    try:
        if config.verbosity >= 4:
            config.logger.info(f'Call of datasail with: e_data: {len(e_data)} entities of {config.path_to_sequence_fasta}, splits: {splits}, names: {names}')
            raw_datasail_splits = datasail(
                e_data = e_data,
                e_weights = e_weights,
                splits = splits,
                techniques = technique,
                names = names,
                e_type = 'P',
                solver = 'SCIP',
                epsilon = eps,
                overflow = 'assign',
                e_sim = (reps, sim_matrix),
                verbose = 'I')
        else:
            with contextlib.redirect_stdout(None):
                raw_datasail_splits = datasail(
                    e_data = e_data,
                    e_weights = e_weights,
                    splits = splits,
                    techniques = technique,
                    names = names,
                    e_type = 'P',
                    solver = 'SCIP',
                    epsilon = eps,
                    overflow = 'assign',
                    e_sim = (reps, sim_matrix))
    except ValueError:
        config.logger.info('DataSAIL failed with the precomputed similarities, falling back to its default similarity')
        raw_datasail_splits = datasail(
                e_data = e_data,
                e_weights = e_weights,
                splits = splits,
                techniques = technique,
                names = names,
                e_type = 'P',
                solver = 'SCIP',
                epsilon = eps,
                overflow = 'assign'
                )

    datasail_splits = raw_datasail_splits[0][technique[0]][0]

    prot_fold = {}
    for rep in datasail_splits:
        fold = int(datasail_splits[rep].split('_')[1])
        for prot_id in groups[rep]:
            prot_fold[prot_id] = fold

    log_fold_similarities(config, prot_fold, similarities)
    return prot_fold


def type_aware_protein_split_assignment(config, type_weights: dict[str, dict[str, int]]) -> dict[str, int]:
    """The fold of every protein, balanced per function type instead of per protein count.

    One joint split over all proteins, not one split per function type: 59 to 78 % of the samples of
    Expression, Activity, Binding and OrganismalFitness sit on proteins that another type measures too
    (StructMAn merges input entries by sequence, the function type belongs to the entry), so the types
    are not separable sets and splitting them apart and glueing the shards back together cannot be made
    leak free - with 5 shared proteins over 4 shards two of them share a shard and then force two shards
    of the other type into one fold, which no permutation of shards can do.

    So the proteins stay one pool, clustered at SPLIT_CLUSTER_SIMILARITY, and only the OBJECTIVE becomes
    type aware (assign_clusters_to_folds).
    """
    seq_map = {prot_id: seqs[0] for prot_id, seqs in parseFasta(config.path_to_sequence_fasta).items()}
    similarities = protein_similarities(config, seq_map)

    clusters = group_similar_proteins(list(seq_map.keys()), similarities, SPLIT_CLUSTER_SIMILARITY)
    if config.verbosity >= 2:
        merged = sorted((len(members) for members in clusters.values()), reverse = True)[:5]
        config.logger.info(f'Type aware split: {len(seq_map)} proteins in {len(clusters)} clusters at '
                           f'{SPLIT_CLUSTER_SIMILARITY}, largest clusters {merged}')

    without_samples = [prot_id for prot_id in seq_map if prot_id not in type_weights]
    if len(without_samples) > 0 and config.verbosity >= 2:
        config.logger.info(f'Type aware split: {len(without_samples)} proteins of the sequence file carry no '
                           'sample and only pull their cluster partners along')

    prot_fold = assign_clusters_to_folds(config, clusters, type_weights, config.crossValidation_fold)

    log_fold_similarities(config, prot_fold, similarities)
    return prot_fold


class DataSAIL_cv(CrossValidation):
    __slots__ = cv_slots + ['prots', 'subslice_refs']
    def __init__(self, samples_store_id = None, sampleSpace: SampleSpace | None = None, config: Config = None, as_list = None):
        t0 = time.time()
        if as_list is not None:
            for slot_number, slot in enumerate(self.__slots__):
                self.__setattr__(slot, as_list[slot_number])
            return
        super().__init__()
        if sampleSpace is None:
            return

        prots = set()
        sample_list: list[tuple[str, str]] = list(sampleSpace.samples.keys())

        for (prot_id, aac) in sample_list:
            prots.add(base_protein_id(prot_id))

        self.prots = list(prots)

        t1 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 1: {t1-t0}')

        if not config.random_split:
            # the samples per protein and function type, so the folds can be balanced per type
            prot_fold = get_datasail_protein_split_assignment(config, type_sample_counts(sample_list, config))

        t2 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 2: {t2-t1}')

        train_test_pairs = {}
        if not config.random_split:
            
            for cv_counter in range(config.crossValidation_fold):
                train_test_pairs[cv_counter] = [[], [], {}] #train - test - subslices test

            for prot_id, cv_counter in prot_fold.items():
                for cv in train_test_pairs:
                    if cv == cv_counter:
                        train_test_pairs[cv][1].append(prot_id)
                    else:
                        train_test_pairs[cv][0].append(prot_id)
                        if cv_counter not in train_test_pairs[cv][2]:
                            train_test_pairs[cv][2][cv_counter] = set()
                        train_test_pairs[cv][2][cv_counter].add(prot_id)

        t3 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 3: {t3-t2}')

        if config.verbosity >= 4:
            config.logger.info(f'Init datasail:\nSplits: {train_test_pairs}\n')

        store = ray.put((config, sampleSpace.samples, sampleSpace.feature_names, sample_list))

        t4 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 4: {t4-t3}')

        init_ids = []
        if not config.random_split:
            for cv_counter in train_test_pairs:
                train_set, test_set, _ = train_test_pairs[cv_counter]

                if config.verbosity >= 2:
                    config.logger.info(f'Init datasail slice {cv_counter=}: {len(test_set)=}')

                init_ids.append(init_lopo_slice.remote(store, test_set, train_set, cv_counter = cv_counter))
        else:
            for cv_counter in range(config.crossValidation_fold):
                if config.verbosity >= 2:
                    config.logger.info(f'Init datasail slice {cv_counter=}')

                init_ids.append(init_lopo_slice.remote(store, None, None, cv_counter = cv_counter, protein_wise=False))

        init_results = ray.get(init_ids)

        t5 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 5: {t5-t4}')

        file_path_dict = {}
        self.subslice_refs = {}

        for cv_counter, cv_slice in init_results:

            
            cv_slice.test_slice_id = cv_counter
            cv_slice.train_slice_ids = []
            for train_cv_counter in range(config.crossValidation_fold):
                if train_cv_counter != cv_counter:
                    cv_slice.train_slice_ids.append(train_cv_counter)

            if config.verbosity >= 4:
                config.logger.info(f'Init CV slice {cv_counter=} {cv_slice.train_slice_ids=}')

            if config.verbosity >= 6:
                cv_slice.featureSanityCheck(verbose = True)

            self.slice_ids.append(cv_counter)
            if not config.random_split:
                if train_test_pairs[cv_counter][2] is not None:
                    cv_slice.subslices = {}
                    for subslice_counter in train_test_pairs[cv_counter][2]:
                        cv_slice.subslices[subslice_counter] = (train_test_pairs[cv_counter][2][subslice_counter])
            else:
                cv_slice.subslices = {}
                for subslice_counter in range(config.crossValidation_fold-1):
                    cv_slice.subslices[subslice_counter] = None


            detectBiasedFeaturesByMeanCorrelation(
                config, cv_slice, samples_store_id, samples=sampleSpace, dummy_call=True
            )

            file_paths, prot_vec_path, weight_path = put_data_to_tmp_storage(cv_slice, sampleSpace, config)

            file_path_dict[cv_counter] = file_paths, prot_vec_path, weight_path

            slice_slices = []

            for i, subslice_test_id in enumerate(cv_slice.subslices.keys()):
                subslice_test_proteins = cv_slice.subslices[subslice_test_id]
                try:
                    remaining_prots = set(cv_slice.train_prots) - subslice_test_proteins
                except TypeError:
                    remaining_prots = []

                if cv_slice.train_equal_test:
                    ignore_samples = None
                else:
                    ignore_samples = set(cv_slice.test_sample_ids)
                test_ids, train_ids = splitDataSet(config, sample_list, specific_id=subslice_test_proteins, protein_wise=(not config.random_split), ignore_samples=ignore_samples)

                cv_slice_slice = CrossValidationSlice(
                    test_ids,
                    train_ids,
                    raw_feature_names=sampleSpace.feature_names,
                    sample_dict=sampleSpace.samples,
                    config=config,
                    name=f"{cv_slice.name}_subslice_{i}",
                    train_prots=remaining_prots,
                    feature_names=cv_slice.feature_names,
                )
                
                cv_slice_slice.test_slice_id = subslice_test_id
                cv_slice_slice.train_slice_ids = []
                for train_cv_counter in range(config.crossValidation_fold):
                    if train_cv_counter == cv_counter:
                        continue
                    if train_cv_counter == subslice_test_id:
                        continue
                    cv_slice_slice.train_slice_ids.append(train_cv_counter)

                slice_slices.append(ray.put(pack(cv_slice_slice)))

            cv_slice.slice_slices = slice_slices

            self.subslice_refs[cv_counter] = cv_slice.slice_slices

            self.slices[cv_counter] = ray.put(pack(cv_slice))

        config.file_path_dict = file_path_dict

        t6 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 6: {t6-t5}')


EVAL_SLICE_ID = 'eval_dataset'


class EvalDatasetSplit(CrossValidation):
    """The HPO setup of --eval_dataset: a single slice that trains on all samples and is scored on an external dataset.

    Like the final model, the slice gets one booster per fold of the cross validation as inner split (the double
    booster takes early stopping and the feature impacts from the held-out fold, so the feature selection never sees
    the evaluation dataset), and the mean prediction of these boosters is scored on the evaluation dataset.

    Mirrors the layout of DataSAIL_cv, which the remote training expects: the packed slice in the object store, its
    inner splits in subslice_refs and its held-out data (here: the evaluation dataset) in config.file_path_dict.
    """
    __slots__ = cv_slots + ['subslice_refs']

    def __init__(self, cross_val_obj: DataSAIL_cv, sampleSpace: SampleSpace, samples_store_id, eval_matrix: np.ndarray, eval_targets, eval_sample_ids: list[tuple[str, str]], config: Config):
        super().__init__()

        fold_ids = list(cross_val_obj.slice_ids)
        train_prots = sorted({base_protein_id(prot_id) for prot_id, _ in sampleSpace.samples})

        eval_slice = CrossValidationSlice(
            test_ids=None,
            train_ids=list(sampleSpace.samples.keys()),
            raw_feature_names=sampleSpace.feature_names,
            sample_dict=sampleSpace.samples,
            config=config,
            name=EVAL_SLICE_ID,
            train_prots=train_prots,
        )
        # Set after the init, which looks the test samples up in the sample dict of the training set
        eval_slice.test_sample_ids = list(eval_sample_ids)
        eval_slice.test_targets = np.asarray(eval_targets, dtype=float)
        eval_slice.test_slice_id = EVAL_SLICE_ID
        eval_slice.train_slice_ids = fold_ids

        # As for the DataSAIL slices: drops the features that are not in the feature matrix or unusable
        detectBiasedFeaturesByMeanCorrelation(config, eval_slice, samples_store_id, samples=sampleSpace, dummy_call=True)

        file_paths, prot_vec_ref, weight_ref = put_matrix_to_object_store(
            eval_matrix, eval_slice.test_targets, eval_slice.get_encoded_test_prot_vec(), config,
            sample_weight_vector(config, eval_slice.test_sample_ids))
        config.file_path_dict[EVAL_SLICE_ID] = file_paths, prot_vec_ref, weight_ref

        # The DataSAIL slices are the inner splits: fold k trains on the other folds and holds out fold k
        slice_refs = [cross_val_obj.slices[fold_id] for fold_id in fold_ids]
        eval_slice.slice_slices = slice_refs

        self.slice_ids.append(EVAL_SLICE_ID)
        self.subslice_refs = {EVAL_SLICE_ID: slice_refs}
        self.slices[EVAL_SLICE_ID] = ray.put(pack(eval_slice))

        if config.verbosity >= 1:
            n_eval_prots = len({prot_id for prot_id, _ in eval_slice.test_sample_ids})
            config.logger.info(
                f'Evaluation dataset split: training on {len(eval_slice.train_sample_ids)} samples of {len(train_prots)} proteins '
                f'with {len(fold_ids)} inner splits, scored on {len(eval_slice.test_sample_ids)} samples of {n_eval_prots} proteins, '
                f'{len(eval_slice.feature_names)} features'
            )

    def reset_confusion_maps(self):
        # The slice lives packed in the object store, it has no confusion maps here
        return


def put_data_to_tmp_storage(cv_slice: CrossValidationSlice, samples: SampleSpace, config: Config):
    feat_matrix = get_raw_feat_matrix_from_sample_ids(cv_slice.test_sample_ids, samples.sample_pos_dict, samples.raw_feature_matrix)
    return put_matrix_to_object_store(feat_matrix, cv_slice.test_targets, cv_slice.get_encoded_test_prot_vec(), config,
                                      sample_weight_vector(config, cv_slice.test_sample_ids))


def load_sample_weight_map(config: Config) -> dict[str, float]:
    """{protein id: weight} of config.sample_weight_file, read once per process ({} without a file)."""
    if config.sample_weight_map is not None:
        return config.sample_weight_map
    path = config.sample_weight_file
    weight_map: dict[str, float] = {}
    if path:
        with open(path) as f:
            for line in f:
                if not line.strip() or line[0] == '#':
                    continue
                words = line.rstrip('\n').split('\t')
                weight_map[words[0]] = float(words[1])
        config.logger.info(f'Sample weights: {len(weight_map)} proteins read from {path}')
    config.sample_weight_map = weight_map
    return weight_map


def system_weight_basis(config: Config, sample_ids) -> np.ndarray | None:
    """Per row the two numbers a per-system weight needs, as an (n, 2) array: the sample count of the
    row's (similarity system, function type) unit, and the index of its function type.

    The weight itself is NOT stored, because it depends on system_weight_alpha, which the HPO varies
    AFTER these matrices have been put into the object store. system_weights_from_basis turns the basis
    into weights per fit instead, which costs one vectorised pass over a float array.

    The unit sizes of every type are cached on config as system_weight_types = {type index:
    (samples of the type, [unit sizes])}, so the per type normalisation is available wherever the basis
    is turned into weights. Returns None when the proteins cannot be clustered (no sequence fasta).
    """
    cached = getattr(config, 'system_weight_units', None)
    if cached is None:
        fasta = getattr(config, 'path_to_sequence_fasta', None)
        if not fasta or not os.path.isfile(fasta):
            config.system_weight_units = {}
            config.system_weight_types = {}
            return None
        seq_map = {prot_id: seqs[0] for prot_id, seqs in parseFasta(fasta).items()}
        clusters = group_similar_proteins(list(seq_map), protein_similarities(config, seq_map),
                                          SPLIT_CLUSTER_SIMILARITY)
        system_of = {member: rep for rep, members in clusters.items() for member in members}

        # samples per (system, type), over ALL samples, so the basis does not depend on the slice
        counts = type_sample_counts(sample_ids, config)
        unit_n: dict[tuple[str, str], int] = {}
        for protein, per_type in counts.items():
            system = system_of.get(protein, protein)
            for function_type, n in per_type.items():
                unit_n[(system, function_type)] = unit_n.get((system, function_type), 0) + n

        type_index = {t: i for i, t in enumerate(sorted({t for _, t in unit_n}))}
        units: dict[str, tuple[int, int]] = {}
        for protein, per_type in counts.items():
            system = system_of.get(protein, protein)
            multi = len(per_type) > 1
            for function_type in per_type:
                sample_protein_id = (f'{protein}{FUNCTION_TYPE_PROTEIN_SEPARATOR}{function_type}'
                                     if multi else protein)
                units[sample_protein_id] = (unit_n[(system, function_type)], type_index[function_type])
        per_type_units: dict[int, tuple[int, list[int]]] = {}
        for (_, function_type), n in unit_n.items():
            index = type_index[function_type]
            total, sizes = per_type_units.get(index, (0, []))
            per_type_units[index] = (total + n, sizes + [n])
        config.system_weight_units = units
        config.system_weight_types = per_type_units
        if config.verbosity >= 2:
            config.logger.info(f'Per-system weighting: {len(seq_map)} proteins in {len(clusters)} systems, '
                               f'{len(unit_n)} (system, function type) units over {len(type_index)} types')
        cached = units

    if not cached:
        return None
    basis = np.ones((len(sample_ids), 2), dtype=np.float32)
    for row, (prot_id, _) in enumerate(sample_ids):
        n, index = cached.get(prot_id, (1, -1))
        basis[row, 0] = n
        basis[row, 1] = index
    return basis


def system_weights_from_basis(config: Config, basis: np.ndarray | None) -> np.ndarray | None:
    """The per-sample weights of a basis for the current config.system_weight_alpha.

    A (system, type) unit of n samples gets total weight proportional to n ** alpha, scaled so that each
    function type keeps the total weight its sample count gives it. alpha 1.0 is therefore exactly the
    unweighted case and returns None, which keeps the no-weighting code path untouched by default.
    """
    if basis is None:
        return None
    alpha = float(getattr(config, 'system_weight_alpha', 1.0))
    if alpha == 1.0:
        return None
    per_type = getattr(config, 'system_weight_types', None) or {}
    weights = np.ones(len(basis), dtype=np.float32)
    sizes = basis[:, 0]
    indices = basis[:, 1]
    for index, (total, unit_sizes) in per_type.items():
        selected = indices == index
        if not selected.any():
            continue
        denominator = float(sum(n ** alpha for n in unit_sizes))
        if denominator <= 0:
            continue
        scale = total / denominator
        weights[selected] = scale * np.power(sizes[selected], alpha - 1.0)
    return weights


def sample_weight_vector(config: Config, sample_ids) -> np.ndarray | None:
    """The weight basis of those samples in their row order, or None when nothing weights them.

    A sample_weight_file still wins and is returned as finished per-row weights (an (n,) array); the
    per-system scheme returns the (n, 2) basis that system_weights_from_basis resolves per fit.
    """
    weight_map = load_sample_weight_map(config)
    if weight_map:
        return np.array([weight_map.get(prot_id, 1.0) for prot_id, _ in sample_ids], dtype=np.float32)
    # The basis has to be stored whenever the HPO may still MOVE alpha, not only when it is already
    # away from 1.0: these matrices are put into the object store once, before the first HPO round.
    searches_alpha = bool(getattr(config, 'hyperOptimization', None)) and \
        getattr(config, 'hpo_do_sample_weighting', False) and getattr(config, 'regression', False)
    if float(getattr(config, 'system_weight_alpha', 1.0)) == 1.0 and not searches_alpha:
        return None
    return system_weight_basis(config, sample_ids)


def put_matrix_to_object_store(feat_matrix: np.ndarray, targets, prot_id_vec: np.ndarray, config: Config,
                               weight_vec: np.ndarray | None = None):
    """The held-out data of a slice in the object store, in row batches: ([(X batch ref, y batch ref)], protein vector ref, weight vector ref).

    The columns of feat_matrix are those of the raw feature matrix of the training samples (feat_pos_dict).
    """
    file_paths: list[tuple[str, str]] = []

    # These chunks only partition the host side storage. The batches that reach the GPU
    # are cut from them by support_classes.Iterator, sized to the pool of the training
    # process and the selected features (see extmem_batch_bytes).
    gmem = get_gpu_memory()[0]*config.vram_limit
    # The share of a GPU one training process gets, --tpgpu models share a card
    sub_share = 1 / config.threads_per_gpu
    num_of_batches = max([1, int(1 * (len(feat_matrix)/ (600 * gmem*sub_share)))])

    batch_size = len(feat_matrix) // num_of_batches
    if len(feat_matrix) % num_of_batches != 0:
        batch_size += 1

    config.logger.info(f'{gmem=} {sub_share=} {num_of_batches=} {batch_size=} {sys.getsizeof(feat_matrix)//num_of_batches=} {len(feat_matrix)=}')

    #prot_vec_path = f'{dump_precursor}_prot_id_vec.npy'
    #prot_id_vec.dump(prot_vec_path)
    prot_vec_ref = ray.put(prot_id_vec)
    # One weight per row, in the row order of the chunks below, so Iterator can cut it like the labels
    weight_ref = ray.put(weight_vec) if weight_vec is not None else None

    for batch_nr in range(num_of_batches):
        batch = np.array(feat_matrix[batch_nr*batch_size:(batch_nr+1)*batch_size], dtype=np.float32)
        if len(batch) == 0:
            continue
        
        y_batch = np.array(targets[batch_nr*batch_size:(batch_nr+1)*batch_size])

        #batch_path = f'{dump_precursor}_X_{batch_nr}_test.npy'
        #batch.dump(batch_path)
        batch_ref = ray.put(batch)
        
        #cp.save(batch_path, batch)

        #y_batch_path = f'{dump_precursor}_y_{batch_nr}_test.npy'
        #y_batch.dump(y_batch_path)

        y_batch_ref = ray.put(y_batch)

        #file_paths.append((batch_path, y_batch_path))
        file_paths.append((batch_ref, y_batch_ref))

    return file_paths, prot_vec_ref, weight_ref