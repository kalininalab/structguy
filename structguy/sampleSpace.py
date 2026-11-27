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


from scipy import stats

from datasail.sail import datasail

from structguy.sequence_util import parseFromFasta
from structguy.base_classes import Feature
from structguy.support_classes import CrossValidationSlice
from structguy.util import median, get_gpu_memory, Config
from structguy.prefiltering import detectBiasedFeaturesByMeanCorrelation
from structguy.class_utils import get_feat_matrix_from_ids, get_feat_matrix, get_raw_feat_matrix_from_sample_ids

from structman.base_utils.base_utils import pack, unpack, Slotted_obj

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

@ray.remote
def para_calc_feat_corr(data_store, left, right):
    feat_matrix, tv_vector = data_store
    corr_values = []
    #none_replacement = -1_000_000
    tv_corrs = {}
    feat_stats: dict[int, tuple[float, float, float, float]] = {}
    for index, value_vec in enumerate(feat_matrix[left:right]):
        feat_nr_a = index + left
        corr_values.append([])
        for feat_nr_b, value_vec_b in enumerate(feat_matrix):
            if feat_nr_a == feat_nr_b:
                corr_values[index].append(1.0)
                continue
            #config.logger.info(f'{value_vec=} {value_vec_b=}')
            cleaned_value_vec = []
            n_a = 0
            cleaned_value_vec_b = []
            n_b = 0
            if feat_nr_a not in tv_corrs:
                tv_vec_a = []
                vec_a = []
                calc_a = True
            else:
                calc_a = False
            if feat_nr_b not in tv_corrs:
                tv_vec_b = []
                vec_b = []
                calc_b = True
            else:
                calc_b = False
            n_both_none = 0


            for ind, value in enumerate(value_vec):
                if tv_vector[ind] is None:
                    continue
                value_b = value_vec_b[ind]
                if value is not None and value_b is not None:
                    cleaned_value_vec.append(value)
                    cleaned_value_vec_b.append(value_b)
                    n_a += 1
                    n_b += 1
                elif value is None and value_b is not None:
                    #cleaned_value_vec.append(none_replacement)
                    #cleaned_value_vec_b.append(value_b)
                    n_b += 1
                elif value is not None and value_b is None:
                    #cleaned_value_vec.append(value)
                    #cleaned_value_vec_b.append(none_replacement)
                    n_a += 1
                else:
                    n_both_none += 1

                if calc_a:
                    if value is not None:
                        tv_vec_a.append(tv_vector[ind])
                        vec_a.append(value)
                if calc_b:
                    if value_b is not None:
                        tv_vec_b.append(tv_vector[ind])
                        vec_b.append(value_b)
            if calc_a:
                tv_corr_a, _ = stats.spearmanr(vec_a, tv_vec_a)
                tv_corrs[feat_nr_a] = tv_corr_a

                try:
                    min_val = min(vec_a)
                    max_val = max(vec_a)
                except ValueError:
                    min_val = None
                    max_val = None
                try:
                    mean_val = sum(vec_a) / len(vec_a)
                    
                except ZeroDivisionError:
                    mean_val = None
                except TypeError:
                    mean_val = None

                try:
                    median_val = median(vec_a)
                except IndexError:
                    median_val = None
                except TypeError:
                    median_val = None

                feat_stats[feat_nr_a] = (min_val, max_val, mean_val, median_val)

            else:
                tv_corr_a = tv_corrs[feat_nr_a]


            if calc_b:
                tv_corr_b, _ = stats.spearmanr(vec_b, tv_vec_b)
                tv_corrs[feat_nr_b] = tv_corr_b
                if feat_nr_b >= left and feat_nr_b < right:
                    try:
                        min_val = min(vec_b)
                        max_val = max(vec_b)
                    except ValueError:
                        min_val = None
                        max_val = None

                    try:
                        mean_val = sum(vec_b) / len(vec_b)
                    except ZeroDivisionError:
                        mean_val = None
                    except TypeError:
                        mean_val = None

                    try:
                        median_val = median(vec_b)
                    except IndexError:
                        median_val = None
                    except TypeError:
                        median_val = None

                    feat_stats[feat_nr_b] = (min_val, max_val, mean_val, median_val)

            else:
                tv_corr_b = tv_corrs[feat_nr_b]


            corr, _ = stats.spearmanr(cleaned_value_vec, cleaned_value_vec_b)
            cov_a = n_a / len(value_vec)
            cov_b = n_b / len(value_vec)
            try:
                cov_both = len(cleaned_value_vec)/(len(value_vec)-n_both_none)
            except ZeroDivisionError:
                cov_both = 0.
            corr_values[index].append((corr, cov_a, cov_b, cov_both, tv_corr_a, tv_corr_b))

    return corr_values, left, right, feat_stats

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
        # Protein-nested split
        test_proteins = set()
        test_set_sum = 0
        if specific_id is None:
            protein_sizes = {}
            for u_ac,aac in sample_id_list:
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
            test_proteins = specific_id

        for (u_ac,aac) in sample_id_list:
            if skip_protein is not None and u_ac == skip_protein:
                continue
            if ignore_samples is not None and (u_ac, aac) in ignore_samples:
                continue

            if u_ac in test_proteins:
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

    def fuse_samples(self, other_samples):
        self.samples.update(other_samples.samples)
        self.features.update(other_samples.features)
        self.feature_matrix_dict.update(other_samples.feature_matrix_dict)
        self.sequence_map.update(other_samples.sequence_map)
        self.fillDefaultValues()
        self.feature_names = list(self.features.keys())

        self.transform_matrix_dict()

    def addFeature(self,name,f_type,group=None,default_value=None,mutation_specific=False):
        feat = Feature(name = name, f_type = f_type,group=group,default_value=default_value,mutation_specific=mutation_specific)
        self.features[name] = feat
        self.feature_names.append(name)

    def removeFeature(self, feat_name):
        del self.features[feat_name]
        self.feature_names.remove(feat_name)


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

    def calc_subsamples_feat_corr_matrix(self, config, n_of_subsamples = 50_000) -> list[list[tuple[float, float, float, float, float, float, float]]]:
        subsamples = self.draw_subsamples(n_of_subsamples=n_of_subsamples)
        feat_matrix, cat_vec = get_feat_matrix_from_ids(
            self.feat_pos_dict,
            self.features,
            self.sample_pos_dict,
            self.raw_feature_matrix,
            subsamples,
            self.feature_names)
        feat_matrix = np.array(feat_matrix)#, dtype=float)
        #feat_matrix = np.nan_to_num(feat_matrix, nan=-1_000_000)
        feat_matrix = feat_matrix.transpose()
        feats_per_process = len(self.feature_names) // config.proc_n
        n_of_procs = config.proc_n
        if feats_per_process == 0:
            feats_per_process = 1
            n_of_procs = len(self.feature_names)
        elif len(self.feature_names) % config.proc_n != 0:
            feats_per_process += 1

        tv_vector = []
        for sample_id in subsamples:
            target_value = self.samples[sample_id].targetValue
            tv_vector.append(target_value)

        data_store = ray.put((feat_matrix, tv_vector))

        feat_corr_processes = []

        feat_corr_matrix: list[list[tuple[float, float, float, float, float, float, float]]] = [[]]*len(self.feature_names) 

        for proc_id in range(n_of_procs):
            left = proc_id * feats_per_process
            right = (proc_id+1) * feats_per_process
            feat_corr_processes.append(para_calc_feat_corr.remote(data_store, left, right))
            if right >= len(self.feature_names):
                break 

        results = ray.get(feat_corr_processes)

        complete_feat_stats: dict[str, tuple[float, float, float, float]] = {}
        for feat_corr_slice, left, right, feat_stats in results:
            #config.logger.info(f'{left=} {right=} {len(feat_corr_slice)=} {feat_stats=}')
            for index in range(left,right):
                slice_index = index-left
                if slice_index >= len(feat_corr_slice):
                    break
                feat_corr_matrix[index] = feat_corr_slice[slice_index]
                #config.logger.info(f'{index=} {slice_index=} {feat_corr_slice[slice_index][:10]=}')
        
            for feat_nr in feat_stats:
                feat_name = self.feature_names[feat_nr]
                #config.logger.info(f'{feat_nr} {feat_name}')
                complete_feat_stats[feat_name] = feat_stats[feat_nr]

        self.feat_stats = complete_feat_stats
        self.feat_corr_matrix = feat_corr_matrix

        config.logger.info(f'{len(self.feat_stats)=} {len(self.feat_corr_matrix)=} {len(self.feature_names)}')
        return feat_corr_matrix


    def external_impute(self, external_impute):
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

    def addValue(self,sample_id,value,feat_name, config = None):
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
        for sample_id in self.samples:
            for feat_name in self.features:
                if feat_name not in self.feature_matrix_dict[sample_id]:
                    self.feature_matrix_dict[sample_id][feat_name] = self.features[feat_name].default

    def dump(self, outfile):
        bu_slotmask = self.deactivate_slot_mask()
        try:
            packed = pack(self)
        except (ValueError, TypeError):
            # TypeError: structman's encoder calls np.save(fix_imports=...), which numpy >= 2.4 rejects for object arrays
            packed = pickle.dumps(self)
        with open(outfile, 'wb') as f:
            f.write(packed)
        self.reactivate_slot_mask(bu_slotmask)

    def write(self, outfile):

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

        for feat_name in self.features:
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
            
        for feat_name in prot_wise_feature_coverage['total']:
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
        samples_to_remove = []
        sample_pos_to_remove = []
        for sample_id in self.samples:
            prot_id, _ = sample_id
            if prot_id in prots_to_remove:
                samples_to_remove.append(sample_id)
                sample_pos_to_remove.append(self.sample_pos_dict[sample_id])

        sample_pos_to_remove_rev = sorted(sample_pos_to_remove, reverse=True)
        sample_pos_to_remove = sorted(sample_pos_to_remove_rev)

        for sample_id in samples_to_remove:
            del self.samples[sample_id]

        update_pos_list = []
        updater = 0
        for pos in sample_pos_to_remove:
            while len(update_pos_list) < pos:
                update_pos_list.append(updater)
            updater += 1

        while len(update_pos_list) < len(self.sample_pos_dict):
            update_pos_list.append(updater)

        for sample_id in self.sample_pos_dict:
            old_pos = self.sample_pos_dict[sample_id]
            updater = update_pos_list[old_pos]
            new_pos = old_pos-updater
            self.sample_pos_dict[sample_id] = new_pos

        for pos in sample_pos_to_remove_rev:

            try:
                del self.raw_feature_matrix[pos]
            except TypeError:
                self.raw_feature_matrix = list(self.raw_feature_matrix)
                del self.raw_feature_matrix[pos]

    def transform_matrix_dict(self, exclude_feats = None, config= None):
        raw_feature_matrix = []
        fixed_feat_names = []
        
        if self.feature_matrix_dict is not None:
            feature_matrix_dict = self.feature_matrix_dict
        else:
            feature_matrix_dict = {}
            for sample_id in self.sample_pos_dict:
                sample_pos = self.sample_pos_dict[sample_id]
                feature_matrix_dict[sample_id] = {}
                for featname in self.feat_pos_dict:
                    feat_pos = self.feat_pos_dict[featname]
                    feature_matrix_dict[sample_id][featname] = self.raw_feature_matrix[sample_pos][feat_pos]
                    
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

                    if config is not None:
                        config.logger.info(f'Setting {feat_name=} to feat_pos_dict')

                    fixed_feat_names.append(feat_name)
            for feat_name in fixed_feat_names:
                try:
                    raw_feature_matrix[sample_pos].append(feature_matrix_dict[sample_id][feat_name])
                except KeyError:
                    raw_feature_matrix[sample_pos].append(0.)
        self.raw_feature_matrix = np.array(raw_feature_matrix)
        self.feature_matrix_dict = None


    def get_feature_value(self, sample_id, feat_name):
        try:
            feat_value = self.raw_feature_matrix[self.sample_pos_dict[sample_id]][self.feat_pos_dict[feat_name]]
        except KeyError:
            feat_value = None
        return feat_value

    def get_feature_value_vector(self, sample_ids, feat_name):
        try:
            feature_id = self.feat_pos_dict[feat_name]
        except KeyError as err:
            print(f'Error in get_feature_value_vector: {err=}')
            return None
        feature_value_vector = []
        sample_positions = []
        for sample_id in sample_ids:
            sample_positions.append(self.sample_pos_dict[sample_id])
        for sample_pos in sample_positions:
            feature_value_vector.append(self.raw_feature_matrix[sample_pos][feature_id])

        return feature_value_vector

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
                    deletion_list.append(sample_id)
                    config.logger.info(f'Outlier detection: {sample_id=} {self.samples[sample_id].targetValue=}')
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
        test_feature_matrix, feat_id_vec, feat_id_dict = self.get_feat_matrix_from_feat_names(extern_feature_list, config, get_feat_id_dict=True)
        test_targets = []
        sample_id_list = []
        for sample_id in self.samples:
            sample_id_list.append(sample_id)
            test_targets.append(self.samples[sample_id].targetValue)

        cat_vec = []
        for feat_name in extern_feature_list:
            if extern_features[feat_name].category_map is None:
                extern_features[feat_name].category_map = {}
                extern_features[feat_name].category_counter = 0
                extern_features[feat_name].category_backmap = {}
            if self.features[feat_name].f_type == 'categorical':
                cat_vec.append('c')
                for sample_id, _ in enumerate(test_feature_matrix):
                    feat_id = feat_id_dict[feat_name]
                    old_encoded_value = test_feature_matrix[sample_id][feat_id]
                    decoded_value = self.features[feat_name].category_backmap[old_encoded_value]
                    # Bug fix ported from 75bb5ec: a category the model was not trained with becomes a missing value,
                    # so the trees take their default direction; a new code past the trained ones sent it down
                    # arbitrary branches (71% of the ProteinGym rows have an unseen structural_classification)
                    if decoded_value not in extern_features[feat_name].category_map:
                        test_feature_matrix[sample_id][feat_id] = None
                        continue
                    new_encoded_value = extern_features[feat_name].category_map[decoded_value]
                    test_feature_matrix[sample_id][feat_id] = new_encoded_value
            else:
                cat_vec.append('q')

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
        prot_map = {}
        for (u_ac,aac) in sampleSpace.samples:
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
        prots = set([])
        for (u_ac,aac) in sampleSpace.samples:
            prots.add(u_ac)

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

def get_datasail_protein_split_assignment(config) -> dict[str, int]:
    # Sequence-identity aware clustering of the proteins in config.path_to_sequence_fasta into
    # config.crossValidation_fold folds, so that similar/related proteins don't end up split
    # across folds (which DataSAIL_cv itself relies on for the xgboost cross validation).
    datasail_test_size = 100 // config.crossValidation_fold
    splits = [datasail_test_size] * config.crossValidation_fold
    names = [f'split_{x}' for x in range(config.crossValidation_fold)]

    eps = 0.05
    if config.random_split:
        technique = ['R']
    else:
        technique = ['C1e']

    try:
        if config.verbosity >= 4:
            config.logger.info(f'Call of datasail with: e_data: {config.path_to_sequence_fasta}, splits: {splits}, names: {names}')
            raw_datasail_splits = datasail(
                e_data = config.path_to_sequence_fasta,
                splits = splits,
                techniques = technique,
                names = names,
                e_type = 'P',
                solver = 'SCIP',
                epsilon = eps,
                overflow = 'assign',
                e_sim = 'mmseqs',
                verbose = 'I')
        else:
            with contextlib.redirect_stdout(None):
                raw_datasail_splits = datasail(
                    e_data = config.path_to_sequence_fasta,
                    splits = splits,
                    techniques = technique,
                    names = names,
                    e_type = 'P',
                    solver = 'SCIP',
                    epsilon = eps,
                    overflow = 'assign',
                    e_sim = 'mmseqs')
    except ValueError:
        raw_datasail_splits = datasail(
                e_data = config.path_to_sequence_fasta,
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
    for prot_id in datasail_splits:
        split_name = datasail_splits[prot_id]
        prot_fold[prot_id] = int(split_name.split('_')[1])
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
            prots.add(prot_id)

        self.prots = list(prots)

        t1 = time.time()
        if config.verbosity >= 2:
            config.logger.info(f'Time for init DataSAIL_cv Part 1: {t1-t0}')

        if not config.random_split:
            prot_fold = get_datasail_protein_split_assignment(config)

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

            file_paths, prot_vec_path = put_data_to_tmp_storage(cv_slice, sampleSpace, config)

            file_path_dict[cv_counter] = file_paths, prot_vec_path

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


def put_data_to_tmp_storage(cv_slice: CrossValidationSlice, samples: SampleSpace, config: Config):

    feat_matrix = get_raw_feat_matrix_from_sample_ids(cv_slice.test_sample_ids, samples.sample_pos_dict, samples.raw_feature_matrix)

    file_paths: list[tuple[str, str]] = []

    gmem = get_gpu_memory()[0]*config.vram_limit
    sub_share = 1 / (config.threads_per_gpu * config.crossValidation_fold * (config.crossValidation_fold-1))
    num_of_batches = max([1, int(1 * (len(feat_matrix)/ (600 * gmem*sub_share)))])

    batch_size = len(feat_matrix) // num_of_batches
    if len(feat_matrix) % num_of_batches != 0:
        batch_size += 1

    config.logger.info(f'{gmem=} {sub_share=} {num_of_batches=} {batch_size=} {sys.getsizeof(feat_matrix)//num_of_batches=} {len(feat_matrix)=}')

    prot_id_vec = cv_slice.get_encoded_test_prot_vec()
    #prot_vec_path = f'{dump_precursor}_prot_id_vec.npy'
    #prot_id_vec.dump(prot_vec_path)
    prot_vec_ref = ray.put(prot_id_vec)

    for batch_nr in range(num_of_batches):
        batch = np.array(feat_matrix[batch_nr*batch_size:(batch_nr+1)*batch_size], dtype=np.float32)
        if len(batch) == 0:
            continue
        
        y_batch = np.array(cv_slice.test_targets[batch_nr*batch_size:(batch_nr+1)*batch_size])

        #batch_path = f'{dump_precursor}_X_{batch_nr}_test.npy'
        #batch.dump(batch_path)
        batch_ref = ray.put(batch)
        
        #cp.save(batch_path, batch)

        #y_batch_path = f'{dump_precursor}_y_{batch_nr}_test.npy'
        #y_batch.dump(y_batch_path)

        y_batch_ref = ray.put(y_batch)

        #file_paths.append((batch_path, y_batch_path))
        file_paths.append((batch_ref, y_batch_ref))

    return file_paths, prot_vec_ref