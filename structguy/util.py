#!/usr/bin/python3
import os
import re
import sys
import logging
import contextlib
import time
import getopt
import statistics
import numpy as np
from psutil import virtual_memory
from scipy import stats
import math
import subprocess as sp
import pickle
import matplotlib
# Force matplotlib to not use any Xwindows backend.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb

from structguy.scripts import radarplot
from structman.base_utils.base_utils import Errorlog, resolve_path, pack, unpack, deep_get_size_of, sizeof_fmt
from structguy.consts import feat_name_category_dict, feature_categories, INTERACTING_POSITIONS_CATEGORY, MUTANT_MODEL_CATEGORY, MUTANT_MODEL_FEATURE_PREFIXES
from structguy.base_classes import Feature

# StructMAn's search modes (structman.base_utils.config_class.SEARCH_MODES), the suffix of its output names
STRUCTMAN_SEARCH_MODES = ('fast', 'balanced', 'deep')

class OutputCapture:
    def __init__(self):
        self.captured_output = ""

    def write(self, text):
        self.captured_output += text

    def replace(self, ReplaceFrom, replaceTo):
        self.captured_output.replace(ReplaceFrom, replaceTo)

    def __str__(self):
        return self.captured_output

def parse_conf(filepath):
    if filepath is None:
        return []
    if not os.path.isfile(filepath):
        return []
    f = open(filepath, 'r')
    lines = f.read().split('\n')
    f.close()

    opt_args = []

    for line in lines:
        if len(line) == 0:
            continue
        if line[0] == '#':
            continue
        
        words = line.split('=')
        if len(words) < 2:
            continue

        # Set config values and remove leading/trailling whitespaces
        opt = words[0].strip()
        arg = words[1].replace("\n","").strip()
        opt_args.append((opt, arg))
    return opt_args

class Config:
    def __init__(self, path_to_project_file, hyperparameters_path = None):
        util_scriptpath = os.path.abspath(resolve_path(__file__))
        settings_path = f'{util_scriptpath.rsplit("/",1)[0]}/../search_db_settings.conf'
        print(f'Parsing search db settings: {settings_path=}')
        search_db_opt_args = parse_conf(settings_path)

        self.logger = None
        self.profiling = False
        self.predict_mode = False
        self.iupred_path = ""
        self.ray_local_mode = False
        mem = virtual_memory()
        self.gigs_of_ram = mem.total / 1024 / 1024 / 1024
        self.errorlog = Errorlog()
        self.python_env_expanded_for_ray = False
        self.gpu_mode = False

        self.vram_limit = 1.0
        # Largest single allocation of xgboost's histogram cache, as share of a process' GPU pool (sets max_cached_hist_node)
        self.hist_cache_vram_share = 0.1
        # Worst-case histogram memory of depthwise tree growth (cache plus level batches), as share of the GPU pool;
        # beyond it xgboost grows lossguide
        self.hist_level_vram_share = 0.25
        self.setup_cuda_mem = False
        # MiB of VRAM kept free per co-resident worker process on a GPU. Every process
        # that touches a GPU needs its own CUDA context on top of whatever RMM pool it
        # allocates, and the pool allocator needs slack to avoid fragmentation stalls.
        # Without this reserve the pool shares add up to the full card and the last
        # process to start fails to allocate.
        self.vram_context_reserve = 1024.0
        # Acceptance gate for the HPO: a candidate must beat the incumbent by at least
        # this multiple of the estimated evaluation noise before it is adopted. 0 or None
        # restores the old behaviour of accepting any improvement, however small.
        self.hpo_noise_gate = 1.0
        # Hang guards of the parallel HPO loop, in hours: no result for this long, or no proposal of the gaussian
        # process for this long, ends the subspace. Lower limits: both grow with the measured candidate durations.
        self.hpo_result_timeout_h = 10.0
        self.hpo_subspace_timeout_h = 20.0
        # Wall time limit of a single HPO candidate in hours, counted from its dispatch (queue time included). Lower
        # limit: it grows to 6 x the median candidate duration. A candidate over it is cancelled and enters the
        # gaussian process as a failed evaluation, the search goes on. 0: no limit
        self.hpo_candidate_timeout_h = 8.0
        # Values of local_features_N measured once before the first round, in ascending order with everything else
        # at the incumbent (e.g. 0,1,2,3,5,8). Empty: no sweep
        self.hpo_local_features_grid = []
        # Score gain over the best smaller N that the sweep demands before it adopts a larger N
        self.hpo_local_features_min_gain = 0.002
        # Folds (the first ones) on which the sweep screens every N before the full cross validation. 0: no screen
        self.hpo_local_features_screen_folds = 1
        # Upper limit of local_features_N in the HPO. 0: the parameter is not searched
        self.hpo_local_features_max = 3
        # HPO candidates evaluated beyond those that fill the GPU slots; they wait in ray's queue and take
        # the GPUs the running candidates leave idle in their last sub-slices. 0: one candidate at a time
        self.hpo_queued_candidates = 1
        # Select the features of the stored chunks on the GPU (support_classes.select_columns_on_device)
        self.gpu_column_select = True
        # Early stopping of an HPO subspace: stop once none of the last hpo_stop_window
        # GP proposals beat the incumbent by the acceptance threshold, and the GP, after
        # subtracting its observed optimism, does not expect its next proposal to either.
        # The threshold is the acceptance gate, but never below hpo_min_improvement.
        self.hpo_early_stop = True
        self.hpo_stop_window = 8
        self.hpo_min_improvement = 0.001
        # Weighted subspace tree (hyperParameterOptimization.WeightedSubdimensionTree):
        # important parameters appear in up to hpo_max_copies leaves, and a leaf is filled
        # up to hpo_leaf_budget summed weight, so important parameters get small leaves.
        # The weights are the prior (PARAMETER_PRIOR_WEIGHTS, first booster scaled by
        # hpo_first_booster_factor, overridable per name with hpo_param_weights) blended
        # with the relevance the gps measured; hpo_relevance_prior_strength is how many
        # fits it takes until the measurement counts as much as the prior.
        # hpo_weighted_tree = False restores the halving tree.
        self.hpo_weighted_tree = True
        self.hpo_leaf_budget = 2.5
        self.hpo_max_copies = 3
        self.hpo_min_leaf_size = 3
        self.hpo_max_leaf_size = 8
        self.hpo_tree_parent_levels = 1
        self.hpo_first_booster_factor = 0.5
        self.hpo_relevance_prior_strength = 4
        self.hpo_param_weights = None
        # Fraction of the non-GP samples that are drawn uniformly from the whole box.
        # The rest are drawn around the incumbent, which is far more productive when the
        # optimization starts from an already good hyperparameter set.
        self.hpo_explore_prob = 0.25
        # Width of the local draws, as a fraction of each parameter's range.
        self.hpo_local_sigma = 0.15
        # Re-evaluate a subspace's winner once before adopting it. The score that won is
        # selected-for-being-high and therefore biased upwards; an independent
        # measurement of the same configuration is not. Costs one extra evaluation per
        # subspace that found an improvement.
        self.hpo_confirm_optimum = True
        # Train every candidate on the same set of random seeds instead of seeding from
        # the wall clock. The comparison between two hyperparameter sets then no longer
        # carries the difference between their random draws, which is the dominant term
        # when the real effect is small. Costs nothing.
        self.common_random_numbers = True
        # Offset applied to every derived seed. Bumped temporarily when a configuration
        # is measured independently (confirmation, re-measurement), so that those checks
        # see genuinely fresh seeds and can catch a candidate that only looks good on the
        # seeds it was selected on.
        self.crn_seed_base = 0
        self.use_external_memory_qdm = False
        self.extMem_max_bin = 128

        self.plot_trees = False

        self.overwrite = False
        self.dataset_name = ''
        self.path_to_sequence_fasta = None
        self.path_to_features_file = None
        self.path_to_processed_features_file = None
        self.path_to_imputed_features_file = None
        # variant_features: sequences (one per line) of substitution variants of a protein in path_to_features_file,
        # and optionally that protein's id (otherwise the most identical wildtype sequence)
        self.path_to_variants_file = None
        self.variant_protein = None
        self.path_structural_feature_table = None
        # StructMAn's <session>.expanded_features_<N>.tsv (--local_features N): the rows of the
        # features table plus the features of each position's interacting positions. When
        # given, the feature table expansion starts from it instead of
        # path_structural_feature_table.
        self.path_expanded_feature_table = None
        # StructMAn's <session>.interacting_positions.tsv, the ranked lists themselves.
        self.path_interacting_positions_table = None
        # StructMAn's alignments folder (--fetch_alignments): one query anchored structure
        # alignment per protein, used as the 'structural' stacked alignment. Defaults to
        # the alignments folder next to path_structural_feature_table, if there is one.
        self.path_to_structman_alignments = None
        self.path_to_multi_savs_table = None
        self.outfolder = None
        self.skip_final_model = False

        self.debug = 1
        self.proc_n = 48
        self.seq_feat_processes = 48

        self.mmseqs_path = ""

        self.search_dbs = []
        #self.msa_dbs = [] #['ref50']
        self.msa_dbs = ['gpw_distant', 'gpw_close']
        #self.gpw_dbs = ['ref50', 'ref90']
        self.gpw_dbs = []
        # StructureDCA-like features of the stacked alignments (structure_dca.py), with couplings between the
        # positions of path_interacting_positions_table. s0 turns interaction strengths into pair weights s / (s + s0).
        # Fits get sdca_num_threads threads, the largest ones up to sdca_max_threads. The contact graphs leave out the
        # interactions weaker than sdca_min_strength.
        # The solver scales up to about 64 threads (Nov 2026, 8000 rows of StoA hop3: 452 s with 8, 188 s with 64,
        # 224 s with 120 threads; deeper alignments scale better, the L-BFGS steps over all couplings are serial).
        # With 8 at most, the largest fit (21 % of the work of goldstandard_v5_2_df, full StoA hop3) took 3.6 h on
        # pluto, hours after all others; with 64 threads 1.2 h.
        self.sdca_features = True
        self.sdca_strength_s0 = 10.0
        self.sdca_min_strength = 10.0
        self.sdca_num_threads = 2
        self.sdca_max_threads = 64
        # Seconds after which a GEMME run is killed (None: no limit); the largest alignments take well below an hour
        self.gemme_timeout = 7200

        self.mmseqs_search_db_ref50 = ""
        self.mmseqs_search_db_ref90 = ""
        self.mmseqs_search_db_ref100 = ''

        for (opt, arg) in search_db_opt_args:
            if opt == 'search_db_folder':
                u50_stem = f'{arg}/uniref50_search_db'
                u90_stem = f'{arg}/uniref90_search_db'

                self.mmseqs_search_db_ref50 = u50_stem
                self.mmseqs_search_db_ref90 = u90_stem

                print(f'Setting mmseqs_search_db_ref50 to {u50_stem}')
                print(f'Setting mmseqs_search_db_ref90 to {u90_stem}')


        self.mmseqs_tmp_folder = ''
        self.tmp_folder = None

        self.msa_db = ''

        self.fasta_mode = False

        self.verbosity = 1

        self.crossValidation=True
        self.crossValidation_fold = 4
        self.multiple_lopo = 1

        self.split_rate = 0.2

        # Compute the SHAP based STD of the predictions (--sd); expensive on deep trees
        self.calc_sd = False

        self.mafft_path = ''
        self.blast_path = ''
        self.psic_source = f'{util_scriptpath.rsplit("/",1)[0]}/resources/psic'
        self.blosum_path = f'{self.psic_source}/Blosum62.txt'

        self.pdb_path = ''


        self.skip_cv = False
        self.suppress_remote_forests = False

        self.feature_selection = 'threeStaged' #Possible key words: threeStaged, 'meanCorrelation', 'regularization', 'double', 'confusion', confusion_and_regu sequential_confusion, sequential_confusion_and_regu, 'confusion_and_regu'
        self.select_feature_for_first_slice_only = True

        self.impute_missing_values = False
        # The processed feature table as TSV; build_model reloads the .dump, so this is only for inspection
        self.write_processed_tsv = False

        self.hpo_do_feat_selection = True
        self.hpo_do_forest_param = True
        self.hpo_do_sample_weighting = True
        # Start the HPO from the best of n random hyperparameter sets instead of the given ones
        # --hpo_single_model: the HPO trains one model per CV fold instead of one per inner split
        self.hpo_single_model = False
        # True while that applies, set around the HPO in learn.py
        self.use_one_sub_slice = False
        self.hpo_random_start = False
        self.hpo_random_start_rounds = 20
        # --legacy_corr_filter: the correlation filter before the best-first rewrite, for comparisons
        self.legacy_corr_filter = False

        self.hp_outputFile = "hyperparameters.conf"

        #reguFS stuff
        self.maxIter = 1000

        self.bfd_factor = 2.0

        self.tvmb_rank_threshold = 0 #2
        self.tvpmb_rank_threshold = 0
        self.corr_thresh = 0.9

        #Confusion feature selection
        self.sequential_confusion_rank_threshold = 91
        self.confusion_rank_threshold = 311
        self.confusion_goodwill = 0.3720368#0.62#0.25        
        self.err_warping_exp = 1.584#1.9855 #4.0
        self.confusion_normalization_exp = 1.2

        self.structure_threshold = None
        self.blacklist = []
        self.color_structures = False

        self.tag_filter = set([])
        self.tag_based_separation = None
        self.target_translator = {}
        self.tag_based_crossValidation = None
        self.targetFilter = set(['nan'])
        self.target_values = None
        self.class_labels = None
        self.binary_thresh = 0.5
        self.protein_filter = set([])
        self.filter_synonymous = False

        self.print_scores_greater_than = 0.0005

        self.add_more_sample_files = []
        self.filterStructuralFeatures = False
        self.addBias = False
        self.remove_t2 = False
        self.prot_based_separation = False
        # The cross validation folds get balanced per function type (sampleSpace.assign_clusters_to_folds),
        # so that no fold comes out without samples of a type. False falls back to DataSAIL's own assignment.
        self.type_aware_split = True
        self.filter_single_variant_prots = False
        self.balanceSubsampling = None
        self.fusePositions = False
        #self.standard_feature_filter = {'dPSIC GPW ref50':0.0}

        self.transform = False
        self.produce_scatterplot = False

        self.weighting = None#'subsample_distance'
        self.geometric_exponent = 2

        # Per protein sample weights for the training loss, '<protein id>\t<weight>' per line, as
        # xgboost's sample weights. A protein the file does not mention keeps weight 1. The policy
        # (what is balanced, and how hard) lives in the file, not here, so two arms of an experiment
        # are two files. Without a file nothing is weighted, which is what the training did before:
        # the older weight vectors (calcSampleWeights, check_auto_weights) never reached xgboost.
        self.sample_weight_file = None
        self.sample_weight_map = None

        #HPO setup
        self.hyperOptimization='twoDim'
        self.cv_hpo = False
        # --eval_dataset: project file of a dataset the HPO scores its candidates on, instead of the cross validation
        self.eval_dataset_path = None
        # Set by the build when the HPO runs on the evaluation dataset split
        self.eval_dataset_hpo = False
        self.cv_hpo_limiter = None
        self.cv_counters = None
        self.optimize_mean = True
        self.repeat_training = 1

        self.feature_penalty = None#0.00001

        self.auto_weighting = False
        self.forest_type = 'random'

        #Forest hyperparameters
        self.tree_depth = 194
        self.min_sample_split = 4
        self.tree_min_leaf_samples = 1
        self.num_of_trees = 382
        self.rel_max_leaf_node_pruning = None#2.
        self.max_leaf_nodes = None #int((2**(depth))/rel_max_leaf_node_pruning)
        self.class_weight = 'balanced_subsample'
        self.max_feature_parameter = 'log2'
        self.max_feature_cont_parameter = 0.362233199721295
        self.bootstrap_parameter = True
        self.min_impurity_decrease_exp = 11.7787
        self.oob_score = False
        self.ccp_alpha_exp = 30#10.365171642057746
        self.max_sample_parameter = 0.9276380091150952
        self.number_of_bins = 2
        self.p_val_thresh = 0.81533
        self.sample_weight_parameter = 1.0
        # Per-system sample weighting: a (similarity system, function type) unit gets weight
        # proportional to its sample count ** system_weight_alpha, the function type totals kept.
        # 1.0 is plain per-sample weighting, i.e. no reweighting at all, and is the default; below 1
        # a system of many measurements counts less than its measurement count. Measured on
        # goldstandard_strict_v5_3_df: 0.75 and 0.50 both cost about 0.0025 mean ProteinGym
        # Spearman overall (Stability -0.0052 resp. -0.0112) while real interface binding assays
        # gained (+0.0113 at 0.50), so the right value is a trade-off the HPO should make.
        self.system_weight_alpha = 1.0
        self.reg_alpha_exp = 3.5 #1.5215717821360353
        self.reg_c_exp = 3.
        self.reg_thresh_exp = 20.
        self.list_ranking_thresh = 150
        self.learning_rate = 0.1
        self.min_child_weight = 1.5
        self.early_stopping = 30
        self.xgb_gamma = 0.1
        self.xgb_alpha = 0.
        self.xgb_lambda = 1.
        self.colsample_bytree = 1.
        self.colsample_bylevel = 1.
        self.colsample_bynode = 1.
        self.max_delta_step = 0.
        self.max_cat_to_onehot = 410
        self.max_cat_threshold = 50

        self.tree_depth_1 = 194
        self.num_of_trees_1 = 382
        self.learning_rate_1 = 0.1
        self.min_child_weight_1 = 1.5
        self.early_stopping_1 = 30
        self.xgb_gamma_1 = 0.1
        self.xgb_alpha_1 = 0.
        self.xgb_lambda_1 = 1.
        self.colsample_bytree_1 = 1.
        self.colsample_bylevel_1 = 1.
        self.colsample_bynode_1 = 1.
        self.max_delta_step_1 = 0.
        self.max_sample_parameter_1 = 0.9276380091150952
        self.max_cat_to_onehot_1 = 410
        self.max_cat_threshold_1 = 50

        self.feat_impact_thresh = 0.
        # Number of interacting positions whose features (IP<k> ..., k <= local_features_N) are used, 0-20, 20 = all
        self.local_features_N = 5
        # SHAP impact filter between the boosters. 'z': remove features whose impact is more than feat_impact_z
        # standard errors (across the held-out proteins) above 0; positive values remove only harmful features,
        # negative values also the unused ones, down to keeping only reliably helpful ones. At least
        # feat_impact_min_keep features (the most helpful) always stay. 'raw': the old rule, impact > feat_impact_thresh.
        self.feat_impact_filter = 'z'
        self.feat_impact_z = 2.0
        self.feat_impact_min_keep = 10
        # 'protein_spearman': change of the protein-wise Spearman without a feature's SHAP contribution,
        # 'abs_error': change of the absolute error; both averaged over the held-out proteins
        self.feat_impact_metric = 'protein_spearman'
        # SHAP interaction values of the first boosters, written per booster and ranked at the end of build_model
        self.log_feature_interactions = False
        self.interaction_max_rows = 4000
        self.interaction_top_features = 200
        # Combination features of the first combination_pairs pairs of this file (e.g. feature_interactions_ranked.tsv)
        self.combination_features_file = None
        self.combination_pairs = 25
        self.combination_ops = ['product', 'ratio', 'difference']
        self.fs_tree_depth = 10
        self.fs_num_of_trees = 50
        self.fs_min_impurity_decrease_exp = 15.
        self.fs_min_sample_split = 20
        self.fs_tree_min_leaf_samples = 3
        self.fs_ccp_alpha_exp = 30.
        self.fs_max_sample_parameter = 0.0583

        self.maximal_exp = 30.0
        self.sub_sample_factor = 1.0

        #intervals for hyperparameter Optimization
        self.class_weights = ['balanced','balanced_subsample',None]
        self.bootstrap_parameters = [True,False]
        self.max_feature_parameters = ['auto','log2','sqrt']
        # Lower bounds above 0: the trainers reject 0 (Return Zero), and the gp proposed it
        self.max_feature_cont_parameter_bounds = [0.05,1.]
        self.min_sample_split_half_step = [2,2000]
        self.min_sample_leaf_half_step = [1,500]
        self.tree_depth_half_step = [1,400]
        self.forest_size_half_step = [10,5000]
        self.min_impurity_decrease_exp_half_step = [1.0,20.0]
        self.oob_scores = [True,False]
        self.ccp_alpha_exp_half_step = [1.,30.]
        self.max_sample_half_step = [0.05,1.]
        self.geometric_exponent_bounds = [0.,4.]
        self.reg_alpha_exp_half_step = [0.,20.]
        self.reg_c_exp_half_step = [-1.,20.]
        self.reg_thresh_exp_half_step = [0.,20.]

        self.list_ranking_thresh_bounds = [0, 'max']
        self.confusion_goodwill_bounds = [0., 1.0]
        self.corr_thresh_bounds = [0.5, 0.97]

        self.tvmb_rank_half_step = [0, 'max']
        self.tvpmb_rank_half_step = [0, 'max']
        self.confusion_rank_threshold_bounds = [0, 'max']
        self.sequential_confusion_rank_threshold_bounds = [0, 'max']
        self.err_warping_exp_bounds = [0.,4.]
        self.confusion_normalization_exp_bounds = [0.,4.]

        self.number_of_bins_half_step = [1,20]
        self.p_val_thresh_half_step = [0.,1.]
        self.sample_weight_parameter_half_step = [0.,1.]
        self.system_weight_alpha_half_step = [0.25,1.]

        overwrite_objective_function = None

        self.path_to_project_file = path_to_project_file

        opt_args = parse_conf(path_to_project_file)
        for opt, arg in opt_args:
            if opt == 'proc_n':
                self.proc_n = int(arg)

            elif opt == 'profiling':
                if arg == 'True':
                    self.profiling = True

            elif opt == 'seq_feat_processes':
                self.seq_feat_processes = int(arg)

            elif opt == 'mmseqs_path':
                self.mmseqs_path = arg

            elif opt == 'mmseqs_tmp_folder':
                self.mmseqs_tmp_folder = arg
            elif opt == 'tmp_folder':
                self.tmp_folder = arg

            elif opt == 'mmseqs_search_db_ref50':
                self.mmseqs_search_db_ref50 = arg
            elif opt == 'mmseqs_search_db_ref90':
                self.mmseqs_search_db_ref90 = arg
            elif opt == 'mmseqs_search_db_ref100':
                self.mmseqs_search_db_ref100 = arg

            elif opt == 'msa_db':
                self.msa_db = arg
                if not os.path.isdir(self.msa_db):
                    os.mkdir(self.msa_db)

            elif opt == 'crossValidation':
                try:
                    self.crossValidation = int(arg)
                except:
                    if arg.count(',') > 0:
                        self.tag_based_crossValidation = arg.split(',')
                    else:
                        self.crossValidation = arg

            elif opt == 'cv_hpo':
                if arg == 'True':
                    self.cv_hpo = True
                elif arg == 'False':
                    self.cv_hpo = False

            elif opt == 'write_processed_tsv':
                self.write_processed_tsv = arg == 'True'

            elif opt == 'feat_impact_metric':
                self.feat_impact_metric = arg
            elif opt == 'feat_impact_filter':
                self.feat_impact_filter = arg
            elif opt == 'feat_impact_min_keep':
                self.feat_impact_min_keep = int(arg)
            elif opt == 'log_feature_interactions':
                self.log_feature_interactions = arg == 'True'
            elif opt == 'interaction_max_rows':
                self.interaction_max_rows = int(arg)
            elif opt == 'interaction_top_features':
                self.interaction_top_features = int(arg)
            elif opt == 'combination_features_file':
                self.combination_features_file = arg
            elif opt == 'combination_pairs':
                self.combination_pairs = int(arg)
            elif opt == 'combination_ops':
                self.combination_ops = [op.strip() for op in arg.split(',') if op.strip()]

            elif opt == 'multiple_lopo':
                self.multiple_lopo = int(arg)

            elif opt == 'binary_thresh':
                self.binary_thresh = float(arg)

            elif opt == 'split_rate':
                self.split_rate = float(arg)

            elif opt == 'mafft_path':
                self.mafft_path = arg

            elif opt == 'blast_path':
                self.blast_path = arg

            elif opt == 'psic_source':
                self.psic_source = arg

            elif opt == 'blosum_path':
                self.blosum_path = arg

            elif opt == 'pdb_path':
                self.pdb_path = arg

            elif opt == 'produce_scatterplot':
                if arg == 'True':
                    self.produce_scatterplot = True

            elif opt == 'target_values':
                self.target_values = arg

            elif opt == 'class_labels':
                self.class_labels = arg.split(',')

            elif opt == 'blacklist':
                self.blacklist = arg.split(',')

            elif opt == 'feature_selection':
                self.feature_selection = arg

            elif opt == 'bfd_factor':
                self.bfd_factor = float(arg)

            elif opt == 'prot_based_separation':
                if arg == 'True':
                    self.prot_based_separation = True
                elif arg == 'False':
                    self.prot_based_separation = False

            elif opt == 'type_aware_split':
                if arg == 'True':
                    self.type_aware_split = True
                elif arg == 'False':
                    self.type_aware_split = False

            elif opt == 'filterStructuralFeatures':
                if arg == 'True':
                    self.filterStructuralFeatures = True
                elif arg == 'False':
                    self.filterStructuralFeatures = False

            elif opt == 'addBias':
                if arg == 'True':
                    self.addBias = True
                elif arg == 'False':
                    self.addBias = False

            elif opt == 'balanceSubsampling':
                if arg == 'None':
                    self.balanceSubsampling = None
                else:
                    self.balanceSubsampling = arg

            elif opt == 'structure_threshold':
                if arg == 'None':
                    self.structure_threshold = None
                else:
                    self.structure_threshold = int(arg)

            elif opt == 'fusePositions':
                if arg == 'True':
                    self.fusePositions = True
                elif arg == 'False':
                    self.fusePositions = False

            elif opt == 'color_structures':
                if arg == 'True':
                    self.color_structures = True
                elif arg == 'False':
                    self.color_structures = False

            elif opt == 'hyperOptimization':
                self.hyperOptimization = arg

            elif opt == 'optimize_mean':
                if arg == 'True':
                    self.optimize_mean = True
                elif arg == 'False':
                    self.optimize_mean = False

            elif opt == 'vram_context_reserve':
                self.vram_context_reserve = float(arg)

            elif opt == 'hpo_noise_gate':
                self.hpo_noise_gate = float(arg)

            elif opt == 'hpo_candidate_timeout_h':
                self.hpo_candidate_timeout_h = float(arg)

            elif opt == 'hpo_queued_candidates':
                self.hpo_queued_candidates = int(arg)

            elif opt == 'hpo_local_features_grid':
                self.hpo_local_features_grid = [int(value) for value in arg.split(',') if value.strip()]

            elif opt == 'hpo_local_features_min_gain':
                self.hpo_local_features_min_gain = float(arg)

            elif opt == 'hpo_local_features_screen_folds':
                self.hpo_local_features_screen_folds = int(arg)

            elif opt == 'hpo_local_features_max':
                self.hpo_local_features_max = int(arg)

            elif opt == 'hpo_explore_prob':
                self.hpo_explore_prob = float(arg)

            elif opt == 'hpo_local_sigma':
                self.hpo_local_sigma = float(arg)

            elif opt == 'hpo_confirm_optimum':
                if arg == 'True':
                    self.hpo_confirm_optimum = True
                elif arg == 'False':
                    self.hpo_confirm_optimum = False

            elif opt == 'common_random_numbers':
                if arg == 'True':
                    self.common_random_numbers = True
                elif arg == 'False':
                    self.common_random_numbers = False

            elif opt == 'crn_seed_base':
                self.crn_seed_base = int(arg)

            elif opt == 'transform':
                if arg == 'True':
                    self.transform = True
                elif arg == 'False':
                    self.transform = False

            elif opt == 'filter_single_variant_prots':
                if arg == 'True':
                    self.filter_single_variant_prots = True
                elif arg == 'False':
                    self.filter_single_variant_prots = False

            elif opt == 'remove_t2':
                if arg == 'True':
                    self.remove_t2 = True
                elif arg == 'False':
                    self.remove_t2 = False

            elif opt == 'objective_function':
                overwrite_objective_function = arg

            elif opt == 'target_map':
                dict_tuples = arg.split(',')
                for dt in dict_tuples:
                    key,value = dt.split(':')
                    self.target_translator[key] = value

            elif opt == 'tag_filter':
                for tag in arg.split(','):
                    if tag == '':
                        continue
                    self.tag_filter.add(tag)

            elif opt == 'protein_filter':
                for u_ac in arg.split(','):
                    if u_ac == '':
                        continue
                    self.protein_filter.add(u_ac)

            elif opt == 'additional_samples':
                datafile = arg
                self.add_more_sample_files.append(datafile)

            elif opt == 'tree_depth':
                self.tree_depth = int(arg)

            elif opt == 'min_sample_split':
                self.min_sample_split = int(arg)

            elif opt == 'tree_min_leaf_samples':
                self.tree_min_leaf_samples = int(arg)

            elif opt == 'num_of_trees':
                self.num_of_trees = int(arg)

            elif opt == 'class_weight':
                self.class_weight = arg

            elif opt == 'max_feature_parameter':
                self.max_feature_parameter = arg

            elif opt == 'max_feature_cont_parameter':
                self.max_feature_cont_parameter = float(arg)

            elif opt == 'min_impurity_decrease_exp':
                self.min_impurity_decrease_exp = float(arg)

            elif opt == 'ccp_alpha_exp':
                self.ccp_alpha_exp = float(arg)

            elif opt == 'max_sample_parameter':
                self.max_sample_parameter = float(arg)

            elif opt == 'tvmb_rank_threshold':
                self.tvmb_rank_threshold = int(arg)

            elif opt == 'tvpmb_rank_threshold':
                self.tvpmb_rank_threshold = int(arg)

            elif opt == 'confusion_rank_threshold':
                self.confusion_rank_threshold = int(arg)

            elif opt == 'sequential_confusion_rank_threshold':
                self.sequential_confusion_rank_threshold = int(arg)

            elif opt == 'err_warping_exp':
                self.err_warping_exp = float(arg)

            elif opt == 'confusion_normalization_exp':
                self.confusion_normalization_exp = float(arg)

            elif opt == 'reg_alpha_exp':
                self.reg_alpha_exp = float(arg)

            elif opt == 'reg_c_exp':
                self.reg_c_exp = float(arg)

            elif opt == 'reg_thresh_exp':
                self.reg_thresh_exp = float(arg)

            elif opt == 'geometric_exp':
                self.geometric_exponent = float(arg)

            elif opt == 'skip_cv':
                if arg == 'True':
                    self.skip_cv = True
                elif arg == 'False':
                    self.skip_cv = False

            elif opt == 'hpo_do_feat_selection':
                if arg == 'True':
                    self.hpo_do_feat_selection = True
                elif arg == 'False':
                    self.hpo_do_feat_selection = False

            elif opt == 'hpo_do_forest_param':
                if arg == 'True':
                    self.hpo_do_forest_param = True
                elif arg == 'False':
                    self.hpo_do_forest_param = False

            elif opt == 'hpo_do_sample_weighting':
                if arg == 'True':
                    self.hpo_do_sample_weighting = True
                elif arg == 'False':
                    self.hpo_do_sample_weighting = False

            elif opt == 'Path_to_dataset_file':
                self.path_to_dataset = arg

            elif opt == 'Path_to_structman_features_file':
                self.path_structural_feature_table = arg

            elif opt == 'Path_to_structman_expanded_features_file':
                self.path_expanded_feature_table = arg

            elif opt == 'Path_to_structman_interacting_positions_file':
                self.path_interacting_positions_table = arg

            elif opt == 'Path_to_structman_alignments_folder':
                self.path_to_structman_alignments = arg

            elif opt == 'sdca_features':
                if arg == 'True':
                    self.sdca_features = True
                elif arg == 'False':
                    self.sdca_features = False

            elif opt == 'sdca_strength_s0':
                self.sdca_strength_s0 = float(arg)

            elif opt == 'sdca_num_threads':
                self.sdca_num_threads = int(arg)

            elif opt == 'sdca_max_threads':
                self.sdca_max_threads = int(arg)

            elif opt == 'sdca_min_strength':
                self.sdca_min_strength = float(arg)

            elif opt == 'gemme_timeout':
                self.gemme_timeout = None if arg == 'None' else float(arg)

            elif opt == 'Path_to_sequences_file':
                self.path_to_sequence_fasta = arg

            elif opt == 'dataset_name':
                self.dataset_name = arg

            elif opt == 'path_to_features_file':
                self.path_to_features_file = arg

            elif opt == 'path_to_processed_features_file':
                self.path_to_processed_features_file = arg

            elif opt == 'outfolder':
                self.outfolder = arg

            elif opt == 'path_to_imputed_features_file':
                self.path_to_imputed_features_file = arg

            elif opt == 'path_to_impute_map':
                self.path_to_impute_map = arg

            elif opt == 'Path_to_multi_savs_table':
                self.path_to_multi_savs_table = arg

            elif opt == 'msa_folder_path':
                self.msa_folder_path = arg

            elif opt == 'sample_weight_file':
                self.sample_weight_file = arg

        if self.path_to_structman_alignments is None and self.path_structural_feature_table is not None:
            # StructMAn names the folder like the feature file: alignments_<search mode> next to
            # <session>_<search mode>.features.tsv. A plain alignments folder is from before the
            # search modes, and next to a feature file of a mode it is the output of an earlier run.
            feature_dir = os.path.dirname(self.path_structural_feature_table)
            stem = os.path.basename(self.path_structural_feature_table).split('.')[0]
            search_mode = stem.rsplit('_', 1)[-1]
            if search_mode in STRUCTMAN_SEARCH_MODES:
                default_alignments = f'{feature_dir}/alignments_{search_mode}'
            else:
                default_alignments = f'{feature_dir}/alignments'
            if os.path.isdir(default_alignments):
                self.path_to_structman_alignments = default_alignments

        if self.mmseqs_search_db_ref50 != '':
            self.search_dbs.append('ref50')
        if self.mmseqs_search_db_ref90 != '':
            self.search_dbs.append('ref90')
        if self.mmseqs_search_db_ref100 != '':
            self.search_dbs.append('ref100')

        self.regression = (self.class_labels is None)
        if not self.regression:
            self.objective_function = 'MCC'
            self.criterion = 'gini'
            self.criteria = ['gini','entropy']
        else:
            self.objective_function = 'Mean Spearman'#'Pearson'#'Spearman'#'MSE'
            self.criterion = 'friedman_mse'
            self.criteria = ['friedman_mse']#,'mae']

        if overwrite_objective_function is not None:
            self.objective_function = overwrite_objective_function


        self.hyperparameters = [
            "tree_depth", 
            "min_sample_split", 
            "tree_min_leaf_samples",
            "num_of_trees", 
            "max_leaf_nodes", 
            "class_weight", 
            "max_feature_parameter", 
            "max_feature_cont_parameter", 
            "bootstrap_parameter", 
            "min_impurity_decrease_exp", 
            "oob_score", 
            "ccp_alpha_exp", 
            'learning_rate',
            'min_child_weight',
            'early_stopping',
            'xgb_gamma',
            'xgb_alpha',
            'xgb_lambda',
            'colsample_bytree',
            'colsample_bylevel',
            'colsample_bynode',
            'max_delta_step',
            'feat_impact_thresh',
            'feat_impact_z',
            'local_features_N',
            "max_sample_parameter",
            "number_of_bins",
            "p_val_thresh",
            "sample_weight_parameter",
            "system_weight_alpha",
            "reg_alpha_exp",
            "reg_c_exp",
            "reg_thresh_exp",
            "confusion_goodwill", 
            "list_ranking_thresh", 
            "sequential_confusion_rank_threshold", 
            "confusion_rank_threshold", 
            "err_warping_exp", 
            "confusion_normalization_exp", 
            'fs_tree_depth',
            'fs_num_of_trees',
            'fs_min_impurity_decrease_exp',
            'fs_min_sample_split',
            'fs_tree_min_leaf_samples',
            'fs_ccp_alpha_exp',
            'fs_max_sample_parameter',
            'corr_thresh',
            "max_cat_to_onehot",
            "max_cat_threshold",
            'tree_depth_1',
            'num_of_trees_1',
            'learning_rate_1',
            'min_child_weight_1',
            'early_stopping_1',
            'xgb_gamma_1',
            'xgb_alpha_1',
            'xgb_lambda_1',
            'colsample_bytree_1',
            'colsample_bylevel_1',
            'colsample_bynode_1',
            'max_delta_step_1',
            'max_sample_parameter_1',
            "max_cat_to_onehot_1",
            "max_cat_threshold_1",
        ]

        self.hyperparameter_set = set(self.hyperparameters)

        #Hyperparameters setup if an HP file is provided
        self.hyperparameters_path = hyperparameters_path
        if hyperparameters_path is not None:
            try:
                f_hp = open(hyperparameters_path, 'r')
                lines_hp = f_hp.read().split('\n')
                f_hp.close()
            except:
                print(f'Error trying to read HP file: {hyperparameters_path}')
                lines_hp = []

            for line in lines_hp:
                if len(line) == 0:
                    continue
                if line[0] == '#':
                    continue
                
                if line.count('=') == 1:
                    words = line.split('=')
                else:
                    words = line.split()
                # CHeck the 'param = value' format
                if len(words) != 2:
                    continue
                
                # Set hyperparameter value
                opt = words[0].strip()
                arg = words[1].replace("\n","").strip()

                if opt == 'tree_depth':
                    self.tree_depth = int(arg)
                    continue
                if opt == 'min_sample_split':
                    self.min_sample_split = int(arg)
                    continue
                if opt == 'tree_min_leaf_samples':
                    self.tree_min_leaf_samples = float(arg)
                    continue
                if opt == 'num_of_trees':
                    self.num_of_trees = int(arg)
                    continue
                # if opt == 'rel_max_leaf_node_pruning':
                #     self.rel_max_leaf_node_pruning = None
                #     continue
                if opt == 'max_leaf_nodes':
                    try:
                        self.max_leaf_nodes = int(arg)
                    except:
                        pass
                    continue
                if opt == 'class_weight':
                    if arg == "None":
                        self.class_weight = None
                    elif arg in ('balanced','balanced_subsample'):
                        self.class_weight = arg
                    continue
                if opt == 'max_feature_parameter':
                    if arg in ('auto','log2','sqrt'):
                        self.max_feature_parameter = arg
                    continue
                if opt == 'max_feature_cont_parameter':
                    flarg = float(arg)
                    if flarg >= 0 and flarg <= 1:
                        self.max_feature_cont_parameter = flarg
                    continue
                if opt == 'bootstrap_parameter':
                    if arg == "True":
                        self.bootstrap_parameter = True
                    if arg == "False":
                        self.bootstrap_parameter = False
                    continue
                if opt == 'min_impurity_decrease_exp':
                    self.min_impurity_decrease_exp = float(arg)
                    continue
                if opt == 'oob_score':
                    if arg == "True":
                        self.oob_score = True
                    if arg == "False":
                        self.oob_score = False
                    continue
                if opt == 'ccp_alpha_exp':
                    self.ccp_alpha_exp = float(arg)
                    continue
                if opt == 'max_sample_parameter':
                    flarg = float(arg)
                    if flarg >= 0 and flarg <= 1:
                        self.max_sample_parameter = flarg
                    continue
                if opt == 'number_of_bins':
                    self.number_of_bins = int(arg)
                    continue
                if opt == 'p_val_thresh':
                    self.p_val_thresh = float(arg)
                    continue
                if opt == 'sample_weight_parameter':
                    self.sample_weight_parameter = float(arg)
                    continue
                if opt == 'system_weight_alpha':
                    self.system_weight_alpha = float(arg)
                    continue
                if opt == 'reg_alpha_exp':
                    self.reg_alpha_exp = float(arg)
                    continue
                if opt == 'reg_c_exp':
                    self.reg_c_exp = float(arg)
                    continue
                if opt == 'reg_thresh_exp':
                    self.reg_thresh_exp = float(arg)
                    continue
                if opt == 'confusion_goodwill':
                    flarg = float(arg)
                    if flarg >= 0 and flarg <= 1:
                        self.confusion_goodwill = flarg
                    continue
                if opt == 'list_ranking_thresh':
                    self.list_ranking_thresh = int(arg)
                    continue
                if opt == 'sequential_confusion_rank_threshold':
                    self.sequential_confusion_rank_threshold = int(arg)
                    continue
                if opt == 'confusion_rank_threshold':
                    self.confusion_rank_threshold = float(arg)
                    continue
                if opt == 'err_warping_exp':
                    self.err_warping_exp = float(arg)
                    continue
                if opt == 'confusion_normalization_exp':
                    self.confusion_normalization_exp = float(arg)
                    continue
                if opt == 'learning_rate':
                    self.learning_rate = float(arg)
                    continue
                if opt == 'min_child_weight':
                    self.min_child_weight = float(arg)
                    continue
                if opt == 'early_stopping':
                    self.early_stopping = int(arg)
                    continue
                if opt == 'xgb_gamma':
                    self.xgb_gamma = float(arg)
                    continue
                if opt == 'xgb_alpha':
                    self.xgb_alpha = float(arg)
                    continue
                if opt == 'xgb_lambda':
                    self.xgb_lambda = float(arg)
                    continue
                if opt == 'colsample_bytree':
                    self.colsample_bytree = float(arg)
                    continue
                if opt == 'colsample_bylevel':
                    self.colsample_bylevel = float(arg)
                    continue
                if opt == 'colsample_bynode':
                    self.colsample_bynode = float(arg)
                    continue
                if opt == 'max_delta_step':
                    self.max_delta_step = float(arg)
                    continue
                if opt == 'feat_impact_thresh':
                    self.feat_impact_thresh = float(arg)
                    continue
                if opt == 'local_features_N':
                    self.local_features_N = int(round(float(arg)))
                    continue
                if opt == 'feat_impact_z':
                    self.feat_impact_z = float(arg)
                    continue
                if opt == 'feat_impact_metric':
                    self.feat_impact_metric = arg
                    continue
                if opt == 'fs_tree_depth':
                    self.fs_tree_depth = int(arg)
                    continue
                if opt == 'fs_num_of_trees':
                    self.fs_num_of_trees = int(arg)
                    continue
                if opt == 'fs_min_impurity_decrease_exp':
                    self.fs_min_impurity_decrease_exp = float(arg)
                    continue
                if opt == 'fs_min_sample_split':
                    self.fs_min_sample_split = int(arg)
                    continue
                if opt == 'fs_tree_min_leaf_samples':
                    self.fs_tree_min_leaf_samples = int(arg)
                    continue
                if opt == 'fs_cpp_alpha_exp':
                    self.fs_ccp_alpha_exp = float(arg)
                    continue
                if opt == 'fs_max_sample_parameter':
                    self.fs_max_sample_parameter = float(arg)
                    continue
                if opt == 'corr_thresh':
                    self.corr_thresh = float(arg)
                    continue

                if opt in self.hyperparameter_set:
                    self.__setattr__(opt, float(arg))
                    continue

        #self.blacklist = ['P28482']#set(['P28482','P42212','P38398','P06654','Q9UK59','P04386','P00552'])
    
        #self.prot_based_separation = True
        #self.filterStructuralFeatures = True
        #self.addBias = False

        #self.balanceSubsampling = 'balanced'
        
        #self.structure_threshold = 1
        #self.fusePositions = False
        #self.color_structures = True
        #self.hyperOptimization=True
        #self.transform = False

        #self.filter_single_variant_prots = True
        #self.remove_t2 = True

    def setByString(self,parameter_name,value):
        attributs = vars(self)
        attribute_types = {attribute_name: type(attributs[attribute_name]) for attribute_name in attributs}

        if parameter_name in attribute_types:
            target_type = attribute_types[parameter_name]
            if isinstance(value, target_type) or isinstance(value, type(None)) or (value == None):
                setattr(self, parameter_name, value)
            elif isinstance(value, float) and target_type is int:
                setattr(self, parameter_name, round(value))
            elif str(target_type).count('float') > 0 and isinstance(value, float):
                setattr(self, parameter_name, value)
            elif target_type is float and isinstance(value, int) and not isinstance(value, bool):
                # e.g. an integer hyperparameter loaded as 31.000000000000004 and then
                # clipped onto its int search limit
                setattr(self, parameter_name, float(value))
            else:
                raise TypeError(f"Value for {parameter_name} should be typed as a {target_type}, but given was: {value} ({type(value)})")
        else:
            raise ValueError(f"Parameter {parameter_name} not known.")

    def getByString(self, parameter_name):
        return getattr(self, parameter_name, None)

    def snapshotHyperParameter(self):
        """Capture every hyperparameter value, so a configuration can be restored later.

        Used by the HPO to keep the best configuration whose score was actually measured
        rather than selected, so that a round which drifts onto something worse can be
        rolled back instead of becoming the new starting point.
        """
        return {hp: getattr(self, hp, None) for hp in self.hyperparameters}

    def restoreHyperParameter(self, snapshot):
        """Put back a snapshot taken by snapshotHyperParameter().

        Assigns directly rather than going through setByString, because the values in the
        snapshot were read straight off the config and already have their final types;
        re-running the coercion would be a no-op at best and a rounding at worst.
        """
        for hp, value in snapshot.items():
            setattr(self, hp, value)


    def logParameter(self):
        for hp in self.hyperparameters:
            self.logger.info(f'{hp}: {self.__getattribute__(hp)}')
        
        return

    def printHyperParameter(self):
        for hp in self.hyperparameters:
            print(f'{hp} {self.__getattribute__(hp)}')  
        return

    def saveHyperParameter(self, outputFileName = None):
        if outputFileName is None:
            outputFileName = self.hp_outputFile

        capture = OutputCapture()
        sys.stdout = capture  # Redirige la sortie standard vers la variable capture
        self.printHyperParameter()
        sys.stdout = sys.__stdout__  # Restaure la sortie standard

        capture.replace(" ", "=")


        hp_file_outpath = f"{self.outfolder}/./{outputFileName}"
        if self.verbosity >= 1:
            print(f'Saving HP file to {hp_file_outpath}')

        with open(hp_file_outpath, "w") as hpfo:
            print(capture, file = hpfo)
            return

    def add_entry_to_project_file(self, field, value):
        new_lines = []
        
        opt_args = parse_conf(self.path_to_project_file)
        overwritten = False

        for opt, arg in opt_args:
            if opt == field:
                new_lines.append(f'{opt} = {value}\n')
                overwritten = True
            else:
                new_lines.append(f'{opt} = {arg}\n')

        if not overwritten:
            new_lines.append(f'{field} = {value}\n')

        f = open(self.path_to_project_file, 'w')
        f.write(''.join(new_lines))
        f.close()

    def remove_entries_from_project_file(self, fields):
        opt_args = parse_conf(self.path_to_project_file)
        new_lines = [f'{opt} = {arg}\n' for opt, arg in opt_args if opt not in fields]

        f = open(self.path_to_project_file, 'w')
        f.write(''.join(new_lines))
        f.close()


    def log_attr_sizes(self):
        tup_list = []
        attrs = [a for a in dir(self) if not a.startswith('__') and not callable(getattr(self, a))]
        for attr_name in attrs:
            obj = self.__getattribute__(attr_name)            
            size = deep_get_size_of(obj)
            tup_list.append((attr_name, size))

        tup_list = sorted(tup_list, key= lambda x :x[1], reverse=True)
        for attr_name, size in tup_list[:10]:
            self.logger.info(f'{attr_name} {sizeof_fmt(size)}')

def tags_to_effect(config, tags):
    if config.target_values is not None:
        target_values = []
        for tag in tags.split(','):
            if tag == '':
                continue
            if tag[0] != '#':
                continue
            try:
                tag_id, tag_value = tag.split(':')
            except:
                try:
                    tag_id, tag_value = tag.split('=')
                except:
                    continue
            if tag_id != config.target_values:
                continue
            try:
                tag_value = float(tag_value)
            except:
                print(f'Given effect tag had non-float tag value: {tag_value}')
                continue
            target_values.append(tag_value)
        if len(target_values) == 0:
            target_value = None
        else:
            target_value = sum(target_values)/len(target_values)
    else:
        target_value = None
        for tag in tags.split(','):
            if tag[:6] == 'label:':
                target_value = tag[6:]

    return target_value

def parse_multi_savs_table(config):
    f = open(config.path_to_multi_savs_table, 'r')
    lines = f.readlines()
    f.close()

    multi_savs = []

    for line in lines[1:]:
        words = line[:-1].split('\t')
        prot_id = words[0]
        aacs = words[1].split(':')
        tags = words[2]
        effect = tags_to_effect(config, tags)
        multi_savs.append((prot_id, aacs, effect))

    return multi_savs

def combine_individual_effects(individual_effects, multiply = True):
    if len(individual_effects) == 1:
        return individual_effects[0]
    if multiply:
        individual_effects = sorted(individual_effects)[:2]
        c = max([individual_effects[0], 0.])
        for e in individual_effects[1:]:
            em = max([e, 0.])
            c = c*em
    else:
        c = sum(individual_effects) + 1.0 - float(len(individual_effects))

    return c

class Scores:
    __slots__ = [
                    'mse', 'wmse', 'r2', 'wr2', 'corr', 'acc', 'roc', 'precision', 'recall', 'f1',
                    'mcc', 'pearson_r', 'n_of_features', 'mean_spearman', 'mean_spear_repeat_std', 'mean_pearson', 'feature_penalty',
                    'train_scores', 'runtime_penalty', 'failed_folds'
                ]
    def __init__(
                    self, mse = None, r2 = None, corr = None, acc = None, roc = None, precision = None,
                    recall = None, f1 = None, mcc = None, pearson_r = None, zero = False, wmse = None,
                    wr2 = None, optimal = False, n_of_features = None, mean_spearman = None, 
                    mean_pearson = None, feature_penalty = None, runtime_penalty = None, mean_spear_repeat_std= None
                ):
        self.n_of_features = n_of_features
        self.feature_penalty = feature_penalty
        self.train_scores = None
        self.mean_spear_repeat_std = mean_spear_repeat_std
        # Number of folds (or repeats) that produced no model and entered as zero scores.
        # Read it with getattr(scores, 'failed_folds', 0): pickled older objects lack it.
        self.failed_folds = 1 if zero else 0
        if zero:
            self.mse = float('inf')
            self.wmse = float('inf')
            self.r2 = -1.0
            self.wr2 = -1.0
            self.corr = 0.0
            self.acc = 0.0
            self.roc = 0.0
            self.precision = 0.0
            self.recall = 0.0
            self.f1 = 0.0
            self.mcc = -1.0
            self.pearson_r = 0.0
            self.mean_spearman = 0.0
            self.mean_pearson = 0.0
            self.runtime_penalty = 999_999_999.
            return
        elif optimal:
            self.mse = 0.
            self.wmse = 0.
            self.r2 = 1.0
            self.wr2 = 1.0
            self.corr = 1.0
            self.acc = 1.0
            self.roc = 1.0
            self.precision = 1.0
            self.recall = 1.0
            self.f1 = 1.0
            self.mcc = 1.0
            self.pearson_r = 1.0
            self.mean_spearman = 1.0
            self.mean_pearson = 1.0
            self.runtime_penalty = 0.
            return
        self.mse = mse
        self.wmse = wmse
        self.r2 = r2
        self.wr2 = wr2
        self.corr = corr
        self.acc = acc
        self.roc = roc
        self.precision = precision
        self.recall = recall
        self.f1 = f1
        self.mcc = mcc
        self.pearson_r = pearson_r
        self.mean_spearman = mean_spearman
        self.mean_pearson = mean_pearson
        self.runtime_penalty = runtime_penalty
        return

    def logger_print(self,config):
        config.logger.info('------------Scores------------')
        config.logger.info(f'Generated for {self.n_of_features} number of features')
        if self.mse is not None:
            config.logger.info(f'-MSE: {self.mse}')
        if self.wmse is not None:
            config.logger.info(f'-weighted MSE: {self.wmse}')
        if self.r2 is not None:
            config.logger.info(f'-R2: {self.r2}')
        if self.wr2 is not None:
            config.logger.info(f'-weighted R2: {self.wr2}')
        if self.corr is not None:
            config.logger.info(f'-Spearmans Correlation: {self.corr}')
        if self.mean_spearman is not None:
            config.logger.info(f'-Mean Protein-Wise Spearmans Corr: {self.mean_spearman}')
        if self.pearson_r is not None:
            config.logger.info(f'-Pearsons Correlation: {self.pearson_r}')
        if self.mean_pearson is not None:
            config.logger.info(f"-Mean Protein-Wise Pearsons Corr: {self.mean_pearson}")
        if self.acc is not None:
            config.logger.info(f'-Accuracy: {self.acc}')
        if self.roc is not None:
            config.logger.info(f'-auROC: {self.roc}')
        if self.precision is not None:
            config.logger.info(f'-Precision: {self.precision}')
        if self.recall is not None:
            config.logger.info(f'-Recall: {self.recall}')
        if self.f1 is not None:
            config.logger.info(f'-F1: {self.f1}')
        if self.mcc is not None:
            config.logger.info(f'-MCC: {self.mcc}')
        if self.feature_penalty is not None:
            config.logger.info(f'Feature penalty term: {self.feature_penalty}')

        config.logger.info('------------------------------')

    def printOut(self, config = None):
        if config is not None:
            self.logger_print(config)
            return
        print('------------Scores------------')
        print(f'Generated for {self.n_of_features} number of features')
        if self.mse is not None:
            print('-MSE:',self.mse)
        if self.wmse is not None:
            print('-weighted MSE:',self.wmse)
        if self.r2 is not None:
            print('-R2:',self.r2)
        if self.wr2 is not None:
            print('-weighted R2:',self.wr2)
        if self.corr is not None:
            print('-Spearmans Correlation:',self.corr)
        if self.mean_spearman is not None:
            print(f'-Mean Protein-Wise Spearmans Corr: {self.mean_spearman}')
        if self.pearson_r is not None:
            print('-Pearsons Correlation:',self.pearson_r)
        if self.mean_pearson is not None:
            print(f"-Mean Protein-Wise Pearsons Corr: {self.mean_pearson}")
        if self.acc is not None:
            print('-Accuracy:',self.acc)
        if self.roc is not None:
            print('-auROC:',self.roc)
        if self.precision is not None:
            print('-Precision:',self.precision)
        if self.recall is not None:
            print('-Recall:',self.recall)
        if self.f1 is not None:
            print('-F1:',self.f1)
        if self.mcc is not None:
            print('-MCC:',self.mcc)
        if self.feature_penalty is not None:
            print(f'Feature penalty term: {self.feature_penalty}')

        print('------------------------------')
        return

    def objective_value(self,config):
        if config.objective_function == 'MCC':
            return self.mcc
        if config.objective_function == 'MSE':
            return self.mse
        if config.objective_function == 'F-Score':
            return self.f1
        if config.objective_function == 'Accuracy':
            return self.acc
        if config.objective_function == 'Spearman':
            return self.corr
        if config.objective_function == 'Pearson':
            return self.pearson_r
        if config.objective_function == 'Mean Spearman':
            return self.mean_spearman
        if config.objective_function == 'Mean Pearson':
            return self.mean_pearson
        if config.objective_function == 'R2':
            return self.r2
        if config.objective_function == 'auROC':
            return self.roc


def calc_protein_wise_corr(y_test, y_pred, prot_id_vec, corr_function, mono_return_score_function = False, y_std = None):
    test_pred_pairs = {}
    for sample_nr, yt_value in enumerate(y_test):
        prot_id = prot_id_vec[sample_nr]
        if isinstance(prot_id, tuple):
            prot_id = prot_id[0]
        if prot_id not in test_pred_pairs:
            test_pred_pairs[prot_id] = [], [], []
        test_pred_pairs[prot_id][0].append(yt_value)
        test_pred_pairs[prot_id][1].append(y_pred[sample_nr])
        if y_std is not None:
            test_pred_pairs[prot_id][2].append(y_std[sample_nr])

    prot_wise_corrs = []
    prot_wise_raw_corrs = []
    corrs = []
    err_corrs = []
    for prot_id in test_pred_pairs:
        try:
            if not mono_return_score_function:
                raw_corr, _ = corr_function(test_pred_pairs[prot_id][0], test_pred_pairs[prot_id][1])
            else:
                raw_corr = corr_function(test_pred_pairs[prot_id][0], test_pred_pairs[prot_id][1])
        except ValueError:
            continue

        if y_std is not None:
            error_vector = np.absolute(np.array(test_pred_pairs[prot_id][0]) - np.array(test_pred_pairs[prot_id][1]))
            if not mono_return_score_function:
                err_corr, _ = corr_function(error_vector, np.array(test_pred_pairs[prot_id][2]))
            else:
                err_corr = corr_function(error_vector, np.array(test_pred_pairs[prot_id][2]))
            err_corrs.append(err_corr)
        corr = abs(raw_corr)
        prot_wise_corrs.append((prot_id, corr))
        prot_wise_raw_corrs.append((prot_id, raw_corr))
        corrs.append(corr)
    if len(corrs) > 0:
        mean_corr = sum(corrs)/len(corrs)
    else:
        mean_corr = 0
    if y_std is not None:
        return prot_wise_corrs, mean_corr, prot_wise_raw_corrs, err_corrs
    else:
        return prot_wise_corrs, mean_corr, prot_wise_raw_corrs


def rho_eval_for_xgboost(predt: np.ndarray, dtest: xgb.DMatrix) -> tuple[str, float]:
    if isinstance(dtest, xgb.DMatrix):
        y = dtest.get_label()
    else:
        y = dtest
    corr, _ = stats.spearmanr(predt, y)
    return (1.0-corr)


def set_estimation_delta(config: Config, first_scores: Scores, scores: Scores):
    obj_first_score: float = get_objective_score(config, first_scores)
    obj_best_score: float = get_objective_score(config, scores)

    config.estimation_delta = obj_best_score - obj_first_score


def objective_function_criterium(config, scores, best_scores, feature_penalty = None, margin=1.0):
    if best_scores is None:
        if scores is None:
            return False
        return True
    if scores is None:
        return False

    obj_score = get_objective_score(config, scores, feature_penalty = feature_penalty)
    obj_best_score = get_objective_score(config, best_scores, feature_penalty = feature_penalty)

    # A None or NaN objective score (e.g. every fold failed, or the mean Spearman correlation was NaN for every
    # protein) is never better than anything, and anything with a score is better than it
    if obj_score is None or obj_score != obj_score:
        return False
    if obj_best_score is None or obj_best_score != obj_best_score:
        return True

    train_score = get_objective_score(config, scores.train_scores, feature_penalty=feature_penalty)
    best_train_score = get_objective_score(config, best_scores.train_scores, feature_penalty = feature_penalty)

    if config.penalize_train_test_gap:
        if config.verbosity >= 2:
            message = f'Objective function criterium - penalize train test gap {obj_score=} {obj_best_score=} {train_score=} {best_train_score=}'

            config.logger.info(message)

        obj_score = ((1+obj_score)**2) - abs(train_score-obj_score)
        obj_best_score = ((1+obj_best_score)**2) - abs(best_train_score-obj_best_score)

        if config.verbosity >= 2:
            message = f'After penalizing: {obj_score=} {obj_best_score=}'
            config.logger.info(message)
    else:
        if config.verbosity >= 2:
            message = f'Objective function criterium {obj_score=} {obj_best_score=} {train_score=} {best_train_score=}'
            config.logger.info(message)

    better = obj_score > (obj_best_score*margin)

    if config.verbosity >= 3:
        print(f'Objective function criterium: {better} {type(obj_score)} {type(obj_best_score)}')

    return better

def get_objective_score(config: Config, scores: Scores, feature_penalty = None):
    if scores is None:
        return False

    greater_is_better = True

    if config.objective_function == 'MCC':
        score = scores.mcc
    elif config.objective_function == 'MSE':
        score = scores.mse
        greater_is_better = False
    elif config.objective_function == 'F-Score':
        score = scores.f1
    elif config.objective_function == 'Accuracy':
        score = scores.acc
    elif config.objective_function == 'Spearman':
        score = scores.corr
    elif config.objective_function == 'Mean Spearman':
        score = scores.mean_spearman
    elif config.objective_function == 'Mean Pearson':
        score = scores.mean_pearson
    elif config.objective_function == 'Pearson':
        score = scores.pearson_r
    elif config.objective_function == 'R2':
        score = scores.r2
    elif config.objective_function == 'auROC':
        score = scores.roc
    else:
        raise 'Unknown objective function'

    if feature_penalty is not None and scores.n_of_features is not None and score is not None and scores.runtime_penalty is not None:
        scores.feature_penalty = scores.n_of_features*feature_penalty
        rp = math.log(max([1.0,(scores.runtime_penalty/3600.)]))*0.001
        if greater_is_better:
            score -= scores.feature_penalty
            score -= rp
        else:
            score += scores.feature_penalty
            score += rp

    return score


def objective_function_delta(config,scores,scores_2):
    if scores is None:
        if scores_2 is None:
            return None
        return scores_2.objective_value(config)
    if scores_2 is None:
        return scores.objective_value(config)

    if config.objective_function == 'MCC':
        return abs(scores.mcc-scores_2.mcc)
    if config.objective_function == 'MSE':
        return abs(scores.mse-scores_2.mse)
    if config.objective_function == 'F-Score':
        return abs(scores.f1-scores_2.f1)
    if config.objective_function == 'Accuracy':
        return abs(scores.acc-scores_2.acc)
    if config.objective_function == 'Spearman':
        return abs(scores.corr-scores_2.corr)
    if config.objective_function == 'Mean Spearman':
        return abs(scores.mean_spearman-scores_2.mean_spearman)
    if config.objective_function == 'Pearson':
        return abs(scores.pearson_r-scores_2.pearson_r)
    if config.objective_function == 'Mean Pearson':
        return abs(scores.mean_pearson-scores_2.mean_pearson)
    if config.objective_function == 'R2':
        return abs(scores.r2-scores_2.r2)
    if config.objective_function == 'auROC':
        return abs(scores.roc-scores_2.roc)

def mean_scores(scores_list):
    def mean(l):
        if len(l) == 0:
            return None
        return sum(l)/len(l)
    mses = []
    r2s = []
    corrs = []
    mean_spearmans = []
    accs = []
    rocs = []
    precisions = []
    recalls = []
    f1s = []
    mccs = []
    pearson_rs = []
    mean_pearsons = []
    n_of_features_s = []
    train_scores_list = []
    failed_folds = 0

    scores_obj: Scores

    for scores_obj in scores_list:
        if scores_obj.mse is not None:
            mses.append(scores_obj.mse)
        if scores_obj.r2 is not None:
            r2s.append(scores_obj.r2)
        if scores_obj.corr is not None:
            corrs.append(scores_obj.corr)
        if scores_obj.mean_spearman is not None:
            if not np.isnan(scores_obj.mean_spearman):
                mean_spearmans.append(scores_obj.mean_spearman)
        if scores_obj.pearson_r is not None:
            pearson_rs.append(scores_obj.pearson_r)
        if scores_obj.mean_pearson is not None:
            mean_pearsons.append(scores_obj.mean_pearson)
        if scores_obj.acc is not None:
            accs.append(scores_obj.acc)
        if scores_obj.roc is not None:
            rocs.append(scores_obj.roc)
        if scores_obj.precision is not None:
            precisions.append(scores_obj.precision)
        if scores_obj.recall is not None:
            recalls.append(scores_obj.recall)
        if scores_obj.f1 is not None:
            f1s.append(scores_obj.f1)
        if scores_obj.mcc is not None:
            mccs.append(scores_obj.mcc)
        if scores_obj.n_of_features is not None:
            n_of_features_s.append(scores_obj.n_of_features)
        if scores_obj.train_scores is not None:
            train_scores_list.append(scores_obj.train_scores)
        failed_folds += getattr(scores_obj, 'failed_folds', 0)


    if len(n_of_features_s) == 0:
        n_of_features = None
    else:
        n_of_features = mean(n_of_features_s)
    # A spread needs at least two values. Fewer happen when folds failed or their mean Spearman
    # correlations were NaN, and with a single slice (--eval_dataset) and repeat_training = 1.
    if len(mean_spearmans) < 2:
        mean_spear_repeat_std = None
    else:
        mean_spear_repeat_std = statistics.stdev(mean_spearmans)

    scores_obj = Scores(mse = mean(mses), r2 = mean(r2s), corr = mean(corrs), acc = mean(accs), roc = mean(rocs),
                        precision = mean(precisions), recall = mean(recalls), f1 = mean(f1s), mcc = mean(mccs),
                        pearson_r = mean(pearson_rs), mean_pearson = mean(mean_pearsons), mean_spearman = mean(mean_spearmans),
                        n_of_features = n_of_features, mean_spear_repeat_std = mean_spear_repeat_std)
    scores_obj.failed_folds = failed_folds
    if len(train_scores_list) > 0:
        mean_train_scores = mean_scores(train_scores_list)
        scores_obj.train_scores = mean_train_scores

    return scores_obj

def writeOutput(outfile,feature_names,feature_matrix,id_vector,reg_vector,seq_id_vector,prediction,test_ids,sub_file_id=None):
    outlines = ['Uniprot Ac\tAAC\tobserved value\tpredicted value\tmax seq id\t%s' % '\t'.join(feature_names)]
    test_ids = sorted(test_ids)
    for pred_pos,pred_value in enumerate(prediction):
        pos = test_ids[pred_pos]

        feature_vector = feature_matrix[pos]
        u_ac,aac,tags = id_vector[pos]
        observed_value = str(reg_vector[pos])
        max_seq = str(seq_id_vector[pos])
        outlines.append('%s\t%s\t%s\t%s\t%s\t%s' % (u_ac,aac,observed_value,str(pred_value),max_seq,'\t'.join([str(x) for x in feature_vector])))

    base_name,f_type = outfile.rsplit('.',1)
    if not os.path.isdir(base_name):
        os.mkdir(base_name)
    outfile = '%s/%s' % (base_name,outfile)

    if sub_file_id != None:
        if sub_file_id in class_order:
            sub_file_id = class_order[sub_file_id]
        outfile = '%s/%s_%s.%s' % (base_name,base_name,sub_file_id,f_type)

    f = open(outfile,'w')
    f.write('\n'.join(outlines))
    f.close()


def hexbinplot(prediction_values,true_values,target_value_name,outfile):
    fig = plt.figure()
    ax = plt.subplot()

    #plt.legend(loc="upper left",fontsize = 12,framealpha=1,fancybox=True)
    
    min_pred = min(prediction_values)
    max_pred = max(prediction_values)
    min_value = min(true_values)
    max_value = max(true_values)

    hb = ax.hexbin(true_values,prediction_values, gridsize=50, cmap='inferno', bins = 'log')
    ax.axis([min_value, max_value, min_pred, max_pred])
    plt.xlabel(target_value_name, fontsize=15)

    ax.yaxis.tick_left()
    ax.yaxis.set_label_position('left')
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label('log10(counts)')
    plt.ylabel('Predicted value', fontsize=15)
    
    plt.tight_layout()
    plt.savefig(outfile,dpi=300)
    plt.clf()

def radar(labels,values,title,outfile):
    N = len(values)

    tupl_list = list(zip(labels,values))
    tupl_list.sort(key= lambda x:x[1])
    labels = [x[0] for x in tupl_list]
    values = [x[1] for x in tupl_list]

    theta = radarplot.radar_factory(N, frame = 'polygon')
    fig, ax = plt.subplots(figsize=(9, 9), nrows=1, ncols=1,
                             subplot_kw=dict(projection='radar'))
    fig.subplots_adjust(wspace=0.25, hspace=0.20, top=0.85, bottom=0.05)

    #ax = axes[0]
    ax.set_rgrids([0.2, 0.4, 0.6, 0.8])
    ax.set_title(title, weight='bold', size='medium', position=(0.5, 1.1),
                 horizontalalignment='center', verticalalignment='center')

    ax.plot(theta, values, color='g')
    ax.fill(theta, values, facecolor='g', alpha=0.25)
    ax.set_varlabels(labels)

    # add legend relative to top-left plot
    #ax = axes[0, 0]
    #legend = ax.legend(labels, loc=(0.9, .95),
    #                   labelspacing=0.1, fontsize='small')

    fig.text(0.5, 0.965, 'Radarplot',
             horizontalalignment='center', color='black', weight='bold',
             size='large')
    plt.tight_layout()
    plt.savefig(outfile,dpi=300)
    plt.clf()

def highlight_scatter(prediction_values, true_values, aacs, target_value_name, outfile):

    highlights = {
        'Q443M': ('s', ([], [])),
        'F334K': ('p', ([], [])),
        'E499T': ('*', ([], [])),
        'P495F': ('d', ([], [])),
        'F310E': ('P', ([], [])),
    }

    scatter_data = [[],[]]

    for pos, predicted_value in enumerate(prediction_values):
        true_value = true_values[pos]
        aac = aacs[pos]

        if aac in highlights:
            highlights[aac][1][0].append(true_value)
            highlights[aac][1][1].append(predicted_value)
        else:
            scatter_data[0].append(true_value)
            scatter_data[1].append(predicted_value)

    ax = plt.subplot()

    plt.scatter(scatter_data[0],scatter_data[1],alpha=0.5,color='green')

    for aac in highlights:
        plt.scatter(highlights[aac][1][0], highlights[aac][1][1],alpha=0.5,color='blue',marker=highlights[aac][0])
        plt.scatter([],[],alpha=1,color='blue',label=aac,marker=highlights[aac][0])

    plt.legend(loc="lower right",fontsize = 12,framealpha=1,fancybox=True)
    
    plt.xlabel(target_value_name, fontsize=15)

    ax.yaxis.tick_left()
    ax.yaxis.set_label_position('left')

    plt.ylabel('Predicted value', fontsize=15)
    
    plt.tight_layout()
    plt.savefig(outfile,dpi=300)
    plt.clf()

def protein_wise_scatter_plot(y_test, y_pred, sample_ids, scatter_folder, tv_values_name):
    test_pred_pairs = {}
    for sample_nr, yt_value in enumerate(y_test):
        prot_id, aac = sample_ids[sample_nr]
        if prot_id not in test_pred_pairs:
            test_pred_pairs[prot_id] = [], [], []
        test_pred_pairs[prot_id][0].append(yt_value)
        test_pred_pairs[prot_id][1].append(y_pred[sample_nr])
        test_pred_pairs[prot_id][2].append(aac)

    for prot_id in test_pred_pairs:

        scatterfile = f"{scatter_folder}/predicted_value_scatterplot_{prot_id.replace('/','_')}.png"

        scatterplot(
            test_pred_pairs[prot_id][1],
            test_pred_pairs[prot_id][0],
            tv_values_name,
            scatterfile,
        )
        if prot_id == 'PPARG_HUMAN_Majithia_2016':
            outfile = f"{scatter_folder}/highlight_scatterplot_{prot_id}.png"
            highlight_scatter(test_pred_pairs[prot_id][1], test_pred_pairs[prot_id][0], test_pred_pairs[prot_id][2], 'Measured effect', outfile)
    return 

def scatterplot(prediction_values,true_values,target_value_name,outfile):

    bal_point = median(prediction_values)
    threshold = median(true_values)
    
    TN = [[],[]]
    FN = [[],[]]
    FP = [[],[]]
    TP = [[],[]]

    for pos,predicted_value in enumerate(prediction_values):
        true_value = true_values[pos]

        if true_value < threshold and predicted_value < bal_point:
            TP[0].append(true_value)
            TP[1].append(predicted_value)
        elif true_value < threshold and predicted_value >= bal_point:
            FP[0].append(true_value)
            FP[1].append(predicted_value)
        elif true_value >= threshold and predicted_value >= bal_point:
            TN[0].append(true_value)
            TN[1].append(predicted_value)
        elif true_value >= threshold and predicted_value < bal_point:
            FN[0].append(true_value)
            FN[1].append(predicted_value)

    ax = plt.subplot()

    plt.scatter(TP[0],TP[1],alpha=0.5,color='darkgreen')
    plt.scatter(FP[0],FP[1],alpha=0.5,color='navy')
    plt.scatter(TN[0],TN[1],alpha=0.5,color='green')
    plt.scatter(FN[0],FN[1],alpha=0.5,color='blue')

    plt.scatter([],[],alpha=1,color='darkgreen',label='TP: %s' % str(len(TP[0])))
    plt.scatter([],[],alpha=1,color='navy',label='FP: %s' % str(len(FP[0])))
    plt.scatter([],[],alpha=1,color='green',label='TN: %s' % str(len(TN[0])))
    plt.scatter([],[],alpha=1,color='blue',label='FN: %s' % str(len(FN[0])))

    plt.legend(loc="upper left",fontsize = 12,framealpha=1,fancybox=True)
    
    min_pred = min(prediction_values)
    max_pred = max(prediction_values)
    min_value = min(true_values)
    max_value = max(true_values)

    #print min_pred,max_pred,min_value,max_value

    plt.plot([threshold, threshold],[min_pred, max_pred] , color='red',lw=2)
    plt.plot([min_value, max_value], [ bal_point, bal_point], color='red',lw=2)
    
    plt.xlabel(target_value_name, fontsize=15)

    ax.yaxis.tick_left()
    ax.yaxis.set_label_position('left')

    plt.ylabel('Predicted value', fontsize=15)
    
    plt.tight_layout()
    plt.savefig(outfile,dpi=300)
    plt.clf()

def plotMPP(config,indatafile,outfile):
    if config.regression:
        return

    f = open(indatafile,'r')
    lines = f.readlines()
    f.close()

    prot_dist = {}
    target_value_pos_map = {}
    for pos,tv in enumerate(config.target_values):
        target_value_pos_map[tv] = pos

    for line in lines:
        words = line.replace('\t',' ').split()
        u_ac = words[0]
        aac = words[1]
        if len(words) > 2:
            tags = words[2]
        else:
            tags = None
        tv = parseTVfromTags(config,tags)
        if not u_ac in prot_dist:
            prot_dist[u_ac] = [0]*len(config.target_values)
        prot_dist[u_ac][target_value_pos_map[tv]] += 1

    histo = {}
    y_max = 0
    max_N = 41
    print('Total number of proteins:',len(prot_dist))
    n_of_pure_pathogenic = 0
    n_of_pure_benign = 0
    n_of_majorly_pathogenic = 0
    n_of_majorly_benign = 0
    n_of_mixed = 0
    for u_ac in prot_dist:
        N = sum(prot_dist[u_ac])
        if N >= max_N:
            N = max_N
        if not N in histo:
            histo[N] = [0] + ([0]*len(prot_dist[u_ac]))
        histo[N][0] += 1
        if histo[N][0] > y_max:
            y_max = histo[N][0]
        for pos,tv_N in enumerate(prot_dist[u_ac]):
            histo[N][pos+1] += tv_N
        if prot_dist[u_ac][0] == 0:
            n_of_pure_pathogenic += 1
        elif prot_dist[u_ac][1] == 0:
            n_of_pure_benign += 1
        else:
            n_of_mixed += 1
        if prot_dist[u_ac][0] >= prot_dist[u_ac][1] * 4:
            n_of_majorly_benign += 1
        if prot_dist[u_ac][1] >= prot_dist[u_ac][0] *4:
            n_of_majorly_pathogenic += 1

    print('Number of pure pathogenic proteins:',n_of_pure_pathogenic)
    print('Number of pure benign proteins:',n_of_pure_benign)
    print('Number of mixed proteins:',n_of_mixed)

    print('Number of majorly pathogenic proteins:',n_of_majorly_pathogenic)
    print('Number of majorly benign proteins:',n_of_majorly_benign)

    color_map = ['orange','green','cyan','purple']
    title = 'Mutations per protein distribution'
    x_labels = []

    fontsize = 18
    small_fontsize = 12

    ind = np.arange(len(histo))    # the x locations for the groups
    width = 0.8 #1.0/float(N)       # the width of the bars: can also be len(x) sequence

    fig = plt.figure(figsize=(0.5*len(histo),9.))
    ax = plt.subplot(111)

    bars = []
    new_bar = True
    plots = []


    for n in range(1,max_N + 1):
        if not n in histo:
            continue
        x_label = n
        x_labels.append(str(x_label))

        total_height = histo[n][0]
        sub_bar_heights = []
        tv_n_sum = sum(histo[n][1:])
        for tv_n in histo[n][1:]:
            sub_bar_heights.append(total_height*tv_n/tv_n_sum)

        last_bar_small = False
        last_bar_ha = 'center'
        for pos,sub_bar_height in enumerate(sub_bar_heights):
            
            value = sub_bar_height
            col = color_map[pos]
            if new_bar:
                p = ax.bar([n-1+width*0.5], value, width,color = col)
                cumulated_values = value
                new_bar = False
            else:
                p = ax.bar([n-1+width*0.5], value, width,bottom=cumulated_values,color = col)
                cumulated_values += value
            '''
            if value[0] > 0.045*y_max:
                plt.text(n+width*0.5,cumulated_values[0]-value[0]*0.5,'%.2f%%' % (value[0]*100.0),ha="center", va="center", color="white", fontsize=fontsize)
                last_bar_small = False
                last_bar_ha = 'center'
            elif hide_small_numbers:
                pass
            elif center_small_sumbers:
                plt.text(n+width*0.5,cumulated_values[0]-value[0]*0.5,'%.2f%%' % (value[0]*100.0),ha="center", va="center", color="white", fontsize=small_fontsize)
            elif not last_bar_small or last_bar_ha == 'right':
                plt.text(n+width*0.5,cumulated_values[0]-value[0]*0.5,'%.2f%%' % (value[0]*100.0),ha="center", va="center", color="white", fontsize=small_fontsize)
                last_bar_small = True
                last_bar_ha = 'center'
            elif last_bar_ha == 'center':
                plt.text(n,cumulated_values[0]-value[0]*0.5,'%.2f%%' % (value[0]*100.0),ha="left", va="center", color="white", fontsize=small_fontsize)
                last_bar_small = True
                last_bar_ha = 'left'
            elif last_bar_ha == 'left':
                plt.text(n+width,cumulated_values[0]-value[0]*0.5,'%.2f%%' % (value[0]*100.0),ha="right", va="center", color="white", fontsize=small_fontsize)
                last_bar_small = True
                last_bar_ha = 'right'
            '''
            plots.append(p)
        new_bar = True

    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.6, box.height])

    plt.ylabel('number of proteins',fontsize=fontsize)
    plt.xlabel('number of mutations per protein',fontsize=fontsize)
    plt.title(title,fontsize=fontsize)
    x_labels[-1] = '>=%s' % str(max_N)
    plt.xticks([x+(width/2.0) for x in ind],['\n'.join(x.split(' ')) for x in x_labels],fontsize=small_fontsize)
    plt.yticks(np.arange(0, y_max+1, y_max//10),["%s" % str(x) for x in np.arange(0, y_max+1, y_max//10)],fontsize=fontsize)

    plt.xlim((0,len(histo)-1+width))
    plt.ylim((0,y_max))
    '''
    if not hide_legend:
        ax.legend([p[0] for p in reversed(plots)], classifications,loc = 7,fontsize=fontsize,bbox_to_anchor = (1.55,0.5))#(2.-N*0.15,0.5)) #good x-values: N=1: 2.7 N=2: 1.85, N=3: 1.55, N=6: 1.275
    '''
    #plt.show()

    plt.savefig(outfile,bbox_inches='tight')
    return


def get_msa_path(out_directory, prot_id, ref_db_id, gpw = False, psic = False, unpacked = False):
    prot_id = prot_id.replace('/','_')
    prot_id = prot_id.replace(',','_')

    if gpw:
        gpw_extension = '_gpw'
    else:
        gpw_extension = ''

    if psic:
        file_type = 'psic'
    else:
        file_type = 'fasta'

    if unpacked:
        gzip_extension = ''
    else:
        gzip_extension = '.gz'

    filename = f'{out_directory}/{prot_id}_{ref_db_id}{gpw_extension}.{file_type}{gzip_extension}'

    filename = filename.replace('(','_')
    filename = filename.replace(')','_')

    return filename

def parseTVfromTags(config,tags):
    for tag in tags.split(','):
        if config.regression:
            parts = tag.split(':')
            if len(parts) < 2:
                continue
            if parts[0] != config.target_values:
                continue
            target_value = float(parts[1])

        else:
            if not tag in config.target_values:
                continue
            target_value = tag
    return target_value

def addReverseMutations(config,indatafile,outfile):
    if config.regression:
        f = open(indatafile,'r')
        lines = f.readlines()
        f.close()
        new_lines = []
        for line in lines:
            if line == '':
                continue
            words = line.split()
            u_ac = words[0]
            aac = words[1]
            tags = words[2]
            target_value = parseTVfromTags(config,tags)
            reverse_aac = '%s%s%s' % (aac[-1],aac[1:-1],aac[0])
            reverse_target_value = config.binary_thresh - target_value

            new_lines.append(line)
            new_lines.append('%s\t%s\t%s:%s\n' % (u_ac,reverse_aac,config.target_values,str(reverse_target_value)))

        f = open(outfile,'w')
        f.write(''.join(new_lines))
        f.close()
    return

def parseFeatureList(featureFile):
    f = open(featureFile,'r')
    lines = f.readlines()
    f.close()

    feature_list = []
    for line in lines:
        if line == '':
            continue
        feature_list.append(line.strip())
    return feature_list


#Needs to be updated
"""
def calculateCorrelationMatrix(config,indatafile,outfile,list_of_features,addTargetValue=False):
    samples = learn.createTrainingSet(config,config.session,infile=indatafile,debug=config.debug)
    samples.oneHotifyAll(config)

    if list_of_features == None:
        list_of_features = samples.feature_names

    if config.addBias:
        (test_feature_matrix,test_targets,train_feature_matrix,train_targets) = samples.setProteinBias(config)
        list_of_features.append('Protein bias')

    corr_matrix = {}
    if addTargetValue:
        for feat_name in list_of_features:
            corr,p_val = samples.featureTargetCorr(feat_name,config)
            corr_matrix[(feat_name,'Target Value')] = corr
            corr_matrix[('Target Value',feat_name)] = corr

    for feat_name_1 in list_of_features:
        for feat_name_2 in list_of_features:
            if (feat_name_2,feat_name_1) in corr_matrix:
                continue
            if feat_name_1 == feat_name_2:
                corr = 1.0
            else:
                corr,p_val = samples.featureCorr(feat_name_1,feat_name_2)
            corr_matrix[(feat_name_1,feat_name_2)] = corr
            corr_matrix[(feat_name_2,feat_name_1)] = corr

    if addTargetValue:
        list_of_features.append('Target Value')
        corr_matrix[('Target Value','Target Value')] = 1.0

    header = 'Spearman correlation\t%s\n' % '\t'.join(list_of_features)
    lines = [header]
    for feat_name_1 in list_of_features:
        corr_list = []
        for feat_name_2 in list_of_features:
            corr_list.append('%.2f' % (corr_matrix[(feat_name_1,feat_name_2)]))
        lines.append('%s\t%s\n' % (feat_name_1,'\t'.join(corr_list)))

    f = open(outfile,'w')
    f.write(''.join(lines))
    f.close()
    return
"""

def printMean(score_list,name):
    N = len(score_list)
    total_quant = 0.

    for score,quant in score_list:
        total_quant += quant

    weighted_scores = []
    for score,quant in score_list:
        weighted_score = score*quant*N/total_quant
        weighted_scores.append(weighted_score)

    try:
        print('Mean %s:' % name, statistics.mean(weighted_scores),'STD:',statistics.stdev(weighted_scores))
    except:
        print('Error in printMean')
    return

def median(l):
    n = len(l)
    l = sorted(l)
    if n == 1:
        return l[0]
    if n == 0:
        return None
    if n % 2 == 0:
        med = (l[(n // 2) - 1] + l[n // 2]) / 2.0
    else:
        med = l[(n - 1) // 2]
    return med

def quartered(value_list):
    n = len(value_list)
    value_list = sorted(value_list)
    if n < 3:
        return None

    threshs = []

    for k in [0.25, 0.5, 0.75]:
        index = (n-1)*k
        if index.is_integer():
            thresh = value_list[int(index)]
        else:
            left = int(index)
            right = left + 1
            thresh = (value_list[left] + value_list[right]) / 2.0
            threshs.append(thresh)

    return threshs


if __name__ == "__main__":
    disclaimer = 'Here comes the disclaimer'
    control = sys.argv[1]
    argv = sys.argv[2:]
    try:
        opts,args = getopt.getopt(argv,"c:i:o:f:n:ht",['help'])
    except getopt.GetoptError:
        print("Illegal Input\n\n",disclaimer)
        sys.exit(2)

    indatafile = ''
    outfile = ''
    config_path = ''
    featureFile = None
    addTargetValue = False
    overwrite_proc_n = None

    for opt,arg in opts:
        if opt == '-c':
            config_path = arg
        if opt == '-i':
            indatafile = arg
        if opt == '-o':
            outfile = arg
        if opt == '-f':
            featureFile = arg
        if opt == '-t':
            addTargetValue = True
        if opt == '-n':
            overwrite_proc_n = int(arg)
        if opt == '-h' or opt == '--help':
            print(disclaimer)
            sys.exit(0)

    config = Config(config_path)

    if overwrite_proc_n is not None:
        config.proc_n = overwrite_proc_n

    if control == 'addReverse':
        addReverseMutations(config,indatafile,outfile)
    if control == 'corrMatrix':
        if featureFile != None:
            list_of_features = parseFeatureList(featureFile)
        else:
            list_of_features = None
        calculateCorrelationMatrix(config,indatafile,outfile,list_of_features,addTargetValue = addTargetValue)
    if control == 'MPP_distribution':
        plotMPP(config,indatafile,outfile)


def storeModel(
        model: list[tuple[xgb.Booster, list[str]]],
        feature_names: list[str],
        config: Config,
        fn: str,
        feat_stats: dict[str, tuple[float, float, float, float]],
        features: dict[str, Feature]
        ) -> None:
    with open(fn, "wb") as output:
        pickle.dump((model, feature_names, config, feat_stats, pack(features)), output, pickle.HIGHEST_PROTOCOL)
    if config.verbosity >= 1:
        print("\n============\nStored model in %s\n============\n" % fn)


def loadModel(fn: str) -> tuple[list[tuple[xgb.Booster, list[str]]], list[str], None, Config, dict[str, tuple[float, float, float, float]], dict[str, Feature]]:
    with open(fn, "rb") as inp:
        data_tuple = pickle.load(inp)
        model, feature_names, config, feat_stats, packed_features = data_tuple
    features = unpack(packed_features)
    try:
        path_to_impute_map = config.path_to_impute_map
        with open(path_to_impute_map, "rb") as inp:
            impute_map = pickle.load(inp)
    except:
        impute_map = None

    if config.verbosity >= 1:
        print("\n============\nLoaded model from {}\n============\n".format(fn))
    return model, feature_names, impute_map, config, feat_stats, features

# The interaction partners of StructMAn's profile columns and their category: contacts within
# the own chain, to other proteins, and to everything else.
PROFILE_PARTNER_CATEGORIES = {
    'neighbor': (1, 0), 'short': (1, 0), 'long': (1, 0),
    'Protein': (5, 1), 'Homomer': (5, 1),
    'Peptide': (8, 1), 'ligand': (8, 1), 'ion': (8, 1), 'metal': (8, 1), 'Sugar': (8, 1),
    'DNA': (8, 1), 'RNA': (8, 1),
}


# 'IP<k> <feature>' and its one-hot columns 'oh_IP<k> <feature>...': the features of the k-th
# interacting position (StructMAn's expanded feature table).
_INTERACTING_POSITION_FEATURE = re.compile(r'^(oh_)?IP\d+ ')


def categorize_feat_by_name(featname):
    # Combination features (comb||<op>||<feature a>||<feature b>) belong to the category of their first feature
    if featname.startswith('comb||'):
        parts = featname.split('||')
        if len(parts) == 4:
            return categorize_feat_by_name(parts[2])
    if featname in feat_name_category_dict:
        return feat_name_category_dict[featname]
    if _INTERACTING_POSITION_FEATURE.match(featname):
        return INTERACTING_POSITIONS_CATEGORY, 0
    if featname.startswith(MUTANT_MODEL_FEATURE_PREFIXES):
        return MUTANT_MODEL_CATEGORY, 0
    if featname.count('GPW ref') > 0:
        if featname.count('close') > 0:
            return 0, 0
        else:
            return 0, 1
    
    if featname[:5] == 'gemme':
        if featname.count('close') > 0:
            return 0, 2
        else:
            return 0, 3

    if featname.count('MSA ') > 0:
        if featname.count('close') > 0:
            return 0, 0
        else:
            return 0, 1


    if featname[:3] == 'mc ' or featname[:3] == 'sc ':
        # StructMAn's interaction profile columns: '<side> <partner> <measure>' (degree, and
        # the older 'score' / 'H-bond score') or '<side> <family> <partner> <measure>' (area,
        # count, presence per RIN family). The partner is the right-most partner word among the
        # middle tokens - a family can share a partner's name ('mc metal neighbor count').
        tokens = featname.split()
        for token in reversed(tokens[1:-1]):
            if token in PROFILE_PARTNER_CATEGORIES:
                return PROFILE_PARTNER_CATEGORIES[token]

    if featname[:4] == 'lig_' or featname[:4] == 'rna_':
        return 8, 1

    if featname[:3] == 'oh_':
        if featname[3:28] == 'structural_classification':
            return 2, 3
        if featname[3:7] == 'ssa_':
            return 7, 0
        if featname[3:15] == 'simple_class' and (featname.count('Peptide') > 0 or featname.count('ligand') > 0 or featname.count('DNA') or featname.count('ion')):
            return 8, 3

    if featname[-4:] == '_rsa' or featname[:4] == 'rsa_' or featname[-13:] == 'surface_value' or featname[1:7] == 'c_rsa_' or featname.count('location') > 0:
        if featname[1:7] == 'c_rsa_':
            return 2, 3
        else:
            return 2, 0

    if featname.count('Centrality') > 0:
        return 3, 3
    
    if featname.count('Inflow') > 0:
        return 3, 3
    
    if featname.count('Outflow') > 0:
        return 3, 3
    
    if featname [-7:] == ' change':
        return 4, 0
    
    if featname.count(' AA_') > 0 or featname[:6] == 'oh_AA ':
        return 4, 1

    if featname[:5] == 'Site_' or featname[:9] == 'Backbone_' or featname[:9] == 'nof_site_' or featname[:8] == 'All_atom':
        return 6, 3
    
    if featname[:12] == 'inter_chain_':
        return 5, 1
    
    if featname[:12] == 'intra_chain_':
        return 1, 0
    
    if featname[:16] == 'oh_Function Type' or featname == 'Function Type':
        return 10, 3
    
    if featname[:4] == 'cis_' or featname[:7] == 'ssbond_' or featname[-6:] == 'ssbond':
        return 7, 0
    
    print(f'Unknown feature for categorization: {featname}')
    return None, None

def categorize_shap(shap_obj, feat_names):
    summed_shaps = [0.] * len(feature_categories)
  
    for pos, shap_val in enumerate(shap_obj.values):
        feat_cat, _ = categorize_feat_by_name(feat_names[pos])
        summed_shaps[feat_cat] += shap_val

    shap_obj.values = np.array(summed_shaps)
    return shap_obj

def categorize_shap_from_xgb(shap_values, feat_names):
    summed_shaps = [0.] * len(feature_categories)
    max_feats = [(0., None, None)] * len(feature_categories)

    for pos, shap_val in enumerate(shap_values):
        feat_cat, _ = categorize_feat_by_name(feat_names[pos])
        summed_shaps[feat_cat] += shap_val
        if abs(shap_val) > abs(max_feats[feat_cat][0]):
            max_feats[feat_cat] = (shap_val, feat_names[pos], pos)

    cat_wise_data = [(pos, summed_shaps[pos], max_feats[pos]) for pos in range(len(feature_categories))] 

    cat_wise_data = sorted(cat_wise_data, key=lambda x:abs(x[1]), reverse=True)
    return cat_wise_data, np.array(summed_shaps)

def cat_shap_full_matrix(explanations, feat_names):
    cat_expl = []
    for pos_exp in explanations:
        summed_shaps = [0.] * len(feature_categories)

        for pos, shap_val in enumerate(pos_exp[:-1]):
            feat_cat, _ = categorize_feat_by_name(feat_names[pos])
            summed_shaps[feat_cat] += shap_val
        
        summed_shaps.append(pos_exp[-1])

        cat_expl.append(summed_shaps)

    return np.array(cat_expl)
        

LOG_FORMAT = '%(asctime)s %(levelname)s %(name)s: %(message)s'

def put_samples(samples):
    """Puts a SampleSpace into the ray object store.

    ray serializes its numpy arrays out-of-band (zero-copy for the workers); structman's pack fails for feature
    matrices over 4 GiB, as msgpack cannot hold larger bytes objects.
    """
    import ray
    return ray.put(samples)

def get_samples(samples_store_id):
    """The SampleSpace behind an object ref of put_samples, or of the older ray.put(pack(samples))."""
    import ray
    samples = ray.get(samples_store_id)
    if isinstance(samples, bytes):
        return unpack(samples)
    return samples

def reset_logger_for_remotes(config):
    numba_logger = logging.getLogger('numba')
    numba_logger.setLevel(logging.WARNING)
    fl_logger = logging.getLogger('filelock')
    fl_logger.setLevel(logging.WARNING)
    main_logger = logging.getLogger(__name__)
    logging.basicConfig(filename=config.logfile, encoding='utf-8', level=logging.DEBUG, format=LOG_FORMAT)
    config.logger = main_logger

def memory_usage_str() -> str:
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except Exception:
        return ''
    try:
        import resource
        # ru_maxrss is in KiB on Linux
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return f', RSS {rss / 2**30:.1f} GiB (peak {peak / 2**30:.1f} GiB)'
    except Exception:
        return f', RSS {rss / 2**30:.1f} GiB'

@contextlib.contextmanager
def log_timing(config, label: str, min_verbosity: int = 1):
    """Logs the wall time and memory of the enclosed block as '[timing] label: ...', so the log shows the bottlenecks of a run."""
    t0 = time.time()
    try:
        yield
    finally:
        if config is not None and config.verbosity >= min_verbosity:
            config.logger.info(f'[timing] {label}: {time.time() - t0:.1f} s{memory_usage_str()}')

def count_dtypes(mat):
    typedict = {}
    for row in mat:
        for ent in row:
            t = type(ent)
            if t not in typedict:
                typedict[t] = 1
            else:
                typedict[t] += 1

    print(f'{typedict=}')

def remove_files(file_paths: list[str]):
    for filename_tuple in file_paths:
        for fi in filename_tuple:
            if os.path.exists(fi):
                os.remove(fi)

def get_gpu_memory():
    command = "nvidia-smi --query-gpu=memory.total --format=csv"
    memory_free_info = sp.check_output(command.split()).decode('ascii').split('\n')[:-1][1:]
    memory_free_values = [int(x.split()[0]) for i, x in enumerate(memory_free_info)]
    return memory_free_values

def dump_ray_logs_snapshot(dump_file_path: str):
    f = open(dump_file_path, 'w')
    cmds = ' '.join(['cat', '/tmp/ray/session_latest/logs/worker-*.out'])
    sp.call(cmds, shell=True, stdout=f)
    cmds = ' '.join(['cat', '/tmp/ray/session_latest/logs/worker-*.err'])
    sp.call(cmds, shell=True, stdout=f)
    f.close()