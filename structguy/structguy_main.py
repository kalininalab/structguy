#!/usr/bin/python
import sys
import getopt
import os
import time
import logging
from datetime import datetime

import numpy as np

from structguy import featureGenerator, util, learn, featureAnalysis, baseline, variant_features
from structguy.sequence_feature_generation import prepare_gemme
from ray.train import ScalingConfig

#from memory_profiler import profile
import structman.base_utils.ray_utils as ray_utils

disclaimer = """
structguy_main.py generate_features [-i -o --verbosity]\n
structguy_main.py build_model [-i -o --verbosity]\n
structguy_main.py build_lasso [-i -o --verbosity]\n
structguy_main.py predict_lasso [-i -m --verbosity]\n
structguy_main.py predict [-i -m --verbosity --sd (SHAP based STD of the predictions, slow)]\n
structguy_main.py variant_features -i --variants=<file> [-m (only the columns of the model) --variant_protein=<id>]\n
MORE TODO\n
"""

#@profile
def parse_arguments(argument_start = 2, manual_args = None):
    if manual_args is None:
        argv = sys.argv[argument_start:]
        try:
            long_paras = [
                'verbosity=', #from 1 to 5
                'hp=',
                'nocv', # Skip Cross Validation
                'nohpo', # Skip Hyperparameter Optimization
                'lopo', # Activate LOPO training setup,
                'endless_hpo',
                'overwrite',
                'feats=',
                'type=',
                'test_config=',
                'support_features=',
                'splits=',
                'random_split',
                'skip_final_model',
                'trace_decisions',
                'filter_syn',
                'penalize_ttg',
                'nofshpo',
                'forces',
                'gpu=',
                'sd',
                'repeat=',
                'select_samples',
                'tpgpu=', # Models trained at the same time on one GPU, an integer >= 1 (default 1)
                'nCV=',
                'extmem',
                'vram=',
                'slice_by_slice',
                'ablation',
                'no_evo',
                'cuda_async_pool',
                'random_start', # Start the HPO with random hyperparameter rounds instead of the given/default ones
                'hpo_single_model', # The HPO trains one model per CV fold instead of one per inner split; the final evaluation is not affected
                'log_interactions', # SHAP interaction values of the first boosters, ranked in feature_interactions_ranked.tsv
                'legacy_corr_filter', # The correlation filter before the best-first rewrite, for comparisons
                'variants=', # variant_features: file with one sequence per line, substitution variants of a protein
                'eval_dataset=', # HPO: project file of a dataset to score the candidates on (mean protein-wise Spearman), instead of the CV
                'variant_protein=', # variant_features: id of that protein, by default the one with the most identical sequence
            ]
            opts, args = getopt.getopt(argv, "i:n:m:d", long_paras)

        except getopt.GetoptError as e:
            print(f"Illegal Input\n{e}\n\n{disclaimer}")
            return
    else:
        opts = manual_args

    path_to_project_file = None

    verbosity_overwrite = None
    path_to_hyperparameters_file = None
    path_to_model = None
    feature_list_file = None

    skip_cv = None
    skip_hpo = None
    force_lopo = False
    overwrite = False

    debug = False

    overwrite_proc_n = None
    forest_type = 'xgboost'
    test_config_path = None

    path_to_splits_file = None
    path_to_support_features = None
    skip_final_model = None

    trace_decisions = False
    plot_sample_forces = False
    calc_sd = False

    select_samples = False
    filter_syn = False
    random_split = False
    bayesianComplete = False
    penalize_train_test_gap = False
    skip_fshpo = False

    multi_gpu = 0
    threads_per_gpu = 1
    repeat = None
    n_cv = None
    use_external_memory_qdm = False
    vram_limit = 1.0
    slice_by_slice = False
    ablation = False
    no_evo = False
    cuda_async_pool = False
    random_start = False
    hpo_single_model = False
    legacy_corr_filter = False
    log_interactions = False
    path_to_variants_file = None
    variant_protein = None
    eval_dataset_path = None

    for opt, arg in opts:
        if opt == '-i':
            path_to_project_file = arg
            if not os.path.isfile(path_to_project_file):
                print(f'Error: {path_to_project_file} is not a valid file path')
                return

        if opt == '-m':
            path_to_model = arg
            if not os.path.isfile(path_to_model):
                print('ERROR: path to model file is invalid')
                return

        if opt == '-d':
            debug = True

        if opt == '--verbosity':
            verbosity_overwrite = int(arg)

        if opt == '--hp':
            path_to_hyperparameters_file = arg

        if opt == '-n':
            overwrite_proc_n = int(arg)
            
        if opt == '--nocv':
            skip_cv = True

        if opt == '--nohpo':
            skip_hpo = True

        if opt == '--lopo':
            force_lopo = True
        
        if opt == '--overwrite':
            overwrite = True

        if opt == '--feats':
            feature_list_file = arg

        if opt == '--type':
            forest_type = arg

        if opt == '--test_config':
            test_config_path = arg

        if opt == '--splits':
            path_to_splits_file = arg

        if opt == '--support_features':
            path_to_support_features = arg

        if opt == '--skip_final_model':
            skip_final_model = True

        if opt == '--trace_decisions':
            trace_decisions = True

        if opt == '--filter_syn':
            filter_syn = True

        if opt == '--random_split':
            random_split = True

        if opt == '--endless_hpo':
            bayesianComplete = True

        if opt == '--penalize_ttg':
            penalize_train_test_gap = True

        if opt == '--nofshpo':
            skip_fshpo = True

        if opt == '--forces':
            plot_sample_forces = True

        if opt == '--sd':
            calc_sd = True

        if opt == '--gpu':
            multi_gpu = int(arg)

        if opt == '--tpgpu':
            try:
                threads_per_gpu = int(arg)
            except ValueError:
                threads_per_gpu = 0
            if threads_per_gpu < 1:
                sys.exit(f'Error: --tpgpu takes the number of models trained at the same time on one GPU, an integer >= 1, not {arg}')

        if opt == '--repeat':
            repeat = int(arg)

        if opt == '--select_samples':
            select_samples = True

        if opt == '--nCV':
            n_cv = int(arg)

        if opt == '--extmem':
            use_external_memory_qdm = True

        if opt == '--vram':
            vram_limit = float(arg)

        if opt == '--slice_by_slice':
            slice_by_slice = True

        if opt == '--ablation':
            ablation = True

        if opt == '--no_evo':
            no_evo = True

        if opt == '--cuda_async_pool':
            cuda_async_pool = True

        if opt == '--random_start':
            random_start = True

        if opt == '--hpo_single_model':
            hpo_single_model = True

        if opt == '--legacy_corr_filter':
            legacy_corr_filter = True

        if opt == '--log_interactions':
            log_interactions = True

        if opt == '--variants':
            path_to_variants_file = arg
            if not os.path.isfile(path_to_variants_file):
                print(f'Error: {path_to_variants_file} is not a valid file path')
                return

        if opt == '--variant_protein':
            variant_protein = arg

        if opt == '--eval_dataset':
            eval_dataset_path = os.path.abspath(arg)
            if not os.path.isfile(eval_dataset_path):
                print(f'Error: {eval_dataset_path} is not a valid file path')
                return

    if path_to_model is not None:
        if path_to_model.count('/') > 0:
            model_name = path_to_model.rsplit("/",1)[1].rsplit('.',1)[0]
        else:
            model_name = path_to_model.rsplit('.',1)[0]
    else:
        model_name = None


    print(f'Parsing config: {path_to_project_file=} {random_split=}')

    config: util.Config = util.Config(path_to_project_file, hyperparameters_path = path_to_hyperparameters_file)

    if n_cv is not None:
        config.crossValidation_fold = n_cv

    if skip_final_model is not None:
        config.skip_final_model = True

    config.vram_limit = vram_limit
    # The flag switches it on; without it the setting of the project conf stays
    if log_interactions:
        config.log_feature_interactions = True
    config.slice_by_slice = slice_by_slice
    config.ablation = ablation
    config.no_evo = no_evo
    config.path_to_model = path_to_model
    if path_to_variants_file is not None:
        config.path_to_variants_file = path_to_variants_file
    if variant_protein is not None:
        config.variant_protein = variant_protein
    config.eval_dataset_path = eval_dataset_path
    config.model_name = model_name
    config.overwrite = overwrite
    config.random_split = random_split
    config.debug_mode = debug
    config.filter_synonymous = filter_syn
    config.penalize_train_test_gap = penalize_train_test_gap

    config.multi_gpu = multi_gpu
    config.threads_per_gpu = threads_per_gpu
    config.use_external_memory_qdm = use_external_memory_qdm
    config.setup_cuda_mem = cuda_async_pool
    config.hpo_random_start = random_start
    config.hpo_single_model = hpo_single_model
    config.legacy_corr_filter = legacy_corr_filter

    if repeat is not None:
        config.repeat_training = repeat

    if skip_fshpo:
        config.hpo_do_feat_selection = False

    config.path_to_splits_file = path_to_splits_file
    if path_to_splits_file is not None:
        config.crossValidation = 'specific'
    config.path_to_support_features = path_to_support_features

    config.trace_decisions = trace_decisions
    config.plot_sample_forces = plot_sample_forces
    config.calc_sd = calc_sd

    config.select_samples = select_samples

    if force_lopo:
        config.crossValidation = 'LOPO'

    if random_split:
        #config.crossValidation = 'Random'
        config.prot_based_separation = False

    if skip_cv is not None:
        config.skip_cv = True

    if skip_hpo is not None:
        config.hyperOptimization = None

    if bayesianComplete:
        config.hyperOptimization = 'bayesianComplete'

    if overwrite_proc_n is not None:
        config.proc_n = overwrite_proc_n

    if verbosity_overwrite is not None:
        config.verbosity = verbosity_overwrite

    if feature_list_file is not None:
        config.feature_selection = 'pre_defined'
        config.feature_list_file = feature_list_file

    if forest_type is not None:
        config.forest_type = forest_type
        if forest_type == 'gradient_boost' or forest_type == 'xgboost':
            #config.impute_missing_values = True
            config.gpu_mode = config.multi_gpu > 0
            

    if config.multi_gpu > 1:
        #import dask
        #from dask_cuda import LocalCUDACluster
        #with LocalCUDACluster(n_workers=config.multi_gpu, threads_per_worker=config.proc_n) as cluster:
        #    pass
        config.gpu_mode = True
        cpu_per_worker = max([1, (config.proc_n//config.multi_gpu) - 2])
        config.scaling_config = ScalingConfig(num_workers=config.multi_gpu, use_gpu=True, resources_per_worker={"CPU": cpu_per_worker})

    if test_config_path is not None:
        test_config = util.Config(test_config_path)
    else:
        test_config = None

    numba_logger = logging.getLogger('numba')
    numba_logger.setLevel(logging.WARNING)
    fl_logger = logging.getLogger('filelock')
    fl_logger.setLevel(logging.WARNING)
    main_logger = logging.getLogger(__name__)

    time_stamp = str(datetime.now()).replace(' ','_')

    log_file = f'{config.outfolder}/main_log_{time_stamp}.log'
    logging.basicConfig(filename=log_file, encoding='utf-8', level=logging.DEBUG, format=util.LOG_FORMAT)

    config.logfile = log_file
    config.logger = main_logger

    return config, test_config

def generate_violins():
    config, _ = parse_arguments()
    featureAnalysis.plot_violins(config)

def feature_generator_main():
    config, test_config = parse_arguments()

    if (config.path_structural_feature_table is not None or config.path_expanded_feature_table is not None
            or config.overwrite):
        logging_level = 0
        if config.verbosity >= 4:
            logging_level = 20
        # Before the parsing: without a running cluster the feature table gets parsed serially
        ray_utils.ray_init(config, overwrite_logging_level = logging_level)
        featureGenerator.expand_structural_feature_table(config)

def variant_features_main():
    config, _ = parse_arguments()
    if config.path_to_variants_file is None:
        print('Error: variant_features needs the variant sequences: --variants=<file>')
        return
    variant_features.write_variant_table(config, config.path_to_model)

#@profile
def build_model_main(manual_args = None):
    config, test_config = parse_arguments(manual_args = manual_args)

    config.saveHyperParameter()

    logging_level = 0
    if config.verbosity >= 4:
        logging_level = 20

    ray_utils.ray_init(config, overwrite_logging_level = logging_level, total_memory_quantile = 0.74, num_gpus=config.multi_gpu)

    out_value = learn.learn(config)

    config.saveHyperParameter()
    return out_value

def predict_main(manual_args = None):
    config, test_config = parse_arguments(manual_args = manual_args)
    config.predict_mode = True
    ray_utils.ray_init(config, overwrite_logging_level = 0)
    score, y_true, y_pred, sample_id_list = learn.evaluate_dataset(config)
    return score, y_true, y_pred

#@profile
def build_lasso_main(manual_args = None):
    config, test_config = parse_arguments(manual_args = manual_args)

    logging_level = 0
    if config.verbosity >= 4:
        logging_level = 20

    ray_utils.ray_init(config, overwrite_logging_level = logging_level, total_memory_quantile = 0.74)

    modelfile = baseline.build_lasso(config)
    return modelfile

def predict_lasso_main(manual_args = None):
    config, test_config = parse_arguments(manual_args = manual_args)
    config.predict_mode = True
    ray_utils.ray_init(config, overwrite_logging_level = 0)
    score, y_true, y_pred, sample_id_list = baseline.predict_lasso(config)
    return score, y_true, y_pred

def prep_gemme():
    config: util.Config
    config, _ = parse_arguments()
    prepare_gemme(config)


def bench_msas():
    config, _ = parse_arguments()

    featureGenerator.msa_bench(config)


def generate_info():
    config: util.Config
    config, _ = parse_arguments()

    featureAnalysis.get_model_info(config)

def check_data():
    config: util.Config
    config, _ = parse_arguments()

    samples = featureGenerator.createTrainingSet(config, for_prediction=True)

    pos_to_sample_id = {pos: sample_id for sample_id, pos in samples.sample_pos_dict.items()}

    outfile = f"{config.outfolder}/{config.dataset_name}_structguy_feature_stats.tsv"
    outlines = ['Feature\tN\tMinimum\tMin Sample\tMaximum\tMax Sample\tMean\tVariance\tMedian']
    for feat_name in samples.feature_names:
        feat_pos = samples.feat_pos_dict[feat_name]

        column = np.asarray(samples.raw_feature_matrix[:, feat_pos], dtype=np.float64)
        valid_positions = np.flatnonzero(~np.isnan(column))
        values = column[valid_positions]

        n = len(values)
        if n == 0:
            outlines.append(f'{feat_name}\t0\tNA\tNA\tNA\tNA\tNA\tNA\tNA')
            continue

        min_val = values.min()
        max_val = values.max()
        u_ac, aac = pos_to_sample_id[valid_positions[np.argmin(values)]]
        min_sample_str = f'{u_ac}_{aac}'
        u_ac, aac = pos_to_sample_id[valid_positions[np.argmax(values)]]
        max_sample_str = f'{u_ac}_{aac}'

        mean_val = values.mean()
        variance_val = values.var()
        median_val = np.median(values)

        outlines.append(f'{feat_name}\t{n}\t{min_val}\t{min_sample_str}\t{max_val}\t{max_sample_str}\t{mean_val}\t{variance_val}\t{median_val}')

    with open(outfile, 'w') as f:
        f.write('\n'.join(outlines))

    config.logger.info(f'Wrote feature statistics to {outfile}')

#@profile
def main():

    start_time = time.time()
    possible_key_words = set([
        'generate_features',
        'build_model',
        'build_lasso',
        'predict',
        'predict_lasso',
        'info',
        'violins',
        'prep_gemme',
        'bench_msas',
        'check_data',
        'variant_features'
        ])

    if len(sys.argv) < 2:
        print(disclaimer)
        return

    key_word = sys.argv[1]

    if key_word not in possible_key_words:
        print(disclaimer)
        return

    if key_word == 'generate_features':
        feature_generator_main()

    if key_word == 'build_model':
        build_model_main()

    if key_word == 'build_lasso':
        build_lasso_main()

    if key_word == 'predict':
        predict_main()

    if key_word == 'predict_lasso':
        predict_lasso_main()

    if key_word == 'info':
        generate_info()

    if key_word == 'violins':
        generate_violins()

    if key_word == 'prep_gemme':
        prep_gemme()

    if key_word == 'bench_msas':
        bench_msas()

    if key_word == 'check_data':
        check_data()

    if key_word == 'variant_features':
        variant_features_main()

    print("--- %s seconds ---" % (time.time() - start_time))

if __name__ == "__main__":
    main()
