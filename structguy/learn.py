import json
import pickle
import re
import sys
import os
import time
import ray
import shap
import numpy

#from memory_profiler import profile

from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import RandomForestRegressor
try:
    from supertree import SuperTree
except ImportError:
    pass
from structman.base_utils.base_utils import pack

from structguy import featureAnalysis, featureGenerator, sampleSpace, trainForest
from structguy.featureSelection import filterCorrelatedFeats
from structguy.featureGenerator import load_data_for_pred
from structguy import hyperParameterOptimization as hpo
from structguy.results_analysis import Results, write_protein_wise_performances
from structguy.support_classes import CrossValidationSlice
from structguy.util import (
    Config, loadModel, storeModel, calc_protein_wise_corr, scatterplot, hexbinplot,
    printMean, radar, parse_multi_savs_table, combine_individual_effects, cat_shap_full_matrix,
    categorize_shap_from_xgb, protein_wise_scatter_plot
)
from structguy.consts import feature_categories

from xgboost import plot_tree, DMatrix, build_info, Booster
import xgboost as xgb
import matplotlib.pyplot as plt


def xgbFeatureImportances(bst, config):
    try:
        feat_importance_map = bst.get_score(importance_type='gain')
    except xgb._c_api.XGBoostError as err:
        print(f'Catched in xgbFeatureImportances {err=}')
        return {}

    feat_score_tuples = []
    for feature_name in feat_importance_map:
        score = feat_importance_map[feature_name]
        feat_score_tuples.append((feature_name, score))
    feat_score_tuples.sort(key=lambda x: x[1], reverse=True)

    for feature_name, score in feat_score_tuples:
        if score == 0.0:
            continue
        if score < config.print_scores_greater_than:
            continue
        config.logger.info(f"{feature_name}: {score}")
    return feat_importance_map

def calcFeatureImportances(booster_list, samples, cv_slice, config, print_them=False):
    forest = booster_list[0][0]
    try:
        feature_scores = forest.feature_importances_
    except AttributeError:
        config.logger.error(f'ERROR: forest was {forest} in calcFeatureImportances')
        return xgbFeatureImportances(forest,config)
    
    feat_score_tuples = []
    feature_importance_map = {}
    # print feature_names

    feature_type_importance = {}

    for pos, feature_name in enumerate(cv_slice.feature_names):
        # print feature_name,': ',feature_scores[pos]
        try:
            feature_importance_map[feature_name] = feature_scores[pos]
        except KeyError:
            config.logger.info(f"Some Error:\n{len(feature_scores)=}, {len(cv_slice.feature_names)=}, {len(cv_slice.features)=}")
            return feature_importance_map
        except IndexError:
            feature_importance_map[feature_name] = 0.0

        if print_them:
            feat_score_tuples.append((feature_name, feature_scores[pos]))

        score = feature_importance_map[feature_name]
        feature_type = samples.features[feature_name].group

        if feature_type not in feature_type_importance:
            feature_type_importance[feature_type] = 0.0
        feature_type_importance[feature_type] += score

    if print_them:
        feat_score_tuples.sort(key=lambda x: x[1], reverse=True)

        for feature_name, score in feat_score_tuples:
            if score == 0.0:
                continue
            if score < config.print_scores_greater_than:
                continue
            config.logger.info(f"{feature_name}: {score}")

        config.logger.info(f"Total feature importance by feature type: {feature_type_importance=}")

    return feature_importance_map


def save_feature_importances(outfile, feature_importance_map):
    lines = ["Feature\tImportance\n"]
    for feat_name in feature_importance_map:
        lines.append(f"{feat_name}\t{feature_importance_map[feat_name]}\n")

    f = open(outfile, "w")
    f.write("".join(lines))
    f.close()

#@profile
def learn(config: Config):
    crossValidation = config.crossValidation

    if config.verbosity >= 1:
        config.logger.info("================================ Start Learn ==============================================")
        config.logger.info(f'{sys.argv}')
        config.logger.info(f"Protein-based randomization: {config.prot_based_separation}")
        config.logger.info(f"add Protein mean values: {config.addBias}")
        config.logger.info(f"Cross Validation: {crossValidation}")
        config.logger.info(f"filter structural features: {config.filterStructuralFeatures}")
        config.logger.info(f"filter samples with no mapped structures: {config.structure_threshold}")
        config.logger.info(f"Clean type-2 circularity from training set: {config.remove_t2}")

        config.logger.info(f"{config.random_split=}")
        config.logger.info("===========================================================================================")
        if config.path_structural_feature_table is not None:
            config.logger.info(f"Using feature file: {config.path_structural_feature_table}")
            config.logger.info(f"Writing processed features to processed feature file: {config.path_structural_feature_table.rsplit('.', 1)[0]}_processed.tsv")
        elif config.path_to_processed_features_file is not None:
            config.logger.info(f"Using feature file: {config.path_to_processed_features_file}")
        config.logger.info(f"Writing output to: {config.outfolder}")
        config.logger.info(f'{build_info()=}')

    #trainForest.setup_memory_resources(config, 1.0, cuda_setup=config.setup_cuda_mem)

    t0 = time.time()
    samples: sampleSpace.SampleSpace = featureGenerator.createTrainingSet(config, stop_matrix_transformation=(config.path_to_support_features is not None))
    if config.path_to_support_features is not None:
        support_samples = featureGenerator.createTrainingSet(
            config,
            stop_matrix_transformation=True,
            other_features_path=config.path_to_support_features,
            filter_none_tv=True,
        )
        samples.fuse_samples(support_samples)

    t_0 = time.time()
    config.logger.info(f"Time for loading dataset: {t_0 - t0} {config.n_of_features=} {config.select_samples=}")

    feats_to_filter = set(filterCorrelatedFeats(config, samples.feat_corr_matrix, samples.feature_names, custom_tresh=0.97))

    if config.verbosity >= 4:
        config.logger.info(f'Feats_to_filter from initial correlation filter: {feats_to_filter}')

    samples.transform_matrix_dict(exclude_feats=feats_to_filter)

    feat_coverage_file = f"{config.outfolder}/prot_wise_feat_coverage.tsv"
    if not os.path.exists(feat_coverage_file) or config.overwrite:
        prot_wise_feature_coverage = samples.write_feature_coverage_matrix(feat_coverage_file, config)
        config.logger.info(f'Wrote prot-wise feature coverages to {feat_coverage_file}')

    if config.select_samples:
        samples.select_bad_prots(prot_wise_feature_coverage, config)
        
    if config.weighting == "geometric":
        samples.setGeometricDistanceMap(config)
        distance_map = ray.put(samples.geometric_distance_map)
    else:
        distance_map = None

    out_value = None
    samples_store_id = ray.put(pack(samples))

    raw_feature_matrix_store_id = ray.put((samples.feat_pos_dict, samples.features))
    
    if not config.skip_cv:

        if crossValidation == "LOPO":
            cross_val_obj = sampleSpace.LOPO(samples, config)
        elif crossValidation == "DataSAIL":
            cross_val_obj = sampleSpace.DataSAIL_cv(samples_store_id=samples_store_id, sampleSpace=samples, config=config)
        elif crossValidation == "specific":
            cross_val_obj = sampleSpace.Given_split(samples, config)
        else:
            cross_val_obj = sampleSpace.X_fold_cv(samples, config, crossValidation)

        cv_slice = cross_val_obj.getCurrentSlice()

        debug = config.debug_mode

        if config.cv_hpo:
            initial_training_input = cross_val_obj
        else:
            initial_training_input = cv_slice

        if config.verbosity >= 3:
            config.logger.info(f"Before initial model training: {config.cv_hpo=} {initial_training_input.slice_slices=}")

        if config.hyperOptimization == "bayesianComplete":
            forest, scores = trainForest.trainForest(
                config,
                initial_training_input,
                samples.feat_corr_matrix, samples.feature_names,
                raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                repeat=config.repeat_training,
                cv_repeat=config.cv_hpo,
                print_out=True,
                debug=debug,
                remote=False,
            )
            hpo.bayesianComplete(
                config,
                initial_training_input,
                scores,
                samples=samples,
                samples_store_id=samples_store_id,
                raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                distance_map=distance_map,
                debug=debug,
            )
        elif config.hyperOptimization == "threeDim":
            if config.multi_gpu > 0:
                gpu_share = config.multi_gpu
            else:
                gpu_share = None
            forest, (first_scores, scores) = trainForest.trainForest(
                config,
                initial_training_input,
                samples.feat_corr_matrix, samples.feature_names,
                raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                repeat=config.repeat_training,
                cv_repeat=config.cv_hpo,
                print_out=True,
                debug=debug,
                #remote=(config.multi_gpu >= len(initial_training_input.slices)),
                remote=(config.multi_gpu > 0),
                get_first_scores=True,
                gpu_share=gpu_share
            )
            hpo.threeDimHyperOptimization(
                config,
                initial_training_input,
                scores,
                first_scores,
                samples=samples,
                samples_store_id=samples_store_id,
                raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                distance_map=distance_map,
                debug=debug,
            )
        else:
            if debug:
                forest, scores = trainForest.trainForest(
                    config,
                    initial_training_input,
                    samples.feat_corr_matrix, samples.feature_names,
                    raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                    distance_map=distance_map,
                    repeat=config.repeat_training,
                    cv_repeat=config.cv_hpo,
                    print_out=True,
                    debug=debug,
                )
                scores.printOut()
            if config.verbosity >= 1:
                config.logger.info("Hyperparamter optimization skipped")

        lopo_scores = {}

        accum_y_pred = []
        accum_true_vals = []

        mses = []
        pearsons = []
        spears = []

        forests = {}

        append = False

        if samples_store_id is None:
            samples_store_id = ray.put(samples)

        for cv_counter in cross_val_obj.slices:
            cv_slice: CrossValidationSlice = cross_val_obj.slices[cv_counter]

            if config.verbosity >= 1:
                config.logger.info(f"{cv_counter=}, {len(cv_slice.train_targets)=}")
                config.logger.info(f"Testset length: {len(cv_slice.test_targets)}")

                cv_slice.printBalance(config)

            print_out = config.verbosity >= 2
            if config.multi_gpu > 0:
                gpu_share = config.multi_gpu
            else:
                gpu_share = None
            booster_list, scores = trainForest.trainForest(
                config,
                cv_slice,
                samples.feat_corr_matrix,
                samples.feature_names,
                raw_feature_matrix_store_id=raw_feature_matrix_store_id,
                distance_map=distance_map,
                repeat=config.repeat_training,
                print_out=print_out,
                debug=debug,
                remote=False,
                gpu_share=gpu_share
            )

            if booster_list is None:
                continue

            forests[cv_counter] = booster_list

            if config.crossValidation == "LOPO":
                lopo_scores[tuple(cv_counter)] = scores

            y_pred = trainForest.booster_list_process_and_predict(booster_list, cv_slice, samples)

            name_add = ""
            if config.random_split:
                name_add = "_random_split"
            elif config.penalize_train_test_gap:
                name_add = '_ptt'
            else:
                name_add = '_ot'

            modelfile = f"{config.outfolder}/StructGuy_trained_on_{config.dataset_name}{name_add}_slice_{cv_counter}.dump"

            storeModel(booster_list, cv_slice.feature_names, config, modelfile, samples.feat_stats, samples.features)

            mses.append((scores.mse, len(cv_slice.test_targets)))
            pearsons.append((scores.pearson_r, 1))
            spears.append(scores.corr)
            prot_wise_spearmans, mean_spearman, raw_corrs = calc_protein_wise_corr(
                cv_slice.test_targets,
                y_pred,
                cv_slice.test_sample_ids,
                stats.spearmanr,
            )

            if config.verbosity >= 1:
                config.logger.info(f"Prot-wise RHO: {mean_spearman}")
                config.logger.info(prot_wise_spearmans)
                if scores.mean_spear_repeat_std is not None:
                    config.logger.info(f'{scores.mean_spear_repeat_std=}')
                for prot_id, spear_ in raw_corrs:
                    if spear_ < 0.3:
                        config.logger.info(f"Low prot-wise rho: {prot_id} - {spear_}")


            for pred in y_pred:
                accum_y_pred.append(pred)
            for true_value in cv_slice.test_targets:
                accum_true_vals.append(true_value)

            if config.outfolder is not None:
                if config.produce_scatterplot and config.crossValidation == "LOPO":
                    base_name = f"{config.outfolder}/{config.dataset_name}"
                    scatterfile = "%s_%s.png" % (base_name, str(cv_counter))
                    hexbinfile = "%s_%s_hexbin.png" % (base_name, str(cv_counter))

                    scatterplot(
                        y_pred,
                        cv_slice.test_targets,
                        config.target_values,
                        scatterfile
                    )
                    hexbinplot(y_pred, cv_slice.test_targets, config.target_values, hexbinfile)

                writeOutput(config, y_pred, cv_slice, samples, append=append)
                if not append:  # Append is only False in the first loop iteration
                    append = True

        if config.verbosity >= 1:
            printMean(mses, "MSE")
            printMean(pearsons, "Pearson's correlation")
        if len(accum_y_pred) > 0:
            cum_spear, _ = stats.spearmanr(accum_y_pred, accum_true_vals)
        else:
            cum_spear = None
        if len(spears) > 0:
            mean_spear = sum(spears) / len(spears)
        else:
            mean_spear = None

        out_value = (cum_spear, mean_spear)


        if config.outfolder is not None and config.produce_scatterplot:
            base_name = f"{config.outfolder}/{config.dataset_name}"
            scatterfile = "%s.png" % (base_name)
            hexbinfile = "%s_hexbin.png" % (base_name)

            # scatterplot(y_pred,test_feature_matrix,feature_names,test_targets,target_values,0.5,observed_value_threshold,scatterfile,feature_highlight='Class')
            # middle_value = (max(accum_y_pred) + min(accum_y_pred))/2.
            if len(accum_y_pred) > 0:

                scatterplot(
                    accum_y_pred,
                    accum_true_vals,
                    config.target_values,
                    scatterfile,
                )
                hexbinplot(accum_y_pred, accum_true_vals, config.target_values, hexbinfile)
                if config.crossValidation == "LOPO":
                    labels = []
                    values = []
                    for lopo_id in lopo_scores:
                        pearson_r = lopo_scores[lopo_id].pearson_r
                        labels.append(str(lopo_id))
                        values.append(pearson_r)
                    title = "Pearson's correlation"
                    radarfile = "%s_radar.png" % (base_name)
                    radar(labels, values, title, radarfile)
    elif (
        config.feature_selection == "confusion"
        or config.feature_selection == "confusion_and_regu"
        or config.feature_selection == "sequential_confusion"
        or config.feature_selection == "threeStaged"
        or config.feature_selection == "sequential_confusion_and_regu"
        or config.feature_selection == "threeStaged_listranking"
    ):
        if crossValidation == "LOPO":
            cross_val_obj = sampleSpace.LOPO(samples, config)
        elif crossValidation == "DataSAIL":
            cross_val_obj = sampleSpace.DataSAIL_cv(samples_store_id=samples_store_id, sampleSpace=samples, config=config)
        elif crossValidation == "specific":
            cross_val_obj = sampleSpace.Given_split(samples, config)
        else:
            cross_val_obj = sampleSpace.X_fold_cv(samples, config)
    else:
        cross_val_obj = None

    if config.outfolder is not None and not config.skip_final_model:
        base_name = f"{config.outfolder}/{config.dataset_name}"
        name_add = ""
        if config.random_split:
            name_add = "_random_split"
        elif config.penalize_train_test_gap:
            name_add = '_ptt'
        else:
            name_add = '_ot'

        if config.ablation:
            name_add = f'{name_add}_ablated'
        if config.no_evo:
            name_add = f'{name_add}_no_evo'
        if getattr(config, 'no_interaction', False):
            name_add = f'{name_add}_no_interaction'

        modelfile = f"{config.outfolder}/StructGuy_trained_on_{config.dataset_name}{name_add}.dump"

        filtered_features_file = "%s_filtered_features.tsv" % (base_name)

        if samples_store_id is None:
            samples_store_id = ray.put(pack(samples))

        booster_list = buildFinalModel(
            samples,
            config,
            raw_feature_matrix_store_id,
            internal_cv=cross_val_obj,
            outfile=modelfile,
            filtered_features_file=filtered_features_file,
        )

        config.add_entry_to_project_file("path_trained_model", modelfile)

        if not config.skip_cv:
            cv_file = "%s_full_cv_forests.dump" % (base_name)
            storeCV(forests, config, cross_val_obj, cv_file)

    return out_value

def val_to_str(val):
    try:
        int_val = int(str(val))
        return str(int_val)
    except ValueError:
        pass
    if val is None:
        val_str = "None"
    else:
        if val < -10:
            prec = 1
        elif val < -1:
            prec = 2
        elif val < -0.1:
            prec = 3
        elif val < -0.01:
            prec = 4
        elif val < -0.001:
            prec = 5
        elif val < 0.0001:
            prec = 6
        elif val < 0.001:
            prec = 5
        elif val < 0.01:
            prec = 4
        elif val < 0.1:
            prec = 3
        elif val < 1:
            prec = 2
        else:
            prec = 1

        val_str = f"{val:.{prec}f}"
    return val_str

def evaluate_dataset(config: Config, preloaded_model=None):
    t0 = time.time()
    extern_feature_names_list: list[str]
    if preloaded_model is not None:
        booster_list, extern_feature_names_list, impute_map, model_config, feat_stats, extern_features = preloaded_model
    else:
        booster_list, extern_feature_names_list, impute_map, model_config, feat_stats, extern_features = loadModel(config.path_to_model)
    t1 = time.time()

    config.logger.info(f"Time for loading model: {t1 - t0} {config.path_to_model=}")

    if config.verbosity >= 4:
        config.logger.info(f"{feat_stats=}")

    model_filename = os.path.basename(config.path_to_model).split(".")[0]
    if model_filename.count("trained_on_") > 0:
        model_name = model_filename.split("trained_on_")[1]
    else:
        model_name = model_filename

    if config.verbosity >= 2:
        config.logger.info(f"{type(extern_feature_names_list)=} {extern_feature_names_list[:5]}\n...\n{extern_feature_names_list[-5:]}")

    if config.verbosity >= 5:
        config.logger.info(f'{extern_feature_names_list=}')

    samples, booster_specific_data = load_data_for_pred(config, impute_map, booster_list, extern_features)

    test_feature_matrix, test_targets, sample_id_list, feat_id_vec, cat_vec = booster_specific_data[0]

    if config.verbosity >= 3:
        feat_coverage_file = f"{config.outfolder}/prot_wise_feat_coverage.tsv"
        if not os.path.exists(feat_coverage_file) or config.overwrite:
            samples.write_feature_coverage_matrix(feat_coverage_file, config)
            config.logger.info(f'Wrote prot-wise feature coverages to {feat_coverage_file}')

    external_feat_pos_dict = dict(zip(extern_feature_names_list, range(len(extern_feature_names_list))))

    if config.verbosity >= 5:
        print(f'{feat_id_vec=}')
        print(f'{samples.feat_pos_dict['oh_Wildtype AA_I']=}')

        for pos, sample_id in enumerate(sample_id_list):
            feat_pos = external_feat_pos_dict['oh_Wildtype AA_I']
            print(f'{sample_id=} {feat_pos=} {test_feature_matrix[pos][feat_pos]=}')
            print(f'{samples.raw_feature_matrix[pos][samples.feat_pos_dict['oh_Wildtype AA_I']]=}')

    if len(test_feature_matrix) == 0:
        return None, None, None, None

    if config.verbosity >= 1:
        config.logger.info(f"Shape of the feature matrix: {len(test_feature_matrix)} {len(test_feature_matrix[0])}")

    """
    max_test_feat_len = 100_000

    if len(test_feature_matrix) > max_test_feat_len:
        nr_splits = len(test_feature_matrix) // max_test_feat_len
        if max_test_feat_len % max_test_feat_len != 0:
            nr_splits += 1
        split_size = (len(test_feature_matrix) // nr_splits) + 1
        total_y_pred = []
        for i in range(nr_splits):
            if config.verbosity >= 1:
                config.logger.info(f"Shape of the feature matrix split: {split_size=}")
            left = i * split_size
            right = (i+1) * split_size
            y_pred = forest.predict(test_feature_matrix[left:right])99
            total_y_pred += y_pred
        y_pred = total_y_pred
    else:
    """
    test_feat_mats: list[DMatrix] = []
    for booster_index, (_, extern_feature_names_list) in enumerate(booster_list):
        test_feature_matrix, test_targets, sample_id_list, feat_id_vec, cat_vec = booster_specific_data[booster_index]
        dtest_feature_matrix = DMatrix(
            numpy.array(test_feature_matrix),
            feature_types=cat_vec,
            enable_categorical=True,
            feature_names = extern_feature_names_list)
        test_feat_mats.append(dtest_feature_matrix)
    y_pred, y_std = trainForest.booster_list_predict(booster_list, test_feat_mats, get_std_vec=True)

    if config.path_to_multi_savs_table is not None:
        multi_savs = parse_multi_savs_table(config)

        effect_dict = {}
        mm_y_pred = []
        combined_y_pred = []
        combined_y_std = []
        mm_test_targets = []
        combined_test_targets = []
        mm_sample_id_list = []
        combined_sample_id_list = []
        new_sample_id_list = []
        new_y_pred = []
        new_y_std = []
        new_test_targets = []
        for pos, sample_id in enumerate(sample_id_list):
            pred_value = y_pred[pos]
            effect_dict[sample_id] = pred_value
            true_value = test_targets[pos]

            pred_std = y_std[pos]

            if true_value is not None:
                combined_test_targets.append(true_value)
                combined_sample_id_list.append(sample_id)
                combined_y_pred.append(pred_value)
                
                new_test_targets.append(true_value)
                new_sample_id_list.append(sample_id)
                new_y_pred.append(pred_value)
                # The STD only for the samples that get a row: a single SAV without target (measured only within
                # multi SAVs) shifted all following STD values onto the wrong rows
                new_y_std.append(pred_std)
                combined_y_std.append(pred_std)
            elif config.target_values is None:
                new_sample_id_list.append(sample_id)
                new_y_pred.append(pred_value)
                new_y_std.append(pred_std)
                combined_sample_id_list.append(sample_id)
                combined_y_pred.append(pred_value)
                combined_y_std.append(pred_std)

        for prot_id, aacs, effect in multi_savs:
            individual_effect_preds = []
            for aac in aacs:
                individual_effect_preds.append(effect_dict[(prot_id, aac)])
            combined_effect = combine_individual_effects(individual_effect_preds)

            combined_test_targets.append(effect)
            combined_sample_id_list.append((prot_id, ":".join(aacs)))
            combined_y_pred.append(combined_effect)
            combined_y_std.append(None)

            mm_test_targets.append(effect)
            mm_sample_id_list.append((prot_id, ":".join(aacs)))
            mm_y_pred.append(combined_effect)

        test_targets = new_test_targets
        y_pred = new_y_pred
        y_std = new_y_std
        sample_id_list = new_sample_id_list

    else:
        mm_y_pred = None

    protein_info = {}
    protein_wise_results = {}
    for pos, sample_id in enumerate(sample_id_list):
        if config.target_values is not None:
            true_value = test_targets[pos]

            if true_value is None:
                config.logger.info(f"Ground truth is None for: {sample_id}")
                sys.exit()
        else:
            true_value = None

        pred_value = y_pred[pos]

        if pred_value is None:
            config.logger.info(f"Predicted value is None for: {sample_id}")

        prot_id, aac = sample_id

        if true_value is not None:
            if prot_id not in protein_info:
                protein_size = samples.get_feature_value(sample_id, "Protein Size")
                protein_info[prot_id] = [protein_size, 0]
            protein_info[prot_id][1] += 1

        if prot_id not in protein_wise_results:
            protein_wise_results[prot_id] = Results()

        protein_wise_results[prot_id].add_result(aac, true_value, pred_value)

    """
    if model_config.regression:
        int_targets = []
        for x in test_targets:
            if x == "Benign":
                int_targets.append(1)
            else:
                int_targets.append(0)
        total_roc_auc = roc_auc_score(int_targets, y_pred)
        prot_wise_roc_aucs, mean_roc_auc, _ = calc_protein_wise_corr(
            int_targets,
            y_pred,
            sample_id_list,
            roc_auc_score,
            mono_return_score_function=True,
        )
        if config.verbosity >= 1:
            config.logger.info(f"Total roc_auc: {total_roc_auc}")
            config.logger.info(f"Prot-wise mean roc_auc: {mean_roc_auc}")

        header = "Protein ID\tSAV\tPredicted effect value\n"
        lines = [header]
        if mm_y_pred is None:
            combined_sample_id_list = sample_id_list
            combined_y_pred = y_pred
            combined_test_targets = test_targets

        for pos, sample_id in enumerate(combined_sample_id_list):
            pred_value = combined_y_pred[pos]
            prot_id, aac = sample_id
            words = [prot_id, aac, str(pred_value)]

            line = "\t".join(words) + "\n"
            lines.append(line)

        predictions_file = f"{config.outfolder}/predictions_by_{model_name}.tsv"
        f = open(predictions_file, "w")
        f.write("".join(lines))
        f.close()

        # write_protein_wise_pearsons(f'{config.outfolder}/protein_wise_results.tsv', prot_wise_roc_aucs, protein_info)
        return mean_roc_auc, int_targets, y_pred
    """

    if config.target_values is not None:
        r2 = r2_score(test_targets, y_pred)
        mse = mean_squared_error(test_targets, y_pred)
        corr, p_value = stats.spearmanr(test_targets, y_pred)
    else:
        r2 = None
        mse = None
        corr = None
        p_value = None

    if config.verbosity >= 1:
        config.logger.info(f"R2-Score: {r2}")
        config.logger.info(f"MSE: {mse}")
        config.logger.info(f"Spearman correlation and p-value: {corr} {p_value}")

    if config.target_values is not None:
        prot_wise_spearmans, mean_spearman, _, err_corrs = calc_protein_wise_corr(test_targets, y_pred, sample_id_list, stats.spearmanr, y_std=y_std)
        prot_wise_pearsons, mean_pearson, _ = calc_protein_wise_corr(test_targets, y_pred, sample_id_list, stats.pearsonr)
    else:
        prot_wise_spearmans = None
        mean_spearman = None
        prot_wise_pearsons = None
        mean_pearson = None
        err_corrs = None

    if config.verbosity >= 1:
        config.logger.info(f"Number of samples: {len(sample_id_list)} {len(test_targets)} {len(y_pred)}")

        config.logger.info(f"Prot-wise mean pearson: {mean_pearson}")
        config.logger.info(f"Prot-wise mean spearman: {mean_spearman}")

    if mm_y_pred is not None:
        prot_wise_spearmans, mean_mm_spearman, _ = calc_protein_wise_corr(mm_test_targets, mm_y_pred, mm_sample_id_list, stats.spearmanr)
        prot_wise_pearsons, mean_pearson, _ = calc_protein_wise_corr(mm_test_targets, mm_y_pred, mm_sample_id_list, stats.pearsonr)

        if config.verbosity >= 1:
            config.logger.info(f"Number of samples: {len(mm_sample_id_list)} {len(mm_test_targets)} {len(mm_y_pred)}")

            config.logger.info(f"Prot-wise mean pearson for multi savs: {mean_pearson}")
            config.logger.info(f"Prot-wise mean spearman for multi savs: {mean_mm_spearman}")

        prot_wise_spearmans, mean_comb_spearman, _ = calc_protein_wise_corr(
            combined_test_targets,
            combined_y_pred,
            combined_sample_id_list,
            stats.spearmanr,
        )
        prot_wise_pearsons, mean_pearson, _ = calc_protein_wise_corr(
            combined_test_targets,
            combined_y_pred,
            combined_sample_id_list,
            stats.pearsonr,
        )

        if config.verbosity >= 1:
            config.logger.info(f"Number of samples: {len(combined_sample_id_list)} {len(combined_test_targets)} {len(combined_y_pred)}")

            config.logger.info(f"Prot-wise mean pearson for all variants: {mean_pearson}")
            config.logger.info(f"Prot-wise mean spearman for all variants: {mean_comb_spearman}")

    # Without target values (e.g. ClinVar labels via class_labels) there are no protein-wise results to write
    if config.target_values is not None and prot_wise_spearmans is not None:
        write_protein_wise_performances(
            f"{config.outfolder}/protein_wise_results.tsv",
            prot_wise_spearmans,
            protein_info,
            err_corrs
        )

    if config.trace_decisions:
        for booster_index, (booster, extern_feature_names_list) in enumerate(booster_list):
            
            dtest_feature_matrix = test_feat_mats[booster_index]
            explanation = booster.predict(dtest_feature_matrix, pred_contribs=True)
            shap_expl = shap.Explanation(explanation[:,:-1], data = test_feature_matrix, feature_names=extern_feature_names_list)
            
            ax = shap.plots.beeswarm(shap_expl, show=False, max_display= 30)
            plt.subplots_adjust(left=0.5, right=0.9)
            plt.savefig(f"{config.outfolder}/beeswarm.png")
            plt.clf()

            cat_expl = cat_shap_full_matrix(explanation, extern_feature_names_list)

            cat_shap_expl = shap.Explanation(cat_expl[:,:-1], feature_names=feature_categories)
            ax = shap.plots.beeswarm(cat_shap_expl, show=False, max_display = len(feature_categories))
            plt.subplots_adjust(left=0.5, right=0.9)
            plt.savefig(f"{config.outfolder}/cat_beeswarm.png")
            plt.clf()

            # config.logger.info(explanation[0])

            # for pos, shap_val in enumerate(explanation[0][:-1]):
            #    config.logger.info(f'{shap_val=} {extern_feature_names_list[pos]}')

            # cat_exp, cat_shaps = categorize_shap_from_xgb(explanation[0][:-1], extern_feature_names_list)

            # shap.plots.force(explanation[0][-1], cat_shaps, matplotlib=True, show=False, feature_names=feature_categories)
            # shap.plots.force(explanation[0], matplotlib=True, show=False, feature_names=extern_feature_names_list)
            # plt.savefig(f"{config.outfolder}/force_plot.png")

            joined_sample_ids = [x[0] + x[1] for x in sample_id_list]
            config.logger.info(f"{len(joined_sample_ids)=} {len(y_pred)=} {len(test_feature_matrix[0])=} {len(extern_feature_names_list)=}")

            # plt.figure(figsize=(120, 80))
            # plot_tree(forest, num_trees = 2)
            # plt.savefig('xgb_viz.png')

            # """
        


        if config.plot_trees:
            st = SuperTree(forest, test_feature_matrix, y_pred, extern_feature_names_list, joined_sample_ids)
            # st.show_tree(2)

            super_tree_folder = f"{config.outfolder}/supertrees"
            if not os.path.isdir(super_tree_folder):
                os.makedirs(super_tree_folder)
            tree_id = 0
            
            for tree in forest:
                outfile = f"{super_tree_folder}/super_tree_{tree_id}.html"
                st.save_html(which_tree=tree_id, filename=outfile)
                tree_id += 1

            
            # config.logger.info(tree_df)

            feat_tree_map = {}
            
            tree_df = forest.trees_to_dataframe()

            tree_id_vec = tree_df["Tree"]
            feat_name_vec = tree_df["Feature"]

            for pos, tree_id in enumerate(tree_id_vec):
                feat_name = feat_name_vec[pos]
                if feat_name not in feat_tree_map:
                    feat_tree_map[feat_name] = set()
                feat_tree_map[feat_name].add(tree_id)

            for feat_name in feat_tree_map:
                config.logger.info(f"{feat_name} {feat_tree_map[feat_name]}")


        # st.save_html()
        # """
    else:
        explanation = None

    if mm_y_pred is None or config.trace_decisions:
        combined_sample_id_list = sample_id_list
        combined_y_pred = y_pred
        combined_test_targets = test_targets
        combined_y_std = y_std

    # number_of_displayed_features = 20
    header = "Protein ID\tSAV\tPredicted effect value\tTree STD"

    # for i in range(number_of_displayed_features):
    #    header += f"\tFeature {i+1}"
    for i in range(len(feature_categories)):
        # header += f"\tFeature category {i+1}\tImpact sum\tMean impact\tMax impact feature"
        header += f"\tFeature category {i + 1}\tShap value\tTop feature of category {i + 1}"
    header += "\n"
    lines = [header]

    if config.target_values is not None:
        eval_header = "Protein ID\tSAV\tPredicted effect value\tTrue value"
        for i in range(len(feature_categories)):
            eval_header += f"\tFeature category {i + 1}\tShap value\tTop feature of category {i + 1}\tFeature Shap value\tFeat value"
        eval_header += "\n"
        eval_lines = [eval_header]

        full_eval_header = "Protein ID\tSAV\tPredicted effect value\tTrue value"
        for feat_name in extern_feature_names_list:
            full_eval_header += f'\t{feat_name}'
        full_eval_header += "\n"
        full_eval_lines = [full_eval_header]

    if config.plot_sample_forces:
        force_plot_folder = f"{config.outfolder}/force_plots"
        if not os.path.isdir(force_plot_folder):
            os.makedirs(force_plot_folder)

    

    for pos, sample_id in enumerate(combined_sample_id_list):
        pred_value = combined_y_pred[pos]
        prot_id, aac = sample_id

        words = [prot_id, aac, str(pred_value), str(combined_y_std[pos])]

        if config.target_values is not None:
            # Protein ID, SAV and prediction: the eval headers have no Tree STD column
            eval_words = words[:3]
            eval_words.append(str(combined_test_targets[pos]))
            full_eval_words = eval_words[:]

        if explanation is not None:
            #print(f'{sample_id} {pos=} {len(explanation[pos][:-1])=} {len(extern_feature_names_list)=}')
            cat_exp, cat_shaps = categorize_shap_from_xgb(explanation[pos][:-1], extern_feature_names_list)
            if config.plot_sample_forces:
                modified_feat_labels = []
                cat_shaps = []
                for cat_pos, shap_val, (max_feat_shap, max_feat, feat_pos) in cat_exp:
                    if max_feat is not None:
                        feat_cat = feature_categories[cat_pos]
                        if feat_pos is not None:
                            val = test_feature_matrix[pos][feat_pos]
                            val_str = val_to_str(val)
                            
                        else:
                            val_str = "None"

                        perc_shap = (100*max_feat_shap)/shap_val

                        feat_st = feat_stats[max_feat]
                        mean_val = feat_st[2]
                        mean_val_str = val_to_str(mean_val)

                        modified_feat_labels.append(f"{feat_cat}\n{max_feat}\nshap={max_feat_shap:.3f} ({perc_shap:.1f}%)\nval={val_str} (mean={mean_val_str})")
                    else:
                        modified_feat_labels.append('None')
                    cat_shaps.append(shap_val)

                shap.plots.force(explanation[pos][-1], numpy.array(cat_shaps), matplotlib=True, show=False, feature_names=modified_feat_labels, figsize=(28,5))
                plt.savefig(f"{force_plot_folder}/{prot_id}_{aac}_cat_force_plot.png")
                shap.plots.force(explanation[pos][-1], explanation[pos][:-1], matplotlib=True, show=False, feature_names=extern_feature_names_list)
                plt.savefig(f"{force_plot_folder}/{prot_id}_{aac}_force_plot.png")
                plt.clf()

            for cat_pos, shap_val, (max_feat_shap, max_feat, feat_pos) in cat_exp:
                feat_cat = feature_categories[cat_pos]
                if shap_val < 0:
                    words.append(f"{feat_cat} features skews prediction towards functional consequence")
                else:
                    words.append(f"{feat_cat} features skews prediction towards wiltype-like effect")
                words.append(str(shap_val))

                if feat_pos is not None:
                    val = test_feature_matrix[pos][feat_pos]
                else:
                    val = None
                words.append(f"{max_feat} (shap={max_feat_shap}, {val=})")

                if config.target_values is not None:
                    eval_words.append(str(feat_cat))
                    eval_words.append(str(shap_val))
                    eval_words.append(str(max_feat))
                    eval_words.append(str(max_feat_shap))
                    eval_words.append(str(val))

            for feat_pos, feat_name in enumerate(extern_feature_names_list):
                shap_val = explanation[pos][feat_pos]
                feat_val = test_feature_matrix[pos][feat_pos]
                if config.target_values is not None:
                    full_eval_words.append(f'{shap_val},{feat_val}')

        line = "\t".join(words) + "\n"
        lines.append(line)
        if config.target_values is not None:
            eval_line = "\t".join(eval_words) + "\n"
            eval_lines.append(eval_line)

            full_eval_line = "\t".join(full_eval_words) + "\n"
            full_eval_lines.append(full_eval_line)


    predictions_file = f"{config.outfolder}/predictions_by_{model_name}.tsv"
    f = open(predictions_file, "w")
    f.write("".join(lines))
    f.close()
    if config.target_values is not None:
        eval_predictions_file = f"{config.outfolder}/predictions_by_{model_name}_with_eval.tsv"
        f = open(eval_predictions_file, "w")
        f.write("".join(eval_lines))
        f.close()

        full_eval_predictions_file = f"{config.outfolder}/predictions_by_{model_name}_full_eval.tsv"
        f = open(full_eval_predictions_file, "w")
        f.write("".join(full_eval_lines))
        f.close()

    if config.produce_scatterplot and config.target_values is not None:
        scatterfile = f"{config.outfolder}/predicted_value_scatterplot.png"
        hexbinfile = f"{config.outfolder}/predicted_value_hexbinplot.png"

        scatterplot(
            y_pred,
            test_targets,
            config.target_values,
            scatterfile,
        )
        hexbinplot(y_pred, test_targets, config.target_values, hexbinfile)

        scatter_folder = f"{config.outfolder}/scatter_plots"
        if not os.path.isdir(scatter_folder):
            os.makedirs(scatter_folder)
        protein_wise_scatter_plot(test_targets, y_pred, combined_sample_id_list, scatter_folder, config.target_values)

    return mean_spearman, combined_test_targets, combined_y_pred, combined_sample_id_list



def refit_model(config: Config, preloaded_model=None):
    t0 = time.time()

    # Load existing model (like evaluate_dataset)
    if preloaded_model is not None:
        booster_list, extern_feature_names_list, impute_map, model_config, feat_stats, extern_features = preloaded_model
    else:
        booster_list, extern_feature_names_list, impute_map, model_config, feat_stats, extern_features = loadModel(config.path_to_model)
    t1 = time.time()
    config.logger.info(f"Time for loading model: {t1 - t0} {config.path_to_model=} {len(booster_list)=}")

    model_filename = os.path.basename(config.path_to_model).split(".")[0]
    if model_filename.count("trained_on_") > 0:
        model_name = model_filename.split("trained_on_")[1]
    else:
        model_name = model_filename

    # Load new dataset (like learn).  We always stop before the internal matrix
    # transformation so we can fuse support features first and then do a single
    # transform without excluding any features -- all of the loaded model's
    # features must remain available in the resulting raw_feature_matrix.
    samples: sampleSpace.SampleSpace = featureGenerator.createTrainingSet(config, stop_matrix_transformation=True)
    if config.path_to_support_features is not None:
        support_samples = featureGenerator.createTrainingSet(
            config,
            stop_matrix_transformation=True,
            other_features_path=config.path_to_support_features,
            filter_none_tv=True,
        )
        samples.fuse_samples(support_samples)

    t2 = time.time()
    config.logger.info(f"Time for loading dataset: {t2 - t1} {config.n_of_features=}")

    # No feature exclusions: we need every feature the loaded model was trained on.
    samples.transform_matrix_dict()

    # Warm-start each booster on the new dataset using xgb_model=booster.
    # Feature alignment is handled by get_test_data_for_feature_list, which maps
    # the new samples onto the exact feature list the booster expects and
    # re-encodes categorical variables to match the original model's encoding.
    refit_booster_list = []
    print(f'{len(booster_list)=}')
    for booster, feat_names in booster_list:
        train_feature_matrix, train_targets, sample_id_list, feat_id_vec, cat_vec = \
            samples.get_test_data_for_feature_list(feat_names, config, extern_features)

        # Extract residue position from each mutation identifier (e.g. "A123G" -> 123)
        # and build the eval set for early stopping out of two parts: the first 15%
        # of unique positions (position-ordered) plus another 15% drawn at random
        # from the remaining positions; the rest is used for training.
        positions = []
        for _, aac in sample_id_list:
            m = re.search(r'\d+', str(aac))
            positions.append(int(m.group()) if m else 0)

        sorted_unique_pos = sorted(set(positions))
        n_first_eval_pos = max(1, int(len(sorted_unique_pos) * 0.15))
        first_eval_positions = sorted_unique_pos[:n_first_eval_pos]
        remaining_positions = sorted_unique_pos[n_first_eval_pos:]

        n_random_eval_pos = min(len(remaining_positions), max(1, int(len(sorted_unique_pos) * 0.15)))
        if n_random_eval_pos > 0:
            random_eval_positions = numpy.random.choice(remaining_positions, size=n_random_eval_pos, replace=False)
        else:
            random_eval_positions = []

        eval_position_set = set(first_eval_positions) | set(random_eval_positions)

        # Build integer encoding of DMS IDs in the same way as
        # CrossValidationSlice.get_encoded_test_prot_vec so that
        # rho_eval_for_xgboost_cb can group samples by protein.
        dms_code_map = {}
        train_X, train_Y, train_codes = [], [], []
        eval_X, eval_Y, eval_codes = [], [], []
        for i, target in enumerate(train_targets):
            if target is None:
                continue
            dms_id, _ = sample_id_list[i]
            if dms_id not in dms_code_map:
                dms_code_map[dms_id] = len(dms_code_map)
            code = dms_code_map[dms_id]
            if positions[i] in eval_position_set:
                eval_X.append(train_feature_matrix[i])
                eval_Y.append(target)
                eval_codes.append(code)
            else:
                train_X.append(train_feature_matrix[i])
                train_Y.append(target)
                train_codes.append(code)

        if len(train_Y) == 0:
            config.logger.warning("refit_model: no training samples with target values; keeping original booster unchanged.")
            refit_booster_list.append((booster, feat_names))
            continue

        # Targets onto the scale of this booster's own predictions (per DMS: mean and std of the targets moved onto the
        # mean and std of the booster's predictions on the same samples). With the raw [0, 1] targets each refit also
        # learned a shift of scale, and early stopping ends it at a different point per refit, so the test predictions
        # of the five fold models were offset against each other: on the benchmark metric (the 5 test folds pooled per
        # fold type) the 1000-round refit fell below the model without refit on the contiguous folds. 8 ProteinGym
        # assays, pooled, contiguous / modulo / random: no refit 0.628 / 0.628 / 0.628, raw targets 0.518 / 0.621 /
        # 0.714, calibrated 0.636 / 0.656 / 0.751 (in_depth_analyses/proteingym_calibration/refit_pooled_prototype.py)
        all_X = numpy.array(train_X + eval_X)
        all_Y = numpy.array(train_Y + eval_Y, dtype=float)
        all_codes = numpy.array(train_codes + eval_codes)
        base_pred = booster.predict(DMatrix(all_X, feature_names=feat_names, feature_types=cat_vec,
                                            enable_categorical=True))
        for code in numpy.unique(all_codes):
            sel = all_codes == code
            y_std = all_Y[sel].std()
            if y_std > 0:
                all_Y[sel] = (all_Y[sel] - all_Y[sel].mean()) / y_std * base_pred[sel].std() + base_pred[sel].mean()
        n_train = len(train_Y)
        train_Y, eval_Y = list(all_Y[:n_train]), list(all_Y[n_train:])

        config.logger.info(
            f"refit_model: warm-starting booster on {len(train_Y)} train / {len(eval_Y)} eval samples, "
            f"{len(feat_names)} features, {len(first_eval_positions)} leading + {len(random_eval_positions)} "
            f"random eval positions out of {len(sorted_unique_pos)}"
        )

        dtrain = DMatrix(
            numpy.array(train_X),
            label=numpy.array(train_Y, dtype=float),
            feature_names=feat_names,
            feature_types=cat_vec,
            enable_categorical=True,
        )
        dtrain.encoded_prot_vec = numpy.array(train_codes)

        _bc = json.loads(booster.save_config())
        _tp = _bc["learner"]["gradient_booster"]["tree_train_param"]
        _lp = _bc["learner"]["learner_train_param"]
        xgb_params = {
            "tree_method": _tp.get("tree_method", "hist"),
            "device": "cuda",
            "objective": _lp.get("objective", "reg:squarederror"),
            "max_depth": int(_tp["max_depth"]),
            "reg_alpha": float(_tp["reg_alpha"]),
            "reg_lambda": float(_tp["reg_lambda"]),
            "colsample_bytree": float(_tp["colsample_bytree"]),
            "colsample_bylevel": float(_tp["colsample_bylevel"]),
            "colsample_bynode": float(_tp["colsample_bynode"]),
            "max_delta_step": float(_tp["max_delta_step"]),
            # gamma 0 and min_child_weight at most 5 instead of the trained values: the targets are scaled to [0, 1] and an
            # assay has a few hundred to a few thousand samples, so the trained gamma (4.5 in hp_for_ptt_xgb) blocked every
            # split on small assays and the refit only added constant leaves; early stopping and the revert guard below
            # keep the refit from overfitting (ProteinGym CV prototype, 10 assays: random split 0.533 -> 0.628,
            # contiguous 0.446 -> 0.461, mean of the per-fold Spearman;
            # in_depth_analyses/proteingym_calibration/refit_calibration_prototype.py)
            "gamma": 0.0,
            "learning_rate": float(_tp["learning_rate"]),
            "min_child_weight": min(5.0, float(_tp["min_child_weight"])),
            "subsample": float(_tp["subsample"]),
            "disable_default_eval_metric": True,
            "max_cat_to_onehot": int(_tp["max_cat_to_onehot"]),
            "max_cat_threshold": int(_tp["max_cat_threshold"]),
        }

        # at most 1000 rounds (early-stopping patience 20%): with the trained subsampling each tree is weak, and the ProteinGym
        # CV prototype gained up to 1000 rounds (10 assays, random / contiguous split: 200 rounds 0.629 / 0.461, 500 rounds
        # 0.689 / 0.481, 1000 rounds 0.716 / 0.491, mean of the per-fold Spearman); 3000 rounds gave 0.740 / 0.497 for 2.3
        # times the refit time
        num_of_rounds = 1000

        callbacks = []
        evals = []
        if len(eval_Y) > 0:
            deval = DMatrix(
                numpy.array(eval_X),
                label=numpy.array(eval_Y, dtype=float),
                feature_names=feat_names,
                feature_types=cat_vec,
                enable_categorical=True,
            )
            deval.encoded_prot_vec = numpy.array(eval_codes)
            evals = [(deval, "eval")]
            early_stopping_rounds = int(num_of_rounds*0.2)
            callbacks.append(xgb.callback.EarlyStopping(
                rounds=early_stopping_rounds,
                min_delta=1e-4,
                save_best=True,
                maximize=False,
                data_name="eval",
                metric_name="irho",
            ))

        # With warm-start XGBoost continues the epoch counter from the original
        # booster's round count, so best_iteration ends up as an absolute index.
        # Record the offset here so we can correct it after training.
        original_n_rounds = booster.num_boosted_rounds()

        refit_booster = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=num_of_rounds,
            xgb_model=booster,
            evals=evals,
            custom_metric=trainForest.rho_eval_for_xgboost_cb if evals else None,
            callbacks=callbacks,
            maximize=False,
            verbose_eval=False,
        )

        # Correct best_iteration from absolute to relative so it is comparable
        # to num_boost_round and meaningful to callers of the returned booster.
        raw_best = refit_booster.attr("best_iteration")
        if raw_best is not None:
            corrected_best = int(raw_best) - original_n_rounds
            refit_booster.set_attr(best_iteration=str(corrected_best))
            config.logger.info(
                f"refit_model: best_iteration corrected {raw_best} -> {corrected_best} "
                f"(original_n_rounds={original_n_rounds}, num_boost_round={num_of_rounds})"
            )

        # Compare original and refit booster on the eval set; keep whichever
        # achieves higher Spearman correlation so refitting never degrades the model.
        if len(eval_Y) > 0:
            eval_true = numpy.array(eval_Y, dtype=float)
            orig_rho, _ = stats.spearmanr(eval_true, booster.predict(deval))
            refit_rho, _ = stats.spearmanr(eval_true, refit_booster.predict(deval))
            config.logger.info(
                f"refit_model: original rho={orig_rho:.4f}, refit rho={refit_rho:.4f} on eval set"
            )
            print(
                f"refit_model: original rho={orig_rho:.4f}, refit rho={refit_rho:.4f} on eval set {refit_booster.best_iteration + 1=} {num_of_rounds=}"
            )
            if orig_rho > refit_rho:
                config.logger.info("refit_model: original booster performed better; reverting.")
                refit_booster_list.append((booster, feat_names))
            else:
                # The refit booster beat the original. Early stopping only told us how
                # many rounds to train for; the model it left us with was fit on the
                # 80% train split only. Do a final round of training on the full
                # dataset (train + eval) for exactly that many rounds so the kept
                # model benefits from all available data.
                best_num_rounds = refit_booster.best_iteration + 1
                dfull = DMatrix(
                    numpy.array(train_X + eval_X),
                    label=numpy.array(train_Y + eval_Y, dtype=float),
                    feature_names=feat_names,
                    feature_types=cat_vec,
                    enable_categorical=True,
                )
                config.logger.info(
                    f"refit_model: retraining on full dataset ({len(train_Y) + len(eval_Y)} samples) "
                    f"for {best_num_rounds} rounds (best_iteration from early stopping)"
                )
                print(
                    f"refit_model: retraining on full dataset ({len(train_Y) + len(eval_Y)} samples) "
                    f"for {best_num_rounds} rounds (best_iteration from early stopping)"
                )
                refit_booster = xgb.train(
                    xgb_params,
                    dfull,
                    num_boost_round=best_num_rounds,
                    xgb_model=booster,
                    verbose_eval=False,
                )
                refit_booster_list.append((refit_booster, feat_names))
        else:
            refit_booster_list.append((refit_booster, feat_names))

    t3 = time.time()
    config.logger.info(f"Time for refitting: {t3 - t2}")

    # Preserve the original feat_stats and extern_features since the feature set is unchanged.
    modelfile = f"{config.outfolder}/StructGuy_refit_on_{config.dataset_name}_from_{model_name}.dump"
    storeModel(refit_booster_list, extern_feature_names_list, config, modelfile, feat_stats, extern_features)
    config.add_entry_to_project_file("path_trained_model", modelfile)

    return refit_booster_list


def writeOutput(config, y_pred, cv_slice, sampleSpace, append=False):
    feature_names = cv_slice.feature_names

    long_feat_name_string = "\t".join(feature_names)

    header = f"Protein Identifier\tAmino Acid Change\tTarget value\tPredicted value\tError\t{long_feat_name_string}\n"
    if not append:
        outlines = [header]
    else:
        outlines = []

    color_map = {}
    for pos, sample_id in enumerate(cv_slice.test_sample_ids):
        u_ac, aac = sample_id
        target_value = cv_slice.test_targets[pos]
        aac_base = aac[:-1]
        if u_ac not in color_map:
            color_map[u_ac] = {}
        if aac_base not in color_map[u_ac]:
            color_map[u_ac][aac_base] = []

        predicted_value = y_pred[pos]
        error = abs(target_value - predicted_value)

        color_map[u_ac][aac_base].append(error)

        feature_vector = []
        for feature_name in feature_names:
            feat = sampleSpace.features[feature_name]
            feature_value = sampleSpace.get_feature_value(sample_id, feature_name)
            feature_vector.append(feat.string_convert(feature_value))

        outlines.append(
            "%s\t%s\t%s\t%s\t%s\t%s\n"
            % (
                u_ac,
                aac,
                str(target_value),
                str(y_pred[pos]),
                str(error),
                "\t".join(feature_vector),
            )
        )
    outfile = f"{config.outfolder}/{config.dataset_name}_stratified_predictions.tsv"
    if not append:
        f = open(outfile, "w")
    else:
        f = open(outfile, "a")
    f.write("".join(outlines))
    f.close()


def storeCV(forests, config, cross_val_obj, cv_file):
    with open(cv_file, "wb") as output:
        pickle.dump((forests, cross_val_obj, config), output, pickle.HIGHEST_PROTOCOL)
    if config.verbosity >= 1:
        config.logger.info("\n============\nStored full CV results in %s\n============\n" % cv_file)


def loadCV(fn):
    with open(fn, "rb") as inp:
        forests, cross_val_object, config = pickle.load(inp)
    if config.verbosity >= 1:
        config.logger.info("\n============\nLoaded full CV from %s\n============\n" % fn)
    return forests, cross_val_object, config


def buildFinalModel(samples, config, raw_feature_matrix_store_id, internal_cv=None, outfile=None, filtered_features_file=None):
    # Some feature selection strategies require an internal cross validation-like slicing
    # An example is the confusion-based feature section

    cross_val_obj: sampleSpace.FullSlice = sampleSpace.FullSlice(samples, config, internal_cv=internal_cv)

    full_slice: CrossValidationSlice = cross_val_obj.slices[0]

    if config.verbosity >= 1:
        full_slice.printBalance(config)

    print_out = config.verbosity >= 1
    if config.multi_gpu > 0:
        gpu_share = config.multi_gpu
    else:
        gpu_share = None

    booster_list: list[tuple[Booster, list[str]]]
    booster_list, _ = trainForest.trainForest(
        config,
        full_slice,
        samples.feat_corr_matrix,
        samples.feature_names,
        raw_feature_matrix_store_id=raw_feature_matrix_store_id,
        print_out=print_out,
        skip_scoring=True,
        gpu_share=gpu_share
    )

    if config.verbosity >= 1:
        config.logger.info(f'{len(booster_list)=}')
        config.logger.info("Full Slice Info after training:")
        full_slice.printBalance(config)

    feat_importance_map = calcFeatureImportances(booster_list, samples, full_slice, config, print_them=print_out)

    if outfile is not None:
        storeModel(booster_list, full_slice.feature_names, config, outfile, samples.feat_stats, samples.features)

    if filtered_features_file is not None:
        save_feature_importances(filtered_features_file, feat_importance_map)

    return booster_list
