"""StructureDCA-like features: sparse Potts models of the stacked alignments, couplings only between interacting positions.

After StructureDCA (Tsishyn et al. 2026, https://github.com/3BioCompBio/StructureDCA): fields h_i and couplings J_ij
are fitted by pseudo-likelihood DCA on an alignment, with couplings restricted to a contact graph C. A substitution
i: a -> b at the wildtype sequence s is scored by the weighted energy difference of their Eq. 4 and 6:

    dE = e_i(b) - e_i(a),  e_i(x) = -w_i h_i(x) - sum_{j in C(i)} w_ij J_ij(x, s_j)      (dE > 0: deleterious)

Like the PSIC features, each weight scheme has a wildtype, a mutant and a difference feature: the wildtype and mutant
values are the log probabilities log P_i(x | s) = -e_i(x) - log sum_y exp(-e_i(y)) over the 20 AAs, conditional on the
rest of the wildtype sequence, and log P_i(a | s) - log P_i(b | s) = dE.

Differences to StructureDCA:
- C comes from StructMAn's interacting_positions.tsv instead of a distance cut-off: the hop 1 partners, symmetrized
  (hop1) and without the interactions weaker than config.sdca_min_strength, and the positions at most 2 (hop2) or 3
  (hop3) steps apart in that graph.
- The weights are applied after fitting, so one fit per alignment and graph gives all weight schemes:
  w_i: one = 1, rsa = 1 - surface_value, scrsa = 1 - sidechain_surface_value, hyd = sc hydrophobic long presence
  (a fraction over the structures);
  w_ij: one = 1, mean = (w_i + w_j) / 2 (StructureDCA[RSA] for rsa-mean), str = s_ij / (s_ij + s0) with the
  interaction strength s_ij.
- Couplings across homomer interfaces are part of the graph: StructMAn folds a contact of the residues i and j of two
  chains of the same entity onto i - j.

Tried without a gain on ProteinGym (Nov 2026) and removed: a binding site weight (rsasite, for ligand, metal, DNA and
RNA contacts) and parts of dJ (over buried, exposed and binding site partners, per shell of the hop2 and hop3 graphs).
Also the site weights hyd2 = hyd^2 and deg = d / (d + 16) with d = sc long degree (with mean only), the best of a
zero-shot screen of site weights by partial Spearman: the model used hyd2-mean in place of hyd, without a gain.
And the pair weights of both positions with unweighted dh, rsaprod = rsa_i rsa_j and strhyd = str_ij hyd_i hyd_j,
the best of a screen of pair weights (neighbor-only weights, centrality and sequence separation added nothing there):
the model used them heavily next to the others, without a gain (ProteinGym 0.5431 vs 0.5432).
"""
import hashlib
import os
import traceback

import numpy as np
import ray

from structguy import util

GRAPHS = {'hop1': 1, 'hop2': 2, 'hop3': 3}
SITE_WEIGHTS = ('one', 'rsa', 'scrsa', 'hyd')
PAIR_WEIGHTS = ('one', 'mean', 'str')
STANDARD_AAS = 'ACDEFGHIKLMNPQRSTVWY'
# The structural feature table columns the site weights come from
RSA_FEATURE = 'surface_value'
SC_RSA_FEATURE = 'sidechain_surface_value'
HYDROPHOBIC_FEATURE = 'sc hydrophobic long presence'
# Alignments with fewer sequences (query included) are not fitted
MIN_MSA_DEPTH = 10
# Sequences below this identity to the query are dropped from the fit. StructureDCA's default 0.25 for the gpw
# alignments (none to 0.3 make no difference there); 0.2 for the structural alignment, whose structural homologs are
# often below: the best of none, 0.15 to 0.3 for the unweighted dE on ProteinGym and the Goldstandard (Nov 2026,
# +0.018 and +0.011 mean Spearman over none).
MIN_SEQID = {'gpw_close': 0.25, 'gpw_distant': 0.25, 'structural': 0.2}
# Fits with StructureDCA's default minimum identity have no settings tag in their cache name
DEFAULT_MIN_SEQID = 0.25


def feature_name(graph: str, weights: str, db: str, aa: str | None = None) -> str:
    """aa: None for the difference, 'wildtype AA' or 'mutant AA' for the log probabilities."""
    if aa is None:
        return f'SDCA {graph} {weights} MSA {db}'
    return f'SDCA {graph} {weights} {aa} MSA {db}'


def weight_schemes() -> list[str]:
    # one-mean is one-one: the mean of unit site weights
    return [f'{w_i}-{w_ij}' for w_i in SITE_WEIGHTS for w_ij in PAIR_WEIGHTS if (w_i, w_ij) != ('one', 'mean')]


def feature_names(db: str) -> list[tuple[str, bool]]:
    """The features of an alignment and whether they are mutation specific."""
    names = []
    for graph in GRAPHS:
        names.append((feature_name(graph, 'dh', db), True))
        names.append((feature_name(graph, 'dJ', db), True))
        for scheme in weight_schemes():
            names.append((feature_name(graph, scheme, db, 'wildtype AA'), False))
            names.append((feature_name(graph, scheme, db, 'mutant AA'), True))
            names.append((feature_name(graph, scheme, db), True))
    return names


def parse_interacting_positions(path: str) -> dict[str, dict[int, list[tuple[int, int, float]]]]:
    """Per protein and position (1-based): the ranked partners (position, hop, strength) of StructMAn's table."""
    partners: dict[str, dict[int, list[tuple[int, int, float]]]] = {}
    with open(path) as f:
        header = f.readline().rstrip('\n').split('\t')
        col = {name: header.index(name) for name in ('Primary Protein ID', 'Position', 'Interacting Positions', 'Hops', 'Strengths')}
        for line in f:
            words = line.rstrip('\n').split('\t')
            if len(words) < len(header):
                continue
            positions = words[col['Interacting Positions']]
            if positions in ('-', ''):
                continue
            hops = words[col['Hops']].split(',')
            strengths = words[col['Strengths']].split(',')
            pos_partners = [
                (int(partner[1:]), int(hop), float(strength))
                for partner, hop, strength in zip(positions.split(','), hops, strengths)
            ]
            prot_id = words[col['Primary Protein ID']]
            partners.setdefault(prot_id, {})[int(words[col['Position']])] = pos_partners
    return partners


def contact_graph(L: int, pos_partners: dict[int, list[tuple[int, int, float]]], max_hop: int,
                  min_strength: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
    """The symmetric contact matrix of the positions at most max_hop steps apart in the hop-1 graph and their
    strengths.

    The hop-1 graph has the hop 1 partners of the table, symmetrized, with the larger strength of both directions,
    without the edges weaker than min_strength (StructMAn's strength: contact area in A^2 plus a bonus per interaction).
    StructMAn cuts its lists after a number of partners, which leaves the further hops incomplete: they are taken
    from the hop-1 graph instead, with StructMAn's strength of the weakest edge on the strongest shortest path.
    Returns the matrices (0-based) and the number of partners outside the sequence, which were dropped.
    """
    contacts = np.zeros((L, L), dtype=np.bool_)
    strength = np.zeros((L, L), dtype=np.float32)
    n_out_of_range = 0
    for pos, partners in pos_partners.items():
        i = pos - 1
        for partner_pos, hop, s in partners:
            if hop != 1:
                continue
            j = partner_pos - 1
            if not (0 <= i < L and 0 <= j < L):
                n_out_of_range += 1
                continue
            if i == j:
                continue
            contacts[i, j] = contacts[j, i] = True
            strength[i, j] = strength[j, i] = max(strength[i, j], s)
    weak = contacts & (strength < min_strength)
    contacts[weak] = False
    strength[weak] = 0.0
    if max_hop == 1:
        return contacts, strength, n_out_of_range

    edges = strength.copy()
    neighbors = [np.flatnonzero(contacts[i]) for i in range(L)]
    for source in range(L):
        frontier = {int(j): float(edges[source, j]) for j in neighbors[source]}
        visited = set(frontier) | {source}
        for _ in range(2, max_hop + 1):
            next_frontier: dict[int, float] = {}
            for u, s_u in frontier.items():
                for v in neighbors[u]:
                    v = int(v)
                    if v in visited:
                        continue
                    s = min(s_u, float(edges[u, v]))
                    if s > next_frontier.get(v, -np.inf):
                        next_frontier[v] = s
            visited.update(next_frontier)
            for v, s in next_frontier.items():
                contacts[source, v] = True
                strength[source, v] = s
            frontier = next_frontier
    return contacts, strength, n_out_of_range


def structural_values(samples, prot_id: str, aacs: list[str], L: int, feat_names) -> dict[str, np.ndarray]:
    """Per structural feature, its value at each position from any sample there, NaN where missing (no sample, no
    structure, feature not in the table)."""
    pos_samples = {}
    for aac in aacs:
        pos_samples.setdefault(int(aac[1:-1]) - 1, (prot_id, aac))
    positions = [pos for pos in pos_samples if 0 <= pos < L]
    sample_ids = [pos_samples[pos] for pos in positions]
    values = {}
    for feat_name in feat_names:
        values[feat_name] = np.full(L, np.nan, dtype=np.float32)
        if feat_name not in samples.feat_pos_dict:
            continue
        for pos, value in zip(positions, samples.get_feature_value_vector(sample_ids, feat_name)):
            if value is not None:
                values[feat_name][pos] = float(value)
    return values


def position_weights(samples, prot_id: str, aacs: list[str], L: int) -> dict[str, np.ndarray]:
    """The site weights w_i per scheme (SITE_WEIGHTS), from the structural features of any sample at each position.

    Positions without a value get the site weight 1, the unweighted value.
    """
    values = structural_values(samples, prot_id, aacs, L, (RSA_FEATURE, SC_RSA_FEATURE, HYDROPHOBIC_FEATURE))
    # StructMAn's relative accessibilities are not capped at 1
    weights = {
        'one': np.ones(L, dtype=np.float32),
        'rsa': np.nan_to_num(1.0 - np.clip(values[RSA_FEATURE], 0.0, 1.0), nan=1.0),
        'scrsa': np.nan_to_num(1.0 - np.clip(values[SC_RSA_FEATURE], 0.0, 1.0), nan=1.0),
        'hyd': np.nan_to_num(values[HYDROPHOBIC_FEATURE], nan=1.0),
    }
    return {name: weight.astype(np.float32) for name, weight in weights.items()}


def substitution_energies(dca, i: int, wt_aa: str) -> tuple[np.ndarray, np.ndarray] | None:
    """dh (20) and dJ (20, L) of wt_aa -> each standard AA at position i (0-based), as dca.eval_mutation_hJarr.

    None if wt_aa is not the AA of the alignment query at i.
    """
    from structuredca.sequence import AminoAcid

    seq_ids = dca.target_sequence_int
    if not (0 <= i < len(seq_ids)) or AminoAcid.ONE_2_ID.get(wt_aa) != seq_ids[i]:
        return None
    wt_id = seq_ids[i]
    aa_ids = [AminoAcid.ONE_2_ID[aa] for aa in STANDARD_AAS]
    dh = dca.h[i, wt_id] - dca.h[i, aa_ids]
    dJ = np.zeros((len(STANDARD_AAS), len(seq_ids)), dtype=np.float32)
    for j in np.flatnonzero(dca.contacts[i]):
        j = int(j)
        couplings = dca.J[i, j][:, seq_ids[j]]
        dJ[:, j] = couplings[wt_id] - couplings[aa_ids]
    return dh, dJ


def log_probabilities(dE: np.ndarray) -> np.ndarray:
    """log P(x) with P(x) proportional to exp(-dE(x))."""
    neg = -dE
    top = neg.max()
    return neg - (top + np.log(np.exp(neg - top).sum()))


def delta_energy_features(dca, aacs: list[str], site_weights: dict[str, np.ndarray], strength: np.ndarray,
                          s0: float, graph: str, db: str) -> dict[str, list[tuple[float, str]]]:
    """Per substitution, dh, dJ and of all weight schemes the wildtype and mutant log probabilities and dE, as
    (value, feature name) like seqfg.fill_prot_mut_map."""
    pair_strength = strength / (strength + s0)
    aa_index = {aa: k for k, aa in enumerate(STANDARD_AAS)}
    pos_aacs: dict[int, list[str]] = {}
    for aac in aacs:
        pos_aacs.setdefault(int(aac[1:-1]) - 1, []).append(aac)

    features: dict[str, list[tuple[float, str]]] = {}
    for i, pos_subs in pos_aacs.items():
        wt_aa = pos_subs[0][0]
        energies = substitution_energies(dca, i, wt_aa)
        if energies is None:
            # Wildtype AA or position not matching the query of the alignment
            continue
        dh, dJ = energies
        scheme_values = {}
        for scheme in weight_schemes():
            w_i_name, w_ij_name = scheme.split('-')
            w = site_weights[w_i_name]
            if w_ij_name == 'one':
                dE = w[i] * dh + dJ.sum(axis=1)
            elif w_ij_name == 'mean':
                dE = w[i] * dh + dJ @ ((w[i] + w) / 2.0)
            else:
                dE = w[i] * dh + dJ @ pair_strength[i]
            scheme_values[scheme] = (dE, log_probabilities(dE))
        for aac in pos_subs:
            mut = aa_index.get(aac[-1])
            if aac[0] != wt_aa or mut is None:
                continue
            values = [(float(dh[mut]), feature_name(graph, 'dh', db)), (float(dJ[mut].sum()), feature_name(graph, 'dJ', db))]
            for scheme, (dE, log_p) in scheme_values.items():
                values.append((float(log_p[aa_index[wt_aa]]), feature_name(graph, scheme, db, 'wildtype AA')))
                values.append((float(log_p[mut]), feature_name(graph, scheme, db, 'mutant AA')))
                values.append((float(dE[mut]), feature_name(graph, scheme, db)))
            features[aac] = values
    return features


def contacts_hash(contacts: np.ndarray) -> str:
    return hashlib.sha1(np.packbits(contacts).tobytes()).hexdigest()[:12]


def fit_cache_path(msa_path: str, graph: str, contacts: np.ndarray, min_seqid: float | None) -> str:
    """The cache of a fit, by contact graph and minimum identity: a fit with other settings is not read."""
    tag = '' if min_seqid == DEFAULT_MIN_SEQID else f'_minid{min_seqid}'
    return f'{msa_path[:-len(".fasta")]}.sdca_{graph}_{contacts_hash(contacts)}{tag}.npz'


def fit_dca(msa_path: str, db: str, graph: str, contacts: np.ndarray, num_threads: int, overwrite: bool):
    """The DCA model of the alignment and contact graph, read from the cache next to the alignment if it was fitted
    with the same contacts."""
    from structuredca.dca_model import DCAModel
    from structuredca.utils import Logger

    logger = Logger(verbose=False, disable_warnings=True, disable_solver_logs=True)
    dca = DCAModel(
        msa_path=msa_path,
        name=os.path.basename(msa_path)[:-len('.fasta')],
        contacts=contacts.copy(),
        wh=np.ones(len(contacts), dtype=np.float32),
        wJ=np.ones(contacts.shape, dtype=np.float32),
        lambda_h=1.0,
        lambda_J=1.0,
        lambda_asymptotic=0.001,
        exclude_gaps=True,
        min_seqid=MIN_SEQID.get(db),
        weights_seqid=0.8,
        contacts_gap_cutoff=None,
        theta_regularization=0.1,
        count_target_sequence=True,
        num_threads=num_threads,
        use_sparse_J=True,
        logger=logger,
    )
    cache_path = fit_cache_path(msa_path, graph, contacts, MIN_SEQID.get(db))
    if os.path.isfile(cache_path) and not overwrite:
        dca.read_coeff(cache_path, logger=logger)
        return dca
    # Fits of earlier contact graphs (another StructMAn run) or settings
    stem = os.path.basename(msa_path)[:-len('.fasta')]
    folder = os.path.dirname(msa_path)
    for fn in os.listdir(folder):
        if fn.startswith(f'{stem}.sdca_{graph}_') and fn.endswith('.npz'):
            os.remove(f'{folder}/{fn}')
    dca.init_dca()
    dca.write_coeff(cache_path)
    return dca


def msa_depth(msa_path: str) -> int:
    with open(msa_path) as f:
        return sum(1 for line in f if line.startswith('>'))


def msa_occupancy(msa_path: str) -> tuple[int, np.ndarray | None]:
    """The number of sequences of an alignment and its residues (non-gaps) per column, None if the rows differ in
    length."""
    seqs: list[list[str]] = []
    with open(msa_path) as f:
        for line in f:
            if line.startswith('>'):
                seqs.append([])
            elif seqs:
                seqs[-1].append(line.strip())
    rows = [''.join(seq) for seq in seqs]
    if not rows or len({len(row) for row in rows}) > 1:
        return len(rows), None
    columns = np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1)
    return len(rows), (columns != ord('-')).sum(0)


def fit_cost(depth: int, occupancy: np.ndarray | None, contacts: np.ndarray) -> float:
    """The work of a pseudo-likelihood gradient: per position, its residues in the alignment times its couplings
    (gap positions are skipped). Predicts the fit times of the Goldstandard alignments with Spearman 0.91; the
    number of iterations varies about threefold on top."""
    degree = contacts.sum(1)
    if occupancy is None or len(occupancy) != len(degree):
        return float(depth * degree.sum())
    return float(occupancy @ degree)


@ray.remote
def para_sdca(prot_id: str, msa_path: str, db: str, graph: str, contacts: np.ndarray, strength: np.ndarray,
              site_weights: dict[str, np.ndarray], aacs: list[str], num_threads: int,
              config) -> tuple[str, dict[str, list[tuple[float, str]]]]:
    """Fits the DCA model of an alignment and contact graph and returns the features of the substitutions."""
    util.reset_logger_for_remotes(config)
    try:
        dca = fit_dca(msa_path, db, graph, contacts, num_threads, config.overwrite)
        return prot_id, delta_energy_features(dca, aacs, site_weights, strength, config.sdca_strength_s0, graph, db)
    except Exception:
        config.logger.warning(f'StructureDCA failed for {prot_id} {db} {graph}:\n{traceback.format_exc()}')
        return prot_id, {}


def submit_sdca_jobs(config, samples, prot_mut_map: dict[str, list[str]], msa_file) -> list:
    """Starts a para_sdca task per protein, alignment and contact graph with interacting positions.

    msa_file(prot_id, db) gives the path of the stacked alignment. The fits are submitted from the largest down, and
    a fit gets threads in proportion to its share of the total work (sdca_num_threads to sdca_max_threads), so the
    largest alignments do not form a long tail at the end. Returns the ray refs, each resolving to
    (prot_id, {aac: [(value, feature name)]}).
    """
    if not config.sdca_features:
        return []
    if config.path_interacting_positions_table is None or not os.path.isfile(config.path_interacting_positions_table):
        config.logger.warning(f'No StructMAn interacting positions table (Path_to_structman_interacting_positions_file in the project file): no StructureDCA features')
        return []

    interacting_positions = parse_interacting_positions(config.path_interacting_positions_table)
    jobs = []
    n_no_partners = 0
    for prot_id, aacs in prot_mut_map.items():
        if prot_id not in interacting_positions:
            n_no_partners += 1
            continue
        seq = samples.sequence_map[prot_id][0]
        L = len(seq)
        graphs = {}
        for graph, max_hop in GRAPHS.items():
            contacts, strength, n_out_of_range = contact_graph(L, interacting_positions[prot_id], max_hop,
                                                               config.sdca_min_strength)
            if n_out_of_range > 0 and max_hop == 1:
                config.logger.warning(f'StructureDCA: {n_out_of_range} interacting positions of {prot_id} outside its sequence (length {L})')
            if contacts.any():
                graphs[graph] = (contacts, strength)
        site_weights = position_weights(samples, prot_id, aacs, L)
        for db in config.msa_dbs:
            msa_path = msa_file(prot_id, db)
            if not os.path.isfile(msa_path):
                continue
            depth, occupancy = msa_occupancy(msa_path)
            if depth < MIN_MSA_DEPTH:
                if config.verbosity >= 3:
                    config.logger.info(f'No StructureDCA features for {prot_id} {db}: {depth} sequences in {msa_path}')
                continue
            for graph, (contacts, strength) in graphs.items():
                cached = os.path.isfile(fit_cache_path(msa_path, graph, contacts, MIN_SEQID.get(db))) and not config.overwrite
                cost = 0.0 if cached else fit_cost(depth, occupancy, contacts)
                jobs.append((cost, prot_id, msa_path, db, graph, contacts, strength, site_weights, aacs))

    # Threads in proportion to the share of the work, so that no fit takes much longer than all of them on all CPUs
    node_cpus = [node['Resources'].get('CPU', 0) for node in ray.nodes() if node['Alive']]
    total_cpus = sum(node_cpus)
    max_threads = int(max(1, min(config.sdca_max_threads, max(node_cpus, default=1))))
    total_cost = sum(job[0] for job in jobs)
    jobs.sort(key=lambda job: -job[0])
    config_store = ray.put(config)
    refs = []
    n_cached = 0
    for cost, prot_id, msa_path, db, graph, contacts, strength, site_weights, aacs in jobs:
        if cost == 0.0:
            num_threads = 1
            n_cached += 1
        else:
            num_threads = int(np.clip(np.ceil(cost / total_cost * total_cpus), min(config.sdca_num_threads, max_threads), max_threads))
        refs.append(para_sdca.options(num_cpus=num_threads).remote(
            prot_id, msa_path, db, graph, contacts, strength, site_weights, aacs, num_threads, config_store
        ))
    config.logger.info(f'StructureDCA: {len(refs)} fits ({n_cached} cached) on {total_cpus:.0f} CPUs, {n_no_partners} proteins without interacting positions')
    return refs
