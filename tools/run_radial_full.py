"""PPO on the whole RADIal dataset with AdaRadar's split, compared with AdaRadar at equal rates on every cube.

DATA. The split of AdaRadar and FFTRadNet: 88 training, 4 validation and 4 test recordings, every labelled frame. The label
index follows the producer's table, camera included (radar_sim/radial_compression_dataset.parse_events).

METHOD. Codec, actor, critic, 21 commands, twelve rounds and start are those of the earlier policy. Different: rho may fall to .03 while q
stays in 4..7, the prices cover the whole rate range, and the budget rule prunes instead of lowering q
(radar_sim/radial_full_learning.py). The decoder lowers the power of the retained cells by the quantization noise above a small
allowance, which costs no bit (radar_sim/radial_full_codec.py). Nothing from the receiver of the compressed cube enters the
encoder.

EQUAL RATES. On every cube AdaRadar codes first, at its released settings. Its complete accounted rate on that cube is then
the budget of our methods on the same cube. ``ppo_coded`` repeats this at the lower rate AdaRadar's integers would need with
an adaptive entropy coder like ours. ``uniform`` gives every tile one rho and one q under the same budgets; its q per
budget is chosen on VALIDATION. It shows what the policy adds.

STAGES. ``train`` learns on TRAIN, chooses the checkpoint and the uniform q on VALIDATION and reports VALIDATION. It cannot read
a test cube. If the package holds the checkpoints of a finished training (candidates.pt), it learns nothing and repeats only
the choice and the report. ``test`` takes the frozen choice from its own package and opens the four test recordings once.

python -B tools/run_radial_full.py --stage count|check|train|test --dataset-root ... --reference-root ... --split-audit ... --out ...
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_sim import radial_full_codec as full
from radar_sim import radial_full_learning as learning
from radar_sim.radial_compression_dataset import CHIP_BYTES


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


O = sibling('run_radial_official_test')  # the scoring receiver, both networks, AdaRadar and its feedback, as in the paper
T, sweep, V20, V18, V17, V13 = O.T, O.sweep, O.V20, O.V18, O.V17, O.V13
common, data, codec, cap, adaradar, fftradnet = O.common, O.data, O.codec, O.cap, O.adaradar, O.fftradnet
PACKAGE = Path(__file__).resolve().parent/'radial_full_gpu'
CANDIDATES = PACKAGE/'candidates.pt'  # actor weights of a finished training by name, arm_<a>_update_<u>
O.PACKAGE = T.PACKAGE = sweep.PACKAGE = V20.PACKAGE = V18.PACKAGE = V17.PACKAGE = PACKAGE
REVISION = 'full.1.2.0-adaradar-split-prune-before-q-equal-rates-excess-noise-decoder'
SEED, PPO_SEED = V17.SEED, T.PPO_SEED
VALIDATION = ('RECORD@2020-11-21_14.25.06', 'RECORD@2020-11-22_12.11.49', 'RECORD@2020-11-22_12.28.47', 'RECORD@2020-11-22_12.49.56')
TEST = O.OFFICIAL
CUBES = dict(train=12220, validation=1481, test=1386)
RATIOS = (50, 25, 12.57, 8, 4, 2)  # AdaRadar's released pruning parameters, ascending rate
POINTS = tuple(zip(('0p46', '0p82', '1p45', '2p11', '3p63', '4p73'), RATIOS))
ADARADAR_NAME = {ratio: f'adaradar_r{sweep.tag(ratio).rstrip("0").rstrip("p")}_s{O.ADARADAR_BITS}' for ratio in RATIOS}
UNIFORM_Q = (4, 5, 6, 7)
ACCOUNTING = 'tile codec of the paper: adaptive code length plus all side information'
WORKERS = 3


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def inventory(dataset, assignment):
    """Metadata only: every recording of the split is present with its frozen number of usable cubes, and the camera took part in the synchronization."""
    roles = pd.read_csv(assignment).set_index('recording').role
    known = pd.read_csv(PACKAGE/'RECORDING_COUNTS_FULL.csv').set_index('recording').cubes
    table = dataset.recording_audit[['recording', 'synchronized_frames', 'usable_label_indexed_frames']].rename(columns={'usable_label_indexed_frames': 'usable_cubes'})
    table = table.assign(role=table.recording.map(roles).fillna('UNASSIGNED'), frozen_cubes=table.recording.map(known).fillna(-1).astype(int), camera=table.recording.map(lambda name: 'camera' in dataset.events.get(name, {})))
    wrong = table.loc[table.usable_cubes.ne(table.frozen_cubes)].recording.tolist()
    by_role = table.groupby('role').usable_cubes.sum().astype(int).to_dict()
    scan = dict(recordings=len(table), cubes_by_role=by_role, changed_recordings=wrong, missing_recordings=sorted(set(roles.index)-set(table.recording)), without_camera_times=table.loc[~table.camera].recording.tolist(),
                contradictory_frames=int(dataset.audit.reason.eq('contradictory_annotation').sum()), synchronization_tolerance_us=data.TOLERANCE_US, ADC_bodies_read=False)
    scan['matches_frozen_split'] = by_role == CUBES and not wrong and not scan['missing_recordings'] and not scan['without_camera_times']
    return table, scan


def build(dataset, assignment, device, stage):
    """``train`` never receives a test row; ``test`` receives no training row beyond the one the runtime needs."""
    frames = V17.partition.assign_frozen_partitions(dataset, assignment, bounded=stage != 'test')
    rows = {role: frame.assign(role=role) for role, frame in zip(V17.partition.ROLES, frames)}
    if stage == 'test':
        rows.update(train=rows['train'].iloc[:1], validation=rows['validation'].iloc[:1])
    elif len(rows['test']):
        raise PermissionError('A test row reached the training stage.')
    runtime = sweep.build_runtime(dataset, assignment, device, rows=rows)
    runtime.codec = full.FullPhysics(dataset.reference_root, device=runtime.device, engineering=runtime.engineering)
    runtime.alpha = O.frozen_alphas()['ca']['a1']
    if learning.GATE != tuple(V13.LABEL_GATE):
        raise AssertionError('The training label gate differs from the scoring gate.')
    learning.index_labels(runtime)
    return runtime


def seed_of(row):
    """The dither and fill of a cube depend only on its name, as in every PPO run."""
    return PPO_SEED+zlib.crc32(row.record_name.encode()) % 2**31


def read_ahead(row):
    """Bring the four byte ranges of a cube into the page cache; the loader then does not wait for the disk."""
    for channel in range(4):
        with open(row[f'chip{channel}_path'], 'rb') as stream:
            stream.seek(int(row[f'chip{channel}_offset']))
            stream.read(CHIP_BYTES)


def upcoming(rows, pool, ahead=4):
    """Iterate rows while the next few are read ahead."""
    for i in range(len(rows)):
        if i == 0:
            for j in range(min(ahead, len(rows))):
                pool.submit(read_ahead, rows.iloc[j])
        elif i+ahead < len(rows):
            pool.submit(read_ahead, rows.iloc[i+ahead])
        yield rows.iloc[i]


# ---------------------------------------------------------------------------
# Scoring: every method on one cube, at AdaRadar's own rates on that cube
# ---------------------------------------------------------------------------
def load_policy(folder, frozen, device):
    path = Path(folder)/frozen['checkpoint']
    if common.sha(path) != frozen['checkpoint_sha256']:
        raise ValueError('The frozen policy changed.')
    fitted = torch.load(Path(folder)/frozen['normalizer'], map_location=device, weights_only=True)
    actor = learning.DeltaPolicy(len(fitted['names']), device)
    actor.load_state_dict(torch.load(path, map_location=device, weights_only=True)['actor'])
    return actor.eval(), fitted


def own_scored(tags):
    """AdaRadar's network sees the original, AdaRadar and our methods."""
    names = {'original', *ADARADAR_NAME.values(), f'adaradar_adaptive_official_s{O.ADARADAR_BITS}', f'adaradar_adaptive_own_s{O.ADARADAR_BITS}'}
    return names | {f'{method}_{tag}' for method in ('ppo', 'uniform') for tag in tags}


class Scorer:
    """The fixed plan of one evaluation. AdaRadar codes a cube first; its rates on that cube are our budgets."""

    def __init__(self, runtime, alphas, actor, fitted, uniform_q, feedback, zero_filled):
        self.runtime, self.alphas, self.actor, self.fitted, self.uniform_q, self.zero_filled = runtime, alphas, actor, fitted, uniform_q, zero_filled
        self.stats = common.read_json(PACKAGE/V17.FFTRADNET_FILES['config'])['dataset']['statistics']
        self.feedback = {name: V18.AdaptiveRate(V18.ADAPTIVE_SETTINGS) for name in ('official', 'own')} if feedback else {}

    @torch.no_grad()
    def cube(self, row, perception, records, label_log):
        runtime, alphas = self.runtime, self.alphas
        case = learning.Case(runtime, row, seed_of(row))
        cube, original, bins = case.cube, case.original, case.bins
        original_os = V17.receivers.cyclic_os_cfar(original['detector']['power'])
        energy = original['spectrum'].abs().square().sum()
        perception.start(row, original)
        perception.add_finetuned('original', original)

        def finish(name, decoded, accounted, received, network=True, **notes):
            record = V13.score(runtime, row, name, cube, original, decoded, accounted, alphas['ca'], bins, case.label_count, label_log, received)
            method_os = V17.receivers.cyclic_os_cfar(received['detector']['power'])
            for key, alpha in alphas['os'].items():
                record.update({f'os_{key}_{k}': v for k, v in codec.detection_metrics(original_os, method_os, alpha, V13.MARGIN_DB).items()})
            record.update(bpcs_kt=record['bpcs'], bpcs_learned=math.nan, learned_chosen=0., codec_ms=math.nan, encode_ms=math.nan, decode_ms=math.nan, entropy_model_ms=math.nan,
                          spectrum_nmse=float((received['spectrum']-original['spectrum']).abs().square().sum()/energy), **notes)
            if network:
                perception.add(name, received)
            records.append(record)
            return record

        def finish_adaradar(name, spectrum, bits, ratio):
            record = finish(name, cube, bits, runtime.receive_spectrum(spectrum), adaradar_comp_ratio=ratio, bpcs_nonzero_only=bits['total_nonzero_only']/cube.numel(), index_bpcs=bits['index_bits']/cube.numel(),
                            bpcs_coded=O.recoded_rate(original['spectrum'], ratio, self.stats))
            record['nmse'] = math.nan  # AdaRadar codes the windowed spectrum, not the cube; compare spectrum_nmse
            return record['bpcs'], record['bpcs_coded']

        budgets, coded, code = {}, {}, (O.ADARADAR_BITS, self.stats['input_mean'], self.stats['input_std'])
        for tag, ratio in POINTS:
            spectrum, bits = adaradar.compress(original['spectrum'], ratio, *code)
            budgets[tag], coded['coded_'+tag] = finish_adaradar(ADARADAR_NAME[ratio], spectrum, bits, ratio)
        for name, controller in self.feedback.items():
            spectrum, bits, ratio = controller.code(row, original['spectrum'], self.stats, perception if name == 'official' else perception.finetuned[O.OWN])
            budgets['fb_'+name], _ = finish_adaradar(f'adaradar_adaptive_{name}_s{O.ADARADAR_BITS}', spectrum, bits, ratio)
        budgets.update(coded)  # the rates AdaRadar's integers would need with our kind of entropy coder

        def finish_ours(name, rho, q, budget, decoder_filter=None, **notes):
            decoded, meta = runtime.codec.encode(case.source, rho, q, decoder_filter)
            if float(meta['bpcs']) > budget+1e-9:
                raise AssertionError(f'{name} exceeds its budget on {row.record_name}.')
            bits = dict(total=int(math.ceil(float(meta['realized_bits'])-1e-6)), accounting=ACCOUNTING, closed_loop_iterations=0)
            finish(name, decoded, bits, runtime.receive(decoded), budget_bpcs=budget, mean_rho=float(rho.mean()), rho_std=float(rho.std()), mean_q=float(q.mean()), q_std=float(q.std()), **notes)

        table = case.table()
        for tag, a in zip(budgets, learning.allocate(self.actor, self.fitted, table, case.features, list(budgets.values()))):
            finish_ours(f'ppo_{tag}', a['rho'], a['q'], a['budget'], price=a['price'], policy_rho=a['policy_rho'])
            if tag in dict(POINTS):  # the same bits decoded as published, without power matching of the retained cells
                finish_ours(f'ppo_unmatched_{tag}', a['rho'], a['q'], a['budget'], 'none', network=False, price=a['price'], policy_rho=a['policy_rho'])
        tags = [tag for tag, _ in POINTS]
        limit = case.features.new_tensor([budgets[tag] for tag in tags])
        q = limit.new_tensor([float(self.uniform_q[tag]) for tag in tags])[:, None].expand(-1, learning.TILES)
        rho, _ = learning.scale_to_budget(table, torch.ones_like(q), q, limit)
        for i, tag in enumerate(tags):
            finish_ours(f'uniform_{tag}', rho[i], q[i], budgets[tag])
        if self.zero_filled:
            decoded, bits = V13.run_method(runtime, dict(kind='legacy_dct'), cube, original, alphas['ca']['a1'], 0)
            finish('zero_filled', decoded, bits, runtime.receive(decoded))
        return records


def evaluate(runtime, rows, scorer, log):
    """All cubes of one worker. Returns the records, the label log and the per-frame network counts."""
    net, _ = fftradnet.load(PACKAGE/V17.FFTRADNET_FILES['model'], PACKAGE/V17.FFTRADNET_FILES['config'], PACKAGE/O.WEIGHTS, runtime.device)
    tags = [tag for tag, _ in POINTS]+['fb_'+name for name in scorer.feedback]
    perception = O.Perception(runtime, net, own_scored(tags))
    records, labels = [], []
    with ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(upcoming(rows, pool)):
            scorer.cube(row, perception, records, labels)
            perception.frames[-1]['record_name'] = row.record_name
            if (i+1) % 25 == 0 or i+1 == len(rows):
                log(f'{i+1}/{len(rows)} cubes')
    return records, labels, perception.frames


def matched_table(frame, observed):
    """One row per method and rate, and the paired difference of our methods to AdaRadar on the same cubes."""
    scores = lambda g: dict(bpcs=g.bpcs.mean(), bpcs_coded=g.bpcs_coded.mean() if 'bpcs_coded' in g else math.nan, labels=100*(1-g.labels_lost.sum()/max(g.labels_detected_original.sum(), 1)), labels_lost=int(g.labels_lost.sum()), labels_detected=int(g.labels_detected_original.sum()),
                            robust=100*(1-g.a1_lost_robust.sum()/max(g.a1_original_robust.sum(), 1)), false=g.a1_new_robust.mean(), rd=g.rd_rmse_db.mean(), spectrum_nmse=g.spectrum_nmse.mean(), score_change_db=g.a1_score_change_db_mean.mean(),
                            robust_os=100*(1-g.os_a1_lost_robust.sum()/max(g.os_a1_original_robust.sum(), 1)), false_os=g.os_a1_new_robust.mean())
    seen = observed.loc[observed.subset.eq('all')].set_index('method')
    rows = []
    for tag, ratio in POINTS:
        for system, method in (('PPO', f'ppo_{tag}'), ('Uniform', f'uniform_{tag}'), ('AdaRadar', ADARADAR_NAME[ratio])):
            row = dict(point=tag, system=system, method=method, **scores(frame.loc[frame.method.eq(method)]))
            for suffix, label in (('', 'official'), ('@adaradar_weights', 'own')):
                if method+suffix in seen.index:
                    row.update({f'{key}_{label}': 100*seen.loc[method+suffix, key] for key in ('mAP', 'mAR', 'F1')})
            rows.append(row)
        g = frame.loc[frame.method.eq(f'ppo_unmatched_{tag}')]
        if len(g):
            rows.append(dict(point=tag, system='PPO without power matching', method=f'ppo_unmatched_{tag}', **scores(g)))
        g = frame.loc[frame.method.eq(f'ppo_coded_{tag}')]
        if len(g):
            row = dict(point=tag, system='PPO at the entropy-coded rate', method=f'ppo_coded_{tag}', **scores(g))
            if f'ppo_coded_{tag}' in seen.index:
                row.update({f'{key}_official': 100*seen.loc[f'ppo_coded_{tag}', key] for key in ('mAP', 'mAR', 'F1')})
            rows.append(row)
    for name in ('official', 'own'):
        for system, method in (('PPO', f'ppo_fb_{name}'), ('AdaRadar', f'adaradar_adaptive_{name}_s{O.ADARADAR_BITS}')):
            g = frame.loc[frame.method.eq(method)]
            if len(g):
                row = dict(point='feedback_'+name, system=system, method=method, **scores(g))
                for suffix, label in (('', 'official'), ('@adaradar_weights', 'own')):
                    if method+suffix in seen.index:
                        row.update({f'{key}_{label}': 100*seen.loc[method+suffix, key] for key in ('mAP', 'mAR', 'F1')})
                rows.append(row)
    return pd.DataFrame(rows)


def paired_intervals(frame, frames, draws=2000):
    """95 % intervals of PPO minus AdaRadar and PPO minus Uniform at equal rates, resampling recordings, and the sign in every recording."""
    rng, rows = np.random.default_rng(SEED), []
    recordings = sorted(frame.scene_name.unique())
    draw = rng.integers(0, len(recordings), (draws, len(recordings)))
    counted = [f for f in frames if f['labelled']]
    pairs = [(tag, f'ppo_{tag}', other, name) for tag, ratio in POINTS for name, other in (('AdaRadar', ADARADAR_NAME[ratio]), ('Uniform', f'uniform_{tag}'))]
    pairs += [(tag, f'ppo_coded_{tag}', ADARADAR_NAME[ratio], 'AdaRadar, entropy coded') for tag, ratio in POINTS if frame.method.eq(f'ppo_coded_{tag}').any()]
    pairs += [(f'feedback_{n}', f'ppo_fb_{n}', f'adaradar_adaptive_{n}_s{O.ADARADAR_BITS}', 'AdaRadar') for n in ('official', 'own') if frame.method.eq(f'ppo_fb_{n}').any()]
    share = lambda top, bottom: lambda s: 100*(1-s[top]/np.maximum(s[bottom], 1))
    mean = lambda key: lambda s: s[key]/s['cubes']
    statistics = dict(labels=share('labels_lost', 'labels_detected_original'), robust=share('a1_lost_robust', 'a1_original_robust'), false=mean('a1_new_robust'), rd=mean('rd_rmse_db'), spectrum_nmse=mean('spectrum_nmse'))
    columns = ['labels_lost', 'labels_detected_original', 'a1_lost_robust', 'a1_original_robust', 'a1_new_robust', 'rd_rmse_db', 'spectrum_nmse']
    sums = {m: g.groupby('scene_name')[columns].sum().assign(cubes=g.groupby('scene_name').size()).reindex(recordings) for m, g in frame.groupby('method')}
    total = lambda table, index: {c: table[c].to_numpy(float)[index].sum(-1) for c in table.columns}
    everything = np.arange(len(recordings))
    f1 = lambda counts: np.array([fftradnet.metrics_from_counts(c)['F1'] for c in counts])*100
    for tag, ours, other, name in pairs:
        for key, value in statistics.items():
            difference = lambda index: value(total(sums[ours], index))-value(total(sums[other], index))
            each = np.array([float(difference(np.array([i]))) for i in everything])
            spread = difference(draw)
            rows.append(dict(point=tag, against=name, score=key, difference=float(difference(everything)), low=float(np.percentile(spread, 2.5)), high=float(np.percentile(spread, 97.5)), per_recording=json.dumps([round(float(x), 3) for x in each])))
        for suffix, label in (('', 'F1_official'), ('@adaradar_weights', 'F1_own')):
            if counted and ours+suffix in counted[0]['counts'] and other+suffix in counted[0]['counts']:
                per = {m: np.stack([np.sum([f['counts'][m+suffix] for f in counted if f['scene_name'] == r], axis=0) for r in recordings]) for m in (ours, other)}
                each = f1(per[ours])-f1(per[other])
                spread = f1(per[ours][draw].sum(1))-f1(per[other][draw].sum(1))
                rows.append(dict(point=tag, against=name, score=label, difference=float(f1(per[ours].sum(0)[None])[0]-f1(per[other].sum(0)[None])[0]), low=float(np.percentile(spread, 2.5)), high=float(np.percentile(spread, 97.5)),
                                 per_recording=json.dumps([round(float(x), 2) for x in each])))
    return pd.DataFrame(rows)


def write_evaluation(folder, records, labels, frames):
    """The tables of one evaluation, from the merged results of all workers."""
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame['learned_chosen'] = frame.learned_chosen.astype(float)
    frame.to_csv(folder/'RESULTS_BY_CUBE.csv', index=False)
    pd.DataFrame(labels).to_csv(folder/'LABELS.csv', index=False)
    V17.summarize(frame).to_csv(folder/'SUMMARY.csv', index=False)
    V17.write_report(folder/'RECORDING_CI.json', V17.recording_bootstrap(frame))
    perception = object.__new__(O.Perception)
    perception.frames = frames
    observed, _ = perception.report(folder)
    counted = [f for f in frames if f['labelled']]
    names = list(counted[0]['counts'])
    np.savez_compressed(folder/'PERCEPTION_COUNTS.npz', methods=np.array(names), records=np.array([f['record_name'] for f in counted]), scenes=np.array([f['scene_name'] for f in counted]),
                        counts=np.stack([np.stack([f['counts'][m] for m in names]) for f in counted]))
    matched, intervals = matched_table(frame, observed), paired_intervals(frame, frames)
    matched.to_csv(folder/'EQUAL_RATES.csv', index=False)
    intervals.to_csv(folder/'EQUAL_RATES_DIFFERENCES.csv', index=False)
    return frame, matched, intervals


# ---------------------------------------------------------------------------
# Training and the choice on VALIDATION
# ---------------------------------------------------------------------------
TRAINING = dict(cubes=12, rollouts=6, query_cubes=6, updates=CUBES['train']//12, epochs=5, minibatch=4096, learning_rate=1e-3, final_learning_share=.1, entropy=.01, final_entropy=.001, auxiliary=1., average=.98, checkpoint_every=100)
ARMS = (dict(seed=1, robust_new_weight=2.), dict(seed=2, robust_new_weight=3.), dict(seed=3, robust_new_weight=4.))  # weight of a new robust peak; validation selected 4
FEATURE_CUBES, SCREEN_CUBES, REPORT_CUBES = 40, 80, 240
SELECTION_RULE = ('On VALIDATION at the six rates of AdaRadar on the same cubes: most wins over AdaRadar in labels kept, robust detections kept, robust false peaks and RD error (a label tie counts as a win), '
                  'then the lowest mean log ratio of the detection cost to the best uniform allocation at the same rate, then the earlier arm and update.')
CONFIG = dict(training=TRAINING, arms=ARMS, ratios=RATIOS, adaradar_bits=O.ADARADAR_BITS, adaradar_feedback=V18.ADAPTIVE_SETTINGS, rho_range=learning.RHO_RANGE, q_range=learning.Q_RANGE, price_range=learning.PRICE_RANGE, price_ladder=len(learning.PRICE_LADDER),
              reward=dict(label_miss=learning.tuned.LABEL_MISS_WEIGHT, robust_lost=learning.tuned.ROBUST_LOST_WEIGHT, robust_new=learning.tuned.ROBUST_NEW_WEIGHT, weak_new=learning.tuned.WEAK_NEW_WEIGHT, rate=learning.tuned.RATE_WEIGHT, nmse=learning.tuned.NMSE_WEIGHT),
              decoder_filter=full.FullPhysics.decoder_filter, training_filter=full.FullPhysics.training_filter, allowance=full.ALLOWANCE, uniform_q=UNIFORM_Q, screen_cubes=SCREEN_CUBES, report_cubes=REPORT_CUBES, selection_rule=SELECTION_RULE, validation=VALIDATION, test=TEST, ppo_seed=PPO_SEED,
              sync_tolerance_us=data.TOLERANCE_US, test_policy='the four test recordings open once, in the test stage, after the policy and the uniform q are frozen on VALIDATION')


def fit_features(runtime, out):
    """Feature screening and normalization on TRAIN cubes and random allocations, and the median number of detections per tile."""
    rows = V13.select_rows(runtime.roster('train'), FEATURE_CUBES)
    generator = torch.Generator(device=runtime.device).manual_seed(SEED+41)
    uniform = lambda *shape: torch.rand(shape, generator=generator, device=runtime.device, dtype=torch.float64)
    matrix, counts, episodes = [], [], 24
    for _, row in rows.iterrows():
        case = learning.Case(runtime, row, seed_of(row))
        counts.append(float((case.s0 > runtime.alpha).sum())/learning.TILES)
        rho = 2**(uniform(episodes, learning.TILES)*math.log2(learning.RHO_RANGE[0]))
        q = learning.Q_RANGE[0]+torch.floor((learning.Q_RANGE[1]-learning.Q_RANGE[0]+1)*uniform(episodes, learning.TILES))
        price = learning.PRICE_RANGE[0]*(learning.PRICE_RANGE[1]/learning.PRICE_RANGE[0])**uniform(episodes)
        for step in range(learning.ROUNDS):
            part = slice(2*step, 2*step+2)
            matrix.append(learning.raw_states(case.features[None].expand(2, -1, -1), rho[part], q[part], learning.ROUNDS-step, price[part]).reshape(2*learning.TILES, -1))
    fitted = learning.fit_features(torch.cat(matrix))
    fitted['weak_scale'] = max(1., float(np.median(counts)))
    common.csv(out/'tables/feature_selection.csv', fitted['rows'])
    torch.save(fitted, out/'feature_normalizer.pt')
    return fitted


def detection_cost(records):
    """The detection part of the training reward, summed over the tiles of a cube; the rate term is left out because rates are equal."""
    return sum(-records[key] for key in ('label_miss_penalty', 'global_miss_penalty', 'score_loss_penalty', 'robust_lost_penalty', 'robust_new_penalty', 'weak_new_penalty', 'nmse_penalty'))


def screen_cube(runtime, case, allocations, weak_scale):
    """Totals of several named allocations of one cube, in double precision."""
    rows = []
    for name, tag, rho, q in allocations:
        reward, totals, *_ = case.evaluate(rho, q, 0., weak_scale)
        rows.append(dict(method=name, point=tag, record_name=case.row.record_name, scene_name=case.row.scene_name, cost=-float(reward.sum()), **totals))
    return rows


def screen_references(runtime, rows, fitted, stats):
    """AdaRadar at its released settings and every uniform q at the same rates, on the screen cubes; and the budgets of each cube."""
    records, budgets = [], {}
    for _, row in rows.iterrows():
        case = learning.Case(runtime, row, seed_of(row), features=False)
        spectrum, limits = case.original['spectrum'], []
        for tag, ratio in POINTS:
            coded, bits = adaradar.compress(spectrum, ratio, O.ADARADAR_BITS, stats['input_mean'], stats['input_std'])
            received = runtime.receive_spectrum(coded)
            tile = case.outcomes(received)
            error = (received['RD']-case.original['RD'])[case.valid]
            limits.append(bits['total']/case.cube.numel())
            records.append(dict(method='adaradar', point=tag, record_name=row.record_name, scene_name=row.scene_name, cost=math.nan, bpcs=limits[-1], rd=float(error.square().mean().sqrt()), robust=case.robust, labels=case.labels,
                                lost=float(tile['robust_lost'].sum()), false=float(tile['robust_new'].sum()), miss=float(tile['miss'].sum())))
        budgets[row.record_name] = limits
        table = case.table()
        for level in UNIFORM_Q:
            q = case.s0.new_full((len(limits), learning.TILES), float(level))
            rho, _ = learning.scale_to_budget(table, torch.ones_like(q), q, q.new_tensor(limits))
            records += screen_cube(runtime, case, [(f'uniform_q{level}', tag, rho[i], q[i]) for i, (tag, _) in enumerate(POINTS)], fitted['weak_scale'])
    return records, budgets


def screen_policies(runtime, policies, fitted, rows, budgets):
    """Several policies, by update, on the screen cubes; every cube is opened once."""
    records = []
    for _, row in rows.iterrows():
        case = learning.Case(runtime, row, seed_of(row))
        for update, policy in policies.items():
            plan = learning.allocate(policy, fitted, case.table(), case.features, budgets[row.record_name])
            records += [dict(r, update=update) for r in screen_cube(runtime, case, [('ppo', tag, a['rho'], a['q']) for (tag, _), a in zip(POINTS, plan)], fitted['weak_scale'])]
    return records


def pooled(table):
    """Scores of one method at every point, pooled over cubes."""
    g = table.groupby('point', sort=False)
    total = g[['lost', 'robust', 'miss', 'labels']].sum()
    return pd.DataFrame(dict(bpcs=g.bpcs.mean(), labels=100*(1-total.miss/total.labels.clip(lower=1)), robust=100*(1-total.lost/total.robust.clip(lower=1)), false=g.false.mean(), rd=g.rd.mean(), cost=g.cost.mean()))


def choose_uniform(references):
    """For each rate the uniform q with the lowest detection cost on the screen cubes."""
    table = references.loc[references.method.str.startswith('uniform')].groupby(['point', 'method']).cost.mean().unstack()
    return {tag: int(table.loc[tag].idxmin().split('_q')[1]) for tag, _ in POINTS}


def rank(screened, references, uniform_q):
    """The pre-registered rule over all checkpoints of all arms."""
    ada = pooled(references.loc[references.method.eq('adaradar')])
    best = pd.concat([references.loc[references.method.eq(f'uniform_q{q}') & references.point.eq(tag)] for tag, q in uniform_q.items()])
    uniform, rows = pooled(best), []
    for (arm, update), g in screened.groupby(['arm', 'update'], sort=True):
        ours = pooled(g)
        won = pd.DataFrame(dict(labels=ours.labels >= ada.labels, robust=ours.robust > ada.robust, false=ours.false < ada.false, rd=ours.rd < ada.rd))
        ratio = np.log(ours.cost/uniform.cost)
        rows.append(dict(arm=int(arm), update=int(update), wins=int(won.to_numpy().sum()), log_cost_ratio=float(ratio.mean()), points_better_than_uniform=int((ratio < 0).sum()), detail=json.dumps(dict(scores=json.loads(ours.round(4).to_json(orient='index')), won=json.loads(won.to_json(orient='index')),
                                                                                                                                                      cost_ratio=json.loads(np.exp(ratio).round(4).to_json())))))
    return pd.DataFrame(rows).sort_values(['wins', 'log_cost_ratio', 'arm', 'update'], ascending=[False, True, True, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stages. Work is shared by a few processes on the one GPU; the dither of a cube depends only on its name, so sharing changes nothing.
# ---------------------------------------------------------------------------
def logger(prefix=''):
    start = time.time()
    return lambda *a: print(prefix, *a, f'[{time.time()-start:.0f}s]', flush=True)


def run_workers(args, jobs, folder):
    """One process per job, at most WORKERS at a time; a failed worker stops the stage and keeps everything written."""
    waiting, active, failed = list(jobs), {}, []
    while (waiting or active) and not failed:
        while waiting and len(active) < WORKERS:
            job = waiting.pop(0)
            command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--stage', args.stage, '--worker', job, '--dataset-root', str(args.dataset_root), '--reference-root', str(args.reference_root),
                       '--split-audit', str(args.split_audit), '--out', str(args.out), '--device', args.device]
            stream = open(folder/f'{job}.log', 'x', encoding='utf-8')
            active[job] = (subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT), stream)
        time.sleep(2)
        for job, (process, stream) in list(active.items()):
            if process.poll() is not None:
                stream.close()
                del active[job]
                if process.returncode:
                    failed.append(job)
    for process, stream in active.values():
        process.terminate()
    if failed:
        raise RuntimeError(f'Workers failed: {failed}. Their logs are in {folder}.')


def shares(rows, count):
    """Whole recordings, spread over ``count`` workers with about equal numbers of cubes; AdaRadar's feedback needs a recording in order."""
    sizes = rows.groupby('scene_name').size().sort_values(ascending=False)
    parts, load = [[] for _ in range(count)], [0]*count
    for name, size in sizes.items():
        i = load.index(min(load))
        parts[i].append(name)
        load[i] += int(size)
    return [part for part in parts if part]


def train_worker(runtime, out, job):
    """One arm: training on TRAIN and the screen of its checkpoints on VALIDATION; with candidates in the package only the screen."""
    arm = int(job.split('_')[1])
    log = logger(job)
    fitted = torch.load(out/'feature_normalizer.pt', map_location=runtime.device, weights_only=True)
    budgets = common.read_json(out/'work/screen_budgets.json')
    train_rows, screen_rows, screened = runtime.roster('train'), screen_rows_of(runtime), []

    def check(policies):
        for update, policy in policies.items():
            torch.save(dict(actor=policy.state_dict()), out/'checkpoints'/f'arm_{arm}_update_{update:04d}.pt')
        table = pd.DataFrame(screen_policies(runtime, policies, fitted, screen_rows, budgets)).assign(arm=arm)
        screened.append(table)
        pd.concat(screened).to_csv(out/'work'/f'screen_arm_{arm}.csv', index=False)
        for update, rows in table.groupby('update'):
            for tag, r in pooled(rows).iterrows():
                log(f'  VALIDATION {update} {tag}: {r.bpcs:.3f} bpcs labels {r.labels:.2f} robust {r.robust:.2f} false {r["false"]:.2f} RD {r.rd:.2f} cost {r.cost:.2f}')

    if CANDIDATES.is_file():
        policies = {}
        for name, weights in torch.load(CANDIDATES, map_location=runtime.device, weights_only=True).items():
            if name.startswith(f'arm_{arm}_'):
                policies[int(name.split('_')[-1])] = policy = learning.DeltaPolicy(len(fitted['names']), runtime.device).eval()
                policy.load_state_dict(weights)
        check(policies)
        return
    with ThreadPoolExecutor(4) as pool:
        requested = set()

        def open_case(position, following):
            for j in set(following)-requested:
                pool.submit(read_ahead, train_rows.iloc[j])
                requested.add(j)
            requested.discard(position)
            row = train_rows.iloc[position]
            return learning.Case(runtime, row, seed_of(row), roster_checked=True)
        _, history = learning.train(open_case, len(train_rows), fitted, dict(TRAINING, **ARMS[arm]), runtime.device, log, lambda update, policy: check({update: policy}))
    pd.DataFrame(history).assign(arm=arm).to_csv(out/'tables'/f'training_arm_{arm}.csv', index=False)


def screen_rows_of(runtime):
    return V13.select_rows(runtime.roster('validation'), SCREEN_CUBES)


def evaluation_worker(runtime, out, job, role, package, feedback, zero_filled, rows):
    """One share of the recordings of an evaluation."""
    frozen = common.read_json(Path(package)/'FROZEN_POLICY.json')
    alphas = O.frozen_alphas()
    actor, fitted = load_policy(package, frozen, runtime.device)
    scorer = Scorer(runtime, alphas, actor, fitted, frozen['uniform_q'], feedback, zero_filled)
    records, labels, frames = evaluate(runtime, rows, scorer, logger(job))
    pd.to_pickle(dict(records=records, labels=labels, frames=frames), out/'work'/f'{job}.pkl')


def merge(out, jobs):
    records, labels, frames = [], [], []
    for job in jobs:
        part = pd.read_pickle(out/'work'/f'{job}.pkl')
        records += part['records']
        labels += part['labels']
        frames += part['frames']
    return records, labels, frames


def show(matched):
    keys = [k for k in ('point', 'system', 'bpcs', 'bpcs_coded', 'labels', 'robust', 'false', 'rd', 'spectrum_nmse', 'mAP_official', 'F1_official', 'mAP_own', 'F1_own') if k in matched]
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 60):
        print(matched[keys].round(3).to_string(index=False), flush=True)


def run_train(args, runtime, out, expected):
    """Feature screening, three arms in parallel, the choice on VALIDATION, and the full VALIDATION report. No test cube is reachable."""
    log = logger()
    (out/'tables').mkdir(parents=True)
    for name in ('work', 'checkpoints'):
        (out/name).mkdir()
    common.write_json(out/'manifest.json', expected)
    if CANDIDATES.is_file():
        log('The package holds the checkpoints of a finished training. Nothing is trained; the choice is made again on VALIDATION.')
        shutil.copyfile(PACKAGE/'feature_normalizer.pt', out/'feature_normalizer.pt')
        fitted = torch.load(out/'feature_normalizer.pt', map_location=runtime.device, weights_only=True)
    else:
        fitted = fit_features(runtime, out)
    log('features kept:', len(fitted['names']), 'median detections per tile:', fitted['weak_scale'])
    stats = common.read_json(PACKAGE/V17.FFTRADNET_FILES['config'])['dataset']['statistics']
    references, budgets = screen_references(runtime, screen_rows_of(runtime), fitted, stats)
    references = pd.DataFrame(references)
    references.to_csv(out/'tables/screen_references.csv', index=False)
    common.write_json(out/'work/screen_budgets.json', budgets)
    uniform_q = choose_uniform(references)
    log('uniform q per rate:', json.dumps(uniform_q))
    torch.cuda.empty_cache() if runtime.device.type == 'cuda' else None
    run_workers(args, [f'arm_{i}' for i in range(len(ARMS))], out/'work')
    screened = pd.concat([pd.read_csv(out/'work'/f'screen_arm_{i}.csv') for i in range(len(ARMS))])
    screened.to_csv(out/'tables/screen.csv', index=False)
    ranking = rank(screened, references, uniform_q)
    ranking.to_csv(out/'CHECKPOINT_RANKING.csv', index=False)
    best = ranking.iloc[0]
    checkpoint = f'checkpoints/arm_{int(best.arm)}_update_{int(best["update"]):04d}.pt'
    frozen = dict(revision=REVISION, arm=int(best.arm), update=int(best['update']), checkpoint=checkpoint, checkpoint_sha256=common.sha(out/checkpoint), normalizer='feature_normalizer.pt', normalizer_sha256=common.sha(out/'feature_normalizer.pt'),
                  trained_in=common.read_json(PACKAGE/'CANDIDATES.json')['training_run'] if CANDIDATES.is_file() else str(out), uniform_q=uniform_q, wins=int(best.wins), log_cost_ratio=float(best.log_cost_ratio), selection_rule=SELECTION_RULE, test_used_for_selection=False)
    common.write_json(out/'FROZEN_POLICY.json', frozen)
    V17.write_report(out/'FROZEN_MODEL.json', dict(completed=True, checkpoint=checkpoint, checkpoint_sha256=frozen['checkpoint_sha256'], source=REVISION, trained_in_this_run=not CANDIDATES.is_file(), test_used_for_selection=False))
    log('FROZEN:', json.dumps({k: frozen[k] for k in ('arm', 'update', 'wins', 'log_cost_ratio', 'uniform_q')}))
    jobs = [f'report_{i}' for i in range(len(shares(report_rows_of(runtime), WORKERS)))]
    run_workers(args, jobs, out/'work')
    _, matched, _ = write_evaluation(out/'validation', *merge(out, jobs))
    show(matched)
    runtime.dataset.assert_unchanged()
    V17.write_report(out/'TRAINING_COMPLETED.json', dict(completed=True, passed=True, context=expected, seed=SEED, test_evaluated=False, test_used_for_selection=False, frozen=frozen, validation_cubes=REPORT_CUBES))
    log('Training stage COMPLETE. The test recordings were not opened. Read validation/EQUAL_RATES.csv and CHECKPOINT_RANKING.csv in', out)


def report_rows_of(runtime):
    return V13.select_rows(runtime.roster('validation'), REPORT_CUBES)


def run_test(args, runtime, out, expected):
    """The frozen policy on the four test recordings, once."""
    log = logger()
    (out/'work').mkdir(parents=True)
    common.write_json(out/'manifest.json', expected)
    frozen = common.read_json(PACKAGE/'FROZEN_POLICY.json')
    if frozen['test_used_for_selection'] is not False or common.sha(PACKAGE/frozen['checkpoint']) != frozen['checkpoint_sha256']:
        raise ValueError('The package does not hold a policy frozen on VALIDATION.')
    jobs = [f'test_{i}' for i in range(len(shares(runtime.roster('test'), WORKERS)))]
    run_workers(args, jobs, out/'work')
    frame, matched, intervals = write_evaluation(out/'test', *merge(out, jobs))
    show(matched)
    won = {}
    for tag, _ in POINTS:
        g = matched.loc[matched.point.eq(tag)].set_index('system')
        p, a = g.loc['PPO'], g.loc['AdaRadar']
        won[tag] = dict(labels=bool(p.labels >= a.labels), robust=bool(p.robust > a.robust), false=bool(p['false'] < a['false']), rd=bool(p.rd < a.rd), mAP=bool(p.mAP_official > a.mAP_official), F1=bool(p.F1_official > a.F1_official), rate_not_above=bool(p.bpcs <= a.bpcs))
    V17.write_report(out/'PREDICTIONS.json', dict(predictions=dict(P1='at each of its six rates AdaRadar is beaten on labels, robust detections, robust false peaks, RD error, mAP and F1 (official network)'), passed=dict(P1=all(all(v.values()) for v in won.values())), detail=dict(P1=won)))
    runtime.dataset.assert_unchanged()
    V17.write_report(out/'SMOKE_COMPLETED.json', dict(completed=True, passed=True, context=expected, seed=SEED, test_evaluated=True, test_used_for_selection=False, entropy_model_trained=False, alphas_db=common.read_json(PACKAGE/'H0_CALIBRATION.json')['alphas_db'],
                                                      cubes=int(frame.record_name.nunique()), pre_registered_points_passed=dict(P1=all(all(v.values()) for v in won.values()))))
    log('Test stage COMPLETE. Read test/EQUAL_RATES.csv, test/EQUAL_RATES_DIFFERENCES.csv and PREDICTIONS.json in', out)


def run_check(runtime, out, expected, stage):
    """Pre-flight on TRAIN cubes: the fast training path against the published codec and the scoring receiver, every budget, one update, and one full scoring."""
    device, checks = runtime.device, {}
    rows = V13.select_rows(runtime.roster('train'), 4) if stage == 'train' else runtime.roster('train')
    for _, row in rows.iterrows():
        scan = type(runtime).label_bins(runtime, row.record_name)
        if not torch.equal(scan[0], runtime.label_bins(row.record_name)[0]) or not torch.equal(runtime.cube(row), learning.load_cube_gpu(row, device, engineering=runtime.engineering)):
            raise AssertionError('The indexed labels or the direct loader differ.')
    published = cap.CapPhysics(runtime.dataset.reference_root, device=device, engineering=runtime.engineering)
    generator = torch.Generator(device=device).manual_seed(5)
    fitted = dict(indices=torch.arange(len(learning.NAMES), device=device), mean=torch.zeros(len(learning.NAMES), device=device, dtype=torch.float64), std=torch.ones(len(learning.NAMES), device=device, dtype=torch.float64), names=list(learning.NAMES), weak_scale=17.)
    actor = learning.DeltaPolicy(len(learning.NAMES), device)
    for _, row in rows.iterrows():
        case = learning.Case(runtime, row, seed_of(row))
        source = published.prepare(case.cube, seed_of(row))
        for _ in range(3):
            rho = (torch.randint(3, 101, (learning.TILES,), generator=generator, device=device).to(torch.float64)/100)
            q = torch.randint(4, 8, (learning.TILES,), generator=generator, device=device).to(torch.float64)
            decoded, meta = published.encode(source, rho, q)
            again, fast = runtime.codec.encode(case.source, rho, q, 'none')
            checks['codec'] = max(checks.get('codec', 0.), float((decoded-again).abs().max()/decoded.abs().max()), float((meta['tile_bits']-fast['tile_bits']).abs().max()))
            checks['rate'] = max(checks.get('rate', 0.), abs(float(runtime.codec.rates(case.table(), rho, q))-float(meta['bpcs'])))
            for rule in full.FILTERS:
                runtime.codec.training_filter = rule
                reward, totals, _, received = case.evaluate(rho, q, .3, 17., rule)
                quick, quick_totals = case.reward(rho, q, .3, 17.)
                if quick_totals[1:].tolist() != [totals['lost'], totals['false'], totals['miss']]:
                    raise AssertionError('The fast training counts differ from the scoring receiver.')
                checks['reward'] = max(checks.get('reward', 0.), float((reward-quick).abs().sum()/reward.abs().sum()))
            del runtime.codec.training_filter  # back to the rule of the class
            r, b, mask = learning.alternatives(rho, q)
            r_old, b_old, _ = learning.v12.alternatives(rho, q)
            r_old, b_old = r_old.clamp(*learning.RHO_RANGE), b_old.clamp(*learning.Q_RANGE)
            same = (r_old[:, :, None] == r_old[:, None, :]) & (b_old[:, :, None] == b_old[:, None, :])
            if not (torch.equal(r, r_old) and torch.equal(b, b_old) and torch.equal(mask, ~torch.tril(same, diagonal=-1).any(2))):
                raise AssertionError('The commands differ from the published ones.')
            metric = codec.detection_metrics(case.original['detector'], received['detector'], runtime.alpha, V13.MARGIN_DB)
            label = codec.label_metrics(case.original['detector'], received['detector'], case.bins, runtime.alpha, *V13.LABEL_GATE)
            if (totals['lost'], totals['false'], totals['robust'], totals['miss'], totals['labels']) != (metric['lost_robust'], metric['new_robust'], metric['original_robust'], label['labels_lost'], label['labels_detected_original']):
                raise AssertionError('The training counts differ from the scoring receiver.')
        plan = learning.allocate(actor, fitted, case.table(), case.features, (.4585, .8208, 1.4541, 2.1064, 3.6327, 4.7299))
        if any(a['bpcs'] > a['budget'] or float(a['q'].min()) < learning.Q_RANGE[0] for a in plan):
            raise AssertionError('A budget or the q bound failed.')
    if checks['codec'] > 1e-9 or checks['rate'] > 1e-9 or checks['reward'] > 1e-4:
        raise AssertionError(f'The fast path differs from the published codec: {checks}')
    seconds = {}
    if stage == 'train':
        roster = V13.select_rows(runtime.roster('train'), 16)
        begun = time.time()
        learning.train(lambda i, _: learning.Case(runtime, roster.iloc[i], seed_of(roster.iloc[i])), len(roster), fitted, dict(TRAINING, **ARMS[2], updates=2, checkpoint_every=10), device, lambda *a: None)
        seconds['update'] = (time.time()-begun)/2
    net, _ = fftradnet.load(PACKAGE/V17.FFTRADNET_FILES['model'], PACKAGE/V17.FFTRADNET_FILES['config'], PACKAGE/O.WEIGHTS, device)
    perception = O.Perception(runtime, net, own_scored([tag for tag, _ in POINTS]))
    if stage == 'test':
        frozen = common.read_json(PACKAGE/'FROZEN_POLICY.json')
        actor, fitted = load_policy(PACKAGE, frozen, device)
    begun, records = time.time(), []
    Scorer(runtime, O.frozen_alphas(), actor, fitted, {tag: 5 for tag, _ in POINTS}, stage == 'test', stage == 'test').cube(rows.iloc[0], perception, records, [])
    seconds['scored_cube'] = time.time()-begun
    result = dict(completed=True, passed=True, context=expected, checks=checks, seconds=seconds, rates={r['method']: round(r['bpcs'], 4) for r in records}, gpu_peak_memory_gb=torch.cuda.max_memory_allocated(device)/1e9 if device.type == 'cuda' else 0., training_started=False, test_evaluated=False)
    V17.write_report(Path(str(out)+'.CHECK.json'), result)
    print(json.dumps({k: result[k] for k in ('checks', 'seconds', 'gpu_peak_memory_gb', 'rates')}, indent=1), flush=True)
    print('Check COMPLETE. Nothing kept, no test cube opened.', flush=True)


def context(runtime, args, out, scan):
    hashes = V17.source_hashes()
    files = [Path(m.__file__) for m in (O, T, sweep, V20, V18, cap, learning.tuned, learning, full, adaradar)]+[Path(__file__)]
    files += [PACKAGE/name for name in (O.WEIGHTS, 'H0_CALIBRATION.json', 'RECORDING_COUNTS_FULL.csv', 'FROZEN_POLICY.json', CANDIDATES.name, 'feature_normalizer.pt') if (PACKAGE/name).is_file()]
    for path in files:
        hashes[str(path.resolve().relative_to(common.ROOT)).replace('\\', '/')] = common.sha(path)
    return dict(revision=REVISION, source_root=str(common.ROOT.resolve()), output=str(out), dataset_root=str(runtime.dataset.root), reference_root=str(runtime.dataset.reference_root), device=str(runtime.device), torch=torch.__version__, cuda_runtime=torch.version.cuda,
                gpu=torch.cuda.get_device_name(runtime.device) if runtime.device.type == 'cuda' else 'cpu-engineering', split=str(Path(args.split_audit).resolve()), split_sha256=common.sha(args.split_audit), inventory=scan, source_hashes=hashes,
                dataset_identity=data.dataset_identity(runtime.dataset), configuration=json.loads(json.dumps(CONFIG, default=str)), seed=SEED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=('count', 'check', 'train', 'test'), required=True)
    for key in ('dataset-root', 'reference-root', 'split-audit', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', default='')
    args = parser.parse_args(argv)
    args.out = out = args.out.resolve()
    stage = 'test' if args.stage == 'test' or (args.stage == 'check' and (PACKAGE/'FROZEN_POLICY.json').is_file()) else 'train'
    if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
        if args.stage != 'count':
            raise RuntimeError('CUDA is required. There is no CPU fallback.')
    dataset = data.prepare_dataset(args.dataset_root, args.reference_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table, scan = inventory(dataset, args.split_audit)
    if not args.worker:
        print(table.groupby('role').agg(recordings=('usable_cubes', 'size'), cubes=('usable_cubes', 'sum')).to_string())
        print(json.dumps(scan, indent=1), flush=True)
    if args.stage == 'count':
        table.to_csv(Path(str(out)+'.COUNT.csv'), index=False)
        V17.write_report(Path(str(out)+'.COUNT.json'), scan)
        return
    if not scan['matches_frozen_split']:
        raise ValueError('The dataset folder differs from the frozen split. See the inventory above.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = build(dataset, args.split_audit, args.device, stage)
    if args.worker:
        torch.set_num_threads(1)
        kind, index = args.worker.rsplit('_', 1)
        if kind == 'arm':
            train_worker(runtime, out, args.worker)
        elif kind == 'report':
            rows = report_rows_of(runtime)
            names = shares(rows, WORKERS)[int(index)]
            evaluation_worker(runtime, out, args.worker, 'validation', out, False, False, rows.loc[rows.scene_name.isin(names)].reset_index(drop=True))
        elif kind == 'test':
            runtime.authorize_test(PACKAGE/'FROZEN_MODEL.json')
            learning.index_labels(runtime)
            rows = runtime.roster('test')
            names = shares(rows, WORKERS)[int(index)]
            evaluation_worker(runtime, out, args.worker, 'test', PACKAGE, True, True, rows.loc[rows.scene_name.isin(names)].reset_index(drop=True))
        return
    expected = json.loads(json.dumps(context(runtime, args, out, scan)))
    receipt = Path(str(out)+'.CHECK.json')
    if args.stage == 'check':
        if receipt.exists():
            raise FileExistsError('This deployment was already checked. Preserve its receipt.')
        run_check(runtime, out, expected, stage)
        return
    checked = common.read_json(receipt)
    if checked.get('context') != expected or checked.get('passed') is not True:
        raise ValueError('Run the matching check first.')
    if out.exists():
        raise FileExistsError('Preserve partial or completed results; never overwrite this study.')
    with common.exclusive(out):
        out.mkdir(parents=True)
        (run_train if args.stage == 'train' else run_test)(args, runtime, out, expected)


if __name__ == '__main__':
    main()
