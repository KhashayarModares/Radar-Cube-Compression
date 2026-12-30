"""All methods on the UW raw-ADC dataset (UWCR) at equal rates on every frame.

PPO with the RADIal method and training (radar_sim/radial_full_learning.py through radar_sim/uw_full_learning.py), uniform allocation,
AdaRadar, Learned ECDQ with the context model transferred from RADIal and with one trained on UWCR, BAQ, and the zero-filled reference.

DATA. The frozen split of whole sequences: 14 training, 4 validation, 4 test (radar_sim/uw_ramp_data.SPLIT). Labels beyond +-60 degrees
are ignored. The CFAR threshold is the frozen one of the earlier UWCR runs, one detection per noise-only map.

EQUAL RATES. AdaRadar codes every frame first, at its six released pruning parameters with 4-bit values. Its complete accounted rate on
that frame is the budget of PPO, uniform allocation and Learned ECDQ on the same frame. AdaRadar needs 64 x 64 blocks, so the 255 Doppler
bins are extended to 256 by repeating the last one, which the decoder drops. Its feedback controller needs a detection network of the
dataset; there is none for UWCR, so the pruning parameters are fixed, as in Table I of the paper.

LEARNED ECDQ. The context model changes only the number of bits, never the reconstruction at a given step. ``radial`` is the frozen RADIal
model. ``uwcr`` is trained on the UWCR training sequences, once from scratch and once from the RADIal weights; VALIDATION keeps the better.
For every budget each model takes the finest step that fits.

LABELS. A label is preserved if a decoded detection lies within two bins of an original detection that supports it, the definition in the
paper's Section II.

STAGES. ``train`` learns on TRAIN, chooses everything on VALIDATION and reports VALIDATION; it holds no row of a test sequence. ``test``
takes the frozen choice from its own package and opens the four test sequences once.

python -B tools/run_uw_full.py --stage check|pilot|train|test --dataset-root ... --out ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from radar_sim import radial_v14_entropy_model as entropy
from radar_sim import radial_v17_baselines as baselines
from radar_sim import radial_v18_adaradar as adaradar
from radar_sim import uw_cfar_labels as labelling
from radar_sim import uw_detection_physics as uw
from radar_sim import uw_full_codec as full
from radar_sim import uw_full_learning as learning
from radar_sim import uw_ppo_physics as physics_module
from radar_sim import uw_ramp_data as data
from radar_sim.radial_adaptive_gpu_physics import cyclic_cfar

cap, v13 = full.cap, full.v13
PACKAGE = Path(__file__).resolve().parent/'uw_full_gpu'
REVISION = 'uw.full.1.0.0-radial-method-equal-rates-with-adaradar-and-retrained-ecdq'
SEED = 20261030
RATIOS = (50, 25, 12.57, 8, 4, 2)  # AdaRadar's released pruning parameters, ascending rate
POINTS = tuple(zip(('r50', 'r25', 'r12p57', 'r8', 'r4', 'r2'), RATIOS))
TAGS = [tag for tag, _ in POINTS]
ADARADAR_BITS, UNIFORM_Q, BAQ_BITS, BAQ_BLOCK = 4, (4, 5, 6, 7), (1, 2, 3), (15, 64)
WORKERS = 4
SCREEN_FRAMES, REPORT_FRAMES, FEATURE_FRAMES = 100, 225, 3  # per sequence
TRAINING = dict(cubes=12, rollouts=6, query_cubes=6, epochs=5, minibatch=4096, learning_rate=1e-3, final_learning_share=.1, entropy=.01, final_entropy=.001, auxiliary=1., average=.98, checkpoint_every=100)
ARMS = (dict(seed=1, robust_new_weight=2.), dict(seed=2, robust_new_weight=3.), dict(seed=3, robust_new_weight=4.))  # as on RADIal
WEAK_SCALE = 17.921875  # detections per tile on RADIal: a weak new peak costs the same as there. UWCR frames hold under one detection per tile
LADDER = tuple(2.**(k/8) for k in range(-8, 57))  # ECDQ steps in noise levels, eight per octave
CONTEXT = dict(epochs=15, batch=32768, lr=2e-3, samples_per_frame=2048, selection_streams=2, ladder_range=(0, 57))  # epochs, batch and lr as on RADIal
SELECTION_RULE = ('On VALIDATION at the six rates of AdaRadar on the same frames: most wins over AdaRadar in labels kept, robust detections kept, robust false peaks and RD error (a label tie counts as a win), '
                  'then the lowest mean log ratio of the detection cost to the best uniform allocation at the same rate, then the earlier arm and update.')
DRY = bool(os.environ.get('UW_FULL_DRY'))  # the whole pipeline in miniature; its test stage reads VALIDATION sequences, never a test sequence
if DRY:
    SCREEN_FRAMES, REPORT_FRAMES, FEATURE_FRAMES = 2, 2, 1
    TRAINING.update(cubes=4, query_cubes=2, rollouts=2, checkpoint_every=2)
    CONTEXT.update(epochs=1)
CONFIG = dict(dry=DRY, training=TRAINING, arms=ARMS, ratios=RATIOS, adaradar_bits=ADARADAR_BITS, rho_range=learning.RHO_RANGE, q_range=learning.Q_RANGE, price_range=learning.PRICE_RANGE, price_ladder=len(learning.PRICE_LADDER), uniform_q=UNIFORM_Q, weak_scale=WEAK_SCALE,
              decoder_filter=full.FullPhysics.decoder_filter, training_filter=full.FullPhysics.training_filter, allowance=full.ALLOWANCE, context=CONTEXT, screen_frames_per_sequence=SCREEN_FRAMES, report_frames_per_sequence=REPORT_FRAMES,
              selection_rule=SELECTION_RULE, baq=dict(bits=BAQ_BITS, block=BAQ_BLOCK), split=data.SPLIT)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))+'\n', encoding='utf-8', newline='\n')


def logger(prefix=''):
    start = time.time()
    return lambda *a: print(prefix, *a, f'[{time.time()-start:.0f}s]', flush=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class Runtime:
    """Frames, labels, codec, receiver and threshold of one stage. A training stage has no row of a test sequence."""

    def __init__(self, root, stage, device, cache=None, engineering=False):
        self.root, self.device, self.engineering = Path(root), torch.device(device), engineering
        self.codec, self.receiver = full.FullPhysics(self.device, engineering=engineering), uw.UWPhysics(self.device, engineering=engineering)
        self.alpha = read_json(PACKAGE/'H0_CALIBRATION.json')['alpha']
        uw.configure_codec()
        baselines.BAQ_BLOCK = BAQ_BLOCK
        roles = ('test',) if stage == 'test' else ('train', 'validation')
        everything = data.sequences(self.root)
        if [len(v) for v in everything.values()] != [14, 4, 4] or sum(len(s.frames) for v in everything.values() for s in v) != 19754:
            raise ValueError('The dataset differs from the frozen one.')
        if DRY:
            everything['test'] = [data.Sequence(s.name, 'test', s.root, s.frames[::450]) for s in everything['validation']]
            everything['train'] = [data.Sequence(s.name, 'train', s.root, s.frames[::450]) for s in everything['train']]
        self.sequences = {s.name: s for role in roles for s in everything[role]}
        if cache is not None and Path(cache).is_file():
            self.labels = pd.read_pickle(cache)
        else:
            self.labels = {s.name: {f: physics_module.visible(r) for f, r in labelling.label_rows(s).items()} for s in self.sequences.values()}
            if cache is not None:
                pd.to_pickle(self.labels, cache)
        self.rows = {role: pd.DataFrame([dict(record_name=f'{s.name}_{int(f):06d}', sequence=s.name, frame=int(f), role=role, motion=labelling.frame_motion(self.labels[s.name][int(f)])) for s in everything[role] for f in s.frames]) for role in roles}

    def load(self, row):
        return uw.load_frame(self.sequences[row.sequence].radar(row.frame))

    def cube(self, row, loaded=None):
        if row.sequence not in self.sequences:
            raise PermissionError('This stage may not read '+row.sequence)
        return torch.from_numpy(self.load(row) if loaded is None else loaded).to(self.device).to(torch.complex64)

    def label_bins(self, row):
        return labelling.label_tensor(self.labels[row.sequence][int(row.frame)], self.device)

    def receive(self, cube):
        return self.receiver.receive(cube)

    @staticmethod
    def receive_spectrum(spectrum):
        """The receiver's steps after its windowed range and Doppler FFTs."""
        rd = 20*torch.log10(spectrum.abs().sum(dim=2).clamp_min(torch.finfo(torch.float64).tiny))
        return dict(RD=rd, spectrum=spectrum, detector=cyclic_cfar(10.**(rd/10.)))


def even(rows, per_sequence):
    """Evenly spaced frames of every sequence, the same ones on every run."""
    parts = [g.iloc[np.unique(np.linspace(0, len(g)-1, min(per_sequence, len(g))).round().astype(int))] for _, g in rows.groupby('sequence', sort=False)]
    return pd.concat(parts).reset_index(drop=True)


def seed_of(row):
    """The dither and fill of a frame depend only on its name."""
    return SEED+zlib.crc32(row.record_name.encode()) % 2**31


def upcoming(runtime, rows, ahead=6):
    """Rows with their frames, read a few ahead by threads."""
    with ThreadPoolExecutor(3) as pool:
        waiting = {}
        for i in range(len(rows)):
            for j in range(i, min(i+ahead, len(rows))):
                if j not in waiting:
                    waiting[j] = pool.submit(runtime.load, rows.iloc[j])
            yield rows.iloc[i], waiting.pop(i).result()


# ---------------------------------------------------------------------------
# The coders of the references
# ---------------------------------------------------------------------------
@torch.no_grad()
def adaradar_code(spectrum, ratio):
    """AdaRadar's released compressor on the receiver's [range, 255 Doppler, channel] spectrum: decoded spectrum and rate."""
    extended = torch.cat((spectrum, spectrum[:, -1:].expand(-1, adaradar.BLOCK*4-spectrum.shape[1], -1)), 1)
    decoded, bits = adaradar.compress(extended, ratio, ADARADAR_BITS)
    return decoded[:, :spectrum.shape[1]], bits, extended


@torch.no_grad()
def adaradar_coded_bits(extended, ratio):
    """The same integers priced by an adaptive code, the rule of tools/run_radial_official_test.recoded_rate."""
    channels = torch.cat((extended.real, extended.imag), -1).to(torch.float64).permute(2, 0, 1)
    d = adaradar.dct_matrix(adaradar.BLOCK, extended.device)
    blocks = adaradar._blocks(channels, adaradar.BLOCK)
    z = (d@blocks@d.T).reshape(*blocks.shape[:3], adaradar.BLOCK**2)
    threshold = z.abs().topk(adaradar.kept_per_block(ratio), dim=-1).values[..., -1:]
    pruned = torch.where(z.abs() >= threshold, z, torch.zeros_like(z))
    levels = 2**(ADARADAR_BITS-1)-1
    step = pruned.abs().amax(-1, keepdim=True)/levels
    integers = torch.round(pruned/torch.where(step > 0, step, torch.ones_like(step))).clamp(-levels, levels).to(torch.int64)
    mask = integers != 0
    tiles, values = mask.sum(-1).numel(), 0.
    for h in range(integers.shape[1]):
        for w in range(integers.shape[2]):
            classes = v13.magnitude_class(integers[:, h, w][mask[:, h, w]])
            values += float(v13.kt_bits(torch.bincount(classes, minlength=v13.CLASSES).to(torch.float64)[None])[0]+classes.sum())

    def binary(ones, total):
        ones = ones.to(torch.float64)
        return float(v13.kt_bits(torch.stack((ones, total-ones), -1)).sum())

    positions = min(binary(mask.sum(0).flatten(), mask.shape[0]), binary(mask.flatten(0, 2).sum(0), tiles), binary(mask.sum((1, 2)).flatten(), mask.shape[1]*mask.shape[2]))
    return values+positions+tiles*adaradar.SCALE_BITS+adaradar.HEADER_BITS


def context_model(path, device):
    model = entropy.ContextModel().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


class Ecdq:
    """Whole-map dithered quantization of one frame; streams and rates are computed once per step of the ladder."""

    def __init__(self, cube, seed, models):
        self.cube, self.seed, self.models, self.streams, self.bits, self.learned = cube, seed, models, {}, {}, {}

    def rate(self, index, name):
        """The shorter of the per-tile adaptive code and the learned model, plus one flag bit, as in the paper."""
        if index not in self.streams:
            self.streams[index] = v13.encode_ecdq(self.cube, beta=LADDER[index], seed=self.seed)
            self.bits[index] = v13.ecdq_bits(self.streams[index])
        if (index, name) not in self.learned:
            self.learned[index, name] = entropy.learned_payload_bits(self.models[name], entropy.compact(self.streams[index]))+self.bits[index]['side']+self.bits[index]['header']
        return (min(self.bits[index]['total'], self.learned[index, name])+1)/self.cube.numel()

    def within(self, budget, name, start):
        """The finest step whose rate fits, walking from ``start``."""
        index = start
        if self.rate(index, name) <= budget:
            while index > 0 and self.rate(index-1, name) <= budget:
                index -= 1
            return index
        while index+1 < len(LADDER):
            index += 1
            if self.rate(index, name) <= budget:
                break
        return index


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
@torch.no_grad()
def near(points, others):
    """True for every original detection with a decoded detection within two bins; Doppler is cyclic."""
    if not len(points) or not len(others):
        return torch.zeros(len(points), dtype=torch.bool, device=points.device)
    delta = (points[:, None]-others[None]).abs()
    delta[..., 1] = torch.minimum(delta[..., 1], uw.N_CHIRPS-delta[..., 1])
    return (delta <= v13.NMS_RADIUS).all(-1).any(1)


@torch.no_grad()
def measure(case, received, alpha, energy):
    """All scores of one decoded frame against the original."""
    metric = v13.detection_metrics(case.original['detector'], received['detector'], alpha)
    support = labelling.gated(case.label_bins, case.found)
    kept = support & near(case.found['points'], v13.detections(received['detector'], alpha))[None]
    detected, robust = support.any(1), (support & case.found['stable'][None]).any(1)
    rd = (received['RD']-case.original['RD'])[case.valid]
    return dict(labels=len(case.label_bins), labels_detected=int(detected.sum()), labels_lost=int((detected & ~kept.any(1)).sum()), labels_robust=int(robust.sum()), labels_lost_robust=int((robust & ~kept.any(1)).sum()),
                detections=metric['original'], detections_lost=metric['lost'], detections_new=metric['new'], robust=metric['original_robust'], robust_lost=metric['lost_robust'], robust_new=metric['new_robust'],
                score_change_db=metric['score_change_db_mean'], background_shift_db=metric['background_shift_db_median'], rd=float(rd.square().mean().sqrt()),
                spectrum_nmse=float((received['spectrum']-case.original['spectrum']).abs().square().sum()/energy))


class Scorer:
    """The fixed plan of one evaluation: AdaRadar first, then our methods and Learned ECDQ within its rate on the same frame."""

    def __init__(self, runtime, actor, fitted, uniform_q, models):
        self.runtime, self.actor, self.fitted, self.uniform_q, self.models, self.starts = runtime, actor, fitted, uniform_q, models, {}

    @torch.no_grad()
    def frame(self, row, loaded, records):
        runtime, codec = self.runtime, self.runtime.codec
        case = learning.Case(runtime, row, seed_of(row), cube=loaded)
        energy, numel = case.original['spectrum'].abs().square().sum(), case.cube.numel()
        tags = dict(record_name=row.record_name, sequence=row.sequence, frame=row.frame, motion=row.motion)

        def finish(method, bpcs, received, **notes):
            records.append(dict(tags, method=method, bpcs=float(bpcs), **measure(case, received, runtime.alpha, energy), **notes))

        budgets, coded = {}, {}
        for tag, ratio in POINTS:
            spectrum, bits, extended = adaradar_code(case.original['spectrum'], ratio)
            budgets[tag], coded['coded_'+tag] = bits['total']/numel, adaradar_coded_bits(extended, ratio)/numel
            finish('adaradar_'+tag, budgets[tag], runtime.receive_spectrum(spectrum), bpcs_coded=coded['coded_'+tag], index_bpcs=bits['index_bits']/numel)

        def ours(name, rho, q, budget, rule=None, **notes):
            decoded, meta = codec.encode(case.source, rho, q, rule)
            if float(meta['bpcs']) > budget+1e-9:
                raise AssertionError(f'{name} exceeds its budget on {row.record_name}.')
            finish(name, meta['bpcs'], runtime.receive(decoded), budget_bpcs=budget, mean_rho=float(rho.mean()), rho_std=float(rho.std()), mean_q=float(q.mean()), q_std=float(q.std()), **notes)

        table, limits = case.table(), {**budgets, **coded}
        for tag, a in zip(limits, learning.allocate(self.actor, self.fitted, table, case.features, list(limits.values()))):
            ours('ppo_'+tag, a['rho'], a['q'], a['budget'], price=a['price'])
            if tag in budgets:
                ours('ppo_unmatched_'+tag, a['rho'], a['q'], a['budget'], 'none', price=a['price'])
        limit = case.features.new_tensor([budgets[tag] for tag in TAGS])
        q = limit.new_tensor([float(self.uniform_q[tag]) for tag in TAGS])[:, None].expand(-1, learning.TILES)
        rho, _ = learning.scale_to_budget(table, torch.ones_like(q), q, limit)
        for i, tag in enumerate(TAGS):
            ours('uniform_'+tag, rho[i], q[i], budgets[tag])
        ecdq, decoded = Ecdq(case.cube, seed_of(row), self.models), {}
        for name in self.models:
            for tag in TAGS:
                key = (row.sequence, tag, name)
                index = self.starts[key] = ecdq.within(budgets[tag], name, self.starts.get(key, 32))
                if index not in decoded:
                    decoded[index] = runtime.receive(v13.decode_ecdq(ecdq.streams[index], case.cube.dtype))
                bpcs = ecdq.rate(index, name)
                finish(f'ecdq_{name}_{tag}', bpcs, decoded[index], budget_bpcs=budgets[tag], beta=LADDER[index], bpcs_adaptive=(ecdq.bits[index]['total']+1)/numel, bpcs_learned=(ecdq.learned[index, name]+1)/numel, within=bpcs <= budgets[tag])
        for bits in BAQ_BITS:
            cube, rate = baselines.baq(case.cube, bits)
            finish(f'baq_{bits}bit', rate['total']/numel, runtime.receive(cube))
        source = codec.published_source(case.cube, seed_of(row))
        cube, meta = codec.legacy(source, codec.tensor(np.full(learning.TILES, .25)), codec.tensor(np.full(learning.TILES, 8.)))
        finish('zero_filled', meta['bpcs'], runtime.receive(cube))


def evaluate(runtime, rows, scorer, log):
    records = []
    for i, (row, loaded) in enumerate(upcoming(runtime, rows)):
        scorer.frame(row, loaded, records)
        if (i+1) % 100 == 0 or i+1 == len(rows):
            log(f'{i+1}/{len(rows)} frames')
    return pd.DataFrame(records)


SYSTEMS = (('PPO', 'ppo_{}'), ('Uniform', 'uniform_{}'), ('AdaRadar', 'adaradar_{}'), ('Learned ECDQ, UWCR model', 'ecdq_uwcr_{}'), ('Learned ECDQ, RADIal model', 'ecdq_radial_{}'), ('PPO without power matching', 'ppo_unmatched_{}'), ('PPO at the entropy-coded rate', 'ppo_coded_{}'))


def pooled_scores(g):
    return dict(bpcs=g.bpcs.mean(), bpcs_coded=g.bpcs_coded.mean() if 'bpcs_coded' in g else math.nan, labels=100*(1-g.labels_lost.sum()/max(g.labels_detected.sum(), 1)), labels_lost=int(g.labels_lost.sum()), labels_detected=int(g.labels_detected.sum()),
                robust=100*(1-g.robust_lost.sum()/max(g.robust.sum(), 1)), robust_lost=int(g.robust_lost.sum()), robust_original=int(g.robust.sum()), false=g.robust_new.mean(), rd=g.rd.mean(), score_change_db=g.score_change_db.mean(), spectrum_nmse=g.spectrum_nmse.mean())


def equal_rates(frame):
    rows = [dict(point=tag, system=system, method=name.format(tag), **pooled_scores(g)) for tag in TAGS for system, name in SYSTEMS for g in [frame.loc[frame.method.eq(name.format(tag))]] if len(g)]
    rows += [dict(point='fixed', system=system, method=method, **pooled_scores(frame.loc[frame.method.eq(method)])) for system, method in (('BAQ', 'baq_1bit'), ('BAQ', 'baq_2bit'), ('BAQ', 'baq_3bit'), ('Zero-filled', 'zero_filled'))]
    return pd.DataFrame(rows)


def differences(frame, draws=2000):
    """95 % intervals of PPO minus every other method at equal rates, resampling whole sequences, and the difference in every sequence."""
    rng, rows, names = np.random.default_rng(SEED), [], sorted(frame.sequence.unique())
    draw, everything = rng.integers(0, len(names), (draws, len(names))), np.arange(len(names))
    columns = ['labels_lost', 'labels_detected', 'robust_lost', 'robust', 'robust_new', 'rd', 'spectrum_nmse']
    sums = {m: g.groupby('sequence')[columns].sum().assign(frames=g.groupby('sequence').size()).reindex(names) for m, g in frame.groupby('method')}
    share = lambda a, b: lambda s: 100*(1-s[a]/np.maximum(s[b], 1))
    statistics = dict(labels=share('labels_lost', 'labels_detected'), robust=share('robust_lost', 'robust'), false=lambda s: s['robust_new']/s['frames'], rd=lambda s: s['rd']/s['frames'], spectrum_nmse=lambda s: s['spectrum_nmse']/s['frames'])
    total = lambda table, index: {c: table[c].to_numpy(float)[index].sum(-1) for c in table.columns}
    pairs = [(tag, 'ppo_'+tag, name.format(tag), system) for tag in TAGS for system, name in SYSTEMS[1:5]]+[(tag, 'ppo_coded_'+tag, 'adaradar_'+tag, 'AdaRadar, entropy coded') for tag in TAGS]+[(tag, 'ecdq_uwcr_'+tag, 'ecdq_radial_'+tag, 'retrained minus transferred ECDQ') for tag in TAGS]
    for tag, a, b, name in pairs:
        for key, value in statistics.items():
            difference = lambda index: value(total(sums[a], index))-value(total(sums[b], index))
            spread, each = difference(draw), [round(float(difference(np.array([i]))), 3) for i in everything]
            rows.append(dict(point=tag, against=name, score=key, difference=float(difference(everything)), low=float(np.percentile(spread, 2.5)), high=float(np.percentile(spread, 97.5)), per_sequence=json.dumps(each)))
    return pd.DataFrame(rows)


def write_evaluation(folder, frame):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder/'RESULTS_BY_FRAME.csv', index=False)
    table, intervals = equal_rates(frame), differences(frame)
    table.to_csv(folder/'EQUAL_RATES.csv', index=False)
    intervals.to_csv(folder/'EQUAL_RATES_DIFFERENCES.csv', index=False)
    pd.DataFrame([dict(sequence=s, method=m, **pooled_scores(g)) for (s, m), g in frame.groupby(['sequence', 'method'], sort=False)]).to_csv(folder/'BY_SEQUENCE.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 80):
        print(table[['point', 'system', 'bpcs', 'labels', 'robust', 'false', 'rd', 'score_change_db', 'spectrum_nmse']].round(3).to_string(index=False), flush=True)
    return table, intervals


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def fit_features(runtime, out):
    """Feature screening and normalization on TRAIN frames and random allocations."""
    generator = torch.Generator(device=runtime.device).manual_seed(SEED+41)
    uniform = lambda *shape: torch.rand(shape, generator=generator, device=runtime.device, dtype=torch.float64)
    matrix, counts, episodes = [], [], 24
    for row, loaded in upcoming(runtime, even(runtime.rows['train'], FEATURE_FRAMES)):
        case = learning.Case(runtime, row, seed_of(row), cube=loaded)
        counts.append(len(case.found['points'])/learning.TILES)
        rho = 2**(uniform(episodes, learning.TILES)*math.log2(learning.RHO_RANGE[0]))
        q = learning.Q_RANGE[0]+torch.floor((learning.Q_RANGE[1]-learning.Q_RANGE[0]+1)*uniform(episodes, learning.TILES))
        price = learning.PRICE_RANGE[0]*(learning.PRICE_RANGE[1]/learning.PRICE_RANGE[0])**uniform(episodes)
        for step in range(learning.ROUNDS):
            part = slice(2*step, 2*step+2)
            matrix.append(learning.raw_states(case.features[None].expand(2, -1, -1), rho[part], q[part], learning.ROUNDS-step, price[part]).reshape(2*learning.TILES, -1))
    fitted = learning.fit_features(torch.cat(matrix))
    fitted['weak_scale'], fitted['detections_per_tile'] = WEAK_SCALE, float(np.median(counts))
    pd.DataFrame(fitted['rows']).to_csv(out/'tables/feature_selection.csv', index=False)
    torch.save(fitted, out/'feature_normalizer.pt')
    return fitted


def screen_frame(case, allocations, weak_scale):
    rows = []
    for name, tag, rho, q in allocations:
        reward, totals, *_ = case.evaluate(rho, q, 0., weak_scale)
        rows.append(dict(method=name, point=tag, record_name=case.row.record_name, sequence=case.row.sequence, cost=-float(reward.sum()), **totals))
    return rows


def screen_references(runtime, rows, fitted):
    """AdaRadar and every uniform q at its rates on the screen frames, and the budgets of every frame."""
    records, budgets = [], {}
    for row, loaded in upcoming(runtime, rows):
        case, limits = learning.Case(runtime, row, seed_of(row), features=False, cube=loaded), []
        for tag, ratio in POINTS:
            spectrum, bits, _ = adaradar_code(case.original['spectrum'], ratio)
            received = runtime.receive_spectrum(spectrum)
            tile, error = case.outcomes(received), (received['RD']-case.original['RD'])[case.valid]
            limits.append(bits['total']/case.cube.numel())
            records.append(dict(method='adaradar', point=tag, record_name=row.record_name, sequence=row.sequence, cost=math.nan, bpcs=limits[-1], rd=float(error.square().mean().sqrt()), robust=case.robust, labels=case.labels,
                                lost=float(tile['robust_lost'].sum()), false=float(tile['robust_new'].sum()), miss=float(tile['miss'].sum())))
        budgets[row.record_name] = limits
        for level in UNIFORM_Q:
            q = case.s0.new_full((len(limits), learning.TILES), float(level))
            rho, _ = learning.scale_to_budget(case.table(), torch.ones_like(q), q, q.new_tensor(limits))
            records += screen_frame(case, [(f'uniform_q{level}', tag, rho[i], q[i]) for i, tag in enumerate(TAGS)], fitted['weak_scale'])
    return records, budgets


def screen_policy(runtime, policy, fitted, rows, budgets):
    records = []
    for row, loaded in upcoming(runtime, rows):
        case = learning.Case(runtime, row, seed_of(row), cube=loaded)
        plan = learning.allocate(policy, fitted, case.table(), case.features, budgets[row.record_name])
        records += [dict(r, price=a['price'], policy_rho=a['policy_rho']) for r, a in zip(screen_frame(case, [('ppo', tag, a['rho'], a['q']) for tag, a in zip(TAGS, plan)], fitted['weak_scale']), plan)]
    return records


def pooled(table):
    g = table.groupby('point', sort=False)
    total = g[['lost', 'robust', 'miss', 'labels']].sum()
    return pd.DataFrame(dict(bpcs=g.bpcs.mean(), labels=100*(1-total.miss/total.labels.clip(lower=1)), robust=100*(1-total.lost/total.robust.clip(lower=1)), false=g.false.mean(), rd=g.rd.mean(), cost=g.cost.mean()))


def choose_uniform(references):
    """For each rate the uniform q with the lowest detection cost on the screen frames."""
    table = references.loc[references.method.str.startswith('uniform')].groupby(['point', 'method']).cost.mean().unstack()
    return {tag: int(table.loc[tag].idxmin().split('_q')[1]) for tag in TAGS}


def rank(screened, references, uniform_q):
    """The rule of the RADIal run over all checkpoints of all arms."""
    ada = pooled(references.loc[references.method.eq('adaradar')])
    uniform, rows = pooled(pd.concat([references.loc[references.method.eq(f'uniform_q{q}') & references.point.eq(tag)] for tag, q in uniform_q.items()])), []
    for (arm, update), g in screened.groupby(['arm', 'update'], sort=True):
        ours = pooled(g)
        won = pd.DataFrame(dict(labels=ours.labels >= ada.labels, robust=ours.robust > ada.robust, false=ours.false < ada.false, rd=ours.rd < ada.rd))
        ratio = np.log(ours.cost/uniform.cost)
        rows.append(dict(arm=int(arm), update=int(update), wins=int(won.to_numpy().sum()), log_cost_ratio=float(ratio.mean()), points_better_than_uniform=int((ratio < 0).sum()),
                         detail=json.dumps(dict(scores=json.loads(ours.round(4).to_json(orient='index')), won=json.loads(won.to_json(orient='index')), cost_ratio=json.loads(np.exp(ratio).round(4).to_json())))))
    return pd.DataFrame(rows).sort_values(['wins', 'log_cost_ratio', 'arm', 'update'], ascending=[False, True, True, True]).reset_index(drop=True)


def open_training(runtime, rows, pool):
    """Cases for learning.train with the next frames read ahead."""
    waiting = {}

    def open_case(position, following):
        for j in [position, *following]:
            if j not in waiting:
                waiting[j] = pool.submit(runtime.load, rows.iloc[j])
        row = rows.iloc[position]
        return learning.Case(runtime, row, seed_of(row), cube=waiting.pop(position).result())

    return open_case


def train_arm(runtime, out, arm):
    """One arm: PPO on TRAIN and the screen of its checkpoints on VALIDATION."""
    log, fitted = logger(f'arm_{arm}'), torch.load(out/'feature_normalizer.pt', map_location=runtime.device, weights_only=True)
    budgets, screen, screened = read_json(out/'work/screen_budgets.json'), even(runtime.rows['validation'], SCREEN_FRAMES), []

    def check(update, policy):
        torch.save(dict(actor=policy.state_dict()), out/'checkpoints'/f'arm_{arm}_update_{update:04d}.pt')
        table = pd.DataFrame(screen_policy(runtime, policy, fitted, screen, budgets)).assign(arm=arm, update=update)
        screened.append(table)
        pd.concat(screened).to_csv(out/'work'/f'screen_arm_{arm}.csv', index=False)
        for tag, r in pooled(table).iterrows():
            log(f'  VALIDATION {update} {tag}: {r.bpcs:.3f} bpcs labels {r.labels:.2f} robust {r.robust:.2f} false {r["false"]:.2f} RD {r.rd:.2f} cost {r.cost:.2f}')

    rows = runtime.rows['train']
    with ThreadPoolExecutor(3) as pool:
        _, history = learning.train(open_training(runtime, rows, pool), len(rows), fitted, dict(TRAINING, updates=len(rows)//TRAINING['cubes'], **ARMS[arm]), runtime.device, log, check)
    pd.DataFrame(history).assign(arm=arm).to_csv(out/'tables'/f'training_arm_{arm}.csv', index=False)


@torch.no_grad()
def symbols(runtime, rows, streams, count, generator, rng, log, label):
    """Random coded components of whole-map ECDQ streams at steps drawn uniformly from the ladder."""
    features, targets = [], []
    for i, (row, loaded) in enumerate(upcoming(runtime, rows)):
        cube = runtime.cube(row, loaded)
        for _ in range(streams):
            stream = v13.encode_ecdq(cube, beta=LADDER[int(rng.integers(*CONTEXT['ladder_range']))], seed=seed_of(row))
            f, t = entropy.sample(entropy.compact(stream), count, generator)
            features.append(f)
            targets.append(t)
        if (i+1) % 2000 == 0 or i+1 == len(rows):
            log(f'{label} {i+1}/{len(rows)} frames')
    return torch.cat(features), torch.cat(targets)


def train_context(runtime, out):
    """The ECDQ context model on the UWCR training sequences: from scratch and from the RADIal weights; VALIDATION keeps the better."""
    log, p = logger('context'), CONTEXT
    generator, rng = torch.Generator(device=runtime.device).manual_seed(SEED), np.random.default_rng(SEED)
    rows_t, targets_t = symbols(runtime, runtime.rows['train'], 1, p['samples_per_frame'], generator, rng, log, 'TRAIN')
    rows_v, targets_v = symbols(runtime, even(runtime.rows['validation'], SCREEN_FRAMES), p['selection_streams'], p['samples_per_frame'], generator, rng, log, 'VALIDATION selection')
    log(f'{len(rows_t)} TRAIN and {len(rows_v)} VALIDATION symbols')
    tables, best = [], (math.inf, None, None)
    for start in ('scratch', 'radial'):
        torch.manual_seed(SEED)
        model = entropy.ContextModel().to(runtime.device) if start == 'scratch' else context_model(PACKAGE/'entropy_model_v20.pt', runtime.device)
        history, epoch = entropy.train(model, rows_t, targets_t, rows_v, targets_v, epochs=p['epochs'], batch=p['batch'], lr=p['lr'], seed=SEED, log=lambda r: log(start, json.dumps(r)))
        tables.append(pd.DataFrame(history).assign(start=start, chosen_epoch=epoch))
        value = min(r['val_bits_per_symbol'] for r in history)
        if value < best[0]:
            best = (value, start, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    pd.concat(tables).to_csv(out/'tables/context_model_training.csv', index=False)
    torch.save(best[2], out/'entropy_model_uwcr.pt')
    write_json(out/'work/context.json', dict(start=best[1], val_bits_per_symbol=best[0], radial_val_bits_per_symbol=float(tables[1].val_bits_per_symbol.iloc[0]), sha256=sha(out/'entropy_model_uwcr.pt')))
    log('context model kept:', best[1], best[0])


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def run_workers(args, jobs, folder):
    """One process per job, at most WORKERS at a time; a failed worker stops the stage and keeps everything written."""
    waiting, active, failed = list(jobs), {}, []
    while (waiting or active) and not failed:
        while waiting and len(active) < WORKERS:
            job = waiting.pop(0)
            stream = open(folder/f'{job}.log', 'x', encoding='utf-8')
            active[job] = (subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--stage', args.stage, '--worker', job, '--dataset-root', str(args.dataset_root), '--out', str(args.out), '--device', args.device], stdout=stream, stderr=subprocess.STDOUT), stream)
        time.sleep(1)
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


def load_choice(folder, frozen, device):
    for name in ('checkpoint', 'normalizer', 'context_model'):
        if sha(Path(folder)/frozen[name]) != frozen[name+'_sha256']:
            raise ValueError(f'The frozen {name} changed.')
    fitted = torch.load(Path(folder)/frozen['normalizer'], map_location=device, weights_only=True)
    actor = learning.DeltaPolicy(len(fitted['names']), device)
    actor.load_state_dict(torch.load(Path(folder)/frozen['checkpoint'], map_location=device, weights_only=True)['actor'])
    models = dict(uwcr=context_model(Path(folder)/frozen['context_model'], device), radial=context_model(PACKAGE/'entropy_model_v20.pt', device))
    return actor.eval(), fitted, models


def evaluation_rows(runtime, stage):
    return runtime.rows['test'] if stage == 'test' else even(runtime.rows['validation'], REPORT_FRAMES)


def evaluate_share(runtime, out, stage, index):
    package = PACKAGE if stage == 'test' else out
    frozen = read_json(package/'FROZEN_CHOICE.json')
    actor, fitted, models = load_choice(package, frozen, runtime.device)
    rows = evaluation_rows(runtime, stage)
    rows = rows.loc[rows.sequence.eq(sorted(rows.sequence.unique())[index])].reset_index(drop=True)
    evaluate(runtime, rows, Scorer(runtime, actor, fitted, frozen['uniform_q'], models), logger(f'part_{index}')).to_pickle(out/'work'/f'part_{index}.pkl')


def merge_evaluation(args, out, folder):
    jobs = [f'part_{i}' for i in range(4)]
    run_workers(args, jobs, out/'work')
    return write_evaluation(folder, pd.concat([pd.read_pickle(out/'work'/f'{job}.pkl') for job in jobs], ignore_index=True))


def run_train(args, runtime, out, expected):
    log = logger()
    fitted = fit_features(runtime, out)
    log('features kept:', len(fitted['names']), 'median detections per tile:', round(fitted['detections_per_tile'], 3), 'weak peaks are divided by', fitted['weak_scale'])
    references, budgets = screen_references(runtime, even(runtime.rows['validation'], SCREEN_FRAMES), fitted)
    references = pd.DataFrame(references)
    references.to_csv(out/'tables/screen_references.csv', index=False)
    write_json(out/'work/screen_budgets.json', budgets)
    uniform_q = choose_uniform(references)
    log('uniform q per rate:', json.dumps(uniform_q))
    for name in ('adaradar', *(f'uniform_q{q}' for q in UNIFORM_Q)):
        print(name, pooled(references.loc[references.method.eq(name)]).round(3).to_string(), sep='\n', flush=True)
    if runtime.device.type == 'cuda':
        torch.cuda.empty_cache()
    run_workers(args, ['context', *(f'arm_{i}' for i in range(len(ARMS)))], out/'work')
    screened = pd.concat([pd.read_csv(out/'work'/f'screen_arm_{i}.csv') for i in range(len(ARMS))])
    screened.to_csv(out/'tables/screen.csv', index=False)
    ranking = rank(screened, references, uniform_q)
    ranking.to_csv(out/'CHECKPOINT_RANKING.csv', index=False)
    best, context = ranking.iloc[0], read_json(out/'work/context.json')
    checkpoint = f'checkpoints/arm_{int(best.arm)}_update_{int(best["update"]):04d}.pt'
    frozen = dict(revision=REVISION, arm=int(best.arm), update=int(best['update']), robust_new_weight=ARMS[int(best.arm)]['robust_new_weight'], checkpoint=checkpoint, checkpoint_sha256=sha(out/checkpoint), normalizer='feature_normalizer.pt', normalizer_sha256=sha(out/'feature_normalizer.pt'),
                  features=len(fitted['names']), context_model='entropy_model_uwcr.pt', context_model_sha256=sha(out/'entropy_model_uwcr.pt'), context=context, uniform_q=uniform_q, wins=int(best.wins), log_cost_ratio=float(best.log_cost_ratio), selection_rule=SELECTION_RULE, test_used_for_selection=False)
    write_json(out/'FROZEN_CHOICE.json', frozen)
    log('FROZEN:', json.dumps({k: frozen[k] for k in ('arm', 'update', 'wins', 'log_cost_ratio', 'uniform_q', 'context')}))
    merge_evaluation(args, out, out/'validation')
    write_json(out/'COMPLETED.json', dict(completed=True, stage='train', context=expected, test_evaluated=False, frozen=frozen))
    log('Training stage COMPLETE. No test sequence was opened.')


def run_test(args, runtime, out, expected):
    log, frozen = logger(), read_json(PACKAGE/'FROZEN_CHOICE.json')
    if frozen['test_used_for_selection'] is not False:
        raise ValueError('The package holds no choice frozen on VALIDATION.')
    merge_evaluation(args, out, out/'test')
    write_json(out/'COMPLETED.json', dict(completed=True, stage='test', context=expected, test_evaluated=True, frozen=frozen))
    log('Test stage COMPLETE.')


def run_check(runtime, out, stage):
    """The fast code against the published tile-by-tile code on this device, one scored frame, and the time of an update."""
    from radar_sim.radial_adaptive_gpu_physics import static_features
    device, checks, seconds = runtime.device, {}, {}
    rows, codec = even(runtime.rows['test' if stage == 'test' else 'train'], 1).iloc[:4], runtime.codec
    generator = torch.Generator(device=device).manual_seed(5)
    note = lambda key, value: checks.__setitem__(key, max(checks.get(key, 0.), float(value)))
    fitted = dict(indices=torch.arange(len(learning.NAMES), device=device), mean=torch.zeros(len(learning.NAMES), device=device, dtype=torch.float64), std=torch.ones(len(learning.NAMES), device=device, dtype=torch.float64), names=list(learning.NAMES), weak_scale=1.)
    actor = learning.DeltaPolicy(len(learning.NAMES), device)
    if stage != 'test':  # the check of the test stage opens no test frame
        for _, row in rows.iterrows():
            case = learning.Case(runtime, row, seed_of(row))
            source = codec.published_source(case.cube, seed_of(row))
            note('features', (static_features(codec, source, codec.maps(case.cube))-case.features).abs().max())
            for _ in range(3):
                rho = torch.randint(3, 101, (learning.TILES,), generator=generator, device=device).to(torch.float64)/100
                q = torch.randint(4, 8, (learning.TILES,), generator=generator, device=device).to(torch.float64)
                old, meta = cap.CapPhysics.encode(codec, source, rho, q)
                new, fast = codec.encode(case.source, rho, q, 'none')
                note('codec', (old-new).abs().max()/old.abs().max())
                note('bits', (meta['tile_bits']-fast['tile_bits']).abs().max())
                note('rate', abs(float(codec.rates(case.table(), rho, q))-float(meta['bpcs'])))
                reward, totals, *_ = case.evaluate(rho, q, .3, 1., codec.training_filter)
                quick, found = case.reward(rho, q, .3, 1.)
                note('counts', max(abs(a-b) for a, b in zip(found[1:].tolist(), (totals['lost'], totals['false'], totals['miss']))))
                note('reward', (reward-quick).abs().sum()/reward.abs().sum())
        if checks['codec'] > 1e-6 or checks['bits'] > 1e-6 or checks['rate'] > 1e-9 or checks['counts'] > 0 or checks['reward'] > 1e-4 or checks['features'] > 1e-6:
            raise AssertionError(f'The fast code differs from the published code: {checks}')
        few = runtime.rows['train'].iloc[::700].reset_index(drop=True)
        with ThreadPoolExecutor(3) as pool:
            begun = time.time()
            learning.train(open_training(runtime, few, pool), len(few), fitted, dict(TRAINING, updates=3, checkpoint_every=10, **ARMS[2]), device, lambda *a: None)
            seconds['update'] = (time.time()-begun)/3
        model = context_model(PACKAGE/'entropy_model_v20.pt', device)
        scorer, records, begun = Scorer(runtime, actor, fitted, {tag: 5 for tag in TAGS}, dict(uwcr=model, radial=model)), [], time.time()
        for _, row in rows.iloc[:2].iterrows():
            scorer.frame(row, None, records)
        seconds['scored_frame'] = (time.time()-begun)/2
        frame = pd.DataFrame(records)
        if not np.allclose(frame.loc[frame.method.str.startswith('ecdq_uwcr')].bpcs, frame.loc[frame.method.str.startswith('ecdq_radial')].bpcs):
            raise AssertionError('Equal context models must give equal rates.')
        checks['rates'] = {m: round(float(g.bpcs.mean()), 3) for m, g in frame.groupby('method', sort=False)}
    else:
        load_choice(PACKAGE, read_json(PACKAGE/'FROZEN_CHOICE.json'), device)
    result = dict(passed=True, stage=stage, checks=checks, seconds=seconds, frames={k: len(v) for k, v in runtime.rows.items()}, gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu', gpu_memory_gb=torch.cuda.max_memory_allocated(device)/1e9 if device.type == 'cuda' else 0.)
    write_json(str(out)+'.CHECK.json', result)
    print(json.dumps(result, indent=1), flush=True)


def run_pilot(runtime, out, updates=240):
    """A short look at one arm before the full run, on TRAIN and a few VALIDATION frames; it writes nothing the study uses."""
    log = logger('pilot')
    (out/'tables').mkdir(parents=True)
    fitted = fit_features(runtime, out)
    screen = even(runtime.rows['validation'], 30)
    references, budgets = screen_references(runtime, screen, fitted)
    references = pd.DataFrame(references)
    q = choose_uniform(references)
    log('features', len(fitted['names']), 'weak scale', fitted['weak_scale'], 'uniform q', json.dumps(q))
    for name in ('adaradar', *(f'uniform_q{level}' for level in UNIFORM_Q)):
        print(name, pooled(references.loc[references.method.eq(name)]).round(3).to_string(), sep='\n', flush=True)

    def check(update, policy):
        table = pd.DataFrame(screen_policy(runtime, policy, fitted, screen, budgets))
        g = table.groupby('point', sort=False)
        print(f'update {update}', pooled(table).assign(q=g.q.mean(), rho=g.rho.mean(), policy_rho=g.policy_rho.mean(), price=g.price.median()).round(4).to_string(), sep='\n', flush=True)

    rows = runtime.rows['train']
    with ThreadPoolExecutor(3) as pool:
        learning.train(open_training(runtime, rows, pool), len(rows), fitted, dict(TRAINING, updates=updates, **dict(ARMS[2], checkpoint_every=80)), runtime.device, log, check)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', choices=('check', 'pilot', 'train', 'test'), required=True)
    for key in ('dataset-root', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', default='')
    args = parser.parse_args(argv)
    out, engineering = args.out.resolve(), torch.device(args.device).type != 'cuda'
    if not engineering:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    stage = 'test' if (PACKAGE/'FROZEN_CHOICE.json').is_file() else 'train'
    if (args.stage == 'test') != (stage == 'test') and args.stage != 'check':
        raise ValueError('The test stage needs a package with a frozen choice, and only the test stage may have one.')
    if args.worker:
        torch.set_num_threads(1)
        runtime = Runtime(args.dataset_root, stage, args.device, cache=out/'work/labels.pkl', engineering=engineering)
        kind, _, index = args.worker.partition('_')
        {'arm': lambda: train_arm(runtime, out, int(index)), 'context': lambda: train_context(runtime, out), 'part': lambda: evaluate_share(runtime, out, stage, int(index))}[kind]()
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.stage in ('check', 'pilot'):
        runtime = Runtime(args.dataset_root, stage, args.device, cache=str(out)+'.labels.pkl', engineering=engineering)
        run_check(runtime, out, stage) if args.stage == 'check' else run_pilot(runtime, out)
        return
    if read_json(str(out)+'.CHECK.json').get('passed') is not True:
        raise ValueError('Run the check first.')
    out.mkdir(parents=True)  # never overwrite a study
    for name in ('work', 'tables', 'checkpoints'):
        (out/name).mkdir()
    runtime = Runtime(args.dataset_root, stage, args.device, cache=out/'work/labels.pkl', engineering=engineering)
    files = [Path(__file__), *sorted((ROOT/'radar_sim').glob('*.py')), *sorted(p for p in PACKAGE.rglob('*') if p.is_file())]
    expected = dict(revision=REVISION, dataset=str(runtime.root), device=args.device, torch=torch.__version__, seed=SEED, configuration=CONFIG, frames={k: len(v) for k, v in runtime.rows.items()}, sources={str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in files})
    write_json(out/'manifest.json', expected)
    (run_train if args.stage == 'train' else run_test)(args, runtime, out, expected)


if __name__ == '__main__':
    main()
