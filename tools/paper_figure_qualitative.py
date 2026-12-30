"""Fig. 3 of the paper: one RADIal validation cube as original, PPO, and AdaRadar at the same rate.

The cube is frame 267 of RECORD@2020-11-22_12.49.56. Of the ten validation cubes with at least three annotations, it is the one
closest to the median robust-detection gain over AdaRadar whose annotations can be drawn. AdaRadar codes the cube first, and its
rate is the budget of the policy, as in the test run.

Each method is one column: its RD map above its bird's-eye view, both with range to the right, so that an object lines up across
them. The RD maps show all of Doppler, centred on bin 0. The counts in the titles cover the whole map, not only the range shown.

Needs the RADIal data (docs/DATASETS.md) and the FFTRadNet files (docs/THIRD_PARTY.md). The camera image is for reference only;
without the camera file of the recording its panel stays empty.

python -B tools/paper_figure_qualitative.py --dataset-root /data/RADIal --reference-root /src/RADIal [--device cuda:0] [--out outputs/figure_qualitative]
"""
from __future__ import annotations

import argparse
import importlib.util
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
DOPPLER, LATERAL, BIN_M = (-128, 128), (-10., 10.), .2  # all of Doppler, the lateral extent of the scene, metres per range bin


@torch.no_grad()
def compute(args):
    """The three panels, the camera image or None, the labels of the frame, their boxes and their RD bins."""
    spec = importlib.util.spec_from_file_location('run_radial_full', ROOT/'tools/run_radial_full.py')
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    learning, codec, detector = R.learning, R.codec, R.fftradnet
    dataset = R.data.prepare_dataset(args.dataset_root, args.reference_root)
    runtime = R.build(dataset, R.PACKAGE/'GLOBAL_SPLIT_FULL.csv', args.device, 'train')  # this stage holds no test cube
    name = f'{args.recording}_frame_{args.frame:06d}'
    row = runtime.roster('validation').set_index('record_name', drop=False).loc[name]
    actor, fitted = R.load_policy(R.PACKAGE, R.common.read_json(R.PACKAGE/'FROZEN_POLICY.json'), runtime.device)
    net, config = detector.load(R.PACKAGE/R.V17.FFTRADNET_FILES['model'], R.PACKAGE/R.V17.FFTRADNET_FILES['config'], R.PACKAGE/R.O.WEIGHTS, runtime.device)
    stats, alpha, margin = config['dataset']['statistics'], R.O.frozen_alphas()['ca']['a1'], 10**(R.V13.MARGIN_DB/10)

    case = learning.Case(runtime, row, R.seed_of(row))
    original = case.original
    spectrum, bits = R.adaradar.compress(original['spectrum'], args.ratio, R.O.ADARADAR_BITS, stats['input_mean'], stats['input_std'])
    budget = bits['total']/case.cube.numel()
    chosen = learning.allocate(actor, fitted, case.table(), case.features, [budget])[0]
    decoded, meta = runtime.codec.encode(case.source, chosen['rho'], chosen['q'])
    received = [('Original', 32., original), ('PPO', float(meta['bpcs']), runtime.receive(decoded)), ('AdaRadar', budget, runtime.receive_spectrum(spectrum))]

    stable = codec.stable_peaks(original['detector'], alpha, margin)
    near_original = codec.neighbourhood_max(codec.peak_scores(original['detector']), 2, 2)
    panels, first = [], None
    for title, bpcs, r in received:
        near = codec.neighbourhood_max(codec.peak_scores(r['detector']), 2, 2)
        lost, new = stable & (near <= alpha), codec.stable_peaks(r['detector'], alpha, margin) & (near_original <= alpha/margin)
        detection, segmentation = detector.predict(net, detector.network_input(r['spectrum'], config)[None])
        prediction, free = detector.decode(detection[0], config), segmentation[0, 0].cpu().numpy()
        first = first or (prediction, free)
        agree = detector.agreement(first[0], prediction)
        panels.append(dict(title=title, bpcs=bpcs, robust=int(stable.sum()), lost=torch.nonzero(lost).cpu().numpy(), new=torch.nonzero(new).cpu().numpy(), RD=r['RD'].cpu().numpy(), seg=free,
                           boxes=detector.official_objects(prediction, .5)[0], kept=agree['objects_kept'], total=agree['objects_original'], fs=float(detector.freespace_iou(first[1][None], free[None]))))
        p = panels[-1]
        print(f"{title}: {bpcs:.3f} bpcs, robust kept {p['robust']-len(p['lost'])}/{p['robust']}, false {len(p['new'])}, objects {p['kept']}/{p['total']}, free-space IoU {p['fs']:.2f}", flush=True)

    labels = dataset.labels[dataset.labels.annotation_evaluable & dataset.labels.Difficult.eq(0)]
    labels = labels[labels.record_name.eq(name)].reset_index(drop=True)
    boxes = detector.boxes(labels.range_m.to_numpy(float), labels.azimuth_deg.to_numpy(float))
    bins = runtime.codec.label_bins(labels, dict(ranges=runtime.codec.ranges, vel=runtime.codec.vel), 'RD').cpu().numpy()
    camera, image = dataset.events[args.recording].get('camera'), None
    if camera and Path(camera['filename']).suffix == '.mjpg':
        events = camera['events']
        k = int((events.timestamp-row.timestamp_us).abs().idxmin())
        with open(camera['filename'], 'rb') as stream:
            stream.seek(int(events.offset[k]))
            image = np.asarray(Image.open(io.BytesIO(stream.read(int(events.datasize[k])))).convert('RGB'))
    return panels, image, labels, boxes, bins


def centred(points, far):
    """Native [range bin, Doppler bin] points as (range m, Doppler bin about 0), up to the end of the range axis."""
    if not len(points):
        return np.zeros(0), np.zeros(0)
    distance, doppler = points[:, 0]*BIN_M, (points[:, 1]+128) % 256-128
    inside = (distance <= far) & (doppler >= DOPPLER[0]) & (doppler < DOPPLER[1])
    return distance[inside], doppler[inside]


def draw(panels, image, labels, truth, bins, stem, far=70.):
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8, 'axes.titlesize': 8, 'axes.linewidth': .5, 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.16, 2.05), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=.015, h_pad=.01, wspace=.015, hspace=.005)
    grid = fig.add_gridspec(2, 4, width_ratios=[.92, 1, 1, 1], height_ratios=[1.06, 1])
    maps = [np.fft.fftshift(p['RD'], axes=1)[:int(far/BIN_M)].T for p in panels]
    low, high = np.percentile(panels[0]['RD'][:250], 5), np.percentile(panels[0]['RD'][:250], 99.9)
    distance, angle = np.meshgrid(np.arange(257)*.4, np.radians((np.arange(225)-112)*.8), indexing='ij')
    forward, right = distance*np.cos(angle), -distance*np.sin(angle)

    ax = fig.add_subplot(grid[0, 0])
    if image is None:
        ax.text(.5, .5, 'camera file\nnot available', transform=ax.transAxes, ha='center', va='center')
    else:
        x0, x1 = max(0, int(labels.x1_pix.min())-60), min(image.shape[1], int(labels.x2_pix.max())+60)
        y0, y1 = max(0, int(labels.y1_pix.min())-60), min(image.shape[0], int(labels.y2_pix.max())+60)
        ax.imshow(image[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        for _, label in labels.iterrows():
            ax.add_patch(Rectangle((label.x1_pix, label.y1_pix), label.x2_pix-label.x1_pix, label.y2_pix-label.y1_pix, fill=False, ec='#00C000', lw=.9))
    ax.set_axis_off()
    ax.set_title('Camera and labels\n(reference only)', pad=2)
    ax = fig.add_subplot(grid[1, 0])
    ax.set_axis_off()
    key = [Line2D([], [], ls='none', marker='o', mfc='none', mec='0.35', ms=5, label='label'), Line2D([], [], ls='none', marker='x', color='red', ms=4, label='lost robust detection'),
           Line2D([], [], ls='none', marker='+', color='darkorange', ms=5, label='added false peak'), Patch(fc='none', ec='black', ls='--', label='label box'),
           Patch(fc='red', ec='red', label='FFTRadNet box'), Patch(fc='#7CCB7C', ec='none', label='predicted free space')]
    ax.legend(handles=key, loc='center', ncol=1, fontsize=7, frameon=True, framealpha=1, edgecolor='.7', borderpad=.35, labelspacing=.22, handlelength=1.3, handletextpad=.5)

    for i, p in enumerate(panels):
        top = fig.add_subplot(grid[0, i+1])
        top.imshow(maps[i], origin='lower', aspect='auto', cmap='viridis', vmin=low, vmax=high, extent=(0., far, *DOPPLER), interpolation='nearest')
        top.scatter(*centred(bins, far), s=30, facecolors='none', edgecolors='white', linewidths=.9, zorder=3)
        for points, marker, color, size in ((p['lost'], 'x', 'red', 11), (p['new'], '+', 'orange', 15)):
            top.scatter(*centred(points, far), s=size, marker=marker, c=color, linewidths=.8, zorder=4)
        name = f"{p['title']}, 32 bpcs" if i == 0 else f"{p['title']}, {p['bpcs']:.2f} bpcs ({32/p['bpcs']:.1f}\u00d7)"
        top.set_title(f"{name}\n{p['robust']-len(p['lost'])}/{p['robust']} robust kept, {len(p['new'])} false peak{'' if len(p['new']) == 1 else 's'}", pad=2)
        top.set_yticks((-100, 0, 100))
        top.tick_params(direction='in', length=2, pad=1.5, labelbottom=False)
        bottom = fig.add_subplot(grid[1, i+1], sharex=top)
        bottom.pcolormesh(forward, right, (p['seg'] >= .5).astype(float), cmap=matplotlib.colors.ListedColormap(['white', '#7CCB7C']), shading='flat', rasterized=True)
        for b in truth:
            bottom.add_patch(Rectangle((b[1], -b[2]), b[3]-b[1], b[2]-b[0], fill=False, ec='black', lw=.9, ls='--', zorder=4))
        for b in p['boxes']:
            bottom.add_patch(Rectangle((b[1], -b[2]), b[3]-b[1], b[2]-b[0], fill=True, fc='red', ec='red', lw=.5, alpha=.85, zorder=3))
        bottom.set_xlim(0., far)
        bottom.set_ylim(LATERAL[1], LATERAL[0])  # forward to the right, the driver's left up
        bottom.set_xlabel('Range (m)', labelpad=1)
        bottom.tick_params(direction='in', length=2, pad=1.5)
        note = f"{p['kept']}/{p['total']} objects" if i == 0 else f"{p['kept']}/{p['total']} objects, free-space IoU {p['fs']:.2f}"
        bottom.text(.985, .05, note, transform=bottom.transAxes, ha='right', va='bottom', fontsize=7, bbox=dict(fc='white', ec='none', alpha=.8, pad=.8), zorder=5)
        if i == 0:
            top.set_ylabel('Doppler bin', labelpad=1)
            bottom.set_ylabel('Lateral (m)', labelpad=1)
        else:
            top.set_yticklabels([])
            bottom.set_yticklabels([])
    for suffix in ('.pdf', '.png'):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)
    print('saved', stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--recording', default='RECORD@2020-11-22_12.49.56', help='a validation recording')
    parser.add_argument('--frame', type=int, default=267)
    parser.add_argument('--ratio', type=float, default=12.57, help="AdaRadar's pruning parameter; it sets the rate of both methods")
    parser.add_argument('--range-m', type=float, default=70., help='right end of the range axis')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path, default=ROOT/'outputs/figure_qualitative')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw(*compute(args), args.out/'fig_qualitative_radial_ppo', args.range_m)


if __name__ == '__main__':
    main()
