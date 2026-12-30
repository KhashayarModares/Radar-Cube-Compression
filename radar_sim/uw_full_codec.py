"""The RADIal codec of radial_full_codec.py on UW frames: 8 channels, 255 chirps, 128 samples, 64 tiles of 32 x 16 cells.

Nothing of the method differs from RADIal: noise-referenced step, subtractive dither, shared mask, noise filling, power matching of
the retained cells (rule ``excess``) and the same rate accounting. Only the grid does. 255 chirps do not divide by 32, so the last
Doppler row of tiles holds 31 chirps. All tiles are computed at once on a grid padded to 256 rows. The padded row is absent: it has
no energy, is ranked last, and is never counted, coded, filled or decoded.

``encode`` with the filter ``none`` equals CapPhysics.encode on this geometry; the run checks that on real frames.
"""
from __future__ import annotations

import math

import torch

from . import radial_cap_codec as cap
from .radial_adaptive_gpu_physics import ca_cfar, cyclic_cfar
from .radial_full_codec import ALLOWANCE, FILTERS, group_quantile
from .radial_full_codec import FullPhysics as RadialFull
from .uw_ppo_physics import UWPPOPhysics

v13, EPS = cap.v13, 1e-12
DOPPLER_TILES, RANGE_TILES = 8, 8
TILES, ROWS, COLUMNS = DOPPLER_TILES*RANGE_TILES, 32, 16
CELLS = ROWS*COLUMNS


def blocks(x):
    """[..., 256, 128] to [..., 64 tiles, 32, 16] in the tile order of the codec."""
    lead = x.shape[:-2]
    return x.reshape(*lead, DOPPLER_TILES, ROWS, RANGE_TILES, COLUMNS).movedim(-2, -3).reshape(*lead, TILES, ROWS, COLUMNS)


def unblocks(x):
    lead = x.shape[:-3]
    return x.reshape(*lead, DOPPLER_TILES, RANGE_TILES, ROWS, COLUMNS).movedim(-3, -2).reshape(*lead, DOPPLER_TILES*ROWS, RANGE_TILES*COLUMNS)


class FullPhysics(UWPPOPhysics):
    decoder_filter, training_filter = RadialFull.decoder_filter, RadialFull.training_filter
    gain = staticmethod(RadialFull.gain)

    def __init__(self, device='cuda:0', engineering=False):
        super().__init__(device, engineering)
        self.missing = DOPPLER_TILES*ROWS-self.shape[1]  # padded chirps: 1
        self.present = blocks(self.pad(torch.ones(self.shape[1:], dtype=torch.bool, device=self.device)))
        self.cells = self.present.sum((1, 2)).to(torch.float64)  # 512, and 496 in the last Doppler row
        self.position_bits = max(1, (CELLS-1).bit_length())  # 9 for 512 and for 496 cells
        if any(max(1, (int(n)-1).bit_length()) != self.position_bits for n in self.cells.unique()):
            raise AssertionError('A position needs the same number of bits in every tile.')

    def pad(self, x):
        """Append the absent chirps after the last shifted Doppler row."""
        return torch.cat((x, x.new_zeros((*x.shape[:-2], self.missing, x.shape[-1]))), -2)

    @torch.no_grad()
    def prepare(self, cube, seed=0):
        """The quantities of CapPhysics.prepare for all tiles at once, with its dither and fill for the same seed."""
        if not isinstance(cube, torch.Tensor) or cube.device != self.device or tuple(cube.shape) != tuple(self.shape) or not torch.is_complex(cube):
            raise ValueError('Expected a device-resident complex cube [channel, chirp, sample].')
        spectrum = torch.fft.fftshift(torch.fft.fft2(cube.to(torch.complex128), dim=(1, 2), norm='ortho'), dim=(1, 2))
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        real = dict(generator=generator, device=self.device, dtype=torch.float64)
        dither = torch.rand((2, *spectrum.shape), **real)-.5
        fill = torch.complex(torch.randn(spectrum.shape, **real), torch.randn(spectrum.shape, **real))/math.sqrt(2)
        z = blocks(self.pad(spectrum))  # [channel, tiles, 32, 16]
        power = z.abs().square()
        cells = torch.where(self.present, power.sum(0), torch.full_like(power[0], -1.)).reshape(TILES, -1)
        order = torch.argsort(cells, dim=1, descending=True, stable=True)
        position = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1], device=self.device).expand_as(order))
        whole, last = TILES-RANGE_TILES, ROWS-self.missing
        median = torch.cat((power[:, :whole].movedim(0, 1).reshape(whole, -1).median(1).values, power[:, whole:, :last].movedim(0, 1).reshape(RANGE_TILES, -1).median(1).values))
        fast = dict(z=torch.stack((z.real, z.imag)), power=power, dither=blocks(self.pad(dither)), fill=blocks(self.pad(fill)), position=position.reshape(TILES, ROWS, COLUMNS), cells=cells.clamp_min(0.), order=order)
        return dict(cube=cube, spectrum=spectrum, sigma=(median/(2*math.log(2))).sqrt(), cube_energy=spectrum.abs().square().sum(), fast=fast)

    def published_source(self, cube, seed=0):
        """The tile-by-tile source of the published codec, for the zero-filled reference and the checks."""
        return super().prepare(cube, seed)

    @torch.no_grad()
    def feature_maps(self, original):
        """The detectors of the range-Doppler map, already computed for ``original``, and of the range-angle map."""
        amplitude = torch.fft.fftshift(torch.fft.fft(original['spectrum']*self.angle_window, len(self.angles), dim=2), dim=2).abs().sum(dim=1)
        ra = 20*torch.log10(amplitude.clamp_min(torch.finfo(torch.float64).tiny))
        return dict(detectors=dict(RD=original['detector'], RA=ca_cfar(10.**(ra/10.))))

    @torch.no_grad()
    def features(self, source, post):
        """The 18 static descriptors of static_features, for all tiles at once."""
        cells, order, count = source['fast']['cells'], source['fast']['order'], self.cells
        energy = cells.sum(1)
        running = cells.gather(1, order).cumsum(1)
        probability = cells/energy.clamp_min(EPS)[:, None]
        entropy = -(probability*probability.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(1)/count.log()
        top = [running.gather(1, (torch.ceil(f*count).clamp_min(1).to(torch.int64)-1)[:, None])[:, 0]/energy.clamp_min(EPS) for f in (.01, .05, .10)]
        fractions = energy/source['cube_energy'].clamp_min(1e-12)
        future = fractions.sum()-fractions.cumsum(0)
        mean_power = source['cube_energy']/source['cube'].numel()
        tile = torch.arange(TILES, device=self.device)
        doppler, rng = tile//RANGE_TILES, tile % RANGE_TILES
        stop = (doppler*ROWS+ROWS).clamp_max(self.shape[1])
        physical = torch.stack(((doppler*ROWS+stop)/2/self.shape[1], (rng*COLUMNS+COLUMNS/2)/self.shape[2], torch.log((energy/(count*self.shape[0])+1e-12)/(mean_power+1e-12)).clamp(-12, 12), top[2], top[0], top[1], entropy,
                                torch.log1p(cells.max(1).values/(energy/count).clamp_min(EPS)), fractions, future), 1)
        summaries, present = [], []
        for kind, dims in (('RD', (0, 1)), ('RA', (0,))):
            shifted = {name: torch.fft.fftshift(post['detectors'][kind][name], dim=dims) for name in ('valid', 'base_peaks', 'score', 'noise')}
            groups = TILES if kind == 'RD' else RANGE_TILES
            group_of = lambda points: points[:, 0]//COLUMNS+(points[:, 1]//ROWS*RANGE_TILES if kind == 'RD' else 0)
            valid = torch.bincount(group_of(torch.nonzero(shifted['valid'])), minlength=groups).to(torch.float64)
            points = torch.nonzero(shifted['base_peaks'])
            group, score, noise = group_of(points), shifted['score'][points[:, 0], points[:, 1]], shifted['noise'][points[:, 0], points[:, 1]]
            number = torch.bincount(group, minlength=groups)
            margin, background = 10*torch.log10(score.clamp_min(1e-300)/1.25), 10*torch.log10(noise.clamp_min(1e-12))
            weak = torch.zeros(groups, dtype=torch.float64, device=self.device).scatter_add_(0, group, ((margin >= 0) & (margin <= 3)).to(torch.float64))/number.clamp_min(1)
            spread = group_quantile(background, group, number, .75)-group_quantile(background, group, number, .25)
            some = number > 0
            summary = torch.stack((weak, torch.where(some, group_quantile(margin, group, number, .1).clamp(-60, 60), self.tensor(-60.)), torch.where(some, spread.clamp(0, 120), self.tensor(0.)), number/valid.clamp_min(1)), 1)
            pick = tile if kind == 'RD' else rng
            summaries.append(summary[pick]); present.append((valid > 0)[pick])
        have = torch.stack(present)[..., None].to(torch.float64)
        stack = torch.stack(summaries)
        cfar = (stack*have).sum(0)/have.sum(0).clamp_min(1)
        cfar[:, 1] = torch.where(have[..., 0] > 0, stack[..., 1], self.tensor(torch.inf)).min(0).values.nan_to_num(posinf=0.)
        matrix = torch.cat((physical, cfar, have.amax(0)), 1)
        aggregates = torch.stack((matrix[:, 3].mean(), matrix[:, 2].std(unbiased=False), matrix[:, 3].std(unbiased=False)))
        return torch.cat((matrix, aggregates.expand(TILES, 3)), 1)

    def decode(self, f, sigma, kept, q, decoder_filter):
        """Quantize and rebuild all tiles from the arrays ``f``, in their precision. Returns the tiles, the integers, the mask and the fill power."""
        mask = f['position'] < kept[:, None, None]
        hidden = ~mask & self.present
        wide = (sigma.clamp_min(1e-12)*2.**(cap.Q_UNITY-q)).to(f['z'].dtype)[:, None, None]
        dither = f['dither']*wide
        integers = torch.round((f['z']+dither)/wide)
        decoded = (integers*wide-dither)*mask
        rebuilt = torch.complex(decoded[0], decoded[1])
        power = (f['power']*hidden).sum((0, 2, 3))/(hidden.sum((1, 2)).clamp_min(1)*self.shape[0])
        rebuilt = rebuilt*self.gain(rebuilt, wide, kept/self.cells*power, decoder_filter)
        return rebuilt+f['fill']*power.sqrt()[:, None, None]*hidden, integers, mask

    @torch.no_grad()
    def encode(self, source, rho, q, decoder_filter=None):
        rho, q = self.tensor(rho), self.tensor(q)
        if rho.shape != (TILES,) or q.shape != rho.shape:
            raise ValueError('Supply exactly one rho and q per tile.')
        if not bool(((rho > 0) & (rho <= 1) & (q >= 1) & (q <= 12) & (q == q.round())).all()):
            raise ValueError('Codec actions require 0<rho<=1 and integer 1<=q<=12.')
        fast = source['fast']
        kept = torch.minimum(torch.ceil(rho*self.cells).clamp_min(1), self.cells)
        rebuilt, integers, mask = self.decode(fast, source['sigma'], kept, q, decoder_filter or self.decoder_filter)
        classes = v13.magnitude_class(integers.to(torch.int64))
        index = classes+v13.CLASSES*torch.arange(TILES, device=self.device)[:, None, None]
        counts = torch.bincount(index[mask.expand_as(index)], minlength=TILES*v13.CLASSES).reshape(TILES, v13.CLASSES).to(torch.float64)
        bits = self.side_bits(kept, self.cells, self.position_bits)+v13.kt_bits(counts)+(counts*torch.arange(v13.CLASSES, device=self.device)).sum(1)
        errors = (torch.complex(fast['z'][0], fast['z'][1])-rebuilt).abs().square().sum((0, 2, 3))
        cube_hat = self.to_cube(rebuilt).to(source['cube'].dtype)
        total = bits.sum()+cap.CUBE_HEADER_BITS
        return cube_hat, dict(bpcs=total/source['cube'].numel(), realized_bits=total, tile_bits=bits, tile_error=errors, nmse=errors.sum()/source['cube_energy'].clamp_min(1e-12), rho=rho, q=q)

    def to_cube(self, tiles):
        return torch.fft.ifft2(torch.fft.ifftshift(unblocks(tiles)[:, :self.shape[1]], dim=(1, 2)), dim=(1, 2), norm='ortho')

    @staticmethod
    def side_bits(kept, cells, position_bits):
        """Step, retained share, and for a pruned tile the fill power and the shorter of a bitmap and a position list."""
        return cap.TILE_SIDE_BITS+(kept < cells)*(cap.FILL_BITS+torch.minimum(cells.expand_as(kept), kept*position_bits))

    @torch.no_grad()
    def quick(self, source, rho, q):
        """``encode`` and the receiver's range-Doppler steps with the large arrays in single precision, for TRAINING rewards only."""
        fast = source['fast']
        if 'single' not in fast:
            fast['single'] = dict(z=fast['z'].float(), power=fast['power'].float(), dither=fast['dither'].float(), fill=fast['fill'].to(torch.complex64), position=fast['position'])
            self.single_windows = (self.range_window.float(), self.doppler_window.float())
        f = fast['single']
        kept = torch.minimum(torch.ceil(rho*self.cells).clamp_min(1), self.cells)
        rebuilt, _, _ = self.decode(f, source['sigma'], kept, q, self.training_filter)
        errors = (torch.complex(f['z'][0], f['z'][1])-rebuilt).abs().square().sum((0, 2, 3)).to(torch.float64)
        adc = self.to_cube(rebuilt).permute(2, 1, 0)
        adc = adc-adc.mean(dim=(0, 1), keepdim=True)
        spectrum = torch.fft.fft(torch.fft.fft(adc*self.single_windows[0], dim=0)*self.single_windows[1], dim=1)
        rd = 20*torch.log10(spectrum.abs().sum(dim=2).to(torch.float64).clamp_min(torch.finfo(torch.float64).tiny))
        return dict(RD=rd, detector=cyclic_cfar(10.**(rd/10.))), dict(tile_error=errors, nmse=errors.sum()/source['cube_energy'].clamp_min(1e-12))

    @torch.no_grad()
    def rate_table(self, source, levels=(4, 5, 6, 7)):
        """Magnitude-class counts of the k strongest cells of every tile, for every k and q: [levels, tiles, 512, classes]."""
        fast = source['fast']
        order = fast['order'][:, :, None].expand(-1, -1, 2*self.shape[0])
        line = lambda x: x.permute(2, 3, 4, 0, 1).reshape(TILES, CELLS, -1).gather(1, order)
        z, dither = line(fast['z']), line(fast['dither'])
        steps = [(source['sigma'].clamp_min(1e-12)*2.**(cap.Q_UNITY-q))[:, None, None] for q in levels]
        classes = [v13.magnitude_class(torch.round((z+dither*step)/step).to(torch.int64)).reshape(TILES*CELLS, -1) for step in steps]
        width = int(max(c.max() for c in classes))+1
        table = [torch.zeros((TILES*CELLS, width), dtype=torch.int32, device=self.device).scatter_add_(1, c, torch.ones_like(c, dtype=torch.int32)).reshape(TILES, CELLS, width).cumsum(1, dtype=torch.int32) for c in classes]
        return dict(counts=torch.stack(table), first=levels[0], numel=source['cube'].numel(), cells=self.cells, position_bits=self.position_bits)

    @staticmethod
    def tile_bits(table, rho, q):
        """Bits of every tile of allocations [..., tiles]; equals ``tile_bits`` of ``encode``."""
        cells = table['cells'].to(rho.device)
        kept = torch.minimum(torch.ceil(rho*cells).clamp_min(1), cells)
        counts = table['counts'][(q-table['first']).to(torch.int64), torch.arange(TILES, device=rho.device).expand_as(kept), kept.to(torch.int64)-1].to(torch.float64)
        counts = torch.nn.functional.pad(counts, (0, v13.CLASSES-counts.shape[-1]))
        return FullPhysics.side_bits(kept, cells, table['position_bits'])+v13.kt_bits(counts)+(counts*torch.arange(v13.CLASSES, device=rho.device)).sum(-1)

    @staticmethod
    def rates(table, rho, q):
        """bpcs of allocations [..., tiles] from ``rate_table``; equals the rate ``encode`` reports."""
        return (FullPhysics.tile_bits(table, rho, q).sum(-1)+cap.CUBE_HEADER_BITS)/table['numel']
