"""The tile codec of radial_cap_codec.py, computed for all 64 tiles at once, with power matching in the decoder and a budget rule that prunes first.

``encode`` returns the numbers of CapPhysics.encode (a test compares them); only the loop over tiles is gone.

POWER MATCHING OF RETAINED CELLS. Dithered quantization adds a known noise power, step^2/6 per complex value, to every
retained coefficient, so retained noise cells stand out from the noise-filled ones and become false peaks. The 16 channels
share one mask, so the decoder can take the channel mean of a cell's decoded power and scale the cell to a lower power.
``power`` removes all of step^2/6, which also pushes weak targets below the detection threshold. ``excess``, the rule in use,
removes only what exceeds ALLOWANCE times the retained share times the fill power of the tile. The allowance grows with the
retained share because the background cells that a sparse tile retains are its strongest ones, closest to the threshold. A tile
without pruned cells has no fill power, so there ``excess`` equals ``power``. The policy was trained with ``power``; ``excess``
was chosen afterwards on VALIDATION. ``none`` is the codec of the earlier policy. No bit is transmitted for any of them, and the rate
does not depend on the choice.

BUDGET RULE. The rule of the earlier policy lowers q below 4 to reach low rates. The step then exceeds four times the noise level, and
the retained cells stand out from the filled ones as false peaks. ``project`` first prunes at the given q, down to RHO_FLOOR.
"""
from __future__ import annotations

import math

import torch

from . import radial_cap_codec as cap
from .arm_e_adaptive_gpu_physics import ca_cfar
from .radial_adaptive_gpu_physics import cyclic_cfar

v13, EPS = cap.v13, 1e-12
FILTERS = ('none', 'power', 'excess')
ALLOWANCE = 2.  # quantization noise up to this factor times retained share times fill power stays in the retained cells
TILES, ROWS, COLUMNS = cap.DOPPLER_TILES*cap.RANGE_TILES, 32, 64


def blocks(x):
    """[..., 256, 512] to [..., 64 tiles, 32, 64] in the tile order of the codec."""
    lead = x.shape[:-2]
    return x.reshape(*lead, cap.DOPPLER_TILES, ROWS, cap.RANGE_TILES, COLUMNS).movedim(-2, -3).reshape(*lead, TILES, ROWS, COLUMNS)


def group_quantile(values, group, number, fraction):
    """torch.quantile (linear) of each group of ``values``; 0 for an empty group."""
    order = torch.argsort(values, stable=True)
    order = order[torch.argsort(group[order], stable=True)]
    ordered = torch.cat((values[order], values.new_zeros(1)))
    first = torch.cat((number.new_zeros(1), number.cumsum(0)[:-1]))
    place = fraction*(number-1).clamp_min(0).to(torch.float64)
    low, high = place.floor().to(torch.int64), place.ceil().to(torch.int64)
    result = torch.lerp(ordered[(first+low).clamp_max(len(values))], ordered[(first+high).clamp_max(len(values))], place-low)
    return torch.where(number > 0, result, torch.zeros_like(result))


def unblocks(x):
    lead = x.shape[:-3]
    return x.reshape(*lead, cap.DOPPLER_TILES, cap.RANGE_TILES, ROWS, COLUMNS).movedim(-3, -2).reshape(*lead, cap.DOPPLER_TILES*ROWS, cap.RANGE_TILES*COLUMNS)


class FullPhysics(cap.CapPhysics):
    decoder_filter, training_filter = 'excess', 'power'  # of ``encode`` and of ``quick``
    _ra = None

    @torch.no_grad()
    def prepare(self, cube, seed=0):
        """The quantities of CapPhysics.prepare, for all tiles at once: spectrum, tile noise level, energy ranks, dither and fill."""
        if not isinstance(cube, torch.Tensor) or cube.device != self.device or tuple(cube.shape) != tuple(self.shape) or not torch.is_complex(cube):
            raise ValueError('Expected a device-resident complex cube [Rx, chirp, fast time].')
        spectrum = torch.fft.fftshift(torch.fft.fft2(cube.to(torch.complex128), dim=(1, 2), norm='ortho'), dim=(1, 2))
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        dither = torch.rand((2, *spectrum.shape), generator=generator, device=self.device, dtype=torch.float64)-.5
        fill = torch.complex(torch.randn(spectrum.shape, generator=generator, device=self.device, dtype=torch.float64), torch.randn(spectrum.shape, generator=generator, device=self.device, dtype=torch.float64))/math.sqrt(2)
        z = blocks(spectrum)  # [Rx, tiles, 32, 64]
        power = z.abs().square()
        cells = power.sum(0).reshape(TILES, -1)
        order = torch.argsort(cells, dim=1, descending=True, stable=True)
        position = torch.empty_like(order).scatter_(1, order, torch.arange(order.shape[1], device=self.device).expand_as(order))
        sigma = (power.movedim(0, 1).reshape(TILES, -1).median(1).values/(2*math.log(2))).sqrt()
        fast = dict(z=torch.stack((z.real, z.imag)), power=power, dither=blocks(dither), fill=blocks(fill), position=position.reshape(TILES, ROWS, COLUMNS), cells=cells, order=order)
        return dict(cube=cube, spectrum=spectrum, sigma=sigma, cube_energy=spectrum.abs().square().sum(), fast=fast)

    @torch.no_grad()
    def ra_from_spectrum(self, spectrum):
        """The calibrated range-angle map in single precision, which is 20 times faster; it only feeds the policy's features."""
        if self._ra is None:
            self._ra = (self.calibration*self.virtual_window[None]).to(torch.complex64).T
        small, rows = spectrum.to(torch.complex64), []
        for start in range(0, len(small), 32):
            chunk = small[start:start+32]
            rows.append((chunk[:, self.tx_indices, :].reshape(-1, 192)@self._ra).abs().reshape(len(chunk), 256, 751).sum(1))
        return torch.cat(rows).to(torch.float64)

    @torch.no_grad()
    def feature_maps(self, original):
        """What ``features`` needs of ``maps``: the detectors of the range-Doppler map, already computed for ``original``, and of the range-angle map."""
        amplitude = self.ra_from_spectrum(original['spectrum'])
        ra = 20*torch.log10(amplitude.clamp_min(torch.finfo(torch.float64).tiny))
        return dict(detectors=dict(RD=original['detector'], RA=ca_cfar(10.**(ra/10.))))

    @torch.no_grad()
    def features(self, source, post):
        """The 18 static descriptors of static_features, for all tiles at once."""
        cells, order = source['fast']['cells'], source['fast']['order']
        count, energy = cells.shape[1], cells.sum(1)
        ordered = cells.gather(1, order)
        probability = cells/energy.clamp_min(EPS)[:, None]
        entropy = -(probability*probability.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(1)/math.log(count)
        top = [ordered[:, :max(1, math.ceil(f*count))].sum(1)/energy.clamp_min(EPS) for f in (.01, .05, .10)]
        fractions = energy/source['cube_energy'].clamp_min(1e-12)
        future = fractions.sum()-fractions.cumsum(0)
        receivers = self.shape[0]
        mean_power = source['cube_energy']/source['cube'].numel()
        tile = torch.arange(TILES, device=self.device)
        doppler, rng = tile//cap.RANGE_TILES, tile % cap.RANGE_TILES
        physical = torch.stack(((doppler*ROWS+ROWS/2)/self.shape[1], (rng*COLUMNS+COLUMNS/2)/self.shape[2], torch.log((energy/(count*receivers)+1e-12)/(mean_power+1e-12)).clamp(-12, 12), top[2], top[0], top[1], entropy,
                                torch.log1p(cells.max(1).values/cells.mean(1).clamp_min(EPS)), fractions, future), 1)
        summaries, present = [], []
        for kind, dims, columns in (('RD', (0, 1), ROWS), ('RA', (0,), None)):
            shifted = {name: torch.fft.fftshift(post['detectors'][kind][name], dim=dims) for name in ('valid', 'base_peaks', 'score', 'noise')}
            groups = TILES if columns else cap.RANGE_TILES
            group_of = lambda points: points[:, 0]//COLUMNS+(points[:, 1]//columns*cap.RANGE_TILES if columns else 0)
            valid = torch.bincount(group_of(torch.nonzero(shifted['valid'])), minlength=groups).to(torch.float64)
            points = torch.nonzero(shifted['base_peaks'])
            group, score, noise = group_of(points), shifted['score'][points[:, 0], points[:, 1]], shifted['noise'][points[:, 0], points[:, 1]]
            number = torch.bincount(group, minlength=groups)
            margin, background = 10*torch.log10(score.clamp_min(1e-300)/1.25), 10*torch.log10(noise.clamp_min(1e-12))
            weak = torch.zeros(groups, dtype=torch.float64, device=self.device).scatter_add_(0, group, ((margin >= 0) & (margin <= 3)).to(torch.float64))/number.clamp_min(1)
            spread = group_quantile(background, group, number, .75)-group_quantile(background, group, number, .25)
            some = number > 0
            summary = torch.stack((weak, torch.where(some, group_quantile(margin, group, number, .1).clamp(-60, 60), self.tensor(-60.)), torch.where(some, spread.clamp(0, 120), self.tensor(0.)), number/valid.clamp_min(1)), 1)
            pick = tile if columns else rng
            summaries.append(summary[pick]); present.append((valid > 0)[pick])
        have = torch.stack(present)[..., None].to(torch.float64)
        stack = torch.stack(summaries)
        cfar = (stack*have).sum(0)/have.sum(0).clamp_min(1)
        cfar[:, 1] = torch.where(have[..., 0] > 0, stack[..., 1], self.tensor(torch.inf)).min(0).values.nan_to_num(posinf=0.)
        matrix = torch.cat((physical, cfar, have.amax(0)), 1)
        aggregates = torch.stack((matrix[:, 3].mean(), matrix[:, 2].std(unbiased=False), matrix[:, 3].std(unbiased=False)))
        return torch.cat((matrix, aggregates.expand(TILES, 3)), 1)

    @torch.no_grad()
    def encode(self, source, rho, q, decoder_filter=None):
        rho, q = self.tensor(rho), self.tensor(q)
        if rho.shape != (TILES,) or q.shape != rho.shape:
            raise ValueError('Supply exactly one rho and q per tile.')
        if not bool(((rho > 0) & (rho <= 1) & (q >= 1) & (q <= 12) & (q == q.round())).all()):
            raise ValueError('Codec actions require 0<rho<=1 and integer 1<=q<=12.')
        decoder_filter = decoder_filter or self.decoder_filter
        fast = source['fast']
        z, receivers, cells = fast['z'], fast['z'].shape[1], ROWS*COLUMNS
        kept = torch.ceil(rho*cells).clamp(1, cells)
        mask = fast['position'] < kept[:, None, None]
        step = source['sigma'].clamp_min(1e-12)*2.**(cap.Q_UNITY-q)
        wide = step[:, None, None]
        dither = fast['dither']*wide
        integers = torch.round((z+dither)/wide)
        decoded = (integers*wide-dither)*mask
        rebuilt = torch.complex(decoded[0], decoded[1])
        hidden = ~mask
        pruned = kept < cells
        power = (fast['power']*hidden).sum((0, 2, 3))/(hidden.sum((1, 2)).clamp_min(1)*receivers)
        rebuilt = rebuilt*self.gain(rebuilt, wide, kept/cells*power, decoder_filter)
        rebuilt = rebuilt+fast['fill']*power.sqrt()[:, None, None]*hidden
        side = cap.TILE_SIDE_BITS+pruned*(cap.FILL_BITS+torch.minimum(self.tensor(float(cells)), kept*max(1, (cells-1).bit_length())))
        classes = v13.magnitude_class(integers.to(torch.int64))
        index = classes+v13.CLASSES*torch.arange(TILES, device=self.device)[:, None, None]
        counts = torch.bincount(index[mask.expand_as(index)], minlength=TILES*v13.CLASSES).reshape(TILES, v13.CLASSES).to(torch.float64)
        bits = side+v13.kt_bits(counts)+(counts*torch.arange(v13.CLASSES, device=self.device)).sum(1)
        errors = (torch.complex(z[0], z[1])-rebuilt).abs().square().sum((0, 2, 3))
        cube_hat = torch.fft.ifft2(torch.fft.ifftshift(unblocks(rebuilt), dim=(1, 2)), dim=(1, 2), norm='ortho').to(source['cube'].dtype)
        total = bits.sum()+cap.CUBE_HEADER_BITS
        return cube_hat, dict(bpcs=total/source['cube'].numel(), realized_bits=total, tile_bits=bits, tile_error=errors, nmse=errors.sum()/source['cube_energy'].clamp_min(1e-12), rho=rho, q=q)

    @torch.no_grad()
    def quick(self, source, rho, q):
        """``encode`` and the receiver's range-Doppler steps with the large arrays in single precision, for TRAINING rewards only.

        Returns (received, meta) with the same keys the reward needs. Scores and reports always use ``encode`` in double precision."""
        fast = source['fast']
        if 'single' not in fast:
            fast['single'] = dict(z=fast['z'].float(), power=fast['power'].float(), dither=fast['dither'].float(), fill=fast['fill'].to(torch.complex64), range_window=self.range_window.float(), doppler_window=self.doppler_window.float())
        f, cells, receivers = fast['single'], ROWS*COLUMNS, self.shape[0]
        kept = torch.ceil(rho*cells).clamp(1, cells)
        mask = fast['position'] < kept[:, None, None]
        wide = (source['sigma'].clamp_min(1e-12)*2.**(cap.Q_UNITY-q)).float()[:, None, None]
        dither = f['dither']*wide
        decoded = (torch.round((f['z']+dither)/wide)*wide-dither)*mask
        rebuilt = torch.complex(decoded[0], decoded[1])
        hidden = ~mask
        power = (f['power']*hidden).sum((0, 2, 3))/(hidden.sum((1, 2)).clamp_min(1)*receivers)
        rebuilt = rebuilt*self.gain(rebuilt, wide, kept/cells*power, self.training_filter)
        rebuilt = rebuilt+f['fill']*power.sqrt()[:, None, None]*hidden
        errors = (torch.complex(f['z'][0], f['z'][1])-rebuilt).abs().square().sum((0, 2, 3)).to(torch.float64)
        cube = torch.fft.ifft2(torch.fft.ifftshift(unblocks(rebuilt), dim=(1, 2)), dim=(1, 2), norm='ortho')
        adc = cube.permute(2, 1, 0)
        adc = adc-adc.mean(dim=(0, 1), keepdim=True)
        spectrum = torch.fft.fft(torch.fft.fft(adc*f['range_window'], dim=0)*f['doppler_window'], dim=1)
        rd = 20*torch.log10(spectrum.abs().sum(dim=2).to(torch.float64).clamp_min(torch.finfo(torch.float64).tiny))
        return dict(RD=rd, detector=cyclic_cfar(10.**(rd/10.))), dict(tile_error=errors, nmse=errors.sum()/source['cube_energy'].clamp_min(1e-12))

    @torch.no_grad()
    def rate_table(self, source, levels=(4, 5, 6, 7)):
        """Magnitude-class counts of the k strongest cells of every tile, for every k and q: [levels, tiles, 2048, classes].

        The integers depend on q only, so these counts are a cumulative sum over the energy ranking, and one table gives the
        exact accounted rate of every allocation of the cube."""
        fast, cells = source['fast'], ROWS*COLUMNS
        order = fast['order'][:, :, None].expand(-1, -1, 2*self.shape[0])
        line = lambda x: x.permute(2, 3, 4, 0, 1).reshape(TILES, cells, -1).gather(1, order)
        z, dither = line(fast['z']), line(fast['dither'])
        steps = [(source['sigma'].clamp_min(1e-12)*2.**(cap.Q_UNITY-q))[:, None, None] for q in levels]
        classes = [v13.magnitude_class(torch.round((z+dither*step)/step).to(torch.int64)).reshape(TILES*cells, -1) for step in steps]
        width = int(max(c.max() for c in classes))+1
        table = [torch.zeros((TILES*cells, width), dtype=torch.int32, device=self.device).scatter_add_(1, c, torch.ones_like(c, dtype=torch.int32)).reshape(TILES, cells, width).cumsum(1, dtype=torch.int32) for c in classes]
        return dict(counts=torch.stack(table), first=levels[0], numel=source['cube'].numel())

    @staticmethod
    def tile_bits(table, rho, q):
        """Bits of every tile of allocations [..., tiles]; equals ``tile_bits`` of ``encode``."""
        cells = ROWS*COLUMNS
        kept = torch.ceil(rho*cells).clamp(1, cells)
        counts = table['counts'][(q-table['first']).to(torch.int64), torch.arange(TILES, device=rho.device).expand_as(kept), kept.to(torch.int64)-1].to(torch.float64)
        counts = torch.nn.functional.pad(counts, (0, v13.CLASSES-counts.shape[-1]))
        side = cap.TILE_SIDE_BITS+(kept < cells)*(cap.FILL_BITS+(kept*max(1, (cells-1).bit_length())).clamp_max(cells))
        return side+v13.kt_bits(counts)+(counts*torch.arange(v13.CLASSES, device=rho.device)).sum(-1)

    @staticmethod
    def rates(table, rho, q):
        """bpcs of allocations [..., tiles] from ``rate_table``; equals the rate ``encode`` reports."""
        return (FullPhysics.tile_bits(table, rho, q).sum(-1)+cap.CUBE_HEADER_BITS)/table['numel']

    @staticmethod
    def gain(rebuilt, step, weighted_fill, decoder_filter):
        """The factor on every cell that lowers the channel mean of its decoded power by the known quantization noise power.

        ``weighted_fill`` is the retained share of every tile times its fill power; the decoder knows both."""
        if decoder_filter not in FILTERS:
            raise ValueError(f'Unknown decoder rule: {decoder_filter}')
        if decoder_filter == 'none':
            return 1.
        noise = step.square()/6
        if decoder_filter == 'excess':
            noise = (noise-ALLOWANCE*weighted_fill[:, None, None]).clamp_min(0)
        return (1-noise/rebuilt.abs().square().mean(0).clamp_min(1e-30)).clamp_min(0).sqrt()
