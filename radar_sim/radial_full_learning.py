"""PPO on the full RADIal split: the actor, critic, 21 commands, twelve rounds, start and reward of the paper, trained over the whole rate range.

BOUNDS. rho may fall to .03 and q stays in 4..7. In the earlier policy rho stopped at .25, so low rates were reached only by lowering q
below 4, outside training, and that made the false peaks at .81 bpcs.
WEIGHT. An arm weighs a new robust peak by 2, 3 or 4 during training; scores and choices always use the weight 2.
PRICE. Each cube of an update draws one rate price, log-uniform over PRICE_RANGE. The state holds its logarithm and the
logarithm of rho, so that the policy resolves small values of both.
CREDIT. Every cube is rolled out several times at its price with the same dither. The critic stays the baseline; the mean
residual of the other rollouts of the same tile is subtracted too, which removes what the critic cannot know about that tile.
Advantages are scaled per price, or the low rates, whose returns are twenty times larger, would drown the high ones.
BUDGET. ``allocate`` takes the lowest price whose rate fits the budget, then one common factor on rho uses the rest of it.
Nothing from the receiver of the compressed cube enters the encoder.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from . import radial_full_codec as full
from . import radial_tuned_learning as tuned
from .radial_adaptive_gpu_physics import load_cube_gpu

cap, v12, v13 = full.cap, tuned.v12, tuned.v13
torch.distributions.Distribution.set_default_validate_args(False)  # the masks and logits are built here; validation costs a device wait per step
ROUNDS, N_ACTIONS, NAMES, TILES = v12.ROUNDS, v12.N_ACTIONS, v12.NAMES, full.TILES
INITIAL_RHO, INITIAL_Q = v12.INITIAL_RHO, v12.INITIAL_Q
DeltaPolicy, normalize, fit_features = v12.DeltaPolicy, v12.normalize, v12.fit_features
RHO_RANGE, Q_RANGE = (.03, 1.), (4., 7.)
PRICE_RANGE = (.008, 5.)
PRICE_LADDER = tuple(PRICE_RANGE[0]*(PRICE_RANGE[1]/PRICE_RANGE[0])**(k/32) for k in range(33))
MARGIN = 10**(tuned.MARGIN_DB/10)
KEEP, MEAN_KEEP, PRICE = (NAMES.index(name) for name in ('current_keep_fraction', 'allocation_mean_keep_fraction', 'rate_price'))


def raw_states(features, rho, q, remaining, price):
    """The paper's state for [E, tiles] allocations; retention and price enter as logarithms."""
    episodes, tiles = rho.shape
    loss = cap.snr_loss_db(q)
    column = lambda x: x[..., None]
    wide = lambda x: x[:, None, None].expand(episodes, tiles, 1)
    margin = features[..., v12.MARGIN]
    return torch.cat((features, wide(rho.mean(1).log2()), wide(q.mean(1)/12.), column(rho.log2()), column(q)/12., features.new_full((episodes, tiles, 1), remaining/ROUNDS), wide(price.log10()),
                      column(margin-loss), column(loss)), dim=2)


RHO_EDITS = v12.base.RHO_EDITS  # hundredths: -20, -5, -1, 0, 1, 5, 20


def alternatives(rho, q):
    """The 21 commands of the paper inside the bounds; a clipped duplicate of an earlier command is masked.

    The edits are ascending, so a result repeats an earlier one exactly if it equals its left neighbour in rho or in q."""
    rho, q = rho.reshape(-1), q.reshape(-1)
    edits, steps = torch.tensor(RHO_EDITS, device=rho.device), torch.tensor((-1., 0., 1.), dtype=q.dtype, device=q.device)
    r = ((rho*100).round().to(torch.int64)[:, None]+edits).clamp(round(100*RHO_RANGE[0]), round(100*RHO_RANGE[1]))
    bits = (q[:, None]+steps).clamp(*Q_RANGE)
    first = lambda x: torch.cat((torch.ones_like(x[:, :1], dtype=torch.bool), x[:, 1:] != x[:, :-1]), 1)
    pair = lambda x, y: (x[:, :, None].expand(-1, -1, 3).reshape(len(x), -1), y[:, None, :].expand(-1, len(RHO_EDITS), -1).reshape(len(y), -1))
    (r_all, bits_all), (r_first, bits_first) = pair(r.to(torch.float64)/100., bits), pair(first(r), first(bits))
    return r_all, bits_all, r_first & bits_first


@torch.no_grad()
def rollout(policy, fitted, features, price, *, deterministic=False, rho=None, q=None, start_step=0):
    """E parallel episodes: ``features`` [E, tiles, F], ``price`` [E]. Returns rho, q [E, tiles] and the visited states."""
    episodes, tiles = features.shape[:2]
    rho = features.new_full((episodes, tiles), INITIAL_RHO) if rho is None else rho.clone()
    q = features.new_full((episodes, tiles), INITIAL_Q) if q is None else q.clone()
    history = []
    for step in range(start_step, ROUNDS):
        states = normalize(raw_states(features, rho, q, ROUNDS-step, price).reshape(episodes*tiles, -1), fitted)
        r, bits, mask = alternatives(rho, q)
        distribution, value = policy(states, mask)
        action = distribution.probs.argmax(1) if deterministic else distribution.sample()
        history.append(dict(states=states, mask=mask, actions=action, log_prob=distribution.log_prob(action), value=value, rho_before=rho, q_before=q))
        rho, q = (x.gather(1, action[:, None]).reshape(episodes, tiles) for x in (r, bits))
    return dict(rho=rho, q=q, history=history)


def padded(scores):
    """The map as a vector with one trailing zero, which stands for every cell outside the range axis."""
    return torch.cat((scores.flatten(), scores.new_zeros(1)))


def window(points, range_radius, doppler_radius, rows, columns):
    """Positions in ``padded`` of the window around each point: Doppler is cyclic, range is not."""
    device = points.device
    dr, dd = (x.flatten() for x in torch.meshgrid(torch.arange(-range_radius, range_radius+1, device=device), torch.arange(-doppler_radius, doppler_radius+1, device=device), indexing='ij'))
    r, d = points[:, :1]+dr, (points[:, 1:]+dd) % columns
    return torch.where((r >= 0) & (r < rows), r*columns+d, torch.full_like(r, rows*columns))


def index_labels(runtime):
    """Look labels up by frame name instead of scanning the table for every cube. Call again after the table grows."""
    groups, empty, physics = dict(tuple(runtime.labels.groupby('record_name'))), runtime.labels.iloc[:0], runtime.physics
    post = dict(ranges=physics.ranges, vel=physics.vel)

    def label_bins(record_name):
        labels = groups.get(record_name, empty).reset_index(drop=True)
        return physics.label_bins(labels, post, 'RD'), len(labels)

    runtime.label_bins = label_bins


class Case:
    """One cube with everything that does not depend on the allocation."""

    def __init__(self, runtime, row, seed, features=True, roster_checked=False):
        self.runtime, self.row, codec = runtime, row, runtime.codec
        # ``runtime.cube`` checks the row against the whole split table. A training roster was checked as a whole at the start.
        self.cube = load_cube_gpu(row, runtime.device, engineering=runtime.engineering) if roster_checked else runtime.cube(row)
        self.source = codec.prepare(self.cube, seed)
        self.original = runtime.receive(self.cube)
        self.bins, self.label_count = runtime.label_bins(row.record_name)
        self.features = codec.features(self.source, codec.feature_maps(self.original)) if features else None
        detector, alpha = self.original['detector'], runtime.alpha
        self.s0 = v13.peak_scores(detector)
        self.near0 = v13.neighbourhood_max(self.s0, v13.NMS_RADIUS, v13.NMS_RADIUS)
        self.stable0 = v13.stable_peaks(detector, alpha, MARGIN)
        self.robust = int(self.stable0.sum())
        self.labels = int((v13.neighbourhood_max((self.s0 > alpha).to(torch.float64), *GATE)[self.bins[:, 0], self.bins[:, 1]] > 0).sum()) if len(self.bins) else 0
        self.valid = detector['valid']

    def table(self):
        """The exact rate of every allocation of this cube, computed once."""
        if getattr(self, '_table', None) is None:
            self._table = self.runtime.codec.rate_table(self.source)
        return self._table

    @torch.no_grad()
    def outcomes(self, received):
        """tuned.tile_outcomes, without recomputing the original's part."""
        alpha, detector = self.runtime.alpha, received['detector']
        s1 = v13.peak_scores(detector)
        near1 = v13.neighbourhood_max(s1, v13.NMS_RADIUS, v13.NMS_RADIUS)

        def count(mask):
            rows, columns = torch.nonzero(mask, as_tuple=True)
            return torch.bincount(cap.tile_of(rows, columns), minlength=TILES).to(torch.float64)

        robust_lost = count(self.stable0 & (near1 <= alpha))
        robust_new = count(v13.stable_peaks(detector, alpha, MARGIN) & (self.near0 <= alpha/MARGIN))
        new = count((s1 > alpha) & (self.near0 <= alpha))
        miss, score_loss = torch.zeros(TILES, dtype=torch.float64, device=s1.device), torch.zeros(TILES, dtype=torch.float64, device=s1.device)
        if len(self.bins):
            status = v13.label_status(self.original['detector'], detector, self.bins, alpha, *GATE, tuned.MARGIN_DB)
            g0, g1 = v13.label_scores(self.original['detector'], detector, self.bins, *GATE)
            tiles = cap.tile_of(self.bins[:, 0], self.bins[:, 1])
            miss.scatter_add_(0, tiles, (status['detected'] & ~status['preserved']).to(torch.float64))
            score_loss.scatter_add_(0, tiles, (10*torch.log10(g0.clamp_min(1e-3)/g1.clamp_min(1e-3))).clamp(0, 20)*status['detected'])
        return dict(miss=miss, score_loss_db=score_loss, robust_lost=robust_lost, robust_new=robust_new, new=new, weak_new=(new-robust_new).clamp_min(0))

    @torch.no_grad()
    def evaluate(self, rho, q, price=0., weak_scale=1., decoder_filter=None):
        """One allocation through codec and receiver: per-tile reward and the totals of the cube."""
        decoded, meta = self.runtime.codec.encode(self.source, rho, q, decoder_filter)
        meta['numel'] = self.cube.numel()
        received = self.runtime.receive(decoded)
        tile = self.outcomes(received)
        reward, _ = tuned.reward_components(tile, meta, price, weak_scale, self.source['cube_energy'])
        rd = (received['RD']-self.original['RD'])[self.valid]
        totals = dict(bpcs=float(meta['bpcs']), nmse=float(meta['nmse']), rd=float(rd.square().mean().sqrt()), robust=self.robust, labels=self.labels, lost=float(tile['robust_lost'].sum()), false=float(tile['robust_new'].sum()),
                      new=float(tile['new'].sum()), miss=float(tile['miss'].sum()), rho=float(rho.mean()), rho_std=float(rho.std()), q=float(q.mean()), q_std=float(q.std()))
        return reward, totals, decoded, received


    @torch.no_grad()
    def prepare_points(self):
        """Index lists of the original map: stable detections with their match windows, and the detections and cells of each label gate."""
        device, alpha = self.s0.device, self.runtime.alpha
        rows, columns = self.s0.shape
        self.p_stable = torch.nonzero(self.stable0)
        self.p_tile = cap.tile_of(self.p_stable[:, 0], self.p_stable[:, 1])
        self.p_window = window(self.p_stable, v13.NMS_RADIUS, v13.NMS_RADIUS, rows, columns)
        self.p_near0 = self.near0
        if len(self.bins):
            found = torch.nonzero(self.s0 > alpha)
            distance = (found[:, None, 1]-self.bins[None, :, 1]).abs()
            inside = ((found[:, None, 0]-self.bins[None, :, 0]).abs() <= GATE[0]) & (torch.minimum(distance, columns-distance) <= GATE[1])
            self.l_found, self.l_inside = window(found, v13.NMS_RADIUS, v13.NMS_RADIUS, rows, columns), inside
            self.l_gate = window(self.bins, *GATE, rows, columns)
            self.l_score = padded(self.s0)[self.l_gate].amax(1)
            self.l_tile = cap.tile_of(self.bins[:, 0], self.bins[:, 1])

    @torch.no_grad()
    def quick_outcomes(self, detector):
        """``outcomes`` evaluated at the detections only; the check compares both."""
        if not hasattr(self, 'p_stable'):
            self.prepare_points()
        alpha, s1 = self.runtime.alpha, v13.peak_scores(detector)
        flat, rows, columns = padded(s1), *s1.shape
        zeros = torch.zeros(TILES, dtype=torch.float64, device=s1.device)
        robust_lost = zeros.scatter_add(0, self.p_tile, (flat[self.p_window].amax(1) <= alpha).to(torch.float64)) if len(self.p_stable) else zeros
        points = torch.nonzero((s1 > alpha) & (self.near0 <= alpha))
        near, tiles = self.near0[points[:, 0], points[:, 1]], cap.tile_of(points[:, 0], points[:, 1])
        new = zeros.scatter_add(0, tiles, torch.ones_like(near))
        power, radius = detector['power'], v13.NMS_RADIUS
        shifts = torch.arange(-radius, radius+1, device=s1.device)
        dr, dd = (x.flatten() for x in torch.meshgrid(shifts, shifts, indexing='ij'))
        other = (dr != 0) | (dd != 0)
        rival = power[(points[:, :1]+dr[other]) % rows, (points[:, 1:]+dd[other]) % columns].amax(1) if len(points) else near
        stable = (s1[points[:, 0], points[:, 1]] > alpha*MARGIN) & (power[points[:, 0], points[:, 1]]/rival.clamp_min(1e-300) >= MARGIN) & (near <= alpha/MARGIN)
        robust_new = zeros.scatter_add(0, tiles, stable.to(torch.float64))
        miss, score_loss = zeros, zeros
        if len(self.bins):
            detected = self.l_inside.any(0)
            matched = flat[self.l_found].amax(1) > alpha if len(self.l_found) else torch.zeros(0, dtype=torch.bool, device=s1.device)
            preserved = (self.l_inside & matched[:, None]).any(0)
            miss = zeros.scatter_add(0, self.l_tile, (detected & ~preserved).to(torch.float64))
            loss = (10*torch.log10(self.l_score.clamp_min(1e-3)/flat[self.l_gate].amax(1).clamp_min(1e-3))).clamp(0, 20)*detected
            score_loss = zeros.scatter_add(0, self.l_tile, loss)
        return dict(miss=miss, score_loss_db=score_loss, robust_lost=robust_lost, robust_new=robust_new, new=new, weak_new=(new-robust_new).clamp_min(0))

    @torch.no_grad()
    def reward(self, rho, q, price, weak_scale, robust_new_weight=tuned.ROBUST_NEW_WEIGHT):
        """The per-tile reward of one training rollout, from the single-precision path, and [bpcs, lost, false, miss] on the device.

        The terms are those of tuned.reward_components, which ``evaluate`` calls; the check compares both."""
        received, meta = self.runtime.codec.quick(self.source, rho, q)
        bits, tile, w = full.FullPhysics.tile_bits(self.table(), rho, q), self.quick_outcomes(received['detector']), tuned
        share, numel = cap.CAP_BPCS*self.cube.numel()/TILES, self.cube.numel()
        reward = -(w.LABEL_MISS_WEIGHT*(tile['miss']+tile['miss'].sum()/TILES)+tile['score_loss_db']/3.+w.ROBUST_LOST_WEIGHT*tile['robust_lost']+robust_new_weight*tile['robust_new']+w.WEAK_NEW_WEIGHT*tile['weak_new']/max(weak_scale, 1.)
                   +w.RATE_WEIGHT*float(price)*bits/share+w.NMSE_WEIGHT*TILES*meta['tile_error']/self.source['cube_energy'].clamp_min(1e-12))
        return reward, torch.stack((bits.sum()/numel, tile['robust_lost'].sum(), tile['robust_new'].sum(), tile['miss'].sum()))


GATE = (10, 2)  # the label gate of the scoring receiver, V13.LABEL_GATE; the run checks that they agree


@torch.no_grad()
def scale_to_budget(table, rho, q, budget, steps=30):
    """For B allocations [B, tiles] and budgets [B]: the largest common factor on rho whose accounted rate fits. q is not touched."""
    smallest = 1/(full.ROWS*full.COLUMNS)
    scaled = lambda factor: (rho*factor[:, None]).clamp(smallest, 1.)
    rate = lambda factor: full.FullPhysics.rates(table, scaled(factor), q)
    low, high = torch.zeros_like(budget), 1/rho.amin(1)
    fits = rate(high) <= budget
    low = torch.where(fits, high, low)
    for _ in range(steps):
        middle = (low+high)/2
        good = rate(middle) <= budget
        low, high = torch.where(good, middle, low), torch.where(good, high, middle)
    return scaled(low), rate(low)


@torch.no_grad()
def allocate(policy, fitted, table, features, budgets, ladder=PRICE_LADDER):
    """For each budget: the lowest price on the ladder whose rate fits, then the common factor on rho. Encoder-side only."""
    prices, limit = features.new_tensor(ladder), features.new_tensor(budgets)
    plan = rollout(policy, fitted, features[None].expand(len(ladder), *features.shape), prices, deterministic=True)
    fits = full.FullPhysics.rates(table, plan['rho'], plan['q'])[None] <= limit[:, None]  # [budgets, prices]
    fits[:, -1] = True  # above every budget the highest price is scaled down
    chosen = fits.to(torch.int64).argmax(1)
    rho, q = plan['rho'][chosen], plan['q'][chosen]
    scaled, spent = scale_to_budget(table, rho, q, limit)
    return [dict(budget=budget, price=ladder[int(chosen[i])], rho=scaled[i], q=q[i], bpcs=float(spent[i]), policy_rho=float(rho[i].mean())) for i, budget in enumerate(budgets)]


def update(policy, optimizer, batch, *, seed, epochs=5, minibatch=4096, entropy_weight=.01, auxiliary=.3, scale=None, query=None, pairing=1.):
    """PPO with clipping .2. ``batch``: history over [cubes*rollouts] episodes, returns [cubes, rollouts, tiles], price index per cube."""
    history, returns = batch['history'], batch['returns']
    cubes, rollouts, tiles = returns.shape
    flat = lambda key: torch.stack([step[key] for step in history])  # [rounds, cubes*rollouts*tiles, ...]
    states, masks, actions, old, before = (flat(key) for key in ('states', 'mask', 'actions', 'log_prob', 'value'))
    target = returns.reshape(1, -1).expand(len(history), -1)
    residual = (target-before).reshape(len(history), cubes, rollouts, tiles)
    others = (residual.sum(2, keepdim=True)-residual)/max(rollouts-1, 1)
    advantage = residual-pairing*others if rollouts > 1 else residual
    advantage = advantage/scale[None, :, None, None]
    advantage = ((advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)).reshape(len(history), -1)
    states, masks, actions, old, target, advantage = (x.reshape(-1, *x.shape[2:]) for x in (states, masks, actions, old, target, advantage))
    weight = (1/scale)[:, None, None].expand(cubes, rollouts, tiles).reshape(1, -1).expand(len(history), -1).reshape(-1)
    generator = torch.Generator(device=states.device).manual_seed(seed)
    logs = []
    for epoch in range(epochs):
        order = torch.randperm(len(states), device=states.device, generator=generator)
        for positions in order.split(minibatch):
            distribution, value = policy(states[positions], masks[positions])
            ratio = (distribution.log_prob(actions[positions])-old[positions]).exp()
            policy_loss = -torch.minimum(ratio*advantage[positions], ratio.clamp(.8, 1.2)*advantage[positions]).mean()
            value_loss = .5*((value-target[positions])*weight[positions]).square().mean()
            entropy = distribution.entropy().mean()
            extra = states.new_zeros(())
            if query is not None and auxiliary:
                probabilities = policy(query['states'], query['mask'])[0].probs
                extra = -(probabilities*query['target']).sum(1).clamp_min(1e-300).log().mean() if query['kind'] == 'compatible' else (probabilities*query['cost']).sum(1).mean()
            loss = policy_loss+.5*value_loss-entropy_weight*entropy+auxiliary*extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(policy.parameters(), .5)
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError('Nonfinite policy or critic gradient; training stopped.')
            optimizer.step()
            logs.append(torch.stack((policy_loss.detach(), value_loss.detach(), extra.detach(), entropy.detach(), ((ratio-1).abs() > .2).to(torch.float64).mean(), norm.detach())))
        with torch.no_grad():
            log_ratio = torch.cat([policy(s, m)[0].log_prob(a) for s, m, a in zip(states.split(65536), masks.split(65536), actions.split(65536))])-old
            kl = (log_ratio.exp()-1-log_ratio).mean()
        if float(kl) > .03:
            break
    spread = 1-(residual.var()/returns.var().clamp_min(1e-12))
    return dict(zip(('policy_loss', 'value_loss', 'auxiliary_loss', 'entropy', 'clip_fraction', 'gradient_norm'), torch.stack(logs).mean(0).tolist()), approx_kl=float(kl), epochs=epoch+1, explained=float(spread))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
class PriceScale:
    """Running size of the paired residual in each of sixteen price bins; advantages and value errors are divided by it."""

    def __init__(self, bins=16):
        self.value, self.bins = [math.nan]*bins, bins

    def get(self, price, size):
        position = math.log(price/PRICE_RANGE[0])/math.log(PRICE_RANGE[1]/PRICE_RANGE[0])
        i = min(self.bins-1, max(0, int(position*self.bins)))
        self.value[i] = size if math.isnan(self.value[i]) else .95*self.value[i]+.05*size
        return max(self.value[i], 1e-3)


def draw_prices(count, generator):
    """One log-uniform price from each of ``count`` equal strata of the range, so that every update covers all rates."""
    share = (torch.arange(count, dtype=torch.float64)+torch.rand(count, generator=generator, dtype=torch.float64))/count
    return (PRICE_RANGE[0]*(PRICE_RANGE[1]/PRICE_RANGE[0])**share).tolist()


@torch.no_grad()
def query_actions(policy, fitted, case, price, step, weak_scale, robust_new_weight=tuned.ROBUST_NEW_WEIGHT):
    """The measured cost of all 21 commands in every tile at one round of the greedy episode, the later rounds recomputed greedily.

    One evaluation applies the same command to all tiles and yields 64 per-tile costs, because each tile answers for its own outcomes."""
    features, p = case.features[None], case.features.new_tensor([price])
    state = rollout(policy, fitted, features, p, deterministic=True)['history'][step]
    rho, q, mask = alternatives(state['rho_before'], state['q_before'])
    if step+1 < ROUNDS:
        final = rollout(policy, fitted, features.expand(N_ACTIONS, -1, -1), p.expand(N_ACTIONS), deterministic=True, rho=rho.T, q=q.T, start_step=step+1)
        rho, q = final['rho'], final['q']
    else:
        rho, q = rho.T, q.T
    cost = torch.stack([-case.reward(rho[a], q[a], price, weak_scale, robust_new_weight)[0] for a in range(N_ACTIONS)], 1)
    return state['states'], mask, cost


def train(open_case, count, fitted, config, device, log=print, checkpoint=None):
    """PPO over ``count`` training cubes; ``open_case(position, following)`` returns a Case with its features.

    The policy that is checked and frozen is the running average of the weights over about 1/(1-average) updates, which removes
    the update-to-update noise of the last step. Rollouts use the current weights. Returns the averaged policy and the history."""
    generator = torch.Generator().manual_seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])
    policy = DeltaPolicy(len(fitted['names']), device)
    averaged = DeltaPolicy(len(fitted['names']), device)
    averaged.load_state_dict(policy.state_dict())
    optimizer = torch.optim.Adam(policy.parameters(), lr=config['learning_rate'], eps=1e-5, capturable=device.type == 'cuda')
    cubes, rollouts, weak_scale, scale = config['cubes'], config['rollouts'], fitted['weak_scale'], PriceScale()
    order, position, history = torch.randperm(count, generator=generator).tolist(), 0, []
    for number in range(1, config['updates']+1):
        done = (number-1)/config['updates']
        for group in optimizer.param_groups:
            group['lr'] = config['learning_rate']*(1-done*(1-config['final_learning_share']))
        prices = draw_prices(cubes, generator)
        asked = set(torch.randperm(cubes, generator=generator)[:config['query_cubes']].tolist())
        visited, returns, totals, queries, robust = [], [], [], [], 0
        for k in range(cubes):
            if position >= count:
                order, position = torch.randperm(count, generator=generator).tolist(), 0
            case = open_case(order[position], [order[j] for j in range(position+1, min(position+5, count))])
            position += 1
            price = case.features.new_full((rollouts,), prices[k])
            play = rollout(policy, fitted, case.features[None].expand(rollouts, -1, -1), price)
            visited.append(play['history'])
            for episode in range(rollouts):
                reward, record = case.reward(play['rho'][episode], play['q'][episode], prices[k], weak_scale, config['robust_new_weight'])
                returns.append(reward)
                totals.append(record)
                robust += case.robust
            if k in asked:
                step = int(torch.randint(ROUNDS, (1,), generator=generator))
                queries.append((k, *query_actions(policy, fitted, case, prices[k], step, weak_scale, config['robust_new_weight'])))
            del case, play
        returns = torch.stack(returns).reshape(cubes, rollouts, TILES)
        residual = returns-returns.mean(1, keepdim=True)
        size = returns.new_tensor([scale.get(p, float(residual[k].square().mean().sqrt())) for k, p in enumerate(prices)])
        merged = [{key: torch.cat([steps[t][key] for steps in visited]) for key in ('states', 'mask', 'actions', 'log_prob', 'value')} for t in range(ROUNDS)]
        query = None
        if queries:
            centred = [((cost-(cost*mask).sum(1, keepdim=True)/mask.sum(1, keepdim=True))/size[k])*mask for k, _, mask, cost in queries]
            query = dict(kind='expected', states=torch.cat([s for _, s, _, _ in queries]), mask=torch.cat([m for _, _, m, _ in queries]), cost=torch.cat(centred))
        entropy = config['entropy']*(1-done)+config['final_entropy']*done
        stats = update(policy, optimizer, dict(history=merged, returns=returns), seed=config['seed']+number, epochs=config['epochs'], minibatch=config['minibatch'], entropy_weight=entropy, auxiliary=config['auxiliary'] if queries else 0., scale=size, query=query)
        decay = min(config['average'], number/(number+10))
        with torch.no_grad():
            for slow, fast in zip(averaged.parameters(), policy.parameters()):
                slow.lerp_(fast, 1-decay)
        if not bool(torch.isfinite(returns).all()):
            raise FloatingPointError('Nonfinite reward; training stopped.')
        bpcs, lost, false, miss = torch.stack(totals).mean(0).tolist()
        history.append(dict(update=number, **stats, bpcs=bpcs, robust_lost_share=lost*len(totals)/max(robust, 1), false=false, label_miss=miss))
        if number % 20 == 0 or number == 1:
            h = history[-1]
            log(f"update {number}/{config['updates']}: R={h['bpcs']:.2f} robust lost={100*h['robust_lost_share']:.1f}% false={h['false']:.1f} KL={h['approx_kl']:.4f} entropy={h['entropy']:.2f} clip={h['clip_fraction']:.3f} value={h['value_loss']:.3f} action cost={h['auxiliary_loss']:.3f} explained={h['explained']:.2f}")
        if checkpoint is not None and (number % config['checkpoint_every'] == 0 or number == config['updates']):
            checkpoint(number, averaged)
    return averaged, history
