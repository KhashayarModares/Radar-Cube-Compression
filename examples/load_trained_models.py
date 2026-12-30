"""Load the trained policies of the paper and print what they contain.

Run from the repository root:   python -B examples/load_trained_models.py
Needs only PyTorch, NumPy and this repository; no dataset.
"""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from radar_sim.radial_full_learning import DeltaPolicy  # noqa: E402
from radar_sim.radial_v14_entropy_model import ContextModel  # noqa: E402

cpu = torch.device('cpu')
for dataset, choice in (('radial', 'FROZEN_POLICY.json'), ('uwcr', 'FROZEN_CHOICE.json')):
    folder = ROOT/'weights'/dataset
    frozen = json.loads((folder/choice).read_text())
    fitted = torch.load(folder/frozen['normalizer'], map_location=cpu, weights_only=True)
    policy = DeltaPolicy(len(fitted['names']), cpu)
    policy.load_state_dict(torch.load(folder/frozen['checkpoint'], map_location=cpu, weights_only=True)['actor'])
    policy.eval()
    # A standardized feature vector of zeros is the average training tile.
    x = torch.zeros(1, len(fitted['names']), dtype=torch.float64)
    with torch.no_grad():
        probabilities = torch.softmax(policy.actor(x), -1)
    print(f'{dataset}: {frozen["checkpoint"]}, training run {frozen["arm"]}, update {frozen["update"]}')
    print(f'  {len(fitted["names"])} features: {", ".join(fitted["names"])}')
    print(f'  actor {sum(p.numel() for p in policy.actor.parameters())} parameters, '
          f'critic {sum(p.numel() for p in policy.critic.parameters())} parameters, {probabilities.shape[-1]} actions')
    print(f'  most likely action at the average tile: {int(probabilities.argmax())} (p = {float(probabilities.max()):.2f})')

for dataset, name in (('radial', 'entropy_model_v20.pt'), ('uwcr', 'entropy_model_uwcr.pt')):
    model = ContextModel()
    model.load_state_dict(torch.load(ROOT/'weights'/dataset/name, map_location=cpu, weights_only=True))
    print(f'Learned ECDQ context model, {dataset}: {sum(p.numel() for p in model.parameters())} parameters')
