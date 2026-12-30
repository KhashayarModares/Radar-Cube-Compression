"""Put a policy that ``--stage train`` froze on VALIDATION into this package, so that ``--stage test`` evaluates it.

python -B tools/radial_full_gpu/make_test_package.py <output folder of the training stage>
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

PACKAGE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(run):
    run = Path(run)
    receipt = json.loads((run/'TRAINING_COMPLETED.json').read_text(encoding='utf-8'))
    frozen = json.loads((run/'FROZEN_POLICY.json').read_text(encoding='utf-8'))
    if receipt['completed'] is not True or receipt['test_evaluated'] is not False or receipt['frozen'] != frozen or frozen['test_used_for_selection'] is not False:
        raise ValueError('Not a completed training stage that left the test closed.')
    if sha(run/frozen['checkpoint']) != frozen['checkpoint_sha256'] or sha(run/frozen['normalizer']) != frozen['normalizer_sha256']:
        raise ValueError('The frozen files changed.')
    if (PACKAGE/'FROZEN_POLICY.json').exists():
        raise FileExistsError('This package already holds a frozen policy.')
    shutil.copyfile(run/frozen['checkpoint'], PACKAGE/'policy.pt')
    shutil.copyfile(run/frozen['normalizer'], PACKAGE/'feature_normalizer.pt')
    moved = dict(frozen, trained_checkpoint=frozen['checkpoint'], checkpoint='policy.pt', normalizer='feature_normalizer.pt', chosen_in=receipt['context']['output'])
    for name in ('candidates.pt', 'CANDIDATES.json'):
        (PACKAGE/name).unlink(missing_ok=True)
    (PACKAGE/'FROZEN_MODEL.json').write_text(json.dumps(dict(completed=True, checkpoint='policy.pt', checkpoint_sha256=frozen['checkpoint_sha256'], source=frozen['revision'], trained_in_this_run=False, test_used_for_selection=False), indent=2)+'\n', encoding='utf-8')
    (PACKAGE/'FROZEN_POLICY.json').write_text(json.dumps(moved, indent=2)+'\n', encoding='utf-8')
    print('Frozen policy in the package:', json.dumps({k: moved[k] for k in ('arm', 'update', 'wins', 'log_cost_ratio', 'uniform_q')}))


if __name__ == '__main__':
    main(sys.argv[1])
