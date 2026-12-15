"""Registered PV60 battery checkpoint and train-only openings for the compute study."""
import json
from pathlib import Path

from envs.mixed_cloud import mixed_queue
from safe_rl_v2.compute_shift_policy import ComputeShiftPolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha, traces
from scripts.diagnose_pv60_absorption import SOURCE as QUEUES
from scripts.ranked_train_inputs import ROOT
from scripts.ranked_experiment import digest

SOURCE = ROOT.parent/'pv-match16/runs/pvfollow4_16'
FIT = (0, 8, 16)
CHECK = (56, 72, 88, 100, 116, 132, 148, 172)
CHECK_SEED = 200017
EVIDENCE = 'docs/research/2026-11-16-pv-uptake.json'


def registered_start():
    proof = json.loads((ROOT/EVIDENCE).read_text())
    assert sha(SOURCE/'boundary.pt') == proof['checkpoint_hashes']['boundary']
    assert sha(SOURCE/'registration.json') == proof['host']['training']['sha256']['registration.json']
    reg = json.loads((SOURCE/'registration.json').read_text())
    ck = read_checkpoint(SOURCE/'boundary.pt')
    assert ck['binding'] == digest(reg) and ck['schema'] == reg['protocol']
    model = ComputeShiftPolicy()
    missing, extra = model.load_state_dict(ck['policy'], strict=False)
    assert set(missing)=={'compute_bias','compute_weights'} and not extra
    return model, reg, ck


def window(reg, offset):
    dates = reg['train_origins'][offset:offset+6]
    if offset:
        batch, index = divmod(offset - 1, 4)
        queue = traces(QUEUES/f'batch_{batch + 1:03}.json.gz')[index]['next_task_queue']
    else:
        queue = mixed_queue(dates[0])
    assert queue['day_index']==offset and queue['next_origin']==dates[0]
    return dates,queue
