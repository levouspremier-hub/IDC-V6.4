"""Start real-IDC joint PPO from the audited last R12 value update."""
import json
from pathlib import Path
import torch

from safe_rl_v2.continuation_storage_value import ContinuationStoragePolicy
from scripts.audit_economic_repair import read_checkpoint
from scripts.diagnose_joint_actions import sha
from scripts.r10_joint_start import complete_batches
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT

PROTOCOL='pv25-r12-continuation-joint-ppo-v1'
LEARNING_METHOD='R12-initialized joint PPO with frozen multi-continuation value head'
ACTOR_STEPS=1_000_000
MILESTONES=(100_000,250_000,500_000,750_000)
PROOF='docs/research/2026-11-15-r12-storage-continuations.json'
SOURCE=Path('/srv/idc/training/r12-value/runs/continuation_value_20261115')
AUDIT=SOURCE.with_name('continuation_value_audit_20261115')
POLICY_FILES={'scripts/r12_joint_start.py','safe_rl_v2/continuation_storage_value.py',
    'safe_rl_v2/tempered_battery_policy.py','safe_rl_v2/settled_battery_policy.py',
    'safe_rl_v2/conservative_joint_credit.py','safe_rl_v2/joint_metered_credit.py',
    'scripts/diagnose_joint_actions.py'}
FROZEN_VALUE_KEYS=('inventory_value.weight','inventory_value.bias','student_mass','student_prior',
    'parent_compute_mass','temperature_offset','storage_coefficients')


def load_start():
    proof=json.loads((ROOT/PROOF).read_text())
    reg=json.loads((SOURCE/'registration.json').read_text())
    path=SOURCE/'update_128.pt'
    if (not proof['verified'] or sha(AUDIT/'report.json')!=proof['audit_report_sha256']
            or sha(SOURCE/'report.json')!=proof['report_sha256'] or sha(path)!=proof['final_sha256']):
        raise ValueError('R12 checkpoint or independent report failed hash verification')
    for f in (SOURCE/'manifest.json',AUDIT/'manifest.json'):
        if json.loads(f.read_text())['status']!='success':raise ValueError('incomplete R12 run')
    state=read_checkpoint(path)
    if state['updates']!=128 or state['schema']!='r12-multiple-continuation-metered-value-v1' or state['binding']!=digest(reg):
        raise ValueError('unexpected R12 stage or registration')
    policy=ContinuationStoragePolicy()
    policy.load_state_dict(state['policy'],strict=True)
    return policy,dict(source=str(path),source_sha256=proof['final_sha256'],source_schema=state['schema'],
        source_policy_sha256=policy_state_hash(policy.state_dict()),audit_report_sha256=proof['audit_report_sha256'],
        previous_battery_learning_steps=int(policy.battery_learning_steps),short_value_updates=128,
        requested_main_steps=ACTOR_STEPS,midpoint_actor_steps=list(MILESTONES),
        actual_final_actor_steps=192*complete_batches(ACTOR_STEPS))


def joint_optimizers(policy,cfg):
    # Fit task/parent-storage preferences and critic online. Keep the metered
    # inventory value calibrated to the three explicitly evaluated continuations.
    actor_modules=(policy.encoder,policy.context,policy.score,policy.base.actor,
                   policy.compute_adjustment,policy.battery_adjustment)
    critic_modules=(policy.value_heads,policy.value_skip)
    policy.requires_grad_(False)
    def enable(modules):
        for module in modules:
            module.requires_grad_(True)
            yield from module.parameters()
    return (torch.optim.Adam(enable(actor_modules),lr=cfg['training']['optimizer']['lr']),
            torch.optim.Adam(enable(critic_modules),lr=cfg['training']['economic_repair']['critic_lr']))
