"""Joint PPO initialized from the released R15 seed-0 policy."""
import json
from pathlib import Path

import torch
from torch import nn

from safe_rl_v2.coupled_dispatch_policy import FEATURES, joint_features
from safe_rl_v2.own_continuation_storage import OwnContinuationStorage
from scripts.audit_economic_repair import read_checkpoint
from scripts.diagnose_joint_actions import sha
from scripts.r10_joint_start import ACTOR_STEPS, MILESTONES, complete_batches
from scripts.r12_joint_start import POLICY_FILES as R12_FILES
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_train_inputs import ROOT

PROTOCOL = 'pv25-r15-own-continuation-joint-ppo-v1'
SURPLUS_PROTOCOL = 'pv60-surplus-r15-own-continuation-joint-ppo-v2'
EARLY_SURPLUS_PROTOCOL = 'pv60-surplus-r15-early-metered-v3'
STORAGE_SURPLUS_PROTOCOL = 'pv60-surplus-r15-storage-reward-v4'
SURPLUS_PROTOCOLS = (SURPLUS_PROTOCOL, EARLY_SURPLUS_PROTOCOL, STORAGE_SURPLUS_PROTOCOL)
LEARNING_METHOD = 'R15 joint PPO on metered returns with frozen six-day outcome estimates'
PROOF = 'docs/research/2026-11-15-r15-own-continuation.json'
SOURCE = Path('/srv/idc/training/r15-release/runs/r15_release_20261115')
POLICY_FILES = R12_FILES | {
    'scripts/r15_joint_start.py', 'scripts/audit_r15_joint_effects.py',
    'scripts/measure_own_continuation.py', 'scripts/check_own_continuation.py',
    'scripts/train_own_continuation.py', 'scripts/diagnose_joint_reversal.py',
    'safe_rl_v2/own_continuation_storage.py', 'safe_rl_v2/power_conditioned_order.py',
    'safe_rl_v2/coupled_dispatch_policy.py', 'safe_rl_v2/deficit_storage_policy.py',
    'safe_rl_v2/green_dispatch_policy.py', 'safe_rl_v2/paired_dispatch_policy.py',
    'scripts/audit_own_continuation.py', 'scripts/measure_coupled_dispatch.py',
    'scripts/evaluate_coupled_dispatch.py', 'scripts/train_coupled_dispatch.py',
    'scripts/promote_own_continuation.py', 'scripts/audit_coupled_dispatch.py',
}
FROZEN_VALUE_KEYS = ('outcome_weights', 'replacement', 'loss_price', 'ordering')


class OnlineStoragePolicy(OwnContinuationStorage):
    def __init__(self, count):
        super().__init__(count)
        self.online_battery = nn.Linear(FEATURES, 13, dtype=torch.float64)
        nn.init.zeros_(self.online_battery.weight)
        nn.init.zeros_(self.online_battery.bias)

    def parameters_for(self, state):
        logits, values, scores = super().parameters_for(state)
        delta = self.online_battery(joint_features(state))
        return torch.cat((logits[:3], logits[3:] + delta.flatten())), values, scores


def warm_start(weights):
    model = OnlineStoragePolicy(len(weights['labels']))
    missing, extra = model.load_state_dict(weights, strict=False)
    if set(missing) != {'online_battery.weight', 'online_battery.bias'} or extra:
        raise ValueError('incompatible released R15 weights')
    return model


def load_start():
    release = json.loads((ROOT/PROOF).read_text())['release']
    archive = release['archive']
    path = SOURCE/'policy.pt'
    if (sha(SOURCE/'report.json') != archive['report_sha256']
            or sha(SOURCE/'manifest.json') != archive['manifest_sha256']
            or sha(path) != release['checkpoint']
            or json.loads((SOURCE/'manifest.json').read_text())['status'] != 'success'
            or json.loads((SOURCE/'report.json').read_text())['sha256'][path.name] != release['checkpoint']):
        raise ValueError('unverified R15 release')
    state = read_checkpoint(path)
    if not (state['complete'] and state['schema'] == 'r15-own-continuation-v1'
            and state['round'] == release['round'] == 1 and state['seed'] == 0
            and state['settings'] == [.95, .08]):
        raise ValueError('unexpected R15 source checkpoint')
    model = warm_start(state['policy'])
    return model, dict(source=str(path), source_sha256=release['checkpoint'], source_schema=state['schema'],
        source_policy_sha256=policy_state_hash(state['policy']), initial_policy_sha256=policy_state_hash(model.state_dict()),
        audit_report_sha256=archive['report_sha256'], previous_battery_learning_steps=int(model.battery_learning_steps),
        requested_main_steps=ACTOR_STEPS, midpoint_actor_steps=list(MILESTONES),
        actual_final_actor_steps=192*complete_batches(ACTOR_STEPS))


def joint_optimizers(policy, cfg):
    policy.requires_grad_(False)
    def enable(modules):
        for module in modules:
            module.requires_grad_(True)
            yield from module.parameters()
    actor = enable((policy.task_head, policy.encoder, policy.context, policy.score, policy.online_battery))
    critic = enable((policy.value_heads, policy.value_skip))
    return (torch.optim.Adam(actor, lr=cfg['training']['optimizer']['lr']),
            torch.optim.Adam(critic, lr=cfg['training']['economic_repair']['critic_lr']))
