"""Bind the audited R10 seed-0 model to a new real-IDC joint PPO experiment."""
import hashlib
import json
from pathlib import Path

from safe_rl_v2.battery_credit_r10 import BatteryPolicy, PROTOCOL as PROBE_LEARNER
from scripts.audit_economic_repair import read_checkpoint
from scripts.ranked_dispatch_2h import policy_state_hash
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT

PROTOCOL = 'pv25-r10-warm-start-joint-ppo-v1'
SOURCE = Path('/srv/idc/training/battery-r10-credit/runs/v54_r10_credit_20261114')
SOURCE_SHA = '9858892dd5b7120ffe8cfcbb9e10543071e460991cd24b58ceecb852164b18a6'
POLICY_SHA = '0951da8432ea3e89aa35da7e06c00f3e81cba6c5e473a661128de50fc76050f9'
PROOF = 'docs/research/2026-11-14-r10-qualification.json'
MILESTONES = (25_000, 50_000, 75_000)
ACTOR_STEPS = 100_000


def complete_batches(steps):
    return (steps + 191) // 192


def load_start():
    proof = json.loads((ROOT / PROOF).read_text())
    audit = SOURCE.with_name(SOURCE.name + '_audit') / 'report.json'
    if hashlib.sha256(audit.read_bytes()).hexdigest() != proof['audit_report_sha256']:
        raise ValueError('wrong audited R10 experiment')
    source_report = SOURCE / 'report.json'
    if hashlib.sha256(source_report.read_bytes()).hexdigest() != proof['training_report_sha256']:
        raise ValueError('wrong original R10 training report')
    source = SOURCE / 'seed0_boundary.pt'
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    if checksum != SOURCE_SHA or checksum != json.loads(source_report.read_text())['sha256'][source.name]:
        raise ValueError('wrong R10 seed-0 checkpoint')
    state = read_checkpoint(source)
    registration = json.loads((SOURCE / 'registration.json').read_text())
    if state['schema'] != PROBE_LEARNER or state['binding'] != digest(registration):
        raise ValueError('R10 learner and checkpoint binding disagree')
    policy = BatteryPolicy()
    policy.load_state_dict(state['policy'], strict=True)
    if policy_state_hash(policy.state_dict()) != POLICY_SHA:
        raise ValueError('R10 parameter digest mismatch')
    return policy, dict(source=str(source), source_sha256=checksum, source_schema=PROBE_LEARNER,
        source_policy_sha256=POLICY_SHA, audit_report_sha256=proof['audit_report_sha256'],
        probe_actor_steps=int(policy.battery_learning_steps), requested_main_steps=ACTOR_STEPS,
        midpoint_actor_steps=list(MILESTONES), actual_final_actor_steps=192*complete_batches(ACTOR_STEPS))
