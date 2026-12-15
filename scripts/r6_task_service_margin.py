"""Fit a service-margin correction on two seeds, then replay the known validation regression."""
import argparse
from functools import lru_cache
import json
from itertools import product

import torch

from safe_rl_v2.task_service_margin import ServiceMarginTaskPolicy
from scripts import r6_task_windows as study
from scripts.audit_economic_repair import read_checkpoint
from scripts.audit_grid_pv_training import sha
from scripts.measure_coupled_dispatch import guarded
from scripts.ranked_experiment import digest
from scripts.ranked_train_inputs import ROOT

PARENT = ROOT.parent/'r6-task-quota16/runs/task_quota16'
PARENT_HASH = 'cd25cc0dfcea7fe620c51c0dac166d8dda725e1cdfc0366a43eff69109e13656'
CONTROLS = study.policy
# A different compute request changes the sampled conditional battery action
# and the subsequent SOC. Fit dispatch and order with the battery in the loop.
CHOICES = tuple(product((8.,15.),(.12,.26,.40),(0.,6.)))
SERVICE_MARGIN = (2.25,8.,20.)


@lru_cache(maxsize=1)
def parent():
    if sha(PARENT/'candidate.pt') != PARENT_HASH:
        raise ValueError('unexpected first task candidate')
    return read_checkpoint(PARENT/'candidate.pt')['policy']


def margin_policy(arm,fit=None):
    if arm in ('fixed','joint_rule','R6'):
        return CONTROLS(arm)
    model=ServiceMarginTaskPolicy()
    if fit:
        reg=json.loads((fit/'registration.json').read_text())
        ck=read_checkpoint(fit/'candidate.pt')
        if (reg['split']!='train' or ck['registration']!=digest(reg)
                or reg['margin_parent'] != PARENT_HASH or reg['margin_actor']!=sha(ROOT/'safe_rl_v2/task_service_margin.py')
                or reg['code']['safe_rl_v2/task_window_policy.py']!=sha(ROOT/'safe_rl_v2/task_window_policy.py')):
            raise ValueError('margin candidate source mismatch')
        model.tariff_days=torch.empty_like(ck['policy']['tariff_days'])
        model.load_state_dict(ck['policy'])
    else:
        model.tariff_days=torch.empty_like(parent()['tariff_days'])
        missing,extra=model.load_state_dict(parent(),strict=False)
        if missing!=['margin_fit'] or extra:
            raise ValueError('unexpected upgrade keys')
        model.dispatch_fit.copy_(torch.tensor(CHOICES[int(arm)]))
        model.margin_fit.copy_(torch.tensor(SERVICE_MARGIN))
    return model.eval()


def run(folder,split,fit,archive,input_hash):
    study.experiment(folder,split,fit,archive,input_hash,train_seeds=study.SEEDS,
                     model_factory=margin_policy,choices=CHOICES,command_module='scripts.r6_task_service_margin',
                     extra_spec=dict(service_margin=SERVICE_MARGIN,margin_parent=PARENT_HASH,margin_actor=sha(ROOT/'safe_rl_v2/task_service_margin.py'),
                                     margin_runner=sha(ROOT/'scripts/r6_task_service_margin.py')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=('train','validation','test'))
    p.add_argument('run')
    p.add_argument('--fit')
    p.add_argument('--inputs',type=study.Path)
    p.add_argument('--inputs-sha256')
    args=p.parse_args()
    if ((args.split!='train')!=bool(args.fit) or bool(args.inputs)!=bool(args.inputs_sha256)
            or (args.split=='train' and args.inputs)):
        p.error('invalid fit / signed replay inputs')
    guarded(args.run,run,args.split,ROOT/'runs'/args.fit if args.fit else None,args.inputs,args.inputs_sha256)
