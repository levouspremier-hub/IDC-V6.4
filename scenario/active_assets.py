"""Single fixed asset family for the repaired execution chain; no runtime fallback."""
from __future__ import annotations

A2_ASSET_EDITION = 'a2_r62'
A2_ASSET_FAMILY = 'idc-assets-20261028-a2-r62'
FAMILY_ID = A2_ASSET_FAMILY
CURRENT_PATHS = {
    'seasonal': 'data/manifest/singapore_2024_forecast_policy_v2_a2_r62.json',
    'forecast': 'data/manifest/singapore_2024_forecast_policy_v3_a2_r62.json',
    'refs': 'configs/frozen_refs/refs_v4_a2_r62.json',
    'split_train': 'data/manifest/formal_splits_v5_a2_r62/train.json',
    'split_validation': 'data/manifest/formal_splits_v5_a2_r62/validation.json',
    'split_test': 'data/manifest/formal_splits_v5_a2_r62/test.json',
    'mapper': 'data/manifest/m13g_arrival_mapper_v1_a2_r62.json',
    'env_release': 'configs/release/idc_formal_env_release_v1_a2_r62.json',
    'training_config': 'configs/training/idc_training_config_v3_a2_r62.json',
    'matrix': 'configs/experiments/m9_experiment_matrix_v5_a2_r62.json',
    'semantics_release': 'configs/release/idc_training_semantics_v3_a2_r62.json',
}
SCHEMAS = {
    'seasonal': 'm1.3g0-singapore-2024-forecast-policy-v2-a2-r62',
    'forecast': 'm1.3feb2a-singapore-2024-forecast-policy-v3-a2-r62',
    'refs': 'm1.3feb2b-frozen-refs-v1-a2-r62',
    'split': 'm1.3feb2b-formal-split-manifest-v5-a2-r62',
    'mapper': 'idc-arrival-cohort-mapper-v3',
    'env_release': 'idc-formal-env-release-v1-a2-r62',
}
# Logical roles retain their public names; the actual frozen paths are explicit.
LIVE_CALIBRATION_PATHS = {
    'refs_v4': CURRENT_PATHS['refs'],
    'formal_split_v5_train': CURRENT_PATHS['split_train'],
    'm13g_arrival_mapper_v1': CURRENT_PATHS['mapper'],
    'env_release_v1': CURRENT_PATHS['env_release'],
    'canonical_parquet': 'data/processed/singapore_2024/half_hour.parquet',
    'exogenous_v3_parquet': 'data/processed/singapore_2024/exogenous_drivers_v3.parquet',
}

# B5 metadata remains independent of B6 execution qualification.
COMPAT_SPLIT_SCHEMA = 'm1.3g-formal-split-manifest-v4-a2-r62'
COMPAT_SPLIT_PATHS = {
    split: f'data/manifest/formal_splits_v4_{A2_ASSET_EDITION}/{split}.json'
    for split in ('train', 'validation', 'test')
}
