"""Admission of raw native 30 Hz bodies, before any body or light modifiers."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .baseline import checked_asset
from lightsem.eval.training_health import motion_metrics, paired_raw_safety_gate
from lightsem.experiments.native_repair.assessment import pair_metrics, raw_metrics
from lightsem.experiments.native_repair.reporting import assess_pair


def raw_gate(world, reference=None, *, check_peaks=False):
    """Apply the frozen native repair checks; expose unpaired scope explicitly."""
    world = np.asarray(world)
    if world.ndim != 3 or world.shape[1:] != (22, 3) or len(world) < 4 or not np.isfinite(world).all():
        return {'status': 'rejected_raw_safety', 'reason': 'invalid_shape_length_or_nonfinite_world'}
    relative = world - world[:, :1]
    world_raw = motion_metrics(world)
    rel_raw = motion_metrics(relative)
    joints = {hashlib.sha256(np.ascontiguousarray(relative[:, j]).tobytes()).digest()
              for j in range(1, relative.shape[1])}
    distinct = len(joints) == relative.shape[1] - 1
    checks = {'world_active': not world_raw['constant_body'],
              'root_relative_active': not rel_raw['constant_body'],
              'no_duplicate_root_relative_joint_streams': distinct}
    summary = {k: world_raw[k] for k in ('speed_p95', 'acceleration_raw', 'jerk_raw', 'finite', 'root_xyz_range_m')}
    result = {'no_duplicate_root_relative_joint_streams': distinct, 'structural_checks': checks,
              'inactive_frame_fraction': world_raw['inactive_frame_fraction'], 'world_measurements': summary}
    if reference is None:
        physical = raw_metrics(world)
        # A native skeleton cannot vary its bone lengths over the song.
        from lightsem.experiments.dynamic_dance.diagnostics import GATE_PARAMETERS
        checks['bone_length_stability'] = physical['bone_drift_p95_m'] <= GATE_PARAMETERS['bone_drift_allowance_m']
        result.update(scope='selected_checkpoint_structural_only', raw_physical=physical)
    else:
        reference = np.asarray(reference)
        if reference.shape != world.shape or not np.isfinite(reference).all():
            return {**result, 'status': 'rejected_raw_safety', 'reason': 'unmatched_or_invalid_reference'}
        reference_world = motion_metrics(reference)
        reference_rel = motion_metrics(reference - reference[:, :1])
        world_gate = paired_raw_safety_gate(world_raw, reference_world)
        relative_gate = paired_raw_safety_gate(rel_raw, reference_rel)
        profile = pair_metrics(world, reference)
        native_checks = assess_pair(profile)
        checks['world_and_articulation_ratios'] = world_gate['status'] == relative_gate['status'] == 'pass'
        checks['native_physical_checks'] = all(native_checks.values())
        result.update(scope='paired_native_raw_30hz', world=world_gate, root_relative=relative_gate,
                      raw_physical=profile, raw_native_checks=native_checks)
        if check_peaks:
            # The 95th percentile can hide a one-frame teleport in a whole song.
            # Apply the same paired ratio ceilings to peak single-joint norms.
            limits = world_gate['limits']
            peaks = {}
            for frame, measured, original in (('world', world_raw, reference_world),
                                               ('root_relative', rel_raw, reference_rel)):
                peaks[frame] = {key: measured[key + '_raw']['max'] / max(original[key + '_raw']['max'], 1e-12)
                                for key in limits}
            checks['peak_kinematics'] = all(value <= limits[k] for ratios in peaks.values() for k, value in ratios.items())
            result['peak_kinematics'] = {'ratios': peaks, 'limits': limits, 'statistic': 'single-joint max'}
    result['status'] = 'pass' if all(checks.values()) else 'rejected_raw_safety'
    return result


def archived_reference(config, source, *, is_selected):
    """Use the selected config's sealed reference only for the identical native inputs."""
    binding = source.metadata['audio']
    if not any(t['audio_sha256'] == binding['audio_sha256'] for t in config.get('cached_tracks', {}).values()):
        return None
    recipe = config.get('trained_recipe', {})
    if 'repair_raw_audit' not in recipe:
        return None
    def asset(key):
        return checked_asset({'path': recipe[key], 'sha256': recipe[key + '_sha256']})
    audit = json.loads(asset('repair_raw_audit').read_text())
    compatibility = json.loads(asset('checkpoint_provenance_compatibility').read_text())
    if (audit['status'] != 'complete' or not compatibility['model_tensor_keys_unchanged']
            or compatibility['output_checkpoint_sha256'] != config['checkpoint']['sha256']):
        raise ValueError('Invalid selected checkpoint/raw-audit binding')
    stereo = (binding.get('stereo_conditioning') or {}).get('context_sha256')
    for row in audit['rows']:
        pins = row['inputs']
        if not (row['checkpoint_sha256'] == compatibility['source_checkpoint_sha256']
                and row['noise_sha256'] == source.metadata['noise_sha256']
                and all(pins[k] == binding[k] for k in ('audio_sha256', 'base92_sha256', 'timeline_sha256'))
                and (pins.get('stereo_conditioning') or {}).get('context_sha256') == stereo):
            continue
        # The selected checkpoint is compared to the historical *parent* body
        # in the sealed experiment. A new candidate is compared to selected C.
        path_key, hash_key = ('baseline_body', 'baseline_body_sha256') if is_selected else ('body_path', 'body_sha256')
        path = checked_asset({'path': row[path_key], 'sha256': row[hash_key]})
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data['time'], source.time):
                raise ValueError('Sealed raw reference uses a different native clock')
            world = data['body']
        return world, {'role': 'historical_incumbent' if is_selected else 'selected_native_c',
                       'source': 'sealed_paired_audit', 'path': str(path), 'sha256': row[hash_key],
                       'audit_sha256': recipe['repair_raw_audit_sha256'], 'noise_sha256': row['noise_sha256']}
    return None
