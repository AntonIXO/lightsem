"""Regression tests for native CLI stage-boundary contracts.

These tests intentionally exercise the command orchestration with all expensive
generation, mapping, and rendering work replaced by small fakes.  They protect
the safety boundary where a failed native body must not be delivered as media.
"""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from lightsem.dance import cli
from lightsem.dance.pipeline import classify_generation_status


def _render_args(tmp_path: Path) -> Namespace:
    """Build the subset of ``render`` arguments consumed by ``do_render``."""

    return Namespace(
        wav=tmp_path / "song.wav",
        aist=None,
        baseline=None,
        d4max=False,
        d6=False,
        device="cpu",
        checkpoint=None,
        d6_checkpoint=None,
        features=None,
        base92=None,
        audio_python=None,
        audio_device=None,
        audio_cache=None,
        seed=None,
        out=tmp_path / "failed.mp4",
        colors=None,
        start=0.0,
        duration=None,
        beams=None,
        lasers=None,
        bulbs=None,
    )


@pytest.mark.parametrize('status', ['failure_diagnostic', 'rejected_raw_safety', 'finite_body_ready'])
def test_do_render_requires_raw_admission_before_mapping_or_encoding(tmp_path, monkeypatch, status):
    """A failed native body must stop before any DMX or video side effects."""

    args = _render_args(tmp_path)
    args.wav.write_bytes(b"test audio placeholder")
    config = {"lighting": {"counts": {"beams": 8, "lasers": 5, "bulbs": 50}}}
    generation = {"baseline_id": "fixed_c", "status": status}

    monkeypatch.setattr(
        cli,
        "_generate",
        lambda _args, _root: (object(), object(), object(), config, generation),
    )

    def unexpected_map(*_args, **_kwargs):
        raise AssertionError("failed generation reached DMX mapping")

    def unexpected_render(*_args, **_kwargs):
        raise AssertionError("failed generation reached video rendering")

    monkeypatch.setattr("lightsem.dance.lighting.map_lights", unexpected_map)
    monkeypatch.setattr("lightsem.dance.render.render_video", unexpected_render)

    with pytest.raises(RuntimeError, match="Refusing to render"):
        cli.do_render(args)

    assert not args.out.exists(), "a rejected generation must not leave media behind"


def test_generation_status_preserves_unqualified_baseline_boundary():
    metrics = {'finite': True, 'constant_body': False}
    assert classify_generation_status(
        {'qualification': {'status': 'user_selected_unqualified_full_data_branch'}}, metrics
    ) == 'unqualified'
    assert classify_generation_status({}, metrics) == 'finite_body_ready'
    assert classify_generation_status({}, {'finite': True, 'constant_body': True}) == 'failure_diagnostic'


def test_compile_world_uses_the_configured_mapper_id(monkeypatch):
    """The mapper implementation must follow the selected config, not a literal ``01``."""

    pytest.importorskip("torch")
    from dataclasses import asdict

    from lightsem.conductor.body_transfer import TransferConfig
    from lightsem.conductor.body_transfer_v2 import make_outputs, map_body as real_map_body
    from lightsem.conductor.body_transfer_v2.common import REFERENCE
    from lightsem.experiments.dynamic_dance_combo import campaign

    captured = {}

    def spy_map_body(body, outputs, algorithm_id, fps=40.0):
        captured["algorithm_id"] = str(algorithm_id)
        return real_map_body(body, outputs, algorithm_id, fps)

    monkeypatch.setattr("lightsem.conductor.body_transfer_v2.map_body", spy_map_body)
    frames = 3
    world = np.repeat(REFERENCE[None], frames, axis=0)
    time = np.arange(frames, dtype=float) / 40.0
    outputs = make_outputs(beams=1, lasers=0, bulbs=0)
    colors = np.tile(np.array([20, 40, 80], dtype=np.uint8), (frames, 1))
    loudness = {
        "time": np.arange(8, dtype=float) / 40.0,
        "momentary": np.full(8, -20.0),
        "short_term": np.full(8, -20.0),
    }

    campaign.compile_world(
        world,
        time,
        outputs,
        colors,
        colors,
        loudness,
        asdict(TransferConfig(apply_motion_limits=False)),
        mapper_id="03",
    )

    assert captured["algorithm_id"] == "03"


def test_lighting_rejects_body_that_does_not_cover_the_song():
    """A short native body cannot be silently held on its final pose."""

    from types import SimpleNamespace

    from lightsem.dance.lighting import _validate_body_for_lighting

    body = SimpleNamespace(
        time=np.arange(2, dtype=float) / 30.0,
        world=np.zeros((2, 22, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="cover"):
        _validate_body_for_lighting(body, end_time=1.0)


def test_lighting_rejects_shifted_native_body_clock():
    """A same-length body with an offset clock must not alter mapper phase."""

    from types import SimpleNamespace

    from lightsem.dance.lighting import _validate_body_for_lighting

    body = SimpleNamespace(
        time=np.arange(31, dtype=float) / 30.0 + 0.1,
        world=np.zeros((31, 22, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="clock"):
        _validate_body_for_lighting(body, end_time=0.5)


@pytest.mark.parametrize('fault', ['explosive', 'teleport', 'nonfinite', 'wrong_draw'])
def test_native_admission_preserves_failed_raw_before_addons(tmp_path, monkeypatch, fault):
    """A different checkpoint must pass the matched raw boundary before D4 or D6."""
    import json
    from types import SimpleNamespace
    from lightsem.dance import pipeline
    from lightsem.experiments.dynamic_dance.contracts import DanceResult

    active = {'checkpoint': {'sha256': 'A'}, 'id': 'selected', 'cached_tracks': {},
              'addons': {'d6': {'checkpoint': {'sha256': 'D'}}}}
    alternative = {**active, 'checkpoint': {'sha256': 'B'}, 'id': 'alternative'}
    config_path = tmp_path / 'candidate.json'
    config_path.write_text('{}')
    monkeypatch.setattr(pipeline, 'load_config', lambda *args: (alternative if args else active, config_path))
    monkeypatch.setattr(pipeline, 'checked_asset', lambda *args: config_path)
    monkeypatch.setattr(pipeline, 'validate_music', lambda *args: None)
    monkeypatch.setattr(pipeline, 'load_stereo_context', lambda *args, **kw: (None, None))
    clock = np.arange(120) / 30.
    music = SimpleNamespace(time=clock)
    binding = {'audio_sha256': 'a', 'timeline_sha256': 't', 'base92_sha256': 'b'}
    monkeypatch.setattr(pipeline, 'music_input', lambda *args, **kw: (music, None, binding, None))
    def native(music, base, config, **kwargs):
        rng = np.random.default_rng(2)
        world = rng.normal(size=(len(clock), 22, 3)).astype('float32') * .002
        candidate = config['id'] == 'alternative'
        if candidate and fault == 'explosive':
            world[::2, 1:] += 5
        if candidate and fault == 'teleport':
            world[len(clock) // 2, :, 0] += 10.
        if candidate and fault == 'nonfinite':
            world[1, 1, 0] = np.nan
        ident = config['checkpoint']
        meta = {'checkpoint': ident, 'draw_seed': 7001, 'noise_reference_frames': 8320,
                'noise_sha256': 'other' if candidate and fault == 'wrong_draw' else 'noise'}
        result = DanceResult(time=clock, world=world, native=np.zeros((len(clock), 139)),
                             contacts=np.zeros((len(clock), 4)), metadata=meta)
        return result, None, None, ident
    monkeypatch.setattr(pipeline, 'native_body', native)
    monkeypatch.setattr(pipeline, 'd6_prediction', lambda *args, **kw: pytest.fail('D6 before admission'))
    monkeypatch.setattr(pipeline, 'modify_body', lambda *args, **kw: pytest.fail('D4 before admission'))
    root = tmp_path / 'run'
    with pytest.raises(ValueError, match='rejected_raw_safety|unqualified'):
        pipeline.generate(tmp_path/'song.wav', root, baseline_config=config_path, d4max=True, d6=True)
    receipt = json.loads((root/'GENERATION.json').read_text())
    if fault == 'explosive':
        assert receipt['status'] == 'rejected_raw_safety'
        assert receipt['raw_safety']['world']['ratios']['jerk'] > 2
        assert receipt['raw_safety']['reference']['role'] == 'selected_native_c'
    elif fault == 'teleport':
        safety = receipt['raw_safety']
        assert receipt['status'] == 'rejected_raw_safety'
        assert safety['world']['status'] == 'pass'
        assert safety['peak_kinematics']['ratios']['world']['speed'] > 1.5
    elif fault == 'wrong_draw':
        assert receipt['status'] == 'unqualified'
    else:
        assert receipt['status'] == 'rejected_raw_safety'
        assert np.isnan(np.load(receipt['source_body'])['world'][1, 1, 0])
    assert Path(receipt['source_body']).is_file()
    assert not (root/'body.npz').exists()
    assert not (root/'plan.npz').exists()
