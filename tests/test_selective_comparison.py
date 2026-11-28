import importlib.util
import json
from pathlib import Path

import pytest

from src.student_model import train_cslt as trainer

ROOT = Path(__file__).resolve().parents[1]


def module():
    path = ROOT / 'scripts/train/prepare_cslt_selective_comparison.py'
    assert path.exists(), 'selective comparison preparer is missing'
    spec = importlib.util.spec_from_file_location('prepare_selective', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_four_arms_differ_only_in_objective_and_output(tmp_path):
    commands = module().build_commands(ROOT, tmp_path)
    assert set(commands) == {'ctc', 'gloss', 'selective', 'selective_preserve'}
    configs = {}
    for name, command in commands.items():
        args = trainer.build_arg_parser().parse_args(command[3:])
        trainer.validate_args(args)
        assert args.epochs == 2 and args.eval_interval == 1 and args.seed == 42
        assert args.eval_beam_width == 10 and args.eval_ctc_temperature == 1.9
        assert not args.freeze_bn_stats
        configs[name] = vars(args)
    varying = {'kd_type', 'kd_weight', 'kd_preserve_weight', 'work_dir', 'teacher_cache_root'}
    assert len({json.dumps({k: v for k, v in c.items() if k not in varying}, sort_keys=True)
                for c in configs.values()}) == 1
    assert configs['selective']['kd_preserve_weight'] == 0
    assert configs['selective_preserve']['kd_preserve_weight'] == .1


def test_prepare_records_hashes_without_launch_and_refuses_existing_dir(tmp_path, monkeypatch):
    m = module()
    # Fixture only replaces input provenance enumeration, not the writer or commands.
    source = tmp_path / 'input.pt'; source.write_bytes(b'checkpoint')
    monkeypatch.setattr(m, 'input_paths', lambda root, commands: [source])
    output = tmp_path / 'comparison'
    manifest = m.prepare(ROOT, output)
    assert manifest['status'] == 'prepared_not_started'
    assert manifest['input_sha256'][str(source)] == m.sha256(source)
    assert not any((output / name).exists() for name in manifest['commands'])
    with pytest.raises(FileExistsError):
        m.prepare(ROOT, output)
