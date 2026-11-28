import hashlib
import json

import pytest
import torch
from torch import nn

from src.student_model import train_cslt as trainer


def test_reference_stays_independent_eval_and_frozen_after_student_update():
    assert hasattr(trainer, 'make_kd_reference'), 'frozen KD reference is missing'
    model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Dropout(.5))
    reference = trainer.make_kd_reference(model)
    before = {k: v.clone() for k, v in reference.state_dict().items()}
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    model(torch.randn(4, 3)).sum().backward(); opt.step()
    reference(torch.randn(4, 3))
    assert all(not m.training for m in reference.modules())
    assert all(not p.requires_grad and p.grad is None for p in reference.parameters())
    assert all(torch.equal(v, reference.state_dict()[k]) for k, v in before.items())
    assert any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def selective_args():
    return trainer.build_arg_parser().parse_args(['--kd_type', 'ctc_selective',
        '--kd_weight', '.1', '--teacher_cache_root', 'cache',
        '--load_model_checkpoint', 'initial.pt'])


def test_selective_cli_reference_is_initialization():
    args = selective_args()
    trainer.validate_args(args)
    assert args.kd_preserve_weight == .1


@pytest.mark.parametrize('field,value', [
    ('load_model_checkpoint', None), ('hand_kd_weight', .1),
    ('kd_preserve_weight', -1), ('kd_preserve_weight', float('nan')),
    ('kd_weight', 0), ('kd_weight', float('nan')),
    ('kd_temperature', float('inf')),
    ('spatial_augment_probability', .5), ('resume_checkpoint', 'last.pt'),
])
def test_selective_invalid_configs_fail_early(field, value):
    args = selective_args()
    setattr(args, field, value)
    with pytest.raises(ValueError):
        trainer.validate_args(args)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, 1)
        self.ctc_head = nn.Linear(1, 2005)
        with torch.no_grad():
            self.ctc_head.bias.fill_(-5); self.ctc_head.bias[4] = 5

    def forward(self, joints, bones, motion):
        x = joints.new_ones(joints.shape[0], 2, 1)
        return {'ctc_logits': self.ctc_head(self.encoder(x))}


class TinyDataset(torch.utils.data.Dataset):
    def __init__(self, **kwargs):
        pass

    def __len__(self):
        return 1

    def __getitem__(self, i):
        teacher = torch.full((2, 2005), -5.)
        teacher[:, 4] = 5
        return dict(vid='sample', joints=torch.ones(3, 8, 42), bones=torch.ones(3, 8, 42),
            motion=torch.ones(3, 8, 42), teacher_feat=torch.zeros(0, 1024),
            teacher_logits=teacher, hand_teacher_logits=torch.zeros(0, 2005),
            gloss_ids=torch.tensor([4]), sentence_ids_word=torch.tensor([4]),
            sentence_ids_char=torch.tensor([4]))


@pytest.mark.parametrize('offload', [False, True])
def test_main_persists_reference_hash_diagnostics_and_keeps_epoch_zero(tmp_path, monkeypatch, offload):
    initial = tmp_path / 'initial.pt'
    torch.save({'model_state_dict': TinyModel().state_dict()}, initial)
    index, vocab = tmp_path / 'index.json', tmp_path / 'vocab.json'
    index.write_text(json.dumps({'sample': {'subset': 'train'}}))
    vocab.write_text(json.dumps({'vocab': {'word': 4}}))
    monkeypatch.setattr(trainer, 'build_model', lambda args: TinyModel())
    monkeypatch.setattr(trainer, 'CSLTDataset', TinyDataset)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(trainer, 'validate_cache_for_training', lambda *a, **kw:
        dict(root=tmp_path, logits=tmp_path, manifest_sha256='test'))
    wers = iter([38.627, 39.0])
    monkeypatch.setattr(trainer, 'evaluate_model', lambda **kw:
        {'ctc': {'wer': next(wers), 'num_sentences': 1}})
    trainer.main(['--kd_type', 'ctc_selective', '--kd_weight', '.1',
        '--teacher_cache_root', str(tmp_path), '--load_model_checkpoint', str(initial),
        '--global_index_path', str(index), '--student_gloss_vocab_path', str(vocab),
        '--work_dir', str(tmp_path / 'run'), '--epochs', '1', '--batch_size', '1',
        '--accumulation_steps', '1', '--num_workers', '0', '--eval_interval', '1']
        + (['--activation_offload'] if offload else []))
    root = tmp_path / 'run'
    metadata = json.loads((root / 'run_metadata.json').read_text())
    assert metadata['kd_reference_sha256'] == hashlib.sha256(initial.read_bytes()).hexdigest()
    assert metadata['kd_gate_decoder'] == 'uncalibrated_greedy_edit_matches'
    assert metadata['activation_offload'] is offload
    assert json.loads((root/'current_batch.json').read_text())['input_lengths']==[8]
    ckpt = torch.load(next(root.glob('epoch_1_*.pt')), weights_only=True)
    assert ckpt['kd_alignment_diagnostics']['fused']['preserved_tokens'] == 1
    assert ckpt['kd_reference_unchanged'] is True
    assert ckpt['preserve_kd_loss'] >= -1e-6
    best = torch.load(root / 'best_model_by_dev_wer.pt', weights_only=True)
    assert best['epoch'] == 0
