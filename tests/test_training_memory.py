import json
import copy

import pytest
import torch
from torch import nn
from src.student_model import train_cslt as tr


def test_cpu_offload_preserves_loss_gradients_and_single_bn_update():
    assert hasattr(tr, 'training_activation_context'), 'activation offload is missing'
    torch.manual_seed(21)
    model=nn.Sequential(nn.Linear(4,8),nn.BatchNorm1d(8),nn.Dropout(.2),nn.Linear(8,3))
    other=copy.deepcopy(model)
    x=torch.randn(8,4)
    results=[]
    for m,enabled in [(model,False),(other,True)]:
        torch.manual_seed(42)
        with tr.training_activation_context(enabled,torch.device('cpu')):
            loss=m(x).square().mean()
        loss.backward();results.append(loss.detach())
    assert torch.equal(*results)
    for a,b in zip(model.parameters(),other.parameters()):
        assert torch.equal(a.grad,b.grad)
    for a,b in zip(model.buffers(),other.buffers()):
        assert torch.equal(a,b)
    assert int(model[1].num_batches_tracked)==1


def test_failed_batch_captures_original_error_without_retry(tmp_path):
    assert hasattr(tr, 'training_batch_diagnostics'), 'batch failure capture is missing'
    batch={'vids':['long','short'],'input_lengths':torch.tensor([898,120])}
    calls=[]
    with pytest.raises(RuntimeError,match='CUDA out of memory'):
        with tr.training_batch_diagnostics(tmp_path,1,3557,batch,torch.device('cpu')):
            calls.append(1)
            raise RuntimeError('CUDA out of memory')
    assert calls==[1]
    record=json.loads((tmp_path/'failed_batch.json').read_text())
    assert record['epoch']==1 and record['batch']==3557
    assert record['sample_ids']==['long','short']
    assert record['input_lengths']==[898,120]
    assert 'CUDA out of memory' in record['error']
    assert (tmp_path/'current_batch.json').exists()


def test_offload_is_opt_in():
    parser=tr.build_arg_parser()
    assert hasattr(parser.parse_args([]),'activation_offload'), 'offload CLI is missing'
    assert not parser.parse_args([]).activation_offload
    assert parser.parse_args(['--activation_offload']).activation_offload


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_offload_preserves_amp_gradients_and_bn():
    torch.manual_seed(22)
    model=nn.Sequential(nn.Conv1d(3,16,3,padding=1),nn.BatchNorm1d(16),nn.Dropout(.2),nn.Conv1d(16,5,1)).cuda()
    other=copy.deepcopy(model)
    x=torch.randn(4,3,410,device='cuda')
    results=[]
    for m,enabled in [(model,False),(other,True)]:
        torch.manual_seed(42)
        with tr.training_activation_context(enabled,torch.device('cuda')):
            with torch.amp.autocast('cuda'):
                loss=m(x).float().square().mean()
        loss.backward();results.append(loss.detach())
    assert torch.equal(*results)
    for a,b in zip(model.parameters(),other.parameters()):
        torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    for a,b in zip(model.buffers(),other.buffers()):
        assert torch.equal(a,b)
