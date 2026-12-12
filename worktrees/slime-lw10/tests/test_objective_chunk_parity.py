"""CPU regression gates for real objective code; not full-model GPU benchmarks."""
from argparse import Namespace
import copy
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_online_dflash_joint_runtime import TinyActor, _packed_mask
from slime.backends.megatron_utils.online_dflash_joint.runtime import (
    install_dflash_capture, begin_dflash_capture, compute_dflash_joint_loss,
    dflash_vocab_parallel_soft_ce_terms,
)


def evaluate(chunk,checkpoint,total_lengths,response_lengths,initial):
    model=TinyActor();model.load_state_dict(initial);model.online_dflash.block_size=16
    install_dflash_capture(model)
    tokens=(torch.arange(sum(total_lengths))%12).unsqueeze(0)
    batch={'tokens':tokens,'full_loss_masks':_packed_mask(total_lengths,response_lengths),
           'total_lengths':total_lengths,'response_lengths':response_lengths}
    begin_dflash_capture(model);logits=model(tokens);policy_loss=logits.square().mean()
    torch.manual_seed(20261208)
    args=Namespace(online_dflash_num_anchors=64,online_dflash_loss_decay_gamma=7.,
                   online_dflash_objective_chunk_blocks=chunk or 4,online_dflash_forward_chunk_blocks=32,
                   online_dflash_forward_checkpoint=checkpoint,online_dflash_objective='soft')
    draft_loss,metrics=compute_dflash_joint_loss(args,batch,logits,model)
    (policy_loss+(10*draft_loss if chunk else 0)).backward()
    grads={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=1.5e-4,betas=(.9,.98),weight_decay=.1)
    optimizer.step()
    updates={n:p.detach()-before[n] for n,p in model.named_parameters()}
    return draft_loss.detach(),metrics,grads,updates

@pytest.mark.parametrize('checkpoint',[False,True])
@pytest.mark.parametrize('lengths,responses',[([96],[80]),([8,75,120],[2,65,110])])
def test_full_objective_loss_all_gradients_and_adamw_updates(checkpoint,lengths,responses):
    torch.manual_seed(73);initial=copy.deepcopy(TinyActor().state_dict())
    baseline=evaluate(4,checkpoint,lengths,responses,initial)
    policy=evaluate(None,checkpoint,lengths,responses,initial)
    for chunk in [8,16,32]:
        actual=evaluate(chunk,checkpoint,lengths,responses,initial)
        torch.testing.assert_close(actual[0],baseline[0],atol=2e-6,rtol=2e-6)
        for key in baseline[1]:torch.testing.assert_close(actual[1][key],baseline[1][key],atol=2e-6,rtol=2e-6)
        assert actual[2].keys()==baseline[2].keys()
        for key in baseline[2]:
            torch.testing.assert_close(actual[2][key],baseline[2][key],atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(actual[3][key],baseline[3][key],atol=2e-7,rtol=2e-4)
            if not key.startswith('online_dflash.'):
                torch.testing.assert_close(actual[2][key],policy[2][key],atol=0,rtol=0)


def tp_worker(rank,init_file):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+init_file,rank=rank,world_size=2)
    try:
        torch.manual_seed(91)
        hidden=torch.randn(64,16,4);initial=torch.randn(4,4)*.1
        head=torch.randn(4,20);teacher=torch.randn(64,16,20,requires_grad=True)
        weights=torch.rand(64,16);weights[:,0]=0;weights[-1,-5:]=0
        ref_param=initial.clone().requires_grad_(True)
        ref_logits=hidden@ref_param@head
        reference=-(teacher.detach().softmax(-1)*ref_logits.log_softmax(-1)).sum(-1)
        ref_loss=(reference*weights).sum()/weights.sum();ref_loss.backward()
        ref_opt=torch.optim.AdamW([ref_param],lr=1.5e-4,betas=(.9,.98));ref_opt.step()
        for chunk in [4,8,16,32]:
            param=initial.clone().requires_grad_(True);local_teacher=teacher.detach().chunk(2,-1)[rank].requires_grad_(True)
            loss=torch.zeros(())
            # The forward graph is shared, and every chunk contributes to one backward.
            draft_hidden=hidden@param
            for start in range(0,64,chunk):
                logits=draft_hidden[start:start+chunk]@head.chunk(2,-1)[rank]
                num,_=dflash_vocab_parallel_soft_ce_terms(logits,local_teacher[start:start+chunk],weights[start:start+chunk],tp_group=dist.group.WORLD)
                loss=loss+num/weights.sum()
            loss.backward();dist.all_reduce(param.grad)
            torch.testing.assert_close(loss,ref_loss,atol=2e-6,rtol=2e-6)
            torch.testing.assert_close(param.grad,ref_param.grad,atol=3e-6,rtol=3e-5)
            assert local_teacher.grad is None
            optimizer=torch.optim.AdamW([param],lr=1.5e-4,betas=(.9,.98));optimizer.step()
            torch.testing.assert_close(param.detach()-initial,ref_param.detach()-initial,atol=2e-7,rtol=2e-4)
    finally:dist.destroy_process_group()


def test_tp2_vocab_shards_match_dense_loss_gradients_and_update(tmp_path):
    mp.spawn(tp_worker,args=(str(tmp_path/'gloo_init'),),nprocs=2,join=True)
