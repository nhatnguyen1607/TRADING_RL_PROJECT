"""Replay one already-recorded TRAIN update per seed; no fitting/selection change."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from training.repair import train_only_netgate as g


def check(root,output):
    start=time.perf_counter();torch.set_num_threads(1);rows=[]
    for seed in g.CONFIG['seeds']:
        folder=root/f'fit_seed{seed}'
        a=torch.load(folder/'step10.pt',weights_only=False,map_location='cpu')
        b=torch.load(folder/'step11.pt',weights_only=False,map_location='cpu')
        assert a['identity']==b['identity']==g.m.sha256(g.LOCK) and a['seed']==b['seed']==seed
        stream=json.loads((folder/'fit_stream.json').read_text());scaler=json.loads((folder/'SCALER.json').read_text())
        assert all(isinstance(r['meta']['seed'],int) and isinstance(r['meta']['terminal_order_cancelled'],bool) for r in stream)
        theta=torch.nn.Parameter(torch.tensor(a['theta'],dtype=torch.float64))
        optimizer=torch.optim.Adam([theta],lr=g.CONFIG['learning_rate'],betas=tuple(g.CONFIG['adam_betas']),eps=g.CONFIG['adam_eps'])
        optimizer.load_state_dict(a['optimizer'])
        grad=g.gradient(stream,theta.detach().numpy().copy(),scaler)
        optimizer.zero_grad();theta.grad=torch.tensor(grad,dtype=torch.float64);optimizer.step()
        np.testing.assert_array_equal(theta.detach().numpy(),np.array(b['theta']))
        np.testing.assert_array_equal(grad,b['history'][-1]['gradient'])
        for key,state in optimizer.state_dict()['state'].items():
            for name,value in state.items():torch.testing.assert_close(value,b['optimizer']['state'][key][name],rtol=0,atol=0)
        rows.append(dict(seed=seed,restored_step=10,reproduced_step=11,parameters='EXACT_PASS',gradient='EXACT_PASS',optimizer='EXACT_PASS'))
    old=Path('artifacts/options_train_only_netgate_20261017/run');overlap=[]
    for seed in [11,22]:
        for path in sorted((old/f'fit_seed{seed}').glob('step*.pt')):
            a=torch.load(path,weights_only=False,map_location='cpu');b=torch.load(root/f'fit_seed{seed}'/path.name,weights_only=False,map_location='cpu')
            assert a['step']==b['step'] and a['seed']==b['seed']
            np.testing.assert_array_equal(a['theta'],b['theta'])
            for r,s in zip(a['history'],b['history']):
                assert r['fit_objective']==s['fit_objective'] and r['validation']==s['validation']
                np.testing.assert_array_equal(r['gradient'],s['gradient'])
            overlap.append(dict(seed=seed,step=a['step'],state_metrics='EXACT_PASS'))
    g.m.write(output,dict(seconds=time.perf_counter()-start,checks=rows,technical_restart_overlap=overlap,
        source_sha256=g.m.sha256(Path(__file__)),policy_parameters_modified=False,evaluation_rerun=False))
    print('PASS: all5 optimizer resumes exact; technical restart overlap exact',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=g.ROOT)
    p.add_argument('--output',type=Path,default=g.DOC/'RESUME_VERIFICATION.json');a=p.parse_args();check(a.root,a.output)
