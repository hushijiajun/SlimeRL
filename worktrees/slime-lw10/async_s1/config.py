"""Freeze the synchronous argv; change only experiment paths and resume step."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = __import__("slimerl_paths").root_path('')
DEFAULT_CASE = 'qwen3_8b_dapo_joint_dflash_official_b16_a64_lw10_long512_ps3407_gs271828_from_a0_oc4_bgverify_async_s1'
BASELINE = Path(__file__).parent / 'baseline/argv.json'
INITIAL_MODELS = ROOT/'checkpoints/fresh_comparison/qwen3_8b_official_dflash'
INITIAL_ACTOR = INITIAL_MODELS/'Qwen3-8B'
INITIAL_DRAFT = INITIAL_MODELS/'Qwen3-8B-DFlash-b16'


def selected_objective_chunk_blocks():
    value = int(os.environ.get('SLIMERL_OBJECTIVE_CHUNK_BLOCKS', '32'))
    if value not in (4, 8, 16, 32):
        raise ValueError('Objective chunk comparison supports only 4, 8, 16, 32')
    return value


def paths(case=None):
    chunk = selected_objective_chunk_blocks()
    default = DEFAULT_CASE.replace('_oc4_', f'_oc{chunk}_')
    case = case or os.environ.get('SLIMERL_ASYNC_CASE', default)
    if f'_oc{chunk}_' not in case:
        raise ValueError(f'Experiment name must contain _oc{chunk}_ to isolate chunk variants')
    if not re.fullmatch(r'[a-zA-Z0-9_]+_async_s1', case):
        raise ValueError('Async experiment name must end in _async_s1 and contain only letters, digits, underscores')
    return {'case': case, 'out': ROOT/'outputs/experiments'/case,
            'report': ROOT/'reports/joint_loss_function'/case,
            'log': ROOT/'logs'/case, 'run': ROOT/'run'/case}


def build_args(start, case=None):
    if not 0 <= start < 512:
        raise ValueError('Start must be in [0, 511]')
    p = paths(case)
    args = [v.replace('${SLIMERL_ROOT}', str(ROOT)) for v in json.loads(BASELINE.read_text())]
    draft = INITIAL_DRAFT if start == 0 else p['out']/f'pairs/D{start}'
    replacements = {'--load': INITIAL_ACTOR if start == 0 else p['out'],
                    '--hf-checkpoint': INITIAL_ACTOR,
                    '--save': p['out'], '--save-hf': p['out']/'pairs/actor_iter_{rollout_id}',
                    '--dump-details': p['report']/'dumps', '--start-rollout-id': start,
                    '--online-dflash-objective-chunk-blocks': selected_objective_chunk_blocks(),
                    '--online-dflash-model-path': draft, '--sglang-speculative-draft-model-path': draft}
    for option, value in replacements.items():
        args[args.index(option)+1] = str(value)
    return args


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--emit',action='store_true')
    parser.add_argument('--case',action='store_true')
    opts=parser.parse_args()
    args=build_args(opts.start)
    if opts.case:
        print(paths()['case'])
    elif opts.emit:
        for value in args:
            sys.stdout.buffer.write(value.encode()+b'\0')
    else:
        print(json.dumps({'paths':{k:str(v) for k,v in paths().items()},'argv':args},indent=2))
