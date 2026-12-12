#!/usr/bin/env python3
"""Plan by default; explicitly execute isolated four-GPU replay when idle."""
import argparse,csv,hashlib,json,math,os,statistics,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from async_s1.config import build_args,paths


def plans(load,draft,input_path,output,start,microbatches,repeats):
    result=[]
    saved={k:os.environ.get(k) for k in ['SLIMERL_OBJECTIVE_CHUNK_BLOCKS','SLIMERL_ASYNC_CASE']}
    try:
        os.environ.pop('SLIMERL_ASYNC_CASE',None)
        for repeat in range(1,repeats+1):
            for chunk in [4,8,16]:
                os.environ['SLIMERL_OBJECTIVE_CHUNK_BLOCKS']=str(chunk)
                args=build_args(start)
                # Keep native scheduler restore for the isolated replay.
                args.remove('--override-opt-param-scheduler')
                for key,value in [('--load',load),('--online-dflash-model-path',draft),('--sglang-speculative-draft-model-path',draft)]:
                    args[args.index(key)+1]=str(value)
                destination=output/f'oc{chunk}_rep{repeat}.json'
                args+=['--objective-benchmark-input',str(input_path),'--objective-benchmark-output',str(destination),'--objective-benchmark-config',f'f32_o{chunk}','--objective-benchmark-microbatches',str(microbatches)]
                result.append({'chunk':chunk,'repeat':repeat,'result':str(destination),'case':paths()['case'],'argv':args})
    finally:
        for key,value in saved.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
    return result


def require_idle(gpus):
    if subprocess.run(['pgrep','-x','gcs_server'],stdout=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('Ray is running; refusing to benchmark alongside an experiment')
    for gpu in gpus:
        memory=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if memory>64:raise RuntimeError(f'GPU {gpu} is busy ({memory} MiB); refusing benchmark')


def summarize(plan,output):
    baseline_identity=None;summary=[]
    for item in plan:
        data=json.loads(Path(item['result']).read_text());rows=data['rows']
        if data['status']!='PASS' or len(rows)!=4:raise ValueError('Invalid replay result')
        rows=sorted(rows,key=lambda r:r['rank'])
        if [r['rank'] for r in rows]!=list(range(4)):raise ValueError('Missing rank')
        identity=(data['input'],data['global_samples'],data['global_tokens'],[(r['schedule_sha256'],r['loaded_iteration'],r['restored_scheduler_steps']) for r in rows])
        if baseline_identity is None:baseline_identity=identity
        if identity!=baseline_identity:raise ValueError('Input schedule or restored state differs')
        for r in rows:
            t=r['telemetry']
            if not t or t.get('amp_overflow') or not t.get('update_successful') or not math.isfinite(r['grad_norm']):raise ValueError('Invalid optimizer result')
        summary.append({'chunk':item['chunk'],'repeat':item['repeat'],'wall_s':max(r['step_wall_s'] for r in rows),'peak_allocated_mib':max(r['peak_allocated_mib'] for r in rows),'peak_reserved_mib':max(r['peak_reserved_mib'] for r in rows),'dflash_loss':rows[0]['losses']['dflash_loss'],'grad_norm':rows[0]['grad_norm']})
    with (output/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    aggregate=[{'chunk':c,'median_wall_s':statistics.median(r['wall_s'] for r in summary if r['chunk']==c),'max_peak_reserved_mib':max(r['peak_reserved_mib'] for r in summary if r['chunk']==c)} for c in [4,8,16]]
    (output/'summary.json').write_text(json.dumps({'status':'REPLAY_COMPLETED','full_model_gradient_parity':'not_measured','cold_process_repetitions':True,'results':aggregate},indent=2)+'\n')
    return aggregate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ['load','draft','input','output']:p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--start',type=int,default=128);p.add_argument('--microbatches',type=int,default=20);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--execute',action='store_true');p.add_argument('--summarize',action='store_true')
    x=p.parse_args()
    if x.microbatches<=0 or x.repeats<=0 or not 0<x.start<512:p.error('positive limits and a resume update are required')
    gpus=x.gpus.split(',')
    if len(gpus)!=4 or len(set(gpus))!=4 or any(not g.isdigit() for g in gpus):p.error('four distinct GPU indices required')
    plan=plans(x.load.resolve(),x.draft.resolve(),x.input.resolve(),x.output.resolve(),x.start,x.microbatches,x.repeats)
    if x.summarize:
        print(json.dumps(summarize(plan,x.output),indent=2));return
    if not x.execute:
        print(json.dumps({'mode':'PLAN_ONLY','commands':plan},indent=2));return
    require_idle(gpus)
    for source in [x.load/'latest_checkpointed_iteration.txt',x.draft/'model.safetensors',x.input]:
        if not source.is_file():raise FileNotFoundError(source)
    for item in plan:
        if Path(item['result']).exists():raise FileExistsError(item['result'])
    x.output.mkdir(parents=True,exist_ok=True)
    (x.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    h=hashlib.sha256()
    with x.input.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    (x.output/'input_identity.json').write_text(json.dumps({'path':str(x.input.resolve()),'sha256':h.hexdigest()},indent=2)+'\n')
    model=subprocess.check_output(['bash','-c','source scripts/models/qwen3-8B.sh; printf "%s\\0" "${MODEL_ARGS[@]}"'],cwd=ROOT).decode().rstrip('\0').split('\0')
    for item in plan:
        require_idle(gpus)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':x.gpus,'CUDA_DEVICE_MAX_CONNECTIONS':'1','SLIMERL_OBJECTIVE_CHUNK_BLOCKS':str(item['chunk']),'SLIMERL_ASYNC_CASE':item['case'],'PYTHONUNBUFFERED':'1','PYTHONPATH':':'.join([str(ROOT),'/root/hujiajun/SlimeRL/worktrees/Megatron-LM-slime','/root/hujiajun/SlimeRL/upstream/SpecForge',str(ROOT/'async_s1/baseline/project_tools'),'/root/hujiajun/SlimeRL/scripts','/root/hujiajun/SlimeRL/upstream/verl-dapo-reproduction'])}
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',str(ROOT/'tools/objective_chunk_benchmark.py'),*model,*item['argv']]
        with Path(item['result']).with_suffix('.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(json.dumps(summarize(plan,x.output),indent=2))

if __name__=='__main__':main()
