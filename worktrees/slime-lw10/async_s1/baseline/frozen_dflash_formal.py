#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os
from pathlib import Path

DEFAULT_CONFIG=__import__("slimerl_paths").root_path('configs/experiments/qwen3_8b_dapo_frozen_official_dflash_kl0_l8k_lp_p72_g16_fresh512.json')
EXPECTED_LOGICAL_ROWS=17917

def sha256(path):
 d=hashlib.sha256()
 with Path(path).open("rb") as f:
  for block in iter(lambda:f.read(1048576),b""): d.update(block)
 return d.hexdigest()

def overlong_penalty(length,max_length=8192,buffer_length=1024,alpha=0.5):
 expected=max_length-buffer_length
 return -float(alpha)*min(1.0,max(0.0,(int(length)-expected)/float(buffer_length)))

def _canonical(row): return json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))

def _convert(row,ordinal):
 required={"data_source","prompt","ability","reward_model","extra_info"}
 if missing:=required-set(row): raise ValueError(f"raw row missing fields: {sorted(missing)}")
 index=row["extra_info"].get("index"); truth=row["reward_model"].get("ground_truth")
 if not index or truth is None: raise ValueError("raw row has empty index or ground truth")
 return {"prompt":row["prompt"],"label":str(truth),"metadata":{
  "official_data_source":row["data_source"],"official_ability":row["ability"],
  "official_reward_model":row["reward_model"],"official_extra_info":row["extra_info"],
  "logical_index_ordinal":int(ordinal),"source":"dapo-math-17k-official-logical-index-view"}}

def logical_index_rows(rows):
 seen={}; out=[]
 for row in rows:
  index=row.get("extra_info",{}).get("index")
  if not index: raise ValueError("raw row has empty extra_info.index")
  canonical=_canonical(row)
  if index in seen:
   if seen[index]!=canonical: raise ValueError(f"conflicting rows for official index {index}")
   continue
  seen[index]=canonical; out.append(_convert(row,len(out)))
 return out

def create_logical_view(source,output,manifest_path,source_revision):
 import pyarrow.parquet as pq
 source,output,manifest_path=map(Path,(source,output,manifest_path)); seen={}; out=[]; physical=duplicates=0
 for batch in pq.ParquetFile(source).iter_batches(batch_size=8192):
  for row in batch.to_pylist():
   physical+=1; index=row.get("extra_info",{}).get("index"); canonical=_canonical(row)
   if not index: raise ValueError(f"empty index at row {physical-1}")
   if index in seen:
    if seen[index]!=canonical: raise ValueError(f"conflicting rows for official index {index}")
    duplicates+=1; continue
   seen[index]=canonical; out.append(_convert(row,len(out)))
 if len(out)!=EXPECTED_LOGICAL_ROWS: raise ValueError(f"expected {EXPECTED_LOGICAL_ROWS}, got {len(out)}")
 output.parent.mkdir(parents=True,exist_ok=True); tmp=output.with_suffix(output.suffix+".tmp"); digest=hashlib.sha256()
 with tmp.open("w",encoding="utf-8") as f:
  for row in out:
   line=json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n"; f.write(line); digest.update(line.encode())
 os.replace(tmp,output)
 manifest={"status":"PASS","source_path":str(source.resolve()),"source_revision":source_revision,
  "source_sha256":sha256(source),"physical_rows":physical,"logical_rows":len(out),
  "duplicate_rows_removed":duplicates,"ordering":"first occurrence in frozen official parquet",
  "output_path":str(output.resolve()),"output_sha256":digest.hexdigest(),
  "conversion_script":str(Path(__file__).resolve()),"conversion_script_sha256":sha256(__file__)}
 manifest_path.parent.mkdir(parents=True,exist_ok=True); manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
 return manifest

def load_config(path=DEFAULT_CONFIG): return json.loads(Path(path).read_text())

def validate_config(c,check_files=False):
 if c.get("schema_version")!=1: raise ValueError("unsupported schema_version")
 if c["resources"]!={"actor_gpus":4,"rollout_gpus":3,"rollout_gpus_per_engine":1}: raise ValueError("layout must be 4+3")
 if c["parallelism"]!={"tp":2,"dp":2,"pp":1,"cp":1}: raise ValueError("parallelism must be TP2 DP2")
 r=c["rollout"]
 if r["dynamic_sampling"]: raise ValueError("dynamic sampling must be disabled")
 if r.get("chat_template_kwargs")!={"enable_thinking":False}: raise ValueError("thinking must be explicitly disabled")
 if r["batch_size"]*r["samples_per_prompt"]!=r["global_batch_size"]: raise ValueError("batch product mismatch")
 if (r["batch_size"],r["samples_per_prompt"],r["global_batch_size"])!=(144,8,1152): raise ValueError("requires 144x8")
 if (r["num_engines"],r["prompts_per_engine"],r["responses_per_engine"])!=(3,48,384): raise ValueError("engine arithmetic mismatch")
 if r["server_concurrency"]!=32: raise ValueError("concurrency must be 32")
 if (r["router_policy"],r["router_assignment_mode"])!=("manual","min_group"): raise ValueError("routing must be manual/min_group")
 if (r["max_response_len"],r["seed"])!=(8192,42): raise ValueError("length/seed mismatch")
 rw=c["reward"]
 if (rw["max_length"],rw["expected_length"],rw["buffer_length"],rw["alpha"])!=(8192,7168,1024,0.5): raise ValueError("LP mismatch")
 if c["training"]["learning_rate"]!=1e-6 or c["training"]["max_grad_norm"]!=1.0: raise ValueError("optimizer mismatch")
 if c["schedule"]["allowed_terminal_updates"]!=[1,3,16,512]: raise ValueError("schedule mismatch")
 result={"status":"PASS","groups":144,"responses":1152,"groups_per_engine":48,"responses_per_engine":384,
  "per_engine_concurrency":32,"aggregate_concurrency":96}
 if check_files:
  keys=("python","slime","hf_model","megatron_reference","official_draft","prompt_data","prompt_manifest","reward_file","official_parser","base_u8_config","u8_manager")
  missing=[c["paths"].get(k) for k in keys if not c["paths"].get(k) or not Path(c["paths"][k]).exists()]
  if missing: raise FileNotFoundError(f"missing prerequisites: {missing}")
  if sha256(c["paths"]["official_parser"])!=rw["official_sha256"]: raise ValueError("official parser checksum mismatch")
  m=json.loads(Path(c["paths"]["prompt_manifest"]).read_text())
  if m["logical_rows"]!=EXPECTED_LOGICAL_ROWS or sha256(c["paths"]["prompt_data"])!=m["output_sha256"]: raise ValueError("logical view mismatch")
 return result

def build_train_args(c,terminal_update,output):
 validate_config(c)
 if terminal_update not in c["schedule"]["allowed_terminal_updates"]: raise ValueError("unsupported terminal update")
 r=c["rollout"]
 return ["--rollout-batch-size",str(r["batch_size"]),"--n-samples-per-prompt",str(r["samples_per_prompt"]),
  "--global-batch-size",str(r["global_batch_size"]),"--sglang-server-concurrency",str(r["server_concurrency"]),
  "--num-rollout",str(terminal_update),"--save",str(output)]

def _module(path):
 spec=importlib.util.spec_from_file_location("formal_u8_base",path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def _replace(a,o,v):
 i=a.index(o); a[i+1]=str(v)
def _drop(a,o,value=True):
 while o in a:
  i=a.index(o); del a[i:i+(2 if value else 1)]

def build_full_train_args(c,terminal,resume):
 validate_config(c,True); p,r=c["paths"],c["rollout"]; manager=_module(p["u8_manager"])
 base=json.loads(Path(p["base_u8_config"]).read_text()); a=manager.build_train_args(base,"new_sglang_rollout","resume" if resume else "fresh")
 repl={"--hf-checkpoint":p["hf_model"],"--ref-load":p["megatron_reference"],"--sglang-speculative-draft-model-path":p["official_draft"],
 "--custom-rm-path":c["reward"]["callable"],"--prompt-data":p["prompt_data"],"--num-rollout":terminal,
 "--rollout-batch-size":r["batch_size"],"--n-samples-per-prompt":r["samples_per_prompt"],"--rollout-max-response-len":r["max_response_len"],
 "--rollout-temperature":r["temperature"],"--rollout-top-p":r["top_p"],"--apply-chat-template-kwargs":json.dumps(r["chat_template_kwargs"],separators=(",",":")),"--global-batch-size":r["global_batch_size"],
 "--seed":r["seed"],"--sglang-server-concurrency":r["server_concurrency"],"--sglang-cuda-graph-max-bs":r["cuda_graph_max_bs"],
 "--max-tokens-per-gpu":c["training"]["max_tokens_per_gpu"],"--lr":c["training"]["learning_rate"],"--clip-grad":c["training"]["max_grad_norm"],
 "--save":p["output"],"--save-interval":c["schedule"]["save_interval"],
 "--load":p["output"] if resume else str(Path(p["output"])/"fresh_finetune_sentinel")}
 for o,v in repl.items(): _replace(a,o,v) if o in a else a.extend([o,str(v)])
 for o,v in (("--use-kl-loss",False),("--kl-loss-coef",True),("--kl-loss-type",True),("--get-mismatch-metrics",False),
  ("--ci-train-rollout-logprob-abs-diff-threshold",True),("--ci-test",False),("--ci-disable-kl-checker",False)):
  _drop(a,o,v)
 _drop(a,"--dump-details",True)
 for flag in ("--rollout-shuffle",):
  if flag not in a:a.append(flag)
 for o,v in (("--rollout-seed",r["seed"]),("--router-policy",r["router_policy"]),("--router-assignment-mode",r["router_assignment_mode"])):
  _replace(a,o,v) if o in a else a.extend([o,str(v)])
 return a

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--config",default=str(DEFAULT_CONFIG)); sp=ap.add_subparsers(dest="cmd",required=True)
 v=sp.add_parser("validate"); v.add_argument("--check-files",action="store_true")
 cv=sp.add_parser("convert-data"); cv.add_argument("--force",action="store_true")
 em=sp.add_parser("emit-argv"); em.add_argument("--terminal-update",type=int,required=True); em.add_argument("--resume",action="store_true")
 x=ap.parse_args(); c=load_config(x.config)
 if x.cmd=="validate": print(json.dumps(validate_config(c,x.check_files),indent=2,sort_keys=True))
 elif x.cmd=="convert-data":
  out=Path(c["paths"]["prompt_data"])
  if out.exists() and not x.force: raise SystemExit(f"refusing overwrite: {out}")
  print(json.dumps(create_logical_view(c["paths"]["raw_parquet"],out,c["paths"]["prompt_manifest"],c["dataset"]["revision"]),indent=2))
 else:
  for item in build_full_train_args(c,x.terminal_update,x.resume): print(item,end="\0")
if __name__=="__main__": main()
