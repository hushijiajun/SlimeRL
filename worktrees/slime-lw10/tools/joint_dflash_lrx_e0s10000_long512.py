#!/usr/bin/env python3
import json, os, shutil, time
from pathlib import Path
import ray
import d6_c_joint_updates_lrfix as b
from slime.observability.logging_utils import configure_logger,finish_tracking,init_tracking
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args
ROOT=__import__("slimerl_paths").root_path('');CASE="qwen3_8b_dapo_joint_dflash_lrx_e0s10000_a64_long512_fresh_20261005"
OUT=ROOT/"outputs/experiments"/CASE;REP=ROOT/"reports/joint_loss_function"/CASE;STATE=REP/"joint_state"
D0=ROOT/"checkpoints/draft/Qwen3-8B-DFlash-lrx-e0s10000";A0=ROOT/"checkpoints/hf/Qwen3-8B";STOP=ROOT/"run"/CASE/"STOP_REQUESTED"
PIN={1,2,3,16,*range(32,513,32)}
b.OUTPUT_ROOT=OUT;b.REPORT_ROOT=REP;b.STATE_ROOT=STATE;b.D5_D1=D0
def pu(r):return int(r)+1
def pn(r):
 r=int(r);return {"actor":f"A{r}","draft":f"D{r}"},{"actor":f"A{r+1}","draft":f"D{r+1}"}
b.pair_update=pu;b.pair_names=pn
def contract():return {"schema_version":1,"branch":"long512","fresh_pair":{"actor":"A0","draft":"D0"},"updates":512,
 "rollout":{"gpus":4,"prompts_per_gpu":64,"prompts":256,"responses_per_prompt":8},
 "objective":{"name":"soft","lambda":0.1,"num_anchors":64,"gamma":7},
 "chunks":{"forward":32,"objective":4,"forward_activation_checkpoint":True},
 "scheduler":{"style":"constant","policy":{"lr":1e-6},"dflash":{"lr":1.5e-4}},
 "retention":{"permanent_updates":sorted(PIN),"keep_latest_committed_pairs":2}}
b.frozen_contract=contract
class Hooks(b.UpdateHooks):
 def save_cursor(self):
  ray.get(self.manager.save.remote(self.rollout_id))
 def stage_joint_checkpoint(self, *, hash_trees=True):
  u=pu(self.rollout_id);ah=OUT/f"pairs/actor_iter_{self.rollout_id}";d=OUT/f"pairs/D{u}"
  self.actor.save_model(self.rollout_id,force_sync=True);self.save_cursor()
  ex=self.actor.export_dflash_bundle(self.source_pair["draft_path"],str(d))
  c=OUT/f"rollout/global_dataset_state_dict_{self.rollout_id}.pt";m=OUT/f"iter_{self.rollout_id:07d}"
  return {"update_successful":True,"amp_overflow":False,"rollout_id":self.rollout_id,
   "actor_path":str(ah),"actor_sha256":b.tree_sha256(ah) if hash_trees else None,"megatron_path":str(m),"megatron_sha256":b.tree_sha256(m) if hash_trees else None,
   "draft_path":str(d),"draft_sha256":ex["manifest"]["model_sha256"],"draft_state_sha256":ex["state_sha256"],
   "draft_rank_count":ex["rank_count"],"optimizer_step":u,"scheduler_state":self.runtime["scheduler_state"],
   "scheduler_num_steps":self.runtime["after_num_steps"],"policy_lr":self.runtime["policy_lr"],
   "dflash_lr":self.runtime["dflash_lr"],"rng_state_sha256":self.runtime["rng_state_sha256_by_rank"],
   "runtime_rows":self.runtime["rank_rows"],"cursor_path":str(c),"cursor_sha256":b.file_sha256(c)}
def remove(p):
 p=Path(p)
 try:p.resolve().relative_to(OUT.resolve())
 except ValueError:raise RuntimeError(f"outside output: {p}")
 if not p.exists() and not p.is_symlink():return False
 shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink();return True
def retain(cur,protected_cursor_rollouts=()):
 keep=PIN|{cur,max(1,cur-1)};deleted=[];failed=[]
 for md in sorted((STATE/"updates").glob("u??????")):
  u=int(md.name[1:]);mp=md/"pair_manifest.json"
  if u>=cur or u in keep or not mp.is_file():continue
  man=json.loads(mp.read_text())
  if man.get("status")!="committed":continue
  for k in ("actor_path","megatron_path","draft_path","cursor_path"):
   if k=="cursor_path" and u-1 in protected_cursor_rollouts:continue
   p=man["checkpoint"].get(k)
   try:
    if p and remove(p):deleted.append({"update":u,"kind":k,"path":p})
   except Exception as e:failed.append({"update":u,"kind":k,"path":p,"error":repr(e)})
 x={"status":"PASS" if not failed else "WARN","current_update":cur,"retained_updates":sorted(keep),"deleted":deleted,"failed":failed}
 b.atomic_write_json(STATE/"updates"/f"u{cur:06d}"/"retention.json",x);return x
def resume(args,actor,mgr,urls):
 man=b.load_active_committed_pair(STATE);s=int(man["update"]);cp=man["checkpoint"]
 if args.start_rollout_id!=s or int(cp["rollout_id"])!=s-1:raise RuntimeError("resume id mismatch")
 ray.get(mgr.load.remote(s-1));rows=actor.get_joint_runtime_state()
 if {int(x["scheduler_num_steps"]) for x in rows}!={int(cp["scheduler_num_steps"])}:raise RuntimeError("scheduler resume mismatch")
 if {str(x["rank"]):x["rng_state_sha256"] for x in rows}!=cp["rng_state_sha256"]:raise RuntimeError("RNG resume mismatch")
 if b.file_sha256(cp["cursor_path"])!=cp["cursor_sha256"]:raise RuntimeError("cursor mismatch")
 b.atomic_write_json(REP/"RESUME_GATE.json",{"status":"PASS","update":s,"pair":man["pair"],"canary":b.canary(urls,f"resume-A{s}-D{s}")})
 return man,s
def run(args):
 configure_logger();pg=create_placement_groups(args);init_tracking(args);mgr=None
 try:
  mgr,_=create_rollout_manager(args,pg["rollout"]);actor,critic=create_training_models(args,pg,mgr)
  if critic is not None:raise RuntimeError("critic forbidden")
  actor.update_weights();urls=ray.get(mgr.get_updatable_engine_urls.remote())
  if len(urls)!=4:raise RuntimeError("four rollout engines required")
  if args.start_rollout_id==0:
   if OUT.exists() or (STATE/"active_pair.json").exists():raise RuntimeError("fresh refuses existing output/state")
   OUT.mkdir(parents=True);(OUT/"pairs").mkdir();REP.mkdir(parents=True,exist_ok=True)
   src={"pair":{"actor":"A0","draft":"D0"},"checkpoint":{"actor_path":str(A0),"draft_path":str(D0)}};start=0
   b.atomic_write_json(REP/"FRESH_GATE.json",{"status":"PASS","pair":src["pair"],"canary":b.canary(urls,"fresh-A0-D0")})
  else:src,start=resume(args,actor,mgr,urls)
  for rid in range(start,512):
   if STOP.exists():b.atomic_write_json(REP/"STOPPED_SAFE.json",{"status":"SAFE_STOP","active_update":rid});return
   names,nxt=pn(rid)
   if src["pair"]!=names:raise RuntimeError("source pair mismatch")
   sf={**names,"actor_path":src["checkpoint"]["actor_path"],"draft_path":src["checkpoint"]["draft_path"]}
   can=b.canary(urls,f"source-A{rid}-D{rid}");before=actor.get_joint_runtime_state();t=time.perf_counter()
   data=ray.get(mgr.generate.remote(rid));rs=time.perf_counter()-t;t=time.perf_counter()
   ray.get(actor.async_train(rid,data));ts=time.perf_counter()-t
   rt=b.validate_runtime_transition(before,actor.get_joint_runtime_state());h=Hooks(actor,mgr,urls,rid,rt,sf,nxt)
   tx=b.PairTransaction(state_root=STATE,update=rid+1,source_pair=sf,next_pair=nxt,frozen_contract=contract(),hooks=h)
   t=time.perf_counter();man=tx.execute();ps=time.perf_counter()-t;ret=retain(rid+1)
   b.atomic_write_json(REP/f"UPDATE_{rid+1:03d}.json",{"status":"PASS","rollout_id":rid,"pair_update":rid+1,
    "source_pair":names,"pair":man["pair"],"source_canary":can,"rollout_s":rs,"joint_train_s":ts,
    "checkpoint_export_publish_s":ps,"end_to_end_s":rs+ts+ps,"runtime":rt,"retention":ret,"manifest":str(tx.manifest_path)})
   src=man
  b.atomic_write_json(REP/"FINAL_GATE.json",{"status":"PASS","updates":512,"final_pair":src["pair"]})
 finally:
  if mgr is not None:ray.get(mgr.dispose.remote())
  finish_tracking(args)
if __name__=="__main__":run(parse_args())
