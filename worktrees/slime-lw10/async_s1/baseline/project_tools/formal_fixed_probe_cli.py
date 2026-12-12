#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import time
from pathlib import Path

import requests

from formal_fixed_probe import (
    aggregate_request_metrics,
    atomic_write_shard,
    build_teacher_forcing_payload,
    calibration_updates,
    canonical_fingerprint,
    compute_sampled_metrics,
    extract_teacher_forced_logprobs,
    select_fixed_prompts,
)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl_atomic(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def config_fingerprint(config):
    selected = {key: config[key] for key in ("spec_version", "prompt_probe", "teacher_forced_kl", "per_update_sampled_drift")}
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def output_paths(config):
    root = Path(config["output_root"])
    return {
        "root": root,
        "selection": root / "prompt_selection.jsonl",
        "selection_manifest": root / "prompt_selection.manifest.json",
        "canonical": root / "canonical_trajectories.jsonl",
        "canonical_manifest": root / "canonical_trajectory_manifest.json",
        "shards": root / "sampled_drift_shards",
        "csv": root / "sampled_drift_by_update.csv",
    }


def prepare_prompts(config, force=False):
    paths = output_paths(config); cfg_fp = config_fingerprint(config)
    if paths["selection"].exists() and not force:
        manifest = json.loads(paths["selection_manifest"].read_text())
        if manifest["config_fingerprint"] != cfg_fp:
            raise RuntimeError("existing prompt selection has a different config fingerprint")
        return manifest
    rows = load_jsonl(config["prompt_probe"]["source"])
    selected = select_fixed_prompts(rows, config["prompt_probe"]["count"], config["prompt_probe"]["selection_seed"])
    write_jsonl_atomic(paths["selection"], selected)
    manifest = {"status": "PASS", "count": len(selected), "config_fingerprint": cfg_fp,
                "selection_fingerprint": canonical_fingerprint(selected, cfg_fp)}
    paths["selection_manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def post(url, payload, timeout=3600):
    response = requests.post(url.rstrip("/") + "/generate", json=payload, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return response.json()


def seed_for(config, canonical_index):
    raw = f'{config["prompt_probe"]["probe_seed"]}:{canonical_index}:0'.encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big")


def init_u0(config, url, model, max_new_tokens=None, workers=8, force=False):
    from transformers import AutoTokenizer
    paths = output_paths(config); prepare_prompts(config)
    if paths["canonical"].exists() and not force:
        return json.loads(paths["canonical_manifest"].read_text())
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    selected = load_jsonl(paths["selection"])
    limit = int(max_new_tokens or config["teacher_forced_kl"]["max_response_length"])

    def one(item):
        prompt = item["row"]["prompt"]
        rendered = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tokenizer(rendered, add_special_tokens=False).input_ids
        seed = seed_for(config, item["canonical_index"])
        payload = {"input_ids": prompt_ids, "sampling_params": {"temperature": 1.0, "top_p": 1.0,
                   "top_k": -1, "sampling_seed": seed, "max_new_tokens": limit,
                   "skip_special_tokens": False}, "return_logprob": True,
                   "logprob_start_len": len(prompt_ids), "top_logprobs_num": 0}
        body = post(url, payload)
        logs = body.get("meta_info", {}).get("output_token_logprobs")
        if not isinstance(logs, list) or not logs:
            raise RuntimeError("u0 generation returned no output_token_logprobs")
        response_ids = [int(x[1]) for x in logs]; initial = [float(x[0]) for x in logs]
        return {"canonical_index": item["canonical_index"], "selection_rank": item["selection_rank"],
                "seed": seed, "prompt_ids": prompt_ids, "response_ids": response_ids,
                "response_mask": [1] * len(response_ids), "initial_logprobs": initial,
                "finish_reason": body.get("meta_info", {}).get("finish_reason"), "text": body.get("text", "")}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        trajectories = list(executor.map(one, selected))
    write_jsonl_atomic(paths["canonical"], trajectories)
    cfg_fp = config_fingerprint(config)
    manifest = {"status": "PASS", "count": len(trajectories), "config_fingerprint": cfg_fp,
                "trajectory_fingerprint": canonical_fingerprint(trajectories, cfg_fp),
                "valid_tokens": sum(len(x["response_ids"]) for x in trajectories), "max_new_tokens": limit}
    paths["canonical_manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def score_update(config, url, logical_update, weight_version, workers=8):
    paths = output_paths(config); manifest = json.loads(paths["canonical_manifest"].read_text())
    identity = {"logical_update": int(logical_update), "weight_version": str(weight_version),
                "trajectory_fingerprint": manifest["trajectory_fingerprint"],
                "config_fingerprint": manifest["config_fingerprint"]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    shard_path = paths["shards"] / f"u{int(logical_update):06d}.json"
    if shard_path.exists():
        existing = json.loads(shard_path.read_text())
        if existing.get("fingerprint") != fingerprint:
            raise RuntimeError(f"fingerprint collision at {shard_path}")
        if existing.get("status") != "PASS":
            raise RuntimeError(f"existing sampled shard is not PASS: {shard_path}")
        return {"write_result": "already-complete", **existing["aggregate"], "logical_update": int(logical_update)}
    trajectories = load_jsonl(paths["canonical"]); started = time.time()

    def one(row):
        payload = build_teacher_forcing_payload(row["prompt_ids"], row["response_ids"])
        current = extract_teacher_forced_logprobs(post(url, payload), len(row["prompt_ids"]), row["response_ids"])
        metrics = compute_sampled_metrics(row["initial_logprobs"], current, row["response_mask"])
        return {"canonical_index": row["canonical_index"], **metrics}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(one, trajectories))
    aggregate = aggregate_request_metrics(rows)
    payload = {**identity, "fingerprint": fingerprint, "status": "PASS", "elapsed_s": time.time() - started,
               "aggregate": aggregate, "requests": rows}
    result = atomic_write_shard(shard_path, payload)
    return {"write_result": result, **aggregate, "logical_update": int(logical_update)}


def aggregate(config):
    paths = output_paths(config); rows=[]
    for path in sorted(paths["shards"].glob("u*.json")):
        shard=json.loads(path.read_text()); rows.append({"logical_update": shard["logical_update"],
            "weight_version": shard["weight_version"], "elapsed_s": shard["elapsed_s"], **shard["aggregate"]})
    paths["csv"].parent.mkdir(parents=True, exist_ok=True)
    fields = ["logical_update", "weight_version", "valid_tokens", "requests", "sampled_log_ratio_mean",
              "sampled_log_ratio_abs_mean", "sampled_reverse_kl", "sampled_low_var_kl_mean", "elapsed_s"]
    with paths["csv"].open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return {"status":"PASS", "completed_updates":[x["logical_update"] for x in rows], "csv":str(paths["csv"])}


def status(config, terminal_update):
    paths=output_paths(config); completed=[]
    for path in sorted(paths["shards"].glob("u*.json")):
        try:
            if json.loads(path.read_text()).get("status") == "PASS": completed.append(int(path.stem[1:]))
        except Exception:
            pass
    exact_due=calibration_updates(terminal_update,
        tuple(config["exact_kl_calibration"]["gate_updates"]), config["exact_kl_calibration"]["interval_updates_after_gate"])
    exact_root=paths["root"] / "exact_kl_shards"
    exact_done=[u for u in exact_due if (exact_root/f"u{u:06d}.json").exists()]
    return {"status":"PASS" if paths["canonical_manifest"].exists() else "NOT_READY",
            "canonical_ready":paths["canonical_manifest"].exists(), "sampled_completed":completed,
            "sampled_missing":[u for u in range(terminal_update+1) if u not in completed],
            "exact_due":exact_due, "exact_completed":exact_done, "exact_missing":[u for u in exact_due if u not in exact_done]}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("prepare-prompts")
    init=sub.add_parser("init-u0"); init.add_argument("--url",required=True); init.add_argument("--model",required=True); init.add_argument("--max-new-tokens",type=int); init.add_argument("--workers",type=int,default=8)
    score=sub.add_parser("score-update"); score.add_argument("--url",required=True); score.add_argument("--logical-update",type=int,required=True); score.add_argument("--weight-version",required=True); score.add_argument("--workers",type=int,default=8)
    sub.add_parser("aggregate")
    st=sub.add_parser("status"); st.add_argument("--terminal-update",type=int,default=512)
    args=parser.parse_args(); config=json.loads(Path(args.config).read_text())
    if args.action=="prepare-prompts": result=prepare_prompts(config)
    elif args.action=="init-u0": result=init_u0(config,args.url,args.model,args.max_new_tokens,args.workers)
    elif args.action=="score-update": result=score_update(config,args.url,args.logical_update,args.weight_version,args.workers)
    elif args.action=="aggregate": result=aggregate(config)
    else: result=status(config,args.terminal_update)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=="__main__": main()
