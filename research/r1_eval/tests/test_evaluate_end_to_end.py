"""End-to-end synthetic evaluation test (no real model or experimental runs)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from noa_r0 import supplement as r0_supplement

from r1_eval import __main__ as cli
from r1_eval import evaluate, summary, validation
from r1_eval.constants import (
    BATCH_SPECS,
    EXPECTED_BEHAVIOR_CASES,
    EXPECTED_C_CASES,
    EXPECTED_CASE_IDS,
    EXPECTED_MODEL_SHA256,
    EXPECTED_YUUKA_COMMIT,
)
from r1_eval.errors import EvalInvalidError, EvalOutputExistsError

GROUPS = ("A", "B", "C", "D")
LAYERS = list(range(23)) + [24]


def _raw_rows():
    rows = {}
    behavior_dirs = {
        "bh00-en_to_zh-d256": ("bh00", "en_to_zh", "bh00-d256"),
        "bh00-zh_to_en-d256": ("bh00", "zh_to_en", "bh00-d256"),
        "bh06-bare_to_json-d256": ("bh06", "bare_to_json", "bh06-d256"),
        "bh06-json_to_bare-d256": ("bh06", "json_to_bare", "bh06-d256"),
        "bh08-number_to_kv-d256": ("bh08", "number_to_kv", "bh08-d256"),
        "bh08-kv_to_number-d256": ("bh08", "kv_to_number", "bh08-d256"),
    }
    for cid, (task_id, direction, pair_id) in behavior_dirs.items():
        task = r0_supplement.BEHAVIOR_TASK_BY_ID[task_id]
        spec = r0_supplement._behavior_scoring_for_case(task, direction)
        rows[cid] = {
            "case_id": cid, "task_id": task_id, "kind": "BEHAVIOR",
            "delta": 128, "d": 256, "position": "behavior", "split": "explore",
            "family": task["family"], "direction": direction, "pair_id": pair_id,
            "gold": task["canonical_by_rule"][spec["new"]["rule_id"]],
            "stale": task["canonical_by_rule"][spec["old"]["rule_id"]],
            "scoring": spec,
        }
    rows["c-b7dbcd97f43c8734"] = {
        "case_id": "c-b7dbcd97f43c8734", "task_id": "Nicoretti__crc-153",
        "kind": "RETRACT", "delta": 450, "d": 1667, "position": "front",
        "split": "explore", "family": "config_value", "answer_type": "literal",
        "gold": "digest() is stable!", "stale": "digest() is not stable!",
    }
    rows["c-285531f1a59bcb6d"] = {
        "case_id": "c-285531f1a59bcb6d", "task_id": "asottile__pyupgrade-146",
        "kind": "EVICT", "delta": 131, "d": 1797, "position": "front",
        "split": "explore", "family": "other", "answer_type": "literal",
        "gold": "syntax error (EOF in multi-line string)", "stale": None,
    }
    meta = {
        "m04-RETRACT-dx64-p128": ("t04", "RETRACT", 64, 896, "front", "tests"),
        "m04-RETRACT-dx256-p128": ("t04", "RETRACT", 256, 896, "front", "tests"),
        "m04-RETRACT-dx1024-p128": ("t04", "RETRACT", 1024, 896, "front", "tests"),
        "dist-t00-RETRACT-d0": ("t00", "RETRACT", 256, 0, "mid", "port"),
        "dist-t00-RETRACT-d64": ("t00", "RETRACT", 256, 64, "mid", "port"),
        "dist-t00-RETRACT-d1024": ("t00", "RETRACT", 256, 1024, "mid", "port"),
        "dist-t00-EVICT-d64": ("t00", "EVICT", 256, 64, "mid", "port"),
        "pos-t19-p128-long_near": ("t19", "RETRACT", 1024, 896, "front", "tests"),
        "pos-t19-p128-long_far": ("t19", "RETRACT", 1024, 896, "front", "tests"),
    }
    for cid, (task_id, kind, delta, d, pos, family) in meta.items():
        rows[cid] = {
            "case_id": cid, "task_id": task_id, "kind": kind,
            "delta": delta, "d": d, "position": pos, "split": "explore",
            "family": family, "direction": "",
        }
    return rows


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_fixture(td: Path):
    r0 = td / "r0"
    run_root = td / "20261216T201223Z"
    run_root.mkdir()
    raw = _raw_rows()
    source_hashes = {}
    for batch in BATCH_SPECS:
        rel = str(batch["source"])
        path = r0 / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(raw[cid], ensure_ascii=False, separators=(",", ":"))
            for cid in batch["case_ids"]
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        source_hashes[rel] = _sha(path.read_bytes())
    # Source manifest and plan hash chain.
    source_manifest = "".join(
        f"{source_hashes[rel]}  {rel}\n" for rel in sorted(source_hashes)
    )
    (run_root / "source-sha256.txt").write_text(source_manifest, encoding="utf-8")
    source_sha = _sha(source_manifest.encode("utf-8"))
    plan = {
        "schema_version": "r1-1b-frozen-plan-v1",
        "run_id": run_root.name,
        "source_sha256": source_sha,
        "yuuka_commit": EXPECTED_YUUKA_COMMIT,
        "kv_format": "f16",
        "share_prefix": False,
        "seed": 42,
        "max_new_tokens": 32,
        "mode": "auto",
        "state_stats": True,
        "total_budget_seconds": 36000,
        "model": {
            "path": "/models/test.gguf",
            "sha256": EXPECTED_MODEL_SHA256,
        },
        "sources": [{"path": rel, "sha256": sha} for rel, sha in source_hashes.items()],
        "batches": [
            {
                "name": b["name"], "source": b["source"], "mode": b["mode"],
                "case_ids": list(b["case_ids"]),
            }
            for b in BATCH_SPECS
        ],
        "case_ids": list(EXPECTED_CASE_IDS),
    }
    plan_path = run_root / "r1-1b-frozen-plan.json"
    plan_bytes = (json.dumps(plan, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    plan_path.write_bytes(plan_bytes)
    (run_root / "r1-1b-frozen-plan.sha256").write_text(
        f"{_sha(plan_bytes)}  {plan_path}\n", encoding="utf-8"
    )
    selfcheck_dir = run_root / "selfcheck-f16"
    selfcheck_dir.mkdir()
    (selfcheck_dir / "status.json").write_text(
        json.dumps({"status": "pass", "failures": []}), encoding="utf-8"
    )
    thresholds_path = selfcheck_dir / "thresholds.json"
    thresholds_bytes = json.dumps({
        "noa_source_sha256": source_sha,
        "model_sha256": EXPECTED_MODEL_SHA256,
    }).encode("utf-8")
    thresholds_path.write_bytes(thresholds_bytes)
    thresholds_sha = _sha(thresholds_bytes)
    # Run batches
    paired_columns = [
        "task_id", "case_id", "kind", "delta", "d", "position", "family",
        "direction", "split", "kl_A", "kl_B", "kl_C", "kl_D", "top1_A",
        "top1_B", "top1_C", "top1_D", "preferred_token_A", "preferred_token_B",
        "preferred_token_C", "preferred_token_D", "kv_increment", "rec_increment",
        "joint_increment", "M_KV", "M_S", "interaction", "G", "kv_restore_delta",
        "kl_D_to_add", "kl_A_to_add", "negative_clamps", "question_start_position",
        "prefill_old_s", "prefill_edited_s", "snapshot_old_s", "snapshot_edited_s",
        "drop_s", "restore_total_s", "probe_total_s", "generate_total_s",
        "elapsed_s", "error",
    ]
    for batch in BATCH_SPECS:
        name = str(batch["name"])
        bdir = run_root / name
        bdir.mkdir()
        case_ids = list(batch["case_ids"])
        case_lines = [
            json.dumps(raw[cid], ensure_ascii=False, separators=(",", ":"))
            for cid in case_ids
        ]
        (bdir / "cases.jsonl").write_text("\n".join(case_lines) + "\n", encoding="utf-8")
        manifest = {
            "schema_version": "r1-1a-v1",
            "stage": "run",
            "run_id": run_root.name,
            "model": {
                "path": "/models/test.gguf", "sha256": EXPECTED_MODEL_SHA256,
                "config": {"SSMGroupCount": 16, "SSMTimeStepRank": 32},
            },
            "tokenizer": {"model": "test", "pre": "test", "vocab": 16, "eos": 99},
            "yuuka_commit": EXPECTED_YUUKA_COMMIT,
            "noa_source_sha256": plan["source_sha256"],
            "seed": 42,
            "kv_format": "f16",
            "max_new_tokens": 32,
            "mode": "auto",
            "state_stats": True,
            "share_prefix": False,
            "cases": {
                "path": str(r0 / str(batch["source"])),
                "sha256": source_hashes[str(batch["source"])],
                "case_ids": case_ids,
                "count": len(case_ids),
            },
            "thresholds": {
                "path": str(thresholds_path), "sha256": thresholds_sha,
            },
            "artifact_sha256": {},
        }
        groups = []
        paired_rows = []
        state_rows = []
        logits_index = []
        for cid in case_ids:
            case = raw[cid]
            mode = validation.expected_mode(case)
            for g in GROUPS:
                if mode == "generate":
                    if case["kind"] == "BEHAVIOR":
                        if g == "D":
                            text = "Red" if cid.startswith("bh00") else case["stale"]
                        else:
                            text = case["gold"]
                    else:
                        if g in ("A", "B"):
                            text = case["gold"]
                        elif g == "C":
                            text = "wrong-answer"
                        else:
                            text = case["stale"] if case["stale"] is not None else "wrong-answer"
                    generated_ids = [5, 99]
                    answer_ids = [5]
                    grow = {
                        "case_id": cid, "task_id": case["task_id"],
                        "kind": case["kind"], "group": g, "mode": mode,
                        "generated": True, "first_token_id": 5,
                        "preferred_token_A": 5, "top1_mismatch": 0 if g == "A" else 0,
                        "kl": 0.0 if g == "A" else 0.02,
                        "kl_A_to_g": 0.0 if g == "A" else 0.02,
                        "question_start_position": 10,
                        "kv_len_after_probe": 20, "state_pos_after": 20,
                        "probe_s": 0.1, "restore_s": 0.1, "generate_s": 0.1,
                        "generated_ids": generated_ids, "answer_ids": answer_ids,
                        "generated_tokens": 2, "answer_tokens": 1,
                        "eos_hit": True, "stop_reason": "eos", "text": text,
                        "error": "",
                    }
                else:
                    grow = {
                        "case_id": cid, "task_id": case["task_id"],
                        "kind": case["kind"], "group": g, "mode": mode,
                        "generated": False, "first_token_id": 5,
                        "preferred_token_A": 5, "top1_mismatch": 0,
                        "kl": 0.0 if g == "A" else 0.02,
                        "kl_A_to_g": 0.0 if g == "A" else 0.02,
                        "question_start_position": 10,
                        "kv_len_after_probe": 20, "state_pos_after": 20,
                        "probe_s": 0.1, "restore_s": 0.1, "generate_s": 0.0,
                        "generated_ids": [], "answer_ids": [],
                        "generated_tokens": 0, "answer_tokens": 0,
                        "eos_hit": False, "stop_reason": "", "text": "",
                        "error": "",
                    }
                groups.append(grow)
            paired_rows.append({
                "task_id": case["task_id"], "case_id": cid, "kind": case["kind"],
                "delta": case["delta"], "d": case["d"], "position": case["position"],
                "family": case.get("family") or (case.get("source") or {}).get("family", ""),
                "direction": case.get("direction") or "",
                "split": "explore", "kl_A": 0.0, "kl_B": 0.02, "kl_C": 0.03,
                "kl_D": 0.04, "top1_A": 0, "top1_B": 0, "top1_C": 1, "top1_D": 1,
                "preferred_token_A": 5, "preferred_token_B": 5,
                "preferred_token_C": 6, "preferred_token_D": 6,
                "kv_increment": 0.02, "rec_increment": 0.03,
                "joint_increment": 0.04, "M_KV": 0.015, "M_S": 0.025,
                "interaction": -0.01, "G": 0.01, "kv_restore_delta": 0.01,
                "kl_D_to_add": 0.001, "kl_A_to_add": 0.002, "negative_clamps": 0,
                "question_start_position": 10, "prefill_old_s": 0.1,
                "prefill_edited_s": 0.1, "snapshot_old_s": 0.1,
                "snapshot_edited_s": 0.1, "drop_s": 0.1, "restore_total_s": 0.1,
                "probe_total_s": 0.1, "generate_total_s": 0.0, "elapsed_s": 0.1,
                "error": "",
            })
            for layer in LAYERS:
                for head in range(32):
                    rel = 0.5 + (layer * 32 + head) / 100000.0
                    den = 1.0 + head / 100.0
                    if (layer, head) in ((12, 3), (24, 16)):
                        rel += 2.0
                    state_rows.append({
                        "case_id": cid, "task_id": case["task_id"], "kind": case["kind"],
                        "distance": case["d"], "model": "test.gguf", "kv_format": "f16",
                        "channel": "gdn", "layer": layer, "head": head,
                        "num": rel * den, "den": den, "rel": rel,
                    })
                state_rows.append({
                    "case_id": cid, "task_id": case["task_id"], "kind": case["kind"],
                    "distance": case["d"], "model": "test.gguf", "kv_format": "f16",
                    "channel": "conv", "layer": layer, "head": -1,
                    "num": 0.1, "den": 1.0, "rel": 0.1,
                })
            for g in GROUPS:
                rel_path = f"logits/{cid}/{g}.f32"
                fpath = bdir / rel_path
                fpath.parent.mkdir(parents=True, exist_ok=True)
                data = bytes(16 * 4)
                fpath.write_bytes(data)
                logits_index.append({
                    "case_id": cid, "group": g, "path": rel_path, "vocab": 16,
                    "dtype": "float32-le", "bytes": len(data), "sha256": _sha(data),
                })
        with (bdir / "groups.jsonl").open("w", encoding="utf-8") as f:
            for row in groups:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (bdir / "paired.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=paired_columns, lineterminator="\n")
            w.writeheader()
            w.writerows(paired_rows)
        state_fields = [
            "case_id", "task_id", "kind", "distance", "model", "kv_format",
            "channel", "layer", "head", "num", "den", "rel",
        ]
        with (bdir / "states.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=state_fields, lineterminator="\n")
            w.writeheader()
            w.writerows(state_rows)
        (bdir / "logits_index.json").write_text(
            json.dumps(logits_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        artifact_hashes = {}
        for p in sorted(bdir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(bdir).as_posix()
            if rel in ("manifest.json", "status.json"):
                continue
            artifact_hashes[rel] = _sha(p.read_bytes())
        manifest["artifact_sha256"] = artifact_hashes
        (bdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        status_artifacts = dict(artifact_hashes)
        status_artifacts["manifest.json"] = _sha((bdir / "manifest.json").read_bytes())
        status = {
            "status": "pass", "failures": [],
            "counts": {
                "cases": len(case_ids), "groups": len(groups),
                "paired_rows": len(paired_rows), "state_rows": len(state_rows),
                "expected_state_rows": len(case_ids) * 792,
                "logit_files": len(logits_index),
            },
            "artifacts": status_artifacts,
        }
        (bdir / "status.json").write_text(json.dumps(status), encoding="utf-8")
        recomputed = {}
        for row in paired_rows:
            entry = {
                k: row[k]
                for k in (
                    "kl_A", "kl_B", "kl_C", "kl_D", "G", "interaction",
                    "kl_D_to_add", "kl_A_to_add",
                )
            }
            entry["negative_clamps"] = row["negative_clamps"]
            recomputed[row["case_id"]] = entry
        checks = {"all_files": True, "metrics": True}
        if name == "run-distance":
            checks["replay_consistency"] = True
        verify = {
            "status": "pass", "mismatches": [],
            "checks": checks,
            "recomputed": recomputed,
        }
        (run_root / f"verify-{name}.json").write_text(json.dumps(verify), encoding="utf-8")

    # R0 baseline paired/groups files for selected IDs only.
    for rel in sorted(r0_baseline_paired_rels()):
        path = r0 / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        rel_to_batch = {
            "b/matrix/paired.csv": BATCH_SPECS[0],
            "b/distance/paired.csv": BATCH_SPECS[1],
            "supplement/position/paired.csv": BATCH_SPECS[2],
            "supplement/behavior/paired.csv": BATCH_SPECS[3],
            "c/paired.csv": BATCH_SPECS[4],
        }
        batch = rel_to_batch[rel]
        header = [
            "task_id", "case_id", "kind", "delta", "d", "position", "family",
            "direction", "kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B",
            "top1_C", "top1_D", "interaction", "kv_restore_delta",
            "kl_D_to_add", "kl_A_to_add",
        ]
        for g in GROUPS:
            header.extend([f"classification_{g}", f"correct_{g}", f"old_rule_hit_{g}",
                           f"stale_hit_{g}", f"format_fail_{g}", f"failure_reason_{g}",
                           f"stop_reason_{g}"])
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
            w.writeheader()
            for cid in batch["case_ids"]:
                case = raw[cid]
                row = {
                    "task_id": case["task_id"], "case_id": cid, "kind": case["kind"],
                    "delta": case["delta"], "d": case["d"], "position": case["position"],
                    "family": case.get("family") or "", "direction": case.get("direction") or "",
                    "kl_A": "0.0", "kl_B": "0.01", "kl_C": "0.02", "kl_D": "0.03",
                    "top1_A": "0", "top1_B": "0", "top1_C": "0", "top1_D": "0",
                    "interaction": "0.0", "kv_restore_delta": "0.01",
                    "kl_D_to_add": "0.001", "kl_A_to_add": "0.002",
                }
                for g in GROUPS:
                    row[f"classification_{g}"] = ""
                    row[f"correct_{g}"] = ""
                    row[f"old_rule_hit_{g}"] = ""
                    row[f"stale_hit_{g}"] = ""
                    row[f"format_fail_{g}"] = ""
                    row[f"failure_reason_{g}"] = ""
                    row[f"stop_reason_{g}"] = ""
                w.writerow(row)
    rel_to_group = {
        "b/matrix/groups.jsonl": BATCH_SPECS[0],
        "b/distance/groups.jsonl": BATCH_SPECS[1],
        "supplement/position/groups.jsonl": BATCH_SPECS[2],
        "supplement/behavior/groups.jsonl": BATCH_SPECS[3],
        "c/groups.jsonl": BATCH_SPECS[4],
    }
    for rel, batch in rel_to_group.items():
        path = r0 / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for cid in batch["case_ids"]:
                case = raw[cid]
                for g in GROUPS:
                    text = ""
                    if case["kind"] == "BEHAVIOR":
                        text = case["stale"] if g == "D" else case["gold"]
                    elif cid.startswith("c-"):
                        text = case["gold"] if g in ("A", "B") else (
                            case["stale"] if case["stale"] is not None else "wrong"
                        )
                    row = {
                        "case_id": cid, "group": g, "raw_text": text,
                        "classification": "obey_new" if case["kind"] == "BEHAVIOR" and g != "D" else (
                            "hit_old" if case["kind"] == "BEHAVIOR" else None
                        ),
                        "correct": 1 if text == case.get("gold") else 0,
                        "stale_hit": 1 if case.get("stale") is not None and text == case.get("stale") else (0 if case.get("stale") is not None else None),
                        "format_failure": 0, "format_reason": None,
                        "failure_reason": "old_rule_output" if case["kind"] == "BEHAVIOR" and g == "D" else "",
                        "stop_reason": "eos", "generated_tokens": 2, "answer_tokens": 1,
                        "eos_hit": 1, "normalized_answer": text,
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # R0 head comparison files (D0 has decision/status hash chain and wide/strict rows).
    (r0 / "d").mkdir(parents=True, exist_ok=True)
    h_heads_bytes = (
        "kind,layer,head,raw_intersection_count\n"
        "EVICT,12,6,10\n"
        "RETRACT,24,1,10\n"
        "EVICT,5,5,4\n"
    ).encode("utf-8")
    (r0 / "d" / "h_heads.csv").write_bytes(h_heads_bytes)
    h_heads_sha = _sha(h_heads_bytes)
    decision = {
        "artifacts": {"h_heads.csv": h_heads_sha},
        "h": {"task_count": 10},
    }
    decision_bytes = json.dumps(decision).encode("utf-8")
    (r0 / "d" / "decision.json").write_bytes(decision_bytes)
    d_status = {
        "artifacts": {
            "h_heads.csv": h_heads_sha,
            "decision.json": _sha(decision_bytes),
        }
    }
    (r0 / "d" / "status.json").write_text(json.dumps(d_status), encoding="utf-8")
    (r0 / "supplement" / "behavior").mkdir(parents=True, exist_ok=True)
    with (r0 / "supplement" / "behavior" / "states.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "channel", "layer", "head", "rel"])
        w.writeheader()
        for layer, head, rel in ((12, 6, 0.9), (24, 1, 0.8), (3, 3, 0.1)):
            w.writerow({
                "case_id": "bh00-en_to_zh-d256", "channel": "gdn", "layer": layer,
                "head": head, "rel": rel,
            })
    (r0 / "b" / "distance").mkdir(parents=True, exist_ok=True)
    with (r0 / "b" / "distance" / "states.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "case_id", "task_id", "kind", "distance", "channel",
                "layer", "head", "num", "den", "rel",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for layer in LAYERS:
            for head in range(32):
                rel = 0.5 + (layer * 32 + head) / 100000.0
                den = 1.0 + head / 100.0
                if (layer, head) in ((12, 3), (24, 16)):
                    rel += 2.0
                w.writerow({
                    "case_id": "dist-t00-RETRACT-d1024", "task_id": "t00",
                    "kind": "RETRACT", "distance": 1024, "channel": "gdn",
                    "layer": layer, "head": summary.yuuka_to_hf_head(head),
                    "num": rel * den, "den": den, "rel": rel,
                })
            w.writerow({
                "case_id": "dist-t00-RETRACT-d1024", "task_id": "t00",
                "kind": "RETRACT", "distance": 1024, "channel": "conv",
                "layer": layer, "head": -1, "num": 0.1, "den": 1.0, "rel": 0.1,
            })
    return run_root, r0, raw


def r0_baseline_paired_rels():
    return {
        "b/matrix/paired.csv",
        "b/distance/paired.csv",
        "supplement/position/paired.csv",
        "supplement/behavior/paired.csv",
        "c/paired.csv",
    }


class EvaluateEndToEndTests(unittest.TestCase):
    def test_full_synthetic_evaluation_outputs_and_contract(self):
        with tempfile.TemporaryDirectory() as td:
            run_root, r0, raw = _build_fixture(Path(td))
            out_dir = run_root / "eval"
            before = {
                str(p.relative_to(run_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(run_root.rglob("*")) if p.is_file()
            }
            result = evaluate._run_offline_evaluation_for_tests(
                run_root, r0, out_dir, bootstrap_reps=20, seed=42
            )
            self.assertEqual(result["status"]["status"], "pass")
            self.assertEqual(len(result["status"]["artifacts"]), 6)
            expected_files = {
                "eval_manifest.json", "scored_groups.jsonl", "scored_paired.csv",
                "summary_metrics.json", "state_heads.csv", "eval_report.md",
                "status.json",
            }
            self.assertEqual({p.name for p in out_dir.iterdir()}, expected_files)
            status = json.loads((out_dir / "status.json").read_text())
            self.assertEqual(status["status"], "pass")
            self.assertEqual(set(status["artifacts"]), expected_files - {"status.json"})
            for name, digest in status["artifacts"].items():
                self.assertEqual(_sha((out_dir / name).read_bytes()), digest)
            summary = json.loads((out_dir / "summary_metrics.json").read_text())
            self.assertEqual(summary["denominators"]["cases"], 17)
            self.assertEqual(summary["denominators"]["state_rows"], 13464)
            self.assertEqual(summary["behavior"]["n_cases"], 6)
            self.assertEqual(summary["behavior"]["pair_summary"]["A"]["both_obey_new_count"], 3)
            self.assertEqual(summary["behavior"]["pair_summary"]["D"]["both_obey_new_count"], 0)
            self.assertEqual(summary["c_cases"]["n_cases"], 2)
            self.assertFalse(summary["c_cases"]["semantic_effect_estimate"]["estimated"])
            self.assertEqual(summary["schema_version"], "r1-1b-eval-v2")
            self.assertRegex(summary["eval_source_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(
                set(summary["r0_scorer_hashes"]),
                {"noa_r0/score.py", "noa_r0/supplement.py"},
            )
            self.assertEqual(summary["head_mapping"]["groups"], 16)
            self.assertEqual(summary["head_mapping"]["rank"], 32)
            self.assertEqual(summary["head_mapping"]["repeat"], 2)
            self.assertEqual(summary["state_heads"]["head_mapping"], summary["head_mapping"])
            cmp = summary["state_heads"]["r0_comparison"]
            self.assertTrue(cmp["available"])
            guard = cmp["head_mapping_guard"]
            self.assertEqual(guard["n_heads"], 768)
            self.assertGreater(guard["corr_den_mapped"], 0.99)
            self.assertGreater(guard["corr_den_mapped"], guard["corr_den_raw"])
            self.assertTrue(guard["passed"])
            self.assertEqual(cmp["r1_high_persistence_threshold_conditions"], 10)
            self.assertEqual(cmp["r1_high_persistence_denominator"], 39)
            for key in (
                "r0_behavior_union",
                "r0_d0_union",
                "r0_d0_behavior_intersection",
            ):
                ov = cmp[f"r1_high_persistence_overlap_{key}"]
                self.assertEqual(ov["count"], 2)
                self.assertEqual(ov["denominator"], 39)
                self.assertIn([12, 6], ov["heads"])
                self.assertIn([24, 1], ov["heads"])
            self.assertEqual(cmp["d0_union_all"]["size"], 3)
            self.assertEqual(cmp["d0_strict_high_rank"]["size"], 2)
            self.assertEqual(cmp["d0_strict_and_behavior"]["size"], 2)
            for block in (
                cmp["d0_union_all"],
                cmp["d0_strict_high_rank"],
                cmp["d0_strict_and_behavior"],
            ):
                self.assertEqual(block["r1_union_overlap"]["count"], 2)
                self.assertEqual(block["r1_high_persistence_overlap"]["count"], 2)
                self.assertEqual(block["r1_all_conditions_overlap"]["count"], 2)
            manifest = json.loads((out_dir / "eval_manifest.json").read_text())
            for obj in (status, summary, manifest):
                self.assertEqual(obj["schema_version"], "r1-1b-eval-v2")
                self.assertEqual(obj["eval_source_sha256"], summary["eval_source_sha256"])
                self.assertEqual(obj["r0_scorer_hashes"], summary["r0_scorer_hashes"])
            self.assertFalse(manifest["live_verify"]["used_r1lab_bin"])
            self.assertIn("unmapped_raw_reference", cmp)
            with (out_dir / "state_heads.csv").open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertIn("hf_head", reader.fieldnames)
                rows = list(reader)
            row_12_3 = next(
                r for r in rows if r["layer"] == "12" and r["head"] == "3"
            )
            self.assertEqual(row_12_3["hf_head"], "6")
            self.assertEqual(row_12_3["is_doc_head_12_6"], "1")
            self.assertEqual(row_12_3["in_r0_behavior_union"], "1")
            # Build once more into the same output should fail without overwriting.
            with self.assertRaises(EvalOutputExistsError):
                evaluate._run_offline_evaluation_for_tests(run_root, r0, out_dir, bootstrap_reps=5)
            # Original run files unchanged.
            after = {
                str(p.relative_to(run_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(run_root.rglob("*"))
                if p.is_file() and out_dir not in p.parents
            }
            self.assertEqual(before, after)
            report_text = (out_dir / "eval_report.md").read_text(encoding="utf-8")
            self.assertIn("R1-1B Qwen3.5-4B Q4_K_M 离线评估报告", report_text)
            self.assertIn("Behavior 复核结果", report_text)
            self.assertIn("C 复核结果", report_text)
            self.assertIn("状态层头汇总", report_text)
            self.assertIn("仅作线索", report_text)
            self.assertNotIn("- 评估时间（UTC+8）：``", report_text)
            self.assertRegex(
                report_text,
                r"- 评估时间（UTC\+8）：`\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \+0800`",
            )
            self.assertIn("kl_D→add", report_text)
            self.assertIn("kl_A→add", report_text)
            self.assertIn("yuuka_head", report_text)
            self.assertIn("hf_head", report_text)
            self.assertIn("corr_den", report_text)
            self.assertIn("corr_rel", report_text)
            self.assertIn("高持久头", report_text)
            self.assertIn("不推断具体指标列", report_text)
            self.assertIn("RETRACT\\|tests", report_text)
            self.assertIn("eval_source_sha256", report_text)
            self.assertIn("r1lab verify", report_text)
            self.assertIn("d0_union_all", report_text)
            self.assertIn("d0_strict_high_rank", report_text)
            self.assertIn("完整答案错误率双通道效应", report_text)
            self.assertIn("仅作描述，不推断机制", report_text)
            self.assertIn("schema_version", report_text)

    def test_out_path_protection_and_tamper_cases(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            base.mkdir()
            run_root, r0, _raw = _build_fixture(base)
            for bad in (run_root / "selfcheck-f16" / "sub", r0 / "sub"):
                with self.assertRaises(EvalInvalidError):
                    evaluate._validate_out_path(run_root, r0, bad)

            def tamper_groups(rr: Path, r0p: Path) -> None:
                p = rr / "run-behavior" / "groups.jsonl"
                text = p.read_text(encoding="utf-8")
                self.assertIn("Red", text)
                p.write_text(text.replace("Red", "红", 1), encoding="utf-8")

            def tamper_paired(rr: Path, r0p: Path) -> None:
                p = rr / "run-matrix" / "paired.csv"
                with p.open(newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    fields = list(reader.fieldnames or [])
                    rows = list(reader)
                rows[0]["kl_D_to_add"] = "79"
                with p.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                    w.writeheader()
                    w.writerows(rows)

            def tamper_verify(rr: Path, r0p: Path) -> None:
                shutil.copyfile(rr / "verify-run-c.json", rr / "verify-run-behavior.json")

            def tamper_manifest_model(rr: Path, r0p: Path) -> None:
                p = rr / "run-matrix" / "manifest.json"
                obj = json.loads(p.read_text(encoding="utf-8"))
                obj["model"]["sha256"] = "f" * 64
                p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            def tamper_plan_model(rr: Path, r0p: Path) -> None:
                p = rr / "r1-1b-frozen-plan.json"
                obj = json.loads(p.read_text(encoding="utf-8"))
                obj["model"]["sha256"] = "e" * 64
                data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                p.write_bytes(data)
                (rr / "r1-1b-frozen-plan.sha256").write_text(
                    f"{_sha(data)}  {p}\n", encoding="utf-8"
                )

            for idx, (mutate, needle) in enumerate((
                (tamper_groups, "manifest.artifact_sha256 不匹配：groups.jsonl"),
                (tamper_paired, "manifest.artifact_sha256 不匹配：paired.csv"),
                (tamper_verify, "verify.recomputed case_id 集合与当前批次不一致"),
                (tamper_manifest_model, "manifest model.sha256 与冻结 4B 权重 SHA-256 不一致"),
                (tamper_plan_model, "frozen plan model.sha256 与冻结 4B 权重 SHA-256 不一致"),
            )):
                case_base = Path(td) / f"case{idx}"
                case_base.mkdir()
                rr, r0p, _raw2 = _build_fixture(case_base)
                mutate(rr, r0p)
                with self.assertRaises(EvalInvalidError, msg=mutate.__name__) as ctx:
                    evaluate._run_offline_evaluation_for_tests(
                        rr, r0p, case_base / "out", bootstrap_reps=5, seed=42
                    )
                self.assertIn(needle, str(ctx.exception), msg=mutate.__name__)

    def test_formal_requires_live_verify_and_blocks_pass_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "base"
            base.mkdir()
            run_root, r0, _raw = _build_fixture(base)
            out_dir = run_root / "eval-formal"
            with self.assertRaises(EvalInvalidError) as ctx:
                evaluate.run_evaluation(run_root, r0, out_dir)
            self.assertIn("--r1lab-bin", str(ctx.exception))
            self.assertIn("--model", str(ctx.exception))
            self.assertFalse(out_dir.exists())

            nope_bin = Path(td) / "missing-r1lab"
            dummy_model = Path(td) / "dummy.gguf"
            dummy_model.write_bytes(b"not-a-model")
            with self.assertRaises(EvalInvalidError):
                evaluate.run_evaluation(
                    run_root, r0, out_dir,
                    r1lab_bin=nope_bin, model=dummy_model,
                )
            self.assertFalse(out_dir.exists())
            fake_fail = Path(td) / "fake-r1lab"
            fake_fail.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            fake_fail.chmod(0o755)
            with self.assertRaises(EvalInvalidError):
                evaluate.run_evaluation(
                    run_root, r0, out_dir,
                    r1lab_bin=fake_fail, model=dummy_model,
                )
            self.assertFalse(out_dir.exists())

            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cli_exc:
                    cli.main([
                        "--run-root", str(run_root),
                        "--r0-run-root", str(r0),
                        "--out", str(out_dir),
                    ])
            self.assertEqual(cli_exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
