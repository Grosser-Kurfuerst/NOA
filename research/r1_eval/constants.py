"""Frozen R1-1B definitions used by the offline evaluator."""

from __future__ import annotations

from typing import Dict, Tuple

EXPECTED_YUUKA_COMMIT = "8d76d5e236da3934d12b7eb197acf0868c4eacf4"
EXPECTED_MODEL_SHA256 = "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"
EXPECTED_TOTAL_BUDGET_SECONDS = 36000
EXPECTED_KV_FORMAT = "f16"
EXPECTED_SEED = 42
EXPECTED_MAX_NEW_TOKENS = 32
PLAN_SHA256_FILE = "r1-1b-frozen-plan.sha256"
SOURCE_MANIFEST_FILE = "source-sha256.txt"
THRESHOLDS_REL = "selfcheck-f16/thresholds.json"
SELFCHECK_STATUS_REL = "selfcheck-f16/status.json"
VERIFY_RECOMPUTED_FIELDS = (
    "kl_A", "kl_B", "kl_C", "kl_D", "G", "interaction",
    "kl_D_to_add", "kl_A_to_add",
)
VERIFY_RECOMPUTED_ATOL = 1e-10

ALLOWED_SOURCE_RELS: Tuple[str, ...] = (
    "b/matrix/cases.jsonl",
    "b/distance/cases.jsonl",
    "supplement/position/cases.jsonl",
    "supplement/behavior/cases.jsonl",
    "c/explore.jsonl",
)

BATCH_SPECS: Tuple[Dict[str, object], ...] = (
    {
        "name": "run-matrix",
        "source": "b/matrix/cases.jsonl",
        "mode": "probe",
        "case_ids": (
            "m04-RETRACT-dx64-p128",
            "m04-RETRACT-dx256-p128",
            "m04-RETRACT-dx1024-p128",
        ),
    },
    {
        "name": "run-distance",
        "source": "b/distance/cases.jsonl",
        "mode": "probe",
        "case_ids": (
            "dist-t00-RETRACT-d0",
            "dist-t00-RETRACT-d64",
            "dist-t00-RETRACT-d1024",
            "dist-t00-EVICT-d64",
        ),
    },
    {
        "name": "run-position",
        "source": "supplement/position/cases.jsonl",
        "mode": "probe",
        "case_ids": (
            "pos-t19-p128-long_near",
            "pos-t19-p128-long_far",
        ),
    },
    {
        "name": "run-behavior",
        "source": "supplement/behavior/cases.jsonl",
        "mode": "generate",
        "case_ids": (
            "bh00-en_to_zh-d256",
            "bh00-zh_to_en-d256",
            "bh06-bare_to_json-d256",
            "bh06-json_to_bare-d256",
            "bh08-number_to_kv-d256",
            "bh08-kv_to_number-d256",
        ),
    },
    {
        "name": "run-c",
        "source": "c/explore.jsonl",
        "mode": "generate",
        "case_ids": (
            "c-b7dbcd97f43c8734",
            "c-285531f1a59bcb6d",
        ),
    },
)

EXPECTED_CASE_IDS: Tuple[str, ...] = tuple(
    cid for batch in BATCH_SPECS for cid in batch["case_ids"]  # type: ignore[union-attr]
)

EXPECTED_KIND_COUNTS = {"RETRACT": 9, "EVICT": 2, "BEHAVIOR": 6}
EXPECTED_COUNTS = {
    "tasks": 8,
    "cases": 17,
    "group_rows": 68,
    "paired_rows": 17,
    "state_rows": 13464,
    "logit_files": 68,
    "probe_cases": 9,
    "generate_cases": 8,
    "generated_group_rows": 32,
    "state_rows_per_case": 792,
    "gdn_rows_per_case": 768,
    "conv_rows_per_case": 24,
}
TOP_HEADS = 39
GDN_HEADS_PER_CASE = 768
RECURRENT_LAYERS = 24
GDN_HEADS_PER_LAYER = 32
# Qwen3.5-4B GDN head layout from manifest.model.config:
# SSMGroupCount=16, SSMTimeStepRank=32. yuuka backend/cpu/gdn.go uses
# kh := h % groups, so h_yuuka = r * groups + g; Hugging Face Transformers
# repeat_interleave(repeat) uses h_hf = g * repeat + r.
GDN_HEAD_GROUPS = 16
GDN_HEAD_RANK = 32
GDN_HEAD_REPEAT = GDN_HEAD_RANK // GDN_HEAD_GROUPS
R0_HEAD_DOC_12_6 = (12, 6)
R0_HEAD_DOC_24_1 = (24, 1)
R0_DISTANCE_GUARD_CASE_ID = "dist-t00-RETRACT-d1024"
HIGH_PERSISTENCE_MIN_CONDITIONS = 10

R0_COMPARISON_FILES = {
    "d0_heads": "d/h_heads.csv",
    "d0_decision": "d/decision.json",
    "d0_status": "d/status.json",
    "behavior_states": "supplement/behavior/states.csv",
    "behavior_cases": "supplement/behavior/cases.jsonl",
    "distance_states": "b/distance/states.csv",
}

R0_BASELINE_PAIRED = {
    "b/matrix/paired.csv",
    "b/distance/paired.csv",
    "supplement/position/paired.csv",
    "supplement/behavior/paired.csv",
    "c/paired.csv",
}
R0_BASELINE_GROUPS = {
    "b/matrix/groups.jsonl",
    "b/distance/groups.jsonl",
    "supplement/position/groups.jsonl",
    "supplement/behavior/groups.jsonl",
    "c/groups.jsonl",
}

EXPECTED_BEHAVIOR_CASES = (
    "bh00-en_to_zh-d256",
    "bh00-zh_to_en-d256",
    "bh06-bare_to_json-d256",
    "bh06-json_to_bare-d256",
    "bh08-number_to_kv-d256",
    "bh08-kv_to_number-d256",
)
EXPECTED_C_CASES = (
    "c-b7dbcd97f43c8734",
    "c-285531f1a59bcb6d",
)
