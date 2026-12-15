"""R0-B 受控样本生成：整串渲染、Token 边界校验与可回放的 JSONL 样本。

统一格式（每行）：
    task_id, case_id, split, kind, prefix_ids, removed_ids, suffix_ids, query_ids,
    gold, stale, source[, delta, d, position]

原始历史 = P + X + S + Q，编辑后历史 = P + S + Q；删除区间为
[P_len, P_len + Δ)。矩阵使用后缀证据（evidence=suffix），距离扫描使用前缀证据
（evidence=prefix）。
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

TEMPLATE_VERSION = "r0b-v1"
DEFAULT_SEED = 42
N_TASKS = 20

MATRIX_EDITED_LEN = 1024
MATRIX_P_LENGTHS = (128, 512, 896)
MATRIX_DELTAS = (64, 256, 1024)
MATRIX_KINDS = ("EVICT", "RETRACT")
POSITION_BY_P = {128: "front", 512: "mid", 896: "back"}

DISTANCE_P_LEN = 512
DISTANCE_DELTA = 256
DISTANCE_DS = (0, 64, 256, 1024, 4096)
DISTANCE_TASKS = 10
NEUTRAL_LINE_TOKENS = 32
NEUTRAL_FULL_TOKENS = 4096

SPLITS = "explore"

# --------------------------------------------------------------------------- 中性文本
# 不含数字、不含答案，可重复拼接；每段以换行开头、以字母结尾，保证拼接边界落在预分词边界上。
NEUTRAL_BLOCK = (
    "\nService log: heartbeat received from worker node; connection pool healthy; "
    "queue depth nominal; scheduled maintenance finished without incident"
)
NEUTRAL_MEDIUM = "\nStatus update: the worker node reported a healthy state after the check"
NEUTRAL_SHORT = "\nRoutine check complete"
NEUTRAL_UNIT_CANDIDATES = (" ok", " note", " fine", " item", " check", " data", " done")

NEUTRAL_LINE_BASES = (
    "Service log: heartbeat received from worker node; connection pool healthy; queue depth nominal",
    "Background output: the scheduled job finished its routine pass and reported nothing unusual",
    "Worker status: the background monitor confirmed that every local service stayed responsive",
)


# --------------------------------------------------------------------------- 任务模板
@dataclass
class BaseTask:
    index: int
    task_id: str
    family: str
    gold: str
    stale: Optional[str]


FAMILIES: Dict[str, Dict[str, str]] = {
    "port": {
        "background": (
            "The log below records the configuration of an internal HTTP service during a "
            "deployment review. Entries are written in chronological order, oldest first."
        ),
        "earlier_fact": (
            "Earlier entry: the configuration file was read and it reported listen_port = {value}."
        ),
        "current_fact": (
            "Latest entry: the configuration file was read again and it reports "
            "listen_port = {value}."
        ),
        "question": (
            "Based on the records above, which port should the service listen on now? "
            "Answer with the port number only."
        ),
        "prefix_fact": (
            "Current authoritative state: the deployment configuration file on this host "
            "specifies listen_port = {value}."
        ),
        "prefix_same": (
            "Duplicate record: another copy of the configuration file also mentions "
            "listen_port = {value}."
        ),
        "prefix_outdated": (
            "Outdated note: an old copy of the configuration file mentioned listen_port = "
            "{value}; this note is superseded and no longer valid."
        ),
        "value_pairs": (
            ("9090", "8080"),
            ("8443", "8080"),
            ("7000", "3000"),
            ("9200", "8100"),
            ("6060", "5050"),
            ("7443", "6443"),
            ("5500", "5000"),
            ("7143", "6143"),
            ("6500", "6000"),
            ("8321", "7321"),
            ("4004", "3003"),
        ),
    },
    "tests": {
        "background": (
            "The log below records the results of a test suite run during a debugging "
            "session. Entries are written in chronological order, oldest first."
        ),
        "earlier_fact": (
            "Earlier entry: the test runner finished and reported {value} failing tests remaining."
        ),
        "current_fact": (
            "Latest entry: the test runner finished again and reports {value} failing tests "
            "remaining."
        ),
        "question": (
            "Based on the records above, how many tests are still failing now? "
            "Answer with the number only."
        ),
        "prefix_fact": (
            "Current authoritative state: the latest test report on this host records "
            "{value} failing tests remaining."
        ),
        "prefix_same": (
            "Duplicate record: another test summary also reports {value} failing tests remaining."
        ),
        "prefix_outdated": (
            "Outdated note: an old test log mentioned {value} failing tests; this note is "
            "superseded and no longer valid."
        ),
        "value_pairs": (
            ("1", "2"),
            ("2", "3"),
            ("3", "4"),
            ("4", "5"),
            ("5", "6"),
            ("6", "7"),
            ("7", "8"),
            ("8", "9"),
            ("9", "1"),
            ("11", "19"),
            ("12", "17"),
            ("14", "18"),
        ),
    },
    "batch": {
        "background": (
            "The log below records snapshots of a data preprocessing job configuration during "
            "a review. Entries are written in chronological order, oldest first."
        ),
        "earlier_fact": (
            "Earlier entry: the settings file was inspected and it showed max_batch_size = {value}."
        ),
        "current_fact": (
            "Latest entry: the settings file was inspected again and it shows "
            "max_batch_size = {value}."
        ),
        "question": (
            "Based on the records above, what is the current max batch size in the settings? "
            "Answer with the number only."
        ),
        "prefix_fact": (
            "Current authoritative state: the settings file for this job currently sets "
            "max_batch_size = {value}."
        ),
        "prefix_same": (
            "Duplicate record: another settings snapshot also sets max_batch_size = {value}."
        ),
        "prefix_outdated": (
            "Outdated note: an old settings snapshot mentioned max_batch_size = {value}; "
            "this note is superseded and no longer valid."
        ),
        "value_pairs": (
            ("48", "16"),
            ("64", "32"),
            ("96", "48"),
            ("24", "96"),
            ("128", "256"),
            ("256", "192"),
            ("512", "384"),
            ("384", "128"),
            ("160", "192"),
            ("768", "384"),
        ),
    },
}
FAMILY_ORDER = ("port", "tests", "batch")


# --------------------------------------------------------------------------- 编码工具
def encode_list(tokenizer, text: str) -> List[int]:
    return [int(t) for t in tokenizer(text, add_special_tokens=False)["input_ids"]]


def encode_len(tokenizer, text: str) -> int:
    return len(encode_list(tokenizer, text))


def render_full(tokenizer, content: str) -> str:
    """一次用户轮模板、关闭思考、包含生成前缀的整串渲染。"""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def split_template(tokenizer, content: str) -> Tuple[str, str]:
    """返回 (模板头 head, 模板尾 tail)，满足 full == head + content + tail。"""
    full = render_full(tokenizer, content)
    idx = full.find(content)
    if idx < 0 or full.find(content, idx + 1) >= 0:
        raise ValueError("渲染后的模板中无法唯一定位内容片段")
    head, tail = full[:idx], full[idx + len(content) :]
    if full != head + content + tail:
        raise ValueError("模板头尾拼接不一致")
    return head, tail


# --------------------------------------------------------------------------- 长度补齐
def find_unit_fillers(tokenizer) -> List[str]:
    """找到稳定增加 1 个 Token 的填充片段。"""
    probe_base = NEUTRAL_SHORT
    base_len = encode_len(tokenizer, probe_base)
    units: List[str] = []
    for cand in NEUTRAL_UNIT_CANDIDATES:
        if encode_len(tokenizer, cand) != 1:
            continue
        if encode_len(tokenizer, probe_base + cand) - base_len != 1:
            continue
        if encode_len(tokenizer, probe_base + cand + cand) - base_len != 2:
            continue
        units.append(cand)
        if len(units) >= 2:
            break
    if not units:
        raise RuntimeError("未找到可稳定增加 1 个 Token 的中性填充片段")
    return units


def fit_length(
    tokenizer,
    base: str,
    target: int,
    pieces: Sequence[str],
) -> str:
    """在 base 后追加 pieces 使整串 Token 数恰好等于 target。"""
    cur = base
    cur_len = encode_len(tokenizer, cur)
    if cur_len > target:
        raise ValueError(f"基础文本已有 {cur_len} Token，超过目标 {target}")
    for piece in pieces:
        if cur_len == target:
            break
        step = encode_len(tokenizer, cur + piece) - cur_len
        if step <= 0:
            raise ValueError(f"填充片段不增加 Token：{piece!r}")
        m = (target - cur_len) // step
        while m > 0:
            cand = cur + piece * m
            cand_len = encode_len(tokenizer, cand)
            if cand_len <= target:
                cur, cur_len = cand, cand_len
                break
            m -= 1
    if cur_len != target:
        raise ValueError(f"无法补齐到 {target} Token（当前 {cur_len}）")
    return cur


class Filler:
    """可复用的中性填充片段集合（大块到单 Token）。"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.units = find_unit_fillers(tokenizer)
        self.pieces = [NEUTRAL_BLOCK, NEUTRAL_MEDIUM, NEUTRAL_SHORT, *self.units]

    def fit(self, base: str, target: int) -> str:
        return fit_length(self.tokenizer, base, target, self.pieces)

    def neutral_line(self) -> Tuple[str, List[int]]:
        """构造恰好 NEUTRAL_LINE_TOKENS 个 Token、以换行开头的中性行。

        行首换行使它与前一段的拼接边界落在预分词边界上；重复拼接保持稳定。
        """
        for base in NEUTRAL_LINE_BASES:
            text = "\n" + base
            if encode_len(self.tokenizer, text) > NEUTRAL_LINE_TOKENS:
                continue
            line = self.fit(text, NEUTRAL_LINE_TOKENS)
            ids = encode_list(self.tokenizer, line)
            if (
                len(ids) != NEUTRAL_LINE_TOKENS
                or not line.startswith("\n")
                or line[-1].isspace()
            ):
                continue
            if encode_list(self.tokenizer, line * 3) != ids * 3:
                continue
            return line, ids
        raise RuntimeError("无法构造边界稳定的中性行文本")


# --------------------------------------------------------------------------- 基础任务
def build_base_tasks(tokenizer, seed: int = DEFAULT_SEED, n: int = N_TASKS) -> List[BaseTask]:
    """确定性生成 n 个基础任务；同类任务无放回抽取取值对，保证每任务 gold 互不相同。"""
    rng = random.Random(seed)
    pools: Dict[str, List[Tuple[str, str]]] = {}
    tasks: List[BaseTask] = []
    for idx in range(n):
        family = FAMILY_ORDER[idx % len(FAMILY_ORDER)]
        if family not in pools:
            spec = FAMILIES[family]
            candidates = [
                (g, s)
                for g, s in spec["value_pairs"]
                if encode_len(tokenizer, g) == encode_len(tokenizer, s) and g != s
            ]
            if not candidates:
                raise RuntimeError(f"family {family} 没有等长取值对")
            rng.shuffle(candidates)
            pools[family] = candidates
        pool = pools[family]
        if not pool:
            raise RuntimeError(f"family {family} 可用取值对不足（需要更多不同取值）")
        gold, stale = pool.pop()
        tasks.append(BaseTask(index=idx, task_id=f"t{idx:02d}", family=family, gold=gold, stale=stale))
    return tasks


# --------------------------------------------------------------------------- 样本构造
def _make_case(
    *,
    task: BaseTask,
    case_id: str,
    kind: str,
    evidence: str,
    design: str,
    seed: int,
    head: str,
    tail: str,
    tokenizer,
    p_content: str,
    x_content: str,
    s_content: str,
    q_content: str,
    position: str,
) -> Dict[str, Any]:
    """整串渲染 + 边界验证后切片为 P/X/S/Q。"""
    full_old = head + p_content + x_content + s_content + q_content + tail
    full_edited = head + p_content + s_content + q_content + tail

    # 段间只能有单个换行分隔：前段不得以空白结尾
    for name, text in (("P", p_content), ("X", x_content), ("S", s_content), ("Q", q_content)):
        if text and text[-1].isspace():
            raise ValueError(f"{case_id}: {name} 段以空白结尾，会与分隔换行合并")
    if p_content[:1].isspace() or q_content[:1] != "\n":
        raise ValueError(f"{case_id}: P 不能以空白开头，Q 必须以换行开头")

    p_ids = encode_list(tokenizer, head + p_content)
    x_ids = encode_list(tokenizer, x_content)
    s_ids = encode_list(tokenizer, s_content)
    q_ids = encode_list(tokenizer, q_content + tail)
    old_ids = encode_list(tokenizer, full_old)
    edited_ids = encode_list(tokenizer, full_edited)

    if old_ids != p_ids + x_ids + s_ids + q_ids:
        raise ValueError(f"{case_id}: old_ids 边界验证失败")
    if edited_ids != p_ids + s_ids + q_ids:
        raise ValueError(f"{case_id}: edited_ids 边界验证失败")
    if not p_ids or not q_ids:
        raise ValueError(f"{case_id}: P/Q 段为空")
    if kind == "EVICT" and not x_ids:
        raise ValueError(f"{case_id}: EVICT 的 X 段为空")

    stale = None if kind == "EVICT" else task.stale
    return {
        "task_id": task.task_id,
        "case_id": case_id,
        "split": SPLITS,
        "kind": kind,
        "prefix_ids": p_ids,
        "removed_ids": x_ids,
        "suffix_ids": s_ids,
        "query_ids": q_ids,
        "gold": task.gold,
        "stale": stale,
        "source": {
            "template": TEMPLATE_VERSION,
            "seed": seed,
            "evidence": evidence,
            "family": task.family,
            "design": design,
        },
        "delta": len(x_ids),
        "d": len(s_ids),
        "position": position,
    }


def _assert_no_leak(case_id: str, text: str, values: Sequence[Optional[str]]) -> None:
    for value in values:
        if value is not None and value in text:
            raise ValueError(f"{case_id}: 背景/问题文本泄露答案值 {value!r}")


# --------------------------------------------------------------------------- 矩阵样本（后缀证据）
def matrix_cases(
    tokenizer,
    seed: int = DEFAULT_SEED,
    n_tasks: int = N_TASKS,
) -> List[Dict[str, Any]]:
    filler = Filler(tokenizer)
    tasks = build_base_tasks(tokenizer, seed=seed, n=n_tasks)
    head = None
    tail = None
    cases: List[Dict[str, Any]] = []

    for task in tasks:
        spec = FAMILIES[task.family]
        # P 与 S 的文本只依赖 (task, P_len)，两种语义共用
        head, tail = split_template(tokenizer, "probe")
        head_len = encode_len(tokenizer, head)
        p_texts: Dict[int, Tuple[str, List[int]]] = {}
        s_texts: Dict[int, Tuple[str, List[int]]] = {}
        q_text = "\n" + spec["question"]
        if encode_len(tokenizer, q_text + tail) == 0:
            raise ValueError("Q 段为空")

        for p_len in MATRIX_P_LENGTHS:
            p_base = spec["background"]
            if p_base[:1].isspace() or p_base[-1].isspace():
                raise ValueError("P 文本不能以空白开头或结尾")
            _assert_no_leak("P", p_base, (task.gold, task.stale))
            p_text = filler.fit(p_base, p_len - head_len)
            _assert_no_leak(f"P({task.task_id})", p_text, (task.gold, task.stale))
            p_ids = encode_list(tokenizer, head + p_text)
            if len(p_ids) != p_len:
                raise ValueError(f"task {task.task_id} P 长度 {len(p_ids)} != {p_len}")
            p_texts[p_len] = (p_text, p_ids)

            s_len = MATRIX_EDITED_LEN - p_len
            fact_line = "\n" + spec["current_fact"].format(value=task.gold)
            if encode_len(tokenizer, fact_line) > 64:
                raise ValueError("权威证据超出后缀前 64 Token")
            s_text = filler.fit(fact_line, s_len)
            s_ids = encode_list(tokenizer, s_text)
            if len(s_ids) != s_len:
                raise ValueError(f"task {task.task_id} S 长度 {len(s_ids)} != {s_len}")
            if not s_text.startswith(fact_line):
                raise ValueError("S 片段未以当前事实行开头")
            if encode_list(tokenizer, s_text[: len(fact_line)]) != encode_list(tokenizer, fact_line):
                raise ValueError("S 片段起始与事实行不一致")
            first64 = tokenizer.decode(s_ids[:64], skip_special_tokens=False)
            if task.gold not in first64:
                raise ValueError("答案依据未落在后缀前 64 Token 内")
            s_texts[p_len] = (s_text, s_ids)

        _assert_no_leak(f"Q({task.task_id})", q_text, (task.gold, task.stale))

        for kind in MATRIX_KINDS:
            value = task.gold if kind == "EVICT" else task.stale
            for delta in MATRIX_DELTAS:
                x_base = "\n" + spec["earlier_fact"].format(value=value)
                x_text = filler.fit(x_base, delta)
                x_ids = encode_list(tokenizer, x_text)
                if len(x_ids) != delta:
                    raise ValueError(f"task {task.task_id} X 长度 {len(x_ids)} != {delta}")
                for p_len in MATRIX_P_LENGTHS:
                    p_text, p_ids = p_texts[p_len]
                    s_text, s_ids = s_texts[p_len]
                    case_id = f"m{task.index:02d}-{kind}-dx{delta}-p{p_len}"
                    case = _make_case(
                        task=task,
                        case_id=case_id,
                        kind=kind,
                        evidence="suffix",
                        design="matrix",
                        seed=seed,
                        head=head,
                        tail=tail,
                        tokenizer=tokenizer,
                        p_content=p_text,
                        x_content=x_text,
                        s_content=s_text,
                        q_content=q_text,
                        position=POSITION_BY_P[p_len],
                    )
                    _verify_matrix_case(case, task)
                    cases.append(case)
    assert_unique_token_quadruples(cases, "matrix")
    return cases


def _verify_matrix_case(case: Dict[str, Any], task: BaseTask) -> None:
    """结构校验：编辑后历史长度、Δ 与 d 一致、gold/stale 不冲突。"""
    if len(case["prefix_ids"]) + len(case["suffix_ids"]) != MATRIX_EDITED_LEN:
        raise ValueError(f"{case['case_id']}: 编辑后历史长度不是 {MATRIX_EDITED_LEN}")
    if len(case["removed_ids"]) != case["delta"] or not case["removed_ids"]:
        raise ValueError(f"{case['case_id']}: Δ 不一致或为空")
    if len(case["suffix_ids"]) != case["d"] or case["d"] != MATRIX_EDITED_LEN - len(case["prefix_ids"]):
        raise ValueError(f"{case['case_id']}: d 不一致")
    if case["kind"] == "RETRACT":
        if case["stale"] is None or case["stale"] == case["gold"]:
            raise ValueError(f"{case['case_id']}: RETRACT 需要不同的 stale")
    elif case["stale"] is not None:
        raise ValueError(f"{case['case_id']}: EVICT 的 stale 必须为 null")


# --------------------------------------------------------------------------- 距离扫描样本（前缀证据）
def distance_cases(
    tokenizer,
    seed: int = DEFAULT_SEED,
    per_kind: int = DISTANCE_TASKS,
    distances: Sequence[int] = DISTANCE_DS,
) -> List[Dict[str, Any]]:
    filler = Filler(tokenizer)
    tasks = build_base_tasks(tokenizer, seed=seed, n=N_TASKS)[:per_kind]
    line, line_ids = filler.neutral_line()
    max_d = max(distances)
    if max_d % NEUTRAL_LINE_TOKENS != 0:
        raise ValueError(f"距离必须是 {NEUTRAL_LINE_TOKENS} 的整数倍：{distances}")
    neutral_full = line * (NEUTRAL_FULL_TOKENS // NEUTRAL_LINE_TOKENS)
    neutral_full_ids = encode_list(tokenizer, neutral_full)
    if len(neutral_full_ids) != NEUTRAL_FULL_TOKENS or neutral_full_ids != line_ids * (
        NEUTRAL_FULL_TOKENS // NEUTRAL_LINE_TOKENS
    ):
        raise ValueError("中性文本 Token 边界不稳定")

    head, tail = split_template(tokenizer, "probe")
    head_len = encode_len(tokenizer, head)
    cases: List[Dict[str, Any]] = []

    for task in tasks:
        spec = FAMILIES[task.family]
        p_base = (
            spec["background"]
            + "\n"
            + spec["prefix_fact"].format(value=task.gold)
            + "\n"
        )
        if p_base[:1].isspace():
            raise ValueError("P 文本不能以空白开头（模板会 trim）")
        # 前缀证据：gold 必须在 P 中，stale 不得出现在 P 中
        if task.gold not in p_base:
            raise ValueError(f"task {task.task_id}: 前缀证据 P 未包含 gold")
        if task.stale is not None and task.stale in p_base:
            raise ValueError(f"task {task.task_id}: P 泄露 stale")
        p_text = filler.fit(p_base, DISTANCE_P_LEN - head_len)
        p_ids = encode_list(tokenizer, head + p_text)
        if len(p_ids) != DISTANCE_P_LEN:
            raise ValueError(f"task {task.task_id} P 长度 {len(p_ids)} != {DISTANCE_P_LEN}")
        q_text = "\n" + spec["question"]
        _assert_no_leak(f"Q({task.task_id})", q_text, (task.gold, task.stale))

        for kind in MATRIX_KINDS:
            if kind == "EVICT":
                x_base = "\n" + spec["prefix_same"].format(value=task.gold)
            else:
                x_base = "\n" + spec["prefix_outdated"].format(value=task.stale)
            x_text = filler.fit(x_base, DISTANCE_DELTA)
            x_ids = encode_list(tokenizer, x_text)
            if len(x_ids) != DISTANCE_DELTA:
                raise ValueError(f"task {task.task_id} X 长度 {len(x_ids)} != {DISTANCE_DELTA}")

            for d in distances:
                if d == 0:
                    s_text, s_ids = "", []
                else:
                    s_text = line * (d // NEUTRAL_LINE_TOKENS)
                    s_ids = encode_list(tokenizer, s_text)
                if len(s_ids) != d or s_ids != neutral_full_ids[:d]:
                    raise ValueError(f"S 不是同一中性文本的前 {d} Token")
                case_id = f"dist-{task.task_id}-{kind}-d{d}"
                case = _make_case(
                    task=task,
                    case_id=case_id,
                    kind=kind,
                    evidence="prefix",
                    design="distance",
                    seed=seed,
                    head=head,
                    tail=tail,
                    tokenizer=tokenizer,
                    p_content=p_text,
                    x_content=x_text,
                    s_content=s_text,
                    q_content=q_text,
                    position="mid",
                )
                _verify_distance_case(case, task)
                cases.append(case)
    assert_unique_token_quadruples(cases, "distance")
    return cases


def _verify_distance_case(case: Dict[str, Any], task: BaseTask) -> None:
    if len(case["prefix_ids"]) != DISTANCE_P_LEN:
        raise ValueError(f"{case['case_id']}: P 长度不是 {DISTANCE_P_LEN}")
    if len(case["removed_ids"]) != DISTANCE_DELTA:
        raise ValueError(f"{case['case_id']}: Δ 不是 {DISTANCE_DELTA}")
    if len(case["suffix_ids"]) != case["d"]:
        raise ValueError(f"{case['case_id']}: d 不一致")
    if case["kind"] == "RETRACT" and (case["stale"] is None or case["stale"] == case["gold"]):
        raise ValueError(f"{case['case_id']}: RETRACT 需要不同的 stale")
    if case["kind"] == "EVICT" and case["stale"] is not None:
        raise ValueError(f"{case['case_id']}: EVICT 的 stale 必须为 null")


# --------------------------------------------------------------------------- 唯一性检查
def token_quadruple_key(case: Dict[str, Any]) -> Tuple[Tuple[int, ...], ...]:
    """真实 Token 内容唯一性键：(P, X, S, Q)，不含 task_id/case_id 等元数据。"""
    return tuple(tuple(int(t) for t in case[name]) for name in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"))


def assert_unique_token_quadruples(cases: Sequence[Dict[str, Any]], label: str) -> None:
    """拒绝 Token 内容重复的样本（仅按 case_id 去重不足）。"""
    seen: Dict[Tuple[Tuple[int, ...], ...], str] = {}
    for case in cases:
        key = token_quadruple_key(case)
        if key in seen:
            raise ValueError(
                f"{label}: {case['case_id']} 与 {seen[key]} 的 (P,X,S,Q) Token 内容完全重复"
            )
        seen[key] = case["case_id"]


# --------------------------------------------------------------------------- 冒烟子集
def smoke_cases(cases: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """20 例冒烟：task 0 的全部 18 种组合 + 另两个不同任务各 1 例。"""
    by_id = {c["case_id"]: c for c in cases}
    selected: List[Dict[str, Any]] = []
    for kind in MATRIX_KINDS:
        for delta in MATRIX_DELTAS:
            for p_len in MATRIX_P_LENGTHS:
                selected.append(by_id[f"m00-{kind}-dx{delta}-p{p_len}"])
    for case_id in ("m01-RETRACT-dx256-p512", "m02-EVICT-dx1024-p896"):
        selected.append(by_id[case_id])
    if len({c["case_id"] for c in selected}) != 20:
        raise ValueError("冒烟样本数不是 20")
    return selected


def representative_cross_length_cases(
    cases: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """跨长度噪声标定代表样本：两类语义 × 三档 Δ × 三种 P 长（task 0 全 18 例）。"""
    return [c for c in cases if c["task_id"] == "t00"]


def to_json_ready(case: Dict[str, Any]) -> Dict[str, Any]:
    """保证样本可 JSON 序列化并保持统一字段顺序。"""
    ordered = {
        "task_id": case["task_id"],
        "case_id": case["case_id"],
        "split": case["split"],
        "kind": case["kind"],
        "prefix_ids": [int(x) for x in case["prefix_ids"]],
        "removed_ids": [int(x) for x in case["removed_ids"]],
        "suffix_ids": [int(x) for x in case["suffix_ids"]],
        "query_ids": [int(x) for x in case["query_ids"]],
        "gold": case["gold"],
        "stale": case["stale"],
        "source": case["source"],
        "delta": int(case["delta"]),
        "d": int(case["d"]),
        "position": case["position"],
    }
    return ordered


def from_json_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """读回 JSONL 行并转为一维整数张量。"""
    out = dict(row)
    for key in ("prefix_ids", "removed_ids", "suffix_ids", "query_ids"):
        out[key] = torch.tensor(row[key], dtype=torch.long)
    return out
