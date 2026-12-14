"""NOA R0 通用工具：哈希、环境信息、数值指标、计时与报告写出。

只放跨阶段复用的纯函数，避免运行时/实验模块互相依赖。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

# 参与 A 阶段验证的共享文件（相对 research/ 根目录）。修改后必须重跑 A 阶段自检。
SHARED_SOURCE_FILES = (
    "configs/4b.yaml",
    "pyproject.toml",
    "noa_r0/check.py",
    "noa_r0/runtime.py",
    "noa_r0/util.py",
)


# --------------------------------------------------------------------------- 哈希 / JSON
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_sources(root: str | Path, patterns: Sequence[str]) -> Dict[str, str]:
    """按相对路径字典序返回 {相对路径: sha256}。"""
    root = Path(root)
    files: List[Path] = []
    for pattern in patterns:
        files.extend(p for p in root.glob(pattern) if p.is_file())
    out: Dict[str, str] = {}
    for p in sorted(set(files), key=lambda p: p.relative_to(root).as_posix()):
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in rel:
            continue
        out[rel] = sha256_file(p)
    return out


def stage_source_hashes(root: str | Path) -> Dict[str, str]:
    """阶段代码与入口的哈希（不含测试）。"""
    return hash_sources(root, ("noa_r0/*.py", "configs/*.yaml", "pyproject.toml"))


def shared_file_hashes(root: str | Path) -> Dict[str, str]:
    root = Path(root)
    return {rel: sha256_file(root / rel) for rel in SHARED_SOURCE_FILES if (root / rel).is_file()}


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: str | Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


# --------------------------------------------------------------------------- 环境信息
def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "ld_preload": os.environ.get("LD_PRELOAD", ""),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:  # pragma: no cover - 环境缺失时记录空值
        info["transformers"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu"] = str(props)
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def upstream_sha(upstream_dir: str | Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"], text=True
        ).strip()
        return out
    except Exception:
        return None


# --------------------------------------------------------------------------- 数值指标
def log_softmax_fp32(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.detach().float().reshape(-1), dim=-1)


def kl_divergence(ref_logits: torch.Tensor, other_logits: torch.Tensor) -> float:
    """KL(A‖g)：先 FP32 log_softmax，再求 sum(exp(logpA) × (logpA − logpg))。"""
    logp = log_softmax_fp32(ref_logits)
    logg = log_softmax_fp32(other_logits)
    value = torch.sum(logp.exp() * (logp - logg)).item()
    return float(value)


def top1_token(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits.detach().float().reshape(-1)).item())


def top1_mismatch(ref_logits: torch.Tensor, other_logits: torch.Tensor) -> int:
    return int(top1_token(ref_logits) != top1_token(other_logits))


def interaction_effect(a: float, b: float, c: float, d: float) -> float:
    """I = D − B − C + A。"""
    return d - b - c + a


def max_abs_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.detach().float() - y.detach().float()).abs().max().item())


def relative_frobenius(x: torch.Tensor, y: torch.Tensor, floor: float = 1e-8) -> Dict[str, float]:
    """FP32 计算 ||x − y||_F / max(||y||_F, floor)，返回分子、分母与相对值。"""
    xf, yf = x.detach().float(), y.detach().float()
    num = torch.linalg.vector_norm(xf - yf).item()
    den = torch.linalg.vector_norm(yf).item()
    return {"num": float(num), "den": float(den), "rel": float(num / max(den, floor))}


# --------------------------------------------------------------------------- 计时
class SegmentTimer:
    """GPU 同步后分段计时。"""

    def __init__(self) -> None:
        self.segments: Dict[str, List[float]] = {}
        self.peak_mb = 0.0

    @staticmethod
    def _sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def reset_peak(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def record_peak(self) -> None:
        if torch.cuda.is_available():
            mb = torch.cuda.max_memory_allocated() / (1024**2)
            self.peak_mb = max(self.peak_mb, float(mb))

    def time(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self_inner):
                timer._sync()
                self_inner._t0 = time.perf_counter()
                return self_inner

            def __exit__(self_inner, exc_type, exc, tb):
                timer._sync()
                elapsed = time.perf_counter() - self_inner._t0
                timer.record_peak()
                timer.segments.setdefault(name, []).append(elapsed)
                return False

        return _Ctx()

    def median(self, name: str) -> Optional[float]:
        import statistics

        vals = self.segments.get(name, [])
        return float(statistics.median(vals)) if vals else None


# --------------------------------------------------------------------------- report.md
def update_report_section(run_dir: str | Path, name: str, body: str) -> None:
    """写入或替换 $RUN/report.md 中的命名小节，保持其他阶段内容不变。"""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "report.md"
    begin = f"<!-- begin:{name} -->"
    end = f"<!-- end:{name} -->"
    block = f"{begin}\n{body.strip()}\n{end}\n"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in text and end in text:
        pre = text[: text.index(begin)]
        post = text[text.index(end) + len(end) :].lstrip("\n")
        text = pre + block + ("\n" + post if post else "")
    else:
        text = (text.rstrip("\n") + "\n\n" if text.strip() else "") + block
    path.write_text(text, encoding="utf-8")
