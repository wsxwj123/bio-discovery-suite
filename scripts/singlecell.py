#!/usr/bin/env python3
"""bio-discovery-suite 低内存单细胞分析、跨患者特征提取与逐亚群患者级差异工具。

严格遵循 `.devflow/INTERFACE.md` §6.1 与 §6.3 对外契约：
- 统一 5 档退出码（0 / 2 / 20 / 40 / 50）、双段式中文大白话报错与全产物敏感值脱敏；
- 多矩阵清单强制执行规范化文件路径 + 内容 SHA-256 双重去重，绝不修改输入原文件；
- 全程保持 scipy.sparse.csr_matrix 稀疏主矩阵（绝不对细胞×基因矩阵调用 .toarray()），
  默认使用纯 BSD-3-Clause `networkx` Louvain 聚类，支持 >10 万细胞低内存运行；
- 经典标志基因辅助注释（证据不足诚实标定 Unknown）并支持人工注释覆盖表；
- 特征基因提取强制跨患者一致性检查（过滤单患者极端主导的假特征）；
- 逐亚群重数独立患者、检测批次完全重合：满足每组 >=3 例且无批次完全重合时运行
  PyDESeq2（显式 case vs control 比较方向）+ 本地离线 GMT 通路富集；
  否则自动降级为 `exploratory_only`（退出码 0）且严禁输出组间 P 值。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
import urllib.parse
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import io as scipy_io
from scipy import sparse, stats
from scipy.sparse.linalg import LinearOperator, svds
from sklearn.neighbors import NearestNeighbors

# 复用同目录 plotting.py 的统一学术配色、300 dpi+SVG 出图与脱敏辅助，以及 _stats_core.bh_fdr
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _stats_core import bh_fdr  # noqa: E402
from plotting import (  # noqa: E402
    ACADEMIC_PALETTE,
    EXIT_ARG,
    EXIT_DATA,
    EXIT_INTERNAL,
    EXIT_OK,
    HIGH_LOW_COLORS,
    SENSITIVE_ENV_VARS,
    PlottingError,
    apply_academic_style,
    save_figure,
)
from plotting import redact_text as _base_redact_text  # noqa: E402

PROXY_URL_CRED_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/@\s\"'<>]+@")
PERCENT_HEX_RE = re.compile(r"%[0-9A-Fa-f]{2}")
CSV_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@")


def _collect_extra_secret_variants() -> list[str]:
    variants: set[str] = set()
    for var_name in SENSITIVE_ENV_VARS:
        raw = os.environ.get(var_name, "")
        if not raw or len(raw) < 3:
            continue
        variants.add(raw)
        for enc in (
            urllib.parse.quote(raw, safe=""),
            urllib.parse.quote(raw),
            urllib.parse.quote_plus(raw),
        ):
            variants.add(enc)
            variants.add(PERCENT_HEX_RE.sub(lambda m: m.group(0).lower(), enc))
    return sorted(variants, key=len, reverse=True)


def redact_text(text: str) -> str:
    """脱敏代理 URL 凭据、查询参数密钥及敏感环境变量（含编码与大小写变体）。"""
    if not text:
        return text
    cleaned = _base_redact_text(text)
    cleaned = PROXY_URL_CRED_RE.sub(r"\1[REDACTED]@", cleaned)
    for secret in _collect_extra_secret_variants():
        if len(secret) >= 6:
            cleaned = re.sub(re.escape(secret), "[REDACTED]", cleaned, flags=re.IGNORECASE)
        elif secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def redact_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {redact_text(str(k)): redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, tuple):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _neutralize_csv_cell(val: Any) -> Any:
    """中和电子表格公式注入：非合法数值且以 =/+/-/@/\\t/\\r/\\n 开头的字符串加前缀单引号。"""
    if not isinstance(val, str) or not val:
        return val
    if val[0] in ("\t", "\r", "\n"):
        return "'" + val
    stripped = val.lstrip(" \t\r\n")
    if not stripped or stripped[0] not in CSV_FORMULA_PREFIXES:
        return val
    try:
        num = float(stripped)
        if math.isfinite(num):
            return val
    except ValueError:
        pass
    return "'" + val


def _neutralize_csv_formula_df(df: pd.DataFrame) -> pd.DataFrame:
    """对动态列名与字符串/对象列执行公式注入中和，保持数值列原始类型与精度不变。"""
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
            out[col] = out[col].map(_neutralize_csv_cell)
    out.columns = [_neutralize_csv_cell(c) if isinstance(c, str) else c for c in out.columns]
    return out


def _normalize_darwin_system_alias(abs_path: Path) -> Path:
    """在 macOS 上将系统自带根别名（/var、/tmp、/etc）映射为 /private/*，避免误杀合法临时目录。"""
    if sys.platform != "darwin":
        return abs_path
    parts = abs_path.parts
    if len(parts) >= 2 and parts[0] == "/" and parts[1] in {"var", "tmp", "etc"}:
        return Path("/private", *parts[1:])
    return abs_path


def _check_no_symlink_components(
    path: Path,
    label: str,
    *,
    must_exist: bool,
    error_code: str,
) -> None:
    """逐级 os.lstat 检查路径及其父目录，严禁读取或写入任何符号链接（symlink）。"""
    abs_path = Path(os.path.normpath(os.path.abspath(str(path))))
    check_path = _normalize_darwin_system_alias(abs_path)
    cur = Path(check_path.anchor)
    for part in check_path.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            if must_exist:
                raise SingleCellError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_FILE_NOT_FOUND",
                    reason=f"找不到所需的{label}文件或目录：{path.name}",
                    suggestion=f"请核对{label}路径是否正确且目标存在后重试。",
                    details={"label": label},
                ) from exc
            return
        if stat.S_ISLNK(st.st_mode):
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code=error_code,
                reason=f"安全门禁拦截了符号链接（symlink）路径：{label}（`{cur.name}`），严禁读取或覆写符号链接。",
                suggestion="请移除路径及其父目录中的符号链接，改用真实常规文件或目录后重试。",
                details={"label": label, "symlink_segment": cur.name},
            )


def _assert_safe_input_path(path: Path, label: str) -> None:
    _check_no_symlink_components(path, label, must_exist=True, error_code="INPUT_SYMLINK_FORBIDDEN")


def _assert_safe_write_target(path: Path, label: str) -> None:
    _check_no_symlink_components(path, label, must_exist=False, error_code="OUTPUT_SYMLINK_FORBIDDEN")

# ---------------------------------------------------------------------------
# 常量与默认经典标志基因库（纯通用医学细胞大类，用户传 --markers-file 时以其为准）
# ---------------------------------------------------------------------------

MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "missing", "not reported", "--", "-"}
)

DEFAULT_CANONICAL_MARKERS: dict[str, list[str]] = {
    "T_cell": ["CD3D", "CD3E", "CD3G", "TRAC", "IL7R"],
    "NK_cell": ["NKG7", "GNLY", "KLRD1", "NCAM1"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19"],
    "Plasma_cell": ["MZB1", "SDC1", "IGHG1", "JCHAIN"],
    "Myeloid": ["LYZ", "CD68", "C1QA", "C1QB", "CD14", "FCGR3A"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "FAP"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "Osteoblast": ["RUNX2", "ALPL", "IBSP", "BGLAP", "SPP1"],
}


# ---------------------------------------------------------------------------
# 异常与统一双段式中文报错
# ---------------------------------------------------------------------------


class SingleCellError(Exception):
    """带退出码与双段式大白话说明的单细胞分析异常。"""

    def __init__(
        self,
        exit_code: int,
        error_code: str,
        reason: str,
        suggestion: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(reason)
        self.exit_code = exit_code
        self.error_code = error_code
        self.reason = reason
        self.suggestion = suggestion
        self.details = details or {}


def _emit_error(err: SingleCellError, as_json: bool) -> int:
    reason = redact_text(err.reason)
    suggestion = redact_text(err.suggestion)
    details = redact_obj(err.details)
    err_code = redact_text(err.error_code)

    sys.stderr.write(redact_text(f"[{err_code}] 原因：{reason}\n下一步建议：{suggestion}\n"))
    sys.stderr.flush()

    if as_json:
        payload = {
            "ok": False,
            "exit_code": err.exit_code,
            "error_code": err_code,
            "reason": reason,
            "suggestion": suggestion,
            "details": details,
        }
        sys.stdout.write(redact_text(json.dumps(payload, ensure_ascii=False, indent=2)) + "\n")
        sys.stdout.flush()
    return err.exit_code


def _emit_success(payload: dict[str, Any], as_json: bool, plain_text: str) -> int:
    safe_payload = redact_obj(payload)
    if as_json:
        sys.stdout.write(redact_text(json.dumps(safe_payload, ensure_ascii=False, indent=2)) + "\n")
    else:
        sys.stdout.write(redact_text(plain_text.rstrip() + "\n"))
    sys.stdout.flush()
    return EXIT_OK


class FriendlyArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise SingleCellError(
            exit_code=EXIT_ARG,
            error_code="INVALID_ARGUMENTS",
            reason=f"命令行参数不完整或格式有误：{message}",
            suggestion="请运行 `python scripts/singlecell.py run --help` 检查必填参数后重试。",
            details={"parser_message": message},
        )


# ---------------------------------------------------------------------------
# 文件哈希、路径规范化与轻量读取辅助
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_content_sha256(path: Path) -> str:
    """计算单文件或 10x 目录（按相对路径排序子文件）的确定性内容 SHA-256，严禁目录内含 symlink。"""
    _assert_safe_input_path(path, f"矩阵内容（{path.name}）")
    if path.is_file():
        return _sha256_file(path)
    if path.is_dir():
        h = hashlib.sha256()
        all_entries = sorted(
            (p for p in path.rglob("*") if not p.name.startswith(".")),
            key=lambda p: p.relative_to(path).as_posix(),
        )
        for entry in all_entries:
            if stat.S_ISLNK(os.lstat(entry).st_mode):
                raise SingleCellError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_SYMLINK_FORBIDDEN",
                    reason=f"安全门禁拦截了矩阵目录 `{path.name}` 内的符号链接子项 `{entry.name}`。",
                    suggestion="请移除矩阵目录中的符号链接文件或子目录，使用真实常规文件后重试。",
                    details={"dir": path.name, "symlink_entry": entry.name},
                )
        files = [p for p in all_entries if p.is_file()]
        for fp in files:
            h.update(fp.relative_to(path).as_posix().encode("utf-8"))
            h.update(b"\x00")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            h.update(b"\x00")
        return h.hexdigest()
    raise FileNotFoundError(str(path))


def normalize_path(raw_path: str, base_dir: Path | None = None) -> Path:
    raw_norm = str(raw_path).strip().replace("\\", "/")
    p = Path(raw_norm)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return Path(os.path.normpath(os.path.abspath(str(p))))


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in MISSING_TOKENS else s


DEFAULT_STR_ID_COLS: frozenset[str] = frozenset(
    {
        "patient_id",
        "patient",
        "case_id",
        "submitter_id",
        "sample_id",
        "sample",
        "sample_ids",
        "geo_accession",
        "matrix_id",
        "matrix",
        "matrix_path",
        "barcode",
        "cell_id",
        "obs_name",
        "group",
        "batch",
        "pair_id",
        "cluster",
        "cluster_id",
        "louvain",
        "leiden",
        "cell_type",
    }
)


def _read_table(
    path: Path,
    label: str,
    *,
    explicit_str_cols: list[str] | None = None,
) -> pd.DataFrame:
    _assert_safe_input_path(path, label)
    if not path.is_file():
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="INPUT_FILE_NOT_FOUND",
            reason=f"找不到所需的{label}文件：{path}",
            suggestion=f"请核对{label}文件路径是否正确且文件存在后重试。",
            details={"path": str(path)},
        )
    str_targets = set(DEFAULT_STR_ID_COLS)
    for c in explicit_str_cols or []:
        if c and c.strip():
            str_targets.add(c.strip().lower())

    ext = path.suffix.lower()
    try:
        if ext in {".xlsx", ".xls"}:
            header_df = pd.read_excel(path, nrows=0)
            dtype_map = {col: str for col in header_df.columns if str(col).strip().lower() in str_targets}
            return pd.read_excel(path, dtype=dtype_map or None)
        sep = "\t" if ext in {".tsv", ".tab"} else None
        if sep is None:
            with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
                first_line = fh.readline()
            sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
        header_df = pd.read_csv(path, sep=sep, nrows=0, encoding="utf-8-sig")
        dtype_map = {col: str for col in header_df.columns if str(col).strip().lower() in str_targets}
        return pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=dtype_map or None)
    except Exception as exc:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="TABLE_READ_FAILED",
            reason=f"读取{label}文件 {path.name} 失败：{exc}",
            suggestion=f"请确认{label}文件编码为 UTF-8 且格式完整后重试。",
            details={"file": path.name},
        ) from exc


def _write_json(path: Path, obj: Any) -> None:
    _assert_safe_write_target(path, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(redact_text(json.dumps(redact_obj(obj), ensure_ascii=False, indent=2)) + "\n")


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    _assert_safe_write_target(path, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_df = _neutralize_csv_formula_df(df)
    buf = io.StringIO()
    safe_df.to_csv(buf, index=False, lineterminator="\n")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(redact_text(buf.getvalue()))


# ---------------------------------------------------------------------------
# 稀疏 10x / h5ad / manifest_samples.csv 读取与双重去重
# ---------------------------------------------------------------------------


def _find_10x_file(dir_path: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        p = dir_path / name
        if p.exists() or p.is_symlink():
            _assert_safe_input_path(p, f"10x 数据文件（{name}）")
            if p.is_file():
                return p
    return None


def _read_lines_maybe_gz(path: Path) -> list[str]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in fh if line.strip()]


def _make_unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in names:
        base = raw.strip() or "UNKNOWN_GENE"
        cnt = seen.get(base, 0)
        if cnt == 0:
            out.append(base)
        else:
            out.append(f"{base}-{cnt}")
        seen[base] = cnt + 1
    return out


def _validate_raw_counts_matrix(mat: Any, source_label: str) -> None:
    """稀疏/稠密零拷贝校验原始计数矩阵：拒绝负值、非有限值及显著非整数（|x - round(x)| > 1e-4）。"""
    if sparse.issparse(mat):
        data = np.asarray(mat.data, dtype=np.float64)
    else:
        data = np.asarray(mat, dtype=np.float64).ravel()

    if data.size == 0:
        return

    non_finite_cnt = int(np.sum(~np.isfinite(data)))
    if non_finite_cnt > 0:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NON_INTEGER_RAW_COUNTS",
            reason=(
                f"单细胞原始计数校验失败：{source_label} 中检测到 {non_finite_cnt} 个 NaN/Inf 非有限值，"
                "不符合原始 UMI 整数计数前提，严禁静默替换为 0 后送入质控或 PyDESeq2。"
            ),
            suggestion="请检查上游矩阵导出流程并提供完整无缺失的原始 UMI 整数计数矩阵（或在 `.h5ad` 的 `layers['counts']` 保存真实原始计数）。",
            details={"source": source_label, "non_finite_count": non_finite_cnt},
        )

    neg_cnt = int(np.sum(data < 0.0))
    if neg_cnt > 0:
        min_val = float(np.min(data))
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NON_INTEGER_RAW_COUNTS",
            reason=(
                f"单细胞原始计数校验失败：{source_label} 中检测到 {neg_cnt} 个负值（最小值 {min_val:.4g}），"
                "疑似已中心化/缩放表达矩阵，严禁静默截断为 0 伪造原始计数。"
            ),
            suggestion="请提供未经中心化/归一化的原始 UMI 非负整数计数矩阵（或将真实原始计数存入 `.h5ad` 的 `layers['counts']`）后重试。",
            details={"source": source_label, "negative_count": neg_cnt, "min_value": min_val},
        )

    frac_diff = np.abs(data - np.rint(data))
    non_int_mask = frac_diff > 1e-4
    non_int_cnt = int(np.sum(non_int_mask))
    if non_int_cnt > 0:
        max_frac = float(np.max(frac_diff))
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NON_INTEGER_RAW_COUNTS",
            reason=(
                f"单细胞原始计数校验失败：{source_label} 中检测到 {non_int_cnt} 个显著非整数数值"
                f"（最大小数偏差 {max_frac:.4g} > 1e-4），疑似已做 log1p / CPM / TP10K 标准化，"
                "严禁静默四舍五入伪造整数计数送入 PyDESeq2。"
            ),
            suggestion="请下载或导出真实原始 UMI 整数计数矩阵（或在 `.h5ad` 中将真实原始计数写入 `layers['counts']`）后重新运行。",
            details={
                "source": source_label,
                "non_integer_count": non_int_cnt,
                "max_fractional_deviation": round(max_frac, 6),
            },
        )


def _read_10x_dir_sparse(dir_path: Path, matrix_id: str) -> ad.AnnData:
    mtx_file = _find_10x_file(dir_path, ("matrix.mtx.gz", "matrix.mtx"))
    feat_file = _find_10x_file(
        dir_path, ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv")
    )
    bc_file = _find_10x_file(dir_path, ("barcodes.tsv.gz", "barcodes.tsv"))
    if not (mtx_file and feat_file and bc_file):
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="INVALID_10X_DIR",
            reason=f"10x 单细胞目录 {dir_path.name} 缺少必需文件（需包含 matrix.mtx[.gz]、features/genes.tsv[.gz] 和 barcodes.tsv[.gz]）。",
            suggestion="请确认该目录为标准 10x Genomics 稀疏矩阵目录，并补齐缺失文件后重试。",
            details={"dir": str(dir_path)},
        )

    opener = gzip.open if mtx_file.suffix.lower() == ".gz" else open
    with opener(mtx_file, "rb") as fh:
        mat = scipy_io.mmread(fh)
    # 入口同步校验 10x 原始矩阵非负整数计数（拒绝负值、NaN/Inf 及显著小数）
    _validate_raw_counts_matrix(mat, f"10x matrix ({matrix_id})")
    # 10x 规范为 genes × cells，转置为 cells × genes 的稀疏 CSR
    x_csr = sparse.csr_matrix(mat.T, dtype=np.float32)

    feat_lines = _read_lines_maybe_gz(feat_file)
    raw_feat_ids: list[str] = []
    raw_gene_names: list[str] = []
    raw_feat_types: list[str] = []
    for line in feat_lines:
        parts = line.split("\t")
        fid = parts[0].strip() if len(parts) >= 1 else ""
        gname = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else fid
        ftype = parts[2].strip() if len(parts) >= 3 else ""
        raw_feat_ids.append(fid or gname)
        raw_gene_names.append(gname)
        raw_feat_types.append(ftype)

    barcodes = _read_lines_maybe_gz(bc_file)
    obs_names = _make_unique_names([f"{matrix_id}__{bc}" for bc in barcodes])

    if x_csr.shape != (len(obs_names), len(raw_gene_names)):
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="MATRIX_DIMENSION_MISMATCH",
            reason=(
                f"矩阵 {matrix_id} 维度（{x_csr.shape[0]} 细胞 × {x_csr.shape[1]} 基因）"
                f"与 barcodes（{len(obs_names)}）或 features（{len(raw_gene_names)}）不一致。"
            ),
            suggestion="请检查该 10x 目录中的三个文件是否来自同一次导出且未损坏。",
            details={"matrix_id": matrix_id},
        )

    # 只要 features.tsv(.gz) 第 3 列存在任意非空特征类型标注，即仅保留 Gene Expression 行，纯非 RNA 矩阵返回 NO_GENE_EXPRESSION_FEATURES
    has_any_feat_type = any(bool(ft) for ft in raw_feat_types)
    filtered_non_rna_ids: list[str] = []
    if has_any_feat_type:
        keep_indices = [
            i for i, ft in enumerate(raw_feat_types) if ft.lower() == "gene expression"
        ]
        filtered_non_rna_ids = [
            raw_feat_ids[i]
            for i, ft in enumerate(raw_feat_types)
            if ft.lower() != "gene expression"
        ]
        if not keep_indices:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="NO_GENE_EXPRESSION_FEATURES",
                reason=f"10x 目录 {dir_path.name} 过滤非表达特征后未保留任何 Gene Expression 基因行。",
                suggestion="请检查 features.tsv(.gz) 第 3 列特征类型标注是否正确，并确认输入包含 Gene Expression 表达矩阵。",
                details={"matrix_id": matrix_id},
            )
        if len(keep_indices) < len(raw_gene_names):
            x_csr = x_csr[:, keep_indices].tocsr()
            x_csr.eliminate_zeros()
            raw_gene_names = [raw_gene_names[i] for i in keep_indices]

    gene_names = _make_unique_names(raw_gene_names)

    obs = pd.DataFrame(index=obs_names)
    obs["orig_barcode"] = barcodes
    obs["matrix_id"] = matrix_id
    var = pd.DataFrame(index=gene_names)
    adata = ad.AnnData(X=x_csr, obs=obs, var=var, layers={"counts": x_csr.copy()})
    adata.uns["non_gene_expression_features_filtered"] = int(len(filtered_non_rna_ids))
    adata.uns["filtered_non_gene_expression_ids"] = filtered_non_rna_ids
    return adata


def _read_single_unit(path: Path, matrix_id: str) -> ad.AnnData:
    if path.is_dir():
        return _read_10x_dir_sparse(path, matrix_id)
    if path.is_file() and path.suffix.lower() == ".h5ad":
        adata = ad.read_h5ad(path)
        if "counts" in adata.layers:
            raw_layer = adata.layers["counts"]
            _validate_raw_counts_matrix(raw_layer, 'layers["counts"]')
            counts_csr = (
                raw_layer.tocsr().astype(np.float32)
                if sparse.issparse(raw_layer)
                else sparse.csr_matrix(np.asarray(raw_layer, dtype=np.float32))
            )
            counts_csr.eliminate_zeros()
            adata.layers["counts"] = counts_csr
            adata.X = counts_csr.copy()
        else:
            _validate_raw_counts_matrix(adata.X, ".X")
            counts_csr = (
                adata.X.tocsr().astype(np.float32)
                if sparse.issparse(adata.X)
                else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
            )
            counts_csr.eliminate_zeros()
            adata.X = counts_csr
            adata.layers["counts"] = counts_csr.copy()
        adata.var_names_make_unique()
        adata.obs_names = _make_unique_names([f"{matrix_id}__{x}" for x in adata.obs_names.astype(str)])
        if "matrix_id" not in adata.obs.columns:
            adata.obs["matrix_id"] = matrix_id
        return adata
    raise SingleCellError(
        exit_code=EXIT_DATA,
        error_code="UNSUPPORTED_MATRIX_FORMAT",
        reason=f"不支持的单细胞矩阵输入格式：{path.name}（仅支持 .h5ad 文件或标准 10x 目录）。",
        suggestion="请传入标准 .h5ad 文件、10x MTX 目录，或在 manifest_samples.csv 中指向这两类合法矩阵。",
        details={"path": str(path)},
    )


def _load_inputs_with_dedup(
    input_path: Path,
    meta_df: pd.DataFrame,
    patient_col: str,
    group_col: str | None,
    batch_col: str | None,
    pair_col: str | None,
) -> tuple[ad.AnnData, dict[str, Any], list[dict[str, str]]]:
    """加载单矩阵或多矩阵清单，强制执行路径 + SHA-256 双重去重并绑定患者元数据。"""
    _assert_safe_input_path(input_path, "单细胞输入")

    input_hashes: list[dict[str, str]] = []
    # 构建 metadata 按 patient_id 索引的辅助映射
    meta_patient_col = patient_col if patient_col in meta_df.columns else None
    if meta_patient_col is None:
        for cand in ("patient_id", "patient", "case_id", "submitter_id"):
            if cand in meta_df.columns:
                meta_patient_col = cand
                break

    meta_by_matrix: dict[str, dict[str, Any]] = {}
    meta_by_sample: dict[str, dict[str, Any]] = {}
    meta_by_patient: dict[str, dict[str, Any]] = {}
    meta_matrix_col = next((c for c in ("matrix_id", "matrix") if c in meta_df.columns), None)
    meta_sample_col = next((c for c in ("sample_id", "sample", "geo_accession") if c in meta_df.columns), None)
    for _, row in meta_df.iterrows():
        rd = row.to_dict()
        if meta_matrix_col:
            mk = _clean_str(row.get(meta_matrix_col))
            if mk and mk not in meta_by_matrix:
                meta_by_matrix[mk] = rd
        if meta_sample_col:
            sk = _clean_str(row.get(meta_sample_col))
            if sk and sk not in meta_by_sample:
                meta_by_sample[sk] = rd
        if meta_patient_col:
            pid = _clean_str(row.get(meta_patient_col))
            if pid and pid not in meta_by_patient:
                meta_by_patient[pid] = rd

    if input_path.is_file() and input_path.suffix.lower() in {".csv", ".tsv", ".tab"}:
        manifest_df = _read_table(
            input_path,
            "多矩阵清单 manifest",
            explicit_str_cols=[c for c in (patient_col, group_col, batch_col, pair_col) if c],
        )
        input_hashes.append({"path": str(input_path), "sha256": _sha256_file(input_path)})
        required_cols = {"matrix_id", "matrix_path", "patient_id"}
        missing_cols = sorted(required_cols - set(manifest_df.columns))
        if missing_cols:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="INVALID_MANIFEST_COLUMNS",
                reason=f"多矩阵清单 {input_path.name} 缺少必填列：{', '.join(missing_cols)}。",
                suggestion="请在 manifest_samples.csv 中补齐 `matrix_id`、`matrix_path` 与 `patient_id` 三列后重试。",
                details={"missing_columns": missing_cols},
            )

        initial_records = int(len(manifest_df))
        seen_paths: dict[str, tuple[str, str]] = {}
        seen_hashes: dict[str, tuple[str, str]] = {}
        dedup_by_path = 0
        dedup_by_hash = 0
        unique_units: list[dict[str, Any]] = []

        for _, row in manifest_df.iterrows():
            mid = _clean_str(row.get("matrix_id"))
            raw_mp = _clean_str(row.get("matrix_path"))
            pid = _clean_str(row.get("patient_id"))
            if not mid or not raw_mp or not pid:
                raise SingleCellError(
                    exit_code=EXIT_DATA,
                    error_code="EMPTY_MANIFEST_ROW",
                    reason="多矩阵清单中存在 `matrix_id`、`matrix_path` 或 `patient_id` 为空的行。",
                    suggestion="请补齐每行必填标识或删除空白行后重试。",
                )
            raw_path_obj = Path(raw_mp.replace("\\", "/"))
            norm_mp = normalize_path(raw_mp, input_path.parent)
            if not raw_path_obj.is_absolute():
                manifest_root = _normalize_darwin_system_alias(
                    Path(os.path.normpath(os.path.abspath(str(input_path.parent))))
                )
                norm_check = _normalize_darwin_system_alias(norm_mp)
                if not norm_check.is_relative_to(manifest_root):
                    raise SingleCellError(
                        exit_code=EXIT_DATA,
                        error_code="MANIFEST_PATH_TRAVERSAL",
                        reason=(
                            f"安全门禁拦截了清单中越界的相对路径（`{mid}` -> `{raw_mp}`）："
                            "相对路径不得通过 `..` 逃逸出清单所在目录子树。"
                        ),
                        suggestion="请将矩阵文件放在清单所在目录或其子目录内，或使用明确授权的绝对常规路径后重试。",
                        details={"matrix_id": mid},
                    )
            _assert_safe_input_path(norm_mp, f"清单矩阵 `{mid}`")
            if not norm_mp.exists():
                raise SingleCellError(
                    exit_code=EXIT_DATA,
                    error_code="MATRIX_PATH_NOT_FOUND",
                    reason=f"多矩阵清单中 `{mid}` 指向的矩阵不存在：{norm_mp}",
                    suggestion="请核对 `matrix_path` 是否拼写正确（支持绝对路径或相对清单目录的路径）。",
                    details={"matrix_id": mid, "matrix_path": str(norm_mp)},
                )
            norm_key = os.path.normcase(str(norm_mp))
            if norm_key in seen_paths:
                prev_pid, prev_mid = seen_paths[norm_key]
                if prev_pid != pid:
                    raise SingleCellError(
                        exit_code=EXIT_DATA,
                        error_code="CONFLICTING_MATRIX_PATIENT_ID",
                        reason=(
                            f"检测到清单中同一矩阵路径（`{prev_mid}` 与 `{mid}`）被标注为互相冲突的患者编号，"
                            "严禁静默覆盖或合并。"
                        ),
                        suggestion=(
                            "请在本地 `manifest_samples.csv` 中核对重复矩阵对应的真实 `patient_id` 映射并修正后重试"
                            "（出于隐私隔离要求，终端报错不展示具体患者编号）。"
                        ),
                        details={"matrix_ids": [prev_mid, mid], "conflict_type": "path"},
                    )
                dedup_by_path += 1
                continue
            content_hash = compute_content_sha256(norm_mp)
            if content_hash in seen_hashes:
                prev_pid, prev_mid = seen_hashes[content_hash]
                if prev_pid != pid:
                    raise SingleCellError(
                        exit_code=EXIT_DATA,
                        error_code="CONFLICTING_MATRIX_PATIENT_ID",
                        reason=(
                            f"检测到清单中内容完全相同（SHA-256 一致）的矩阵（`{prev_mid}` 与 `{mid}`）被标注为互相冲突的患者编号，"
                            "严禁静默覆盖或合并。"
                        ),
                        suggestion=(
                            "请在本地 `manifest_samples.csv` 中核对内容重复矩阵的真实 `patient_id` 来源并修正后重试"
                            "（出于隐私隔离要求，终端报错不展示具体患者编号）。"
                        ),
                        details={
                            "matrix_ids": [prev_mid, mid],
                            "content_sha256": content_hash,
                            "conflict_type": "content_sha256",
                        },
                    )
                dedup_by_hash += 1
                continue

            seen_paths[norm_key] = (pid, mid)
            seen_hashes[content_hash] = (pid, mid)
            input_hashes.append({"path": str(norm_mp), "sha256": content_hash})
            unique_units.append(
                {
                    "matrix_id": mid,
                    "matrix_path": norm_mp,
                    "patient_id": pid,
                    "row": row.to_dict(),
                    "sha256": content_hash,
                }
            )

        adatas: list[ad.AnnData] = []
        filtered_feature_id_union: set[str] = set()
        fallback_filtered_max = 0
        for unit in unique_units:
            sub = _read_single_unit(unit["matrix_path"], unit["matrix_id"])
            unit_filtered_ids = sub.uns.get("filtered_non_gene_expression_ids")
            if isinstance(unit_filtered_ids, list):
                filtered_feature_id_union.update(str(x) for x in unit_filtered_ids)
            fallback_filtered_max = max(
                fallback_filtered_max,
                int(sub.uns.get("non_gene_expression_features_filtered", 0) or 0),
            )
            pid = unit["patient_id"]
            mid = unit["matrix_id"]
            sub.obs[patient_col] = pid
            sub.obs["matrix_id"] = mid
            u_row = unit["row"]
            # 元数据匹配优先按 matrix_id / sample_id，未命中再回退 patient_id
            m_info = meta_by_matrix.get(mid)
            if m_info is None:
                raw_sids = _clean_str(u_row.get("sample_ids") or u_row.get("sample_id"))
                for sid_tok in re.split(r"[,;|\s]+", raw_sids):
                    if sid_tok and sid_tok in meta_by_sample:
                        m_info = meta_by_sample[sid_tok]
                        break
            if m_info is None:
                m_info = meta_by_patient.get(pid, {})
            for col in (group_col, batch_col, pair_col):
                if not col:
                    continue
                val = _clean_str(u_row.get(col)) or _clean_str(m_info.get(col))
                sub.obs[col] = val if val else "NA"
            adatas.append(sub)

        if not adatas:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_MANIFEST",
                reason="多矩阵清单去重后没有任何可加载的矩阵单元。",
                suggestion="请检查清单文件内容并确保至少包含 1 份有效单细胞矩阵。",
            )

        adata = adatas[0] if len(adatas) == 1 else ad.concat(adatas, join="outer", fill_value=0.0)
        adata.X = sparse.csr_matrix(adata.X, dtype=np.float32)
        non_rna_filtered = (
            len(filtered_feature_id_union) if filtered_feature_id_union else fallback_filtered_max
        )
        dedup_stats = {
            "input_mode": "manifest_samples",
            "initial_records": initial_records,
            "initial_matrix_units": len(unique_units),
            "initial_patients": int(adata.obs[patient_col].nunique()),
            "dedup_removed_by_path": dedup_by_path,
            "dedup_removed_by_hash": dedup_by_hash,
            "dedup_removed_total": dedup_by_path + dedup_by_hash,
            "non_gene_expression_features_filtered": int(non_rna_filtered),
            "unmatched_barcode_cells_dropped": 0,
        }
        return adata, dedup_stats, input_hashes

    # 单文件 .h5ad 或单个 10x 目录
    content_hash = compute_content_sha256(input_path)
    input_hashes.append({"path": str(input_path), "sha256": content_hash})
    adata = _read_single_unit(input_path, input_path.stem or "M1")
    non_rna_filtered = int(adata.uns.get("non_gene_expression_features_filtered", 0) or 0)
    unmatched_barcode_cells_dropped = 0
    obs_sample_col = next(
        (
            c
            for c in (meta_sample_col, "sample_id", "sample", "geo_accession")
            if c and c in adata.obs.columns
        ),
        None,
    )

    # 若 obs 中缺少 patient_col，尝试从 metadata 按 barcode / sample_id 或单患者回填；未匹配细胞一律排除，严禁并入虚拟患者
    if patient_col not in adata.obs.columns:
        bc_col = None
        for cand in ("barcode", "cell_id", "obs_name"):
            if cand in meta_df.columns:
                bc_col = cand
                break
        if bc_col and meta_patient_col:
            bc_map: dict[str, str] = {}
            for b_raw, p_raw in zip(
                meta_df[bc_col].tolist(), meta_df[meta_patient_col].tolist(), strict=True
            ):
                bk = _clean_str(b_raw)
                pk = _clean_str(p_raw)
                if not bk or not pk:
                    continue
                if bk in bc_map and bc_map[bk] != pk:
                    raise SingleCellError(
                        exit_code=EXIT_DATA,
                        error_code="CONFLICTING_MATRIX_PATIENT_ID",
                        reason=(
                            f"元数据中细胞条形码 `{bk}` 同时映射到多个互相冲突的患者编号，"
                            "严禁静默覆盖。"
                        ),
                        suggestion=(
                            "请在本地 metadata 表中核对并修正冲突条形码对应的唯一 `patient_id` 后重试"
                            "（出于隐私隔离要求，终端报错不展示具体患者编号）。"
                        ),
                        details={"barcode": bk, "conflict_type": "barcode_patient_id"},
                    )
                bc_map[bk] = pk
            orig_bc = adata.obs.get("orig_barcode", pd.Series(adata.obs_names, index=adata.obs_names))
            mapped_pid = orig_bc.map(lambda x: bc_map.get(_clean_str(x), ""))
            keep_mask = mapped_pid.astype(str).str.len() > 0
            unmatched_barcode_cells_dropped = int((~keep_mask).sum())
            if unmatched_barcode_cells_dropped > 0:
                adata = adata[keep_mask.to_numpy()].copy()
                mapped_pid = mapped_pid.loc[keep_mask]
            adata.obs[patient_col] = mapped_pid.astype(str).values
        elif obs_sample_col and meta_sample_col and meta_patient_col:
            sample_to_pid: dict[str, str] = {}
            for s_raw, p_raw in zip(
                meta_df[meta_sample_col].tolist(), meta_df[meta_patient_col].tolist(), strict=True
            ):
                sk = _clean_str(s_raw)
                pk = _clean_str(p_raw)
                if not sk or not pk:
                    continue
                if sk in sample_to_pid and sample_to_pid[sk] != pk:
                    raise SingleCellError(
                        exit_code=EXIT_DATA,
                        error_code="CONFLICTING_MATRIX_PATIENT_ID",
                        reason=f"元数据中样本 `{sk}` 同时对应多个冲突的患者编号，严禁静默覆盖。",
                        suggestion="请在本地 metadata 表中修正该样本对应的唯一 `patient_id` 后重试。",
                        details={"sample_id": sk},
                    )
                sample_to_pid[sk] = pk
            mapped_pid = adata.obs[obs_sample_col].map(lambda x: sample_to_pid.get(_clean_str(x), ""))
            keep_mask = mapped_pid.astype(str).str.len() > 0
            unmatched_barcode_cells_dropped = int((~keep_mask).sum())
            if unmatched_barcode_cells_dropped > 0:
                adata = adata[keep_mask.to_numpy()].copy()
                mapped_pid = mapped_pid.loc[keep_mask]
            adata.obs[patient_col] = mapped_pid.astype(str).values
        else:
            valid_meta_pids = (
                sorted({_clean_str(v) for v in meta_df[meta_patient_col].tolist() if _clean_str(v)})
                if meta_patient_col
                else []
            )
            if len(valid_meta_pids) == 1:
                adata.obs[patient_col] = valid_meta_pids[0]
            else:
                raise SingleCellError(
                    exit_code=EXIT_DATA,
                    error_code="MISSING_PATIENT_MAPPING",
                    reason=f"单矩阵输入中缺少患者编号列 `{patient_col}`，且无法从 metadata 自动按细胞条形码、样本编号或唯一非空患者回填。",
                    suggestion=f"请在 .h5ad 的 obs 中包含 `{patient_col}` 或 `sample_id` 列，或在 metadata 中提供有效非空患者编号映射后重试。",
                )
    else:
        cleaned_existing_pid = adata.obs[patient_col].map(_clean_str)
        invalid_mask = (cleaned_existing_pid == "") | (cleaned_existing_pid.str.upper() == "P_UNKNOWN")
        if invalid_mask.any():
            unmatched_barcode_cells_dropped += int(invalid_mask.sum())
            keep_mask = ~invalid_mask
            adata = adata[keep_mask.to_numpy()].copy()
            cleaned_existing_pid = cleaned_existing_pid.loc[keep_mask]
        adata.obs[patient_col] = cleaned_existing_pid.astype(str).values

    if adata.n_obs == 0:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NO_MATCHED_PATIENT_CELLS",
            reason="排除未匹配患者身份的条形码细胞后未剩余任何有效细胞。",
            suggestion="请核对矩阵条形码/样本编号与 metadata 映射表是否一致后重试。",
            details={"unmatched_barcode_cells_dropped": int(unmatched_barcode_cells_dropped)},
        )

    for col in (group_col, batch_col, pair_col):
        if col and col not in adata.obs.columns:
            if obs_sample_col and meta_by_sample:
                mapped = [
                    _clean_str(meta_by_sample.get(_clean_str(s), {}).get(col))
                    or _clean_str(meta_by_patient.get(_clean_str(p), {}).get(col))
                    or "NA"
                    for s, p in zip(
                        adata.obs[obs_sample_col].tolist(),
                        adata.obs[patient_col].tolist(),
                        strict=True,
                    )
                ]
                adata.obs[col] = mapped
            else:
                mapped = adata.obs[patient_col].astype(str).map(
                    lambda p, c=col: _clean_str(meta_by_patient.get(p, {}).get(c)) or "NA"
                )
                adata.obs[col] = mapped

    dedup_stats = {
        "input_mode": "single_10x_dir" if input_path.is_dir() else "single_h5ad",
        "initial_records": 1,
        "initial_matrix_units": 1,
        "initial_patients": int(adata.obs[patient_col].nunique()),
        "dedup_removed_by_path": 0,
        "dedup_removed_by_hash": 0,
        "dedup_removed_total": 0,
        "non_gene_expression_features_filtered": int(non_rna_filtered),
        "unmatched_barcode_cells_dropped": int(unmatched_barcode_cells_dropped),
    }
    return adata, dedup_stats, input_hashes


# ---------------------------------------------------------------------------
# 稀疏质控、隐式中心化 PCA 与纯 BSD Louvain 聚类
# ---------------------------------------------------------------------------


def _sparse_qc_filter(
    adata: ad.AnnData, warnings_list: list[str]
) -> tuple[ad.AnnData, dict[str, Any]]:
    """按样本/矩阵执行稀疏自适应 MAD 质控，优先校验并使用真实原始计数层 layers['counts']。"""
    if "counts" in adata.layers:
        raw_src = adata.layers["counts"]
        _validate_raw_counts_matrix(raw_src, 'layers["counts"]')
        x_csr = (
            raw_src.tocsr().astype(np.float32)
            if sparse.issparse(raw_src)
            else sparse.csr_matrix(np.asarray(raw_src, dtype=np.float32))
        )
    else:
        _validate_raw_counts_matrix(adata.X, ".X")
        x_csr = (
            adata.X.tocsr().astype(np.float32)
            if sparse.issparse(adata.X)
            else sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
        )
    # 清理 CSR 显式存储的 0.0，防止虚增每细胞检出基因数
    x_csr.eliminate_zeros()
    adata.X = x_csr
    adata.layers["counts"] = x_csr.copy()

    n_cells_before = int(adata.n_obs)
    n_genes_total = int(adata.n_vars)

    total_counts = np.asarray(x_csr.sum(axis=1)).ravel()
    n_genes_by_counts = np.diff(x_csr.indptr)
    mt_mask = np.array(
        [g.upper().startswith("MT-") or g.upper().startswith("MT_") for g in adata.var_names],
        dtype=bool,
    )
    if mt_mask.any():
        mt_counts = np.asarray(x_csr[:, mt_mask].sum(axis=1)).ravel()
        pct_mt = np.where(total_counts > 0, (mt_counts / np.maximum(total_counts, 1e-9)) * 100.0, 100.0)
    else:
        pct_mt = np.zeros(n_cells_before, dtype=np.float32)

    adata.obs["total_counts"] = total_counts
    adata.obs["n_genes_by_counts"] = n_genes_by_counts
    adata.obs["pct_counts_mt"] = pct_mt

    # 动态适配基线门槛（兼顾大型真实单细胞和基因数精简的合成数据集）
    min_genes_floor = max(3, min(200, int(round(n_genes_total * 0.08)))) if n_genes_total < 2000 else 200
    min_counts_floor = 10 if n_genes_total < 500 else 200

    keep_mask = np.zeros(n_cells_before, dtype=bool)
    matrix_ids = adata.obs["matrix_id"].astype(str).values
    for mid in pd.unique(matrix_ids):
        idx = np.where(matrix_ids == mid)[0]
        c_tot = total_counts[idx]
        c_ng = n_genes_by_counts[idx]
        c_mt = pct_mt[idx]

        med_mt = float(np.median(c_mt))
        mad_mt = float(np.median(np.abs(c_mt - med_mt)))
        mt_upper = min(25.0, max(15.0, med_mt + max(5.0, 5.0 * mad_mt)))

        med_ng = float(np.median(c_ng))
        mad_ng = float(np.median(np.abs(c_ng - med_ng)))
        ng_lower = max(min_genes_floor, int(math.floor(med_ng - max(5.0, 4.0 * mad_ng))))
        if ng_lower > med_ng * 0.8:
            ng_lower = min_genes_floor

        local_keep = (c_tot >= min_counts_floor) & (c_ng >= ng_lower) & (c_mt <= mt_upper)
        # 安全保护：若严格 MAD 筛掉超过 50% 细胞，退回温和硬阈值避免小测试集被滤空，并显式记入 warnings
        if local_keep.mean() < 0.5:
            relaxed_counts = max(5, min_counts_floor // 2)
            relaxed_genes = max(3, min_genes_floor // 2)
            local_keep = (c_tot >= relaxed_counts) & (c_ng >= relaxed_genes) & (c_mt <= 25.0)
            warnings_list.append(
                f"质控阈值放宽提醒：样本 `{mid}` 按严格自适应 MAD 过滤后保留率低于 50%，"
                f"已自动放宽为温和硬阈值（总计数 >= {relaxed_counts}、检出基因 >= {relaxed_genes}、线粒体比例 <= 25%）。"
            )
        keep_mask[idx] = local_keep

    n_cells_after = int(keep_mask.sum())
    if n_cells_after < 5:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="TOO_FEW_CELLS_AFTER_QC",
            reason=f"单细胞质量控制后仅剩 {n_cells_after} 个有效细胞（质控前 {n_cells_before} 个），无法进行聚类分析。",
            suggestion="请检查输入矩阵是否为原始表达计数、基因名是否正常或是否存在极高比例线粒体/空液滴污染。",
            details={"cells_before_qc": n_cells_before, "cells_after_qc": n_cells_after},
        )

    filtered = adata[keep_mask].copy()
    filtered.X = sparse.csr_matrix(filtered.X, dtype=np.float32)
    filtered.layers["counts"] = sparse.csr_matrix(filtered.layers["counts"], dtype=np.float32)

    qc_stats = {
        "cells_before_qc": n_cells_before,
        "cells_after_qc": n_cells_after,
        "cells_removed_qc": n_cells_before - n_cells_after,
        "min_genes_floor": int(min_genes_floor),
        "min_counts_floor": int(min_counts_floor),
    }
    return filtered, qc_stats


def _sparse_normalize_log1p(adata: ad.AnnData, target_sum: float = 1e4) -> None:
    """全程稀疏行归一化 + log1p，严禁转稠密。"""
    x = sparse.csr_matrix(adata.X, dtype=np.float32)
    row_sums = np.asarray(x.sum(axis=1)).ravel()
    scale = np.where(row_sums > 0, target_sum / np.maximum(row_sums, 1e-9), 0.0).astype(np.float32)
    x_norm = sparse.diags(scale, format="csr") @ x
    x_norm = x_norm.tocsr()
    x_norm.data = np.log1p(np.maximum(x_norm.data, 0.0))
    adata.X = x_norm


def _sparse_pca(x_csr: sparse.csr_matrix, n_components: int, seed: int) -> np.ndarray:
    """隐式中心化稀疏 SVD（零稠密主矩阵分配），支持 >10 万细胞并安全兼容极小基因数。"""
    n_obs, n_vars = x_csr.shape

    # 大基因数时先按稀疏方差选高变基因子集（保留全部表达信号的同时大幅降低内存与计算量）
    if n_vars > 2000:
        mean_all = np.asarray(x_csr.mean(axis=0)).ravel()
        sq = x_csr.copy()
        sq.data = sq.data ** 2
        mean_sq = np.asarray(sq.mean(axis=0)).ravel()
        var_all = np.maximum(mean_sq - mean_all ** 2, 0.0)
        top_idx = np.argsort(var_all)[-2000:]
        x_sub = x_csr[:, top_idx].tocsr()
    else:
        x_sub = x_csr

    n_o, n_v = x_sub.shape
    min_dim = min(n_o, n_v)
    if min_dim <= 2:
        # 极小维度（<=2 列或 <=2 行）时直接构造最多 2 列低成本数组，避免 svds 要求 1 <= k < min(M, N) 报错
        if min_dim == 0:
            return np.zeros((n_o, 1), dtype=np.float32)
        coo = x_sub.tocoo()
        dense_tiny = np.zeros((n_o, n_v), dtype=np.float64)
        dense_tiny[coo.row, coo.col] = coo.data
        centered = dense_tiny - dense_tiny.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        return (u * s).astype(np.float32)

    k = max(1, min(n_components, n_o - 2, n_v - 1))
    col_mean = np.asarray(x_sub.mean(axis=0), dtype=np.float64).ravel()
    x_t = x_sub.T.tocsr()

    def _matvec(v: np.ndarray) -> np.ndarray:
        v1 = np.asarray(v, dtype=np.float64).ravel()
        return np.asarray(x_sub @ v1, dtype=np.float64).ravel() - float(np.dot(col_mean, v1))

    def _rmatvec(u: np.ndarray) -> np.ndarray:
        u1 = np.asarray(u, dtype=np.float64).ravel()
        return np.asarray(x_t @ u1, dtype=np.float64).ravel() - col_mean * float(np.sum(u1))

    linop = LinearOperator((n_o, n_v), matvec=_matvec, rmatvec=_rmatvec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(n_o, n_v))
    u, s, _ = svds(linop, k=k, v0=v0, tol=1e-4)
    order = np.argsort(s)[::-1]
    u = u[:, order]
    s = s[order]
    return (u * s).astype(np.float32)


def _cluster_cells(
    adata: ad.AnnData,
    *,
    method: str,
    resolution: float,
    seed: int,
) -> tuple[str, int]:
    """在稀疏 PCA 空间构 kNN 图，默认运行纯 BSD networkx Louvain 聚类。"""
    if method == "leiden":
        try:
            import igraph as ig  # type: ignore[import-not-found]
            import leidenalg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="LEIDEN_NOT_INSTALLED",
                reason="您指定了 `--cluster-method leiden`，但当前运行环境未安装可选的 GPL 依赖包 `leidenalg` / `python-igraph`。",
                suggestion="建议改用默认纯 BSD 许可的 `--cluster-method louvain`（无需额外安装），或在本地确认开源合规后手动安装 `leidenalg` 与 `python-igraph`。",
            ) from exc

    pcs = _sparse_pca(adata.X, n_components=20, seed=seed)
    adata.obsm["X_pca"] = pcs

    n_obs = adata.n_obs
    n_neighbors = min(15, max(5, int(round(math.sqrt(n_obs)))))
    n_neighbors = min(n_neighbors, n_obs - 1)

    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine", algorithm="auto")
    nn.fit(pcs)
    distances, indices = nn.kneighbors(pcs)

    # 构对称加权图（跳过自身列 0）
    rows = np.repeat(np.arange(n_obs, dtype=np.int32), n_neighbors)
    cols = indices[:, 1:].ravel().astype(np.int32)
    dists = distances[:, 1:].ravel().astype(np.float64)
    weights = np.clip(1.0 - dists, 0.05, 1.0)

    if method == "leiden":
        g_ig = ig.Graph(n=n_obs, edges=list(zip(rows.tolist(), cols.tolist(), strict=True)), directed=False)
        g_ig.es["weight"] = weights.tolist()
        g_ig.simplify(combine_edges="max")
        part = leidenalg.find_partition(
            g_ig,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(resolution),
            seed=int(seed),
        )
        raw_labels = np.asarray(part.membership, dtype=np.int32)
        # 按簇大小降序重编号为 "0", "1", ...
        counts = pd.Series(raw_labels).value_counts()
        remap = {old: str(new_i) for new_i, old in enumerate(counts.index.tolist())}
        labels = [remap[int(x)] for x in raw_labels]
        adata.obs["cluster"] = pd.Categorical(labels)
        return "leiden", len(remap)

    # 默认纯 BSD-3-Clause networkx Louvain
    adj = sparse.coo_matrix((weights, (rows, cols)), shape=(n_obs, n_obs)).tocsr()
    adj = adj.maximum(adj.T).tocoo()
    upper = adj.row < adj.col
    graph = nx.Graph()
    graph.add_nodes_from(range(n_obs))
    graph.add_weighted_edges_from(
        zip(adj.row[upper].tolist(), adj.col[upper].tolist(), adj.data[upper].tolist(), strict=True)
    )
    communities = nx.algorithms.community.louvain_communities(
        graph,
        weight="weight",
        resolution=float(resolution),
        seed=int(seed),
    )
    communities_sorted = sorted(communities, key=len, reverse=True)
    labels = ["0"] * n_obs
    for c_idx, nodes in enumerate(communities_sorted):
        cid = str(c_idx)
        for node in nodes:
            labels[int(node)] = cid

    adata.obs["cluster"] = pd.Categorical(labels)
    return "louvain", len(communities_sorted)


# ---------------------------------------------------------------------------
# 标志基因计算、经典标志辅助注释（Unknown 保底）与人工覆盖
# ---------------------------------------------------------------------------


def _load_markers_dict(markers_file: Path | None) -> dict[str, list[str]]:
    if markers_file is None:
        return dict(DEFAULT_CANONICAL_MARKERS)
    _assert_safe_input_path(markers_file, "标志基因文件")
    if not markers_file.is_file():
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="MARKERS_FILE_NOT_FOUND",
            reason=f"找不到标志基因文件：{markers_file}",
            suggestion="请核对 `--markers-file` 路径是否正确后重试。",
        )
    if markers_file.suffix.lower() == ".json":
        try:
            raw = json.loads(markers_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="INVALID_MARKERS_JSON",
                reason=f"解析标志基因 JSON 失败：{exc}",
                suggestion="请提供形如 `{\"Fibroblast\": [\"COL1A1\", \"DCN\"]}` 的合法 JSON 文件。",
            ) from exc
        if isinstance(raw, dict):
            return {str(k).strip(): [str(g).strip() for g in v if str(g).strip()] for k, v in raw.items() if isinstance(v, list)}
        if isinstance(raw, list):
            out: dict[str, list[str]] = defaultdict(list)
            for item in raw:
                if isinstance(item, dict):
                    ct = _clean_str(item.get("cell_type") or item.get("celltype") or item.get("name"))
                    gs = item.get("markers") or item.get("genes") or []
                    if ct and isinstance(gs, list):
                        out[ct].extend(str(g).strip() for g in gs if str(g).strip())
            return dict(out)
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="INVALID_MARKERS_JSON",
            reason="标志基因 JSON 顶层须为字典或列表。",
            suggestion="请使用 `{细胞类型: [基因列表]}` 格式重新编写 `--markers-file`。",
        )

    df = _read_table(markers_file, "标志基因表")
    ct_col = next((c for c in ("cell_type", "celltype", "type", "label") if c in df.columns), df.columns[0])
    g_col = next((c for c in ("gene", "marker", "markers", "genes", "symbol") if c in df.columns), df.columns[min(1, len(df.columns) - 1)])
    out_map: dict[str, list[str]] = defaultdict(list)
    for _, row in df.iterrows():
        ct = _clean_str(row.get(ct_col))
        raw_g = _clean_str(row.get(g_col))
        if ct and raw_g:
            for tok in re.split(r"[,;|\s]+", raw_g):
                if tok.strip():
                    out_map[ct].append(tok.strip())
    return dict(out_map)


def _load_annotation_overrides(overrides_file: Path | None) -> dict[str, str]:
    if overrides_file is None:
        return {}
    df = _read_table(overrides_file, "人工注释覆盖表")
    if df.empty:
        return {}
    c_col = next((c for c in ("cluster", "cluster_id", "louvain", "leiden") if c in df.columns), df.columns[0])
    t_col = next((c for c in ("cell_type", "celltype", "annotation", "label", "new_label") if c in df.columns), df.columns[min(1, len(df.columns) - 1)])
    overrides: dict[str, str] = {}
    for _, row in df.iterrows():
        cid = _clean_str(row.get(c_col))
        ct = _clean_str(row.get(t_col))
        if cid and ct:
            overrides[cid] = ct
    return overrides


def _sparse_cluster_stats(
    x_csr: sparse.csr_matrix, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """纯稀疏计算簇内/簇外每基因均值、方差与非零表达比例（零稠密转换）。"""
    x_in = x_csr[mask]
    x_out = x_csr[~mask]
    n_in = max(x_in.shape[0], 1)
    n_out = max(x_out.shape[0], 1)

    mean_in = np.asarray(x_in.mean(axis=0), dtype=np.float64).ravel()
    mean_out = np.asarray(x_out.mean(axis=0), dtype=np.float64).ravel()

    x_in_sq = x_in.copy()
    x_in_sq.data = x_in_sq.data ** 2
    var_in = np.maximum(np.asarray(x_in_sq.mean(axis=0), dtype=np.float64).ravel() - mean_in ** 2, 1e-8)

    x_out_sq = x_out.copy()
    x_out_sq.data = x_out_sq.data ** 2
    var_out = np.maximum(np.asarray(x_out_sq.mean(axis=0), dtype=np.float64).ravel() - mean_out ** 2, 1e-8)

    pct_in = np.asarray((x_in > 0).sum(axis=0), dtype=np.float64).ravel() / n_in
    pct_out = np.asarray((x_out > 0).sum(axis=0), dtype=np.float64).ravel() / n_out
    return mean_in, mean_out, var_in, var_out, pct_in, pct_out


def _bh_adjust_with_total_tests(pvals: list[float], m_total: int) -> np.ndarray:
    """按全基因组检验总数 m_total 执行严格 BH-FDR 校正，杜绝初筛 Top-K 后分母缩水。"""
    n_sel = len(pvals)
    if n_sel == 0:
        return np.array([], dtype=np.float64)
    m = max(int(m_total), n_sel)
    p_arr = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    order = np.argsort(p_arr, kind="mergesort")
    p_sorted = p_arr[order]
    ranks = np.arange(1, n_sel + 1, dtype=np.float64)
    raw_q = p_sorted * (float(m) / ranks)
    # 从后向前取累计最小保证单调性，再裁剪至 [0, 1]
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    out = np.empty(n_sel, dtype=np.float64)
    out[order] = q_sorted
    return out


def _annotate_and_find_markers(
    adata: ad.AnnData,
    markers_dict: dict[str, list[str]],
    overrides: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """计算各簇标志基因表、自动注释（无明确匹配标 Unknown）并应用人工覆盖。"""
    x_csr = sparse.csr_matrix(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names.astype(str))
    upper_to_idx = {g.upper(): i for i, g in enumerate(genes)}

    clusters = sorted(adata.obs["cluster"].astype(str).unique().tolist(), key=lambda s: int(s) if s.isdigit() else s)
    cluster_vals = adata.obs["cluster"].astype(str).values

    auto_annotations: dict[str, str] = {}
    marker_rows: list[dict[str, Any]] = []

    for cid in clusters:
        mask = cluster_vals == cid
        n_in = int(mask.sum())
        n_out = int((~mask).sum())
        mean_in, mean_out, var_in, var_out, pct_in, pct_out = _sparse_cluster_stats(x_csr, mask)
        diff = mean_in - mean_out
        log2fc = diff / math.log(2.0)

        # 经典标志基因打分与 Unknown 保底判定
        best_ct = "Unknown"
        best_score = 0.0
        for ct_name, m_genes in markers_dict.items():
            matched_idx = [upper_to_idx[g.upper()] for g in m_genes if g.upper() in upper_to_idx]
            if not matched_idx:
                continue
            diffs_m = diff[matched_idx]
            pcts_m = pct_in[matched_idx]
            up_frac = float(np.mean((diffs_m > 0.25) & (pcts_m >= 0.25)))
            score = float(np.mean(np.maximum(0.0, diffs_m) * pcts_m))
            if up_frac >= 0.5 and score > best_score:
                best_score = score
                best_ct = ct_name
        if best_score < 0.30:
            best_ct = "Unknown"
        auto_annotations[cid] = best_ct

        # 稀疏 Welch t 统计量快速初筛 top 候选标志基因，再计算精确 p 值与 BH-FDR
        se = np.sqrt(var_in / max(n_in, 1) + var_out / max(n_out, 1))
        t_stat = diff / np.maximum(se, 1e-8)
        # 优先选取上调标志基因（最多每簇取前 25 个）
        n_top = min(25, len(genes))
        top_indices = np.argsort(t_stat)[-n_top:][::-1]

        pvals = []
        sub_x_in = x_csr[mask][:, top_indices].tocsc()
        sub_x_out = x_csr[~mask][:, top_indices].tocsc()
        for local_j in range(len(top_indices)):
            if n_in >= 2 and n_out >= 2:
                # 仅展开当前单基因 1D 表达向量（按稀疏非零索引回填，全程不调用主矩阵 .toarray()）
                col_in = sub_x_in.getcol(local_j)
                v_in = np.zeros(n_in, dtype=np.float32)
                v_in[col_in.indices] = col_in.data
                col_out = sub_x_out.getcol(local_j)
                v_out = np.zeros(n_out, dtype=np.float32)
                v_out[col_out.indices] = col_out.data
                try:
                    _, pval = stats.mannwhitneyu(v_in, v_out, alternative="greater")
                    pval = float(pval)
                except ValueError:
                    pval = 1.0
            else:
                pval = 1.0
            pvals.append(pval)

        # 严格以全基因组检验基数 m_total = len(genes) 做 BH-FDR，杜绝先挑 Top 25 导致的分母缩水失真
        padjs = _bh_adjust_with_total_tests(pvals, m_total=len(genes))
        for local_j, g_idx in enumerate(top_indices):
            marker_rows.append(
                {
                    "cluster": cid,
                    "auto_cell_type": best_ct,
                    "cell_type": overrides.get(cid, best_ct),
                    "gene": str(genes[g_idx]),
                    "mean_in": round(float(mean_in[g_idx]), 4),
                    "mean_out": round(float(mean_out[g_idx]), 4),
                    "log2fc": round(float(log2fc[g_idx]), 4),
                    "pct_in": round(float(pct_in[g_idx]), 4),
                    "pct_out": round(float(pct_out[g_idx]), 4),
                    "pvalue": float(pvals[local_j]),
                    "padj": float(padjs[local_j]),
                }
            )

    final_annotations = {cid: overrides.get(cid, auto_annotations[cid]) for cid in clusters}
    adata.obs["cell_type"] = adata.obs["cluster"].astype(str).map(final_annotations)
    markers_df = pd.DataFrame(marker_rows)
    return markers_df, auto_annotations, final_annotations


# ---------------------------------------------------------------------------
# 跨患者一致性特征基因提取（防单个高细胞数患者主导）
# ---------------------------------------------------------------------------


def _extract_cross_patient_signature(
    adata: ad.AnnData,
    *,
    target_celltype: str,
    patient_col: str,
    min_cells_per_patient: int,
    min_patient_fraction: float,
    warnings_list: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """逐独立患者检验目标亚群上调方向，强制过滤单患者驱动假特征。"""
    x_csr = sparse.csr_matrix(adata.X, dtype=np.float32)
    genes = np.asarray(adata.var_names.astype(str))
    n_genes = len(genes)

    ct_series = adata.obs["cell_type"].astype(str)
    target_mask = (ct_series == target_celltype).values
    if not target_mask.any():
        avail = sorted(ct_series.unique().tolist())
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="TARGET_CELLTYPE_NOT_FOUND",
            reason=f"指定的目标细胞类型 `{target_celltype}` 在聚类注释结果中不存在（当前可用：{', '.join(avail)}）。",
            suggestion="请检查 `--target-celltype` 拼写，或先查阅 `tables/cluster_markers.csv` 确认细胞类型后再用 `--annotation-overrides` 修正。",
            details={"requested": target_celltype, "available": avail},
        )

    # 全合并 log2FC（仅作对照参考，展示单患者驱动基因如何被识别过滤）
    pooled_in, pooled_out, _, _, pooled_pct_in, _ = _sparse_cluster_stats(x_csr, target_mask)
    pooled_lfc = (pooled_in - pooled_out) / math.log(2.0)

    # 筛选具备目标亚群与背景细胞的独立患者
    patients = adata.obs[patient_col].astype(str).values
    unique_patients = sorted(pd.unique(patients).tolist())

    def _find_eval_patients(min_t: int) -> list[str]:
        valid: list[str] = []
        for pid in unique_patients:
            p_mask = patients == pid
            n_t = int((p_mask & target_mask).sum())
            n_o = int((p_mask & (~target_mask)).sum())
            if n_t >= min_t and n_o >= 2:
                valid.append(pid)
        return valid

    eval_patients = _find_eval_patients(min_cells_per_patient)
    if len(eval_patients) < 2:
        eval_patients = _find_eval_patients(2)

    n_eval = len(eval_patients)
    if n_eval == 0:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NO_EVALUABLE_PATIENTS_FOR_SIGNATURE",
            reason=f"目标细胞类型 `{target_celltype}` 中没有同时具备足够目标细胞与背景细胞的独立患者，无法提取跨患者特征基因。",
            suggestion="请检查目标细胞类型选择或调低 `--min-cells-per-patient` 后重试。",
        )

    # 逐患者计算每个基因在目标亚群 vs 其余细胞的 log2FC、表达比例及总表达贡献
    lfc_mat = np.zeros((n_eval, n_genes), dtype=np.float64)
    pct_mat = np.zeros((n_eval, n_genes), dtype=np.float64)
    sum_target_mat = np.zeros((n_eval, n_genes), dtype=np.float64)
    up_mat = np.zeros((n_eval, n_genes), dtype=bool)

    for p_i, pid in enumerate(eval_patients):
        p_mask = patients == pid
        t_mask = p_mask & target_mask
        o_mask = p_mask & (~target_mask)
        x_t = x_csr[t_mask]
        x_o = x_csr[o_mask]

        m_t = np.asarray(x_t.mean(axis=0), dtype=np.float64).ravel()
        m_o = np.asarray(x_o.mean(axis=0), dtype=np.float64).ravel()
        p_t = np.asarray((x_t > 0).sum(axis=0), dtype=np.float64).ravel() / max(x_t.shape[0], 1)
        s_t = np.asarray(x_t.sum(axis=0), dtype=np.float64).ravel()

        lfc_p = (m_t - m_o) / math.log(2.0)
        lfc_mat[p_i] = lfc_p
        pct_mat[p_i] = p_t
        sum_target_mat[p_i] = s_t
        up_mat[p_i] = (lfc_p > 0.25) & (p_t >= 0.15) & (m_t > m_o * 1.15)

    n_patients_up = up_mat.sum(axis=0)
    patient_up_frac = n_patients_up / float(n_eval)
    median_patient_lfc = np.median(lfc_mat, axis=0)
    mean_patient_pct = np.mean(pct_mat, axis=0)

    total_target_expr = sum_target_mat.sum(axis=0)
    max_patient_contrib = np.where(
        total_target_expr > 0,
        sum_target_mat.max(axis=0) / np.maximum(total_target_expr, 1e-9),
        0.0,
    )

    is_mt = np.array([g.upper().startswith("MT-") or g.upper().startswith("MT_") for g in genes], dtype=bool)
    signature_scope = "cell_identity_marker"
    if n_eval < 2:
        # 严格禁止单患者生成“跨患者一致特征”：所有基因 selected 强制置 False
        signature_status = "insufficient_patients_lt2"
        selected_mask = np.zeros(n_genes, dtype=bool)
        if warnings_list is not None:
            warnings_list.append(
                f"跨患者特征阻断提醒：目标细胞类型 `{target_celltype}` 过滤后仅剩 {n_eval} 位可评估独立患者（< 2），"
                "按统计规范严禁降为单患者提取跨患者一致特征，所有基因 `selected` 已置 False（signature_status=insufficient_patients_lt2）。"
            )
    else:
        signature_status = "ok"
        min_patients_req = 2
        selected_mask = (
            (~is_mt)
            & (patient_up_frac >= float(min_patient_fraction))
            & (n_patients_up >= min_patients_req)
            & (median_patient_lfc > 0.25)
        )

    # 识别被过滤掉的单患者驱动假阳性（用于透明记录）
    filtered_single_patient = (
        (~selected_mask)
        & (~is_mt)
        & (pooled_lfc > 0.5)
        & (n_patients_up <= 1)
    )

    df = pd.DataFrame(
        {
            "gene": genes,
            "selected": selected_mask,
            "signature_status": signature_status,
            "signature_scope": signature_scope,
            "n_patients_evaluated": n_eval,
            "n_patients_up": n_patients_up.astype(int),
            "patient_up_fraction": np.round(patient_up_frac, 4),
            "median_patient_lfc": np.round(median_patient_lfc, 4),
            "mean_patient_pct_in": np.round(mean_patient_pct, 4),
            "pooled_lfc": np.round(pooled_lfc, 4),
            "pooled_pct_in": np.round(pooled_pct_in, 4),
            "max_patient_contrib_fraction": np.round(max_patient_contrib, 4),
            "single_patient_driver_filtered": filtered_single_patient,
        }
    )
    df = df.sort_values(
        by=["selected", "patient_up_fraction", "median_patient_lfc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    selected_genes = df.loc[df["selected"], "gene"].astype(str).tolist()[:50]
    sig_stats = {
        "target_celltype": target_celltype,
        "signature_status": signature_status,
        "signature_scope": signature_scope,
        "n_patients_evaluated": n_eval,
        "min_patient_fraction": float(min_patient_fraction),
        "n_selected_genes": len(selected_genes),
        "n_single_patient_drivers_filtered": int(filtered_single_patient.sum()),
    }
    return df, selected_genes, sig_stats


# ---------------------------------------------------------------------------
# 逐亚群患者级 Pseudobulk 差异（PyDESeq2 / 探索降级）与离线 GMT 富集
# ---------------------------------------------------------------------------


def _is_batch_completely_confounded(pb_meta: pd.DataFrame, group_col: str, batch_col: str | None) -> bool:
    if not batch_col or batch_col not in pb_meta.columns:
        return False
    vals = pb_meta[batch_col].astype(str).str.strip()
    valid = vals[~vals.str.lower().isin({"", "na", "nan", "none", "unknown"})]
    if valid.nunique() < 2:
        return False
    ct = pd.crosstab(pb_meta.loc[valid.index, batch_col].astype(str), pb_meta.loc[valid.index, group_col].astype(str))
    # 每个 batch 仅含单一分组，则分组与批次完全重合无法分离
    groups_per_batch = (ct > 0).sum(axis=1)
    return bool((groups_per_batch <= 1).all())


def _parse_gmt(gmt_path: Path) -> dict[str, list[str]]:
    _assert_safe_input_path(gmt_path, "离线通路基因集文件")
    if not gmt_path.is_file():
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="GMT_FILE_NOT_FOUND",
            reason=f"找不到离线通路基因集文件：{gmt_path}",
            suggestion="请核对 `--gmt` 路径是否正确后重试。",
        )
    gene_sets: dict[str, list[str]] = {}
    for line in gmt_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 3:
            name = parts[0]
            genes = list(dict.fromkeys(parts[2:]))
            if genes:
                gene_sets[name] = genes
    if not gene_sets:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_GMT_FILE",
            reason=f"离线通路文件 {gmt_path.name} 中未解析出任何有效通路基因集。",
            suggestion="请确认 `.gmt` 为制表符分隔格式（通路名<TAB>描述<TAB>基因1<TAB>基因2...）。",
        )
    return gene_sets


def _run_offline_enrichment(
    de_df: pd.DataFrame,
    gmt_path: Path,
    seed: int,
    warnings_list: list[str] | None = None,
) -> pd.DataFrame:
    """严格离线通路富集（优先 gseapy.prerank，回退纯离线超几何检验并显式记入 warnings，绝不联网）。"""
    gene_sets = _parse_gmt(gmt_path)
    all_genes = de_df["gene"].astype(str).tolist()
    all_genes_upper = {g.upper(): g for g in all_genes}

    # 统一将基因集映射到矩阵真实基因名（大小写不敏感匹配）
    mapped_sets: dict[str, list[str]] = {}
    for pw, gs in gene_sets.items():
        matched = [all_genes_upper[g.upper()] for g in gs if g.upper() in all_genes_upper]
        if len(matched) >= 2:
            mapped_sets[pw] = list(dict.fromkeys(matched))

    if not mapped_sets:
        return pd.DataFrame(
            columns=[
                "pathway",
                "method",
                "nes",
                "pvalue",
                "gsea_perm_fdr",
                "padj",
                "overlap_count",
                "gene_set_size",
                "leading_genes",
            ]
        )

    # 1) 优先尝试 gseapy.prerank（纯本地离线）
    fallback_reason = ""
    try:
        import gseapy as gp

        rank_col = "stat" if ("stat" in de_df.columns and de_df["stat"].notna().sum() >= 5) else "log2FoldChange"
        rnk_df = de_df[["gene", rank_col]].dropna().copy()
        rnk_df = rnk_df.sort_values(rank_col, ascending=False).drop_duplicates("gene")
        rnk_series = pd.Series(rnk_df[rank_col].astype(float).values, index=rnk_df["gene"].astype(str).values)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pre = gp.prerank(
                rnk=rnk_series,
                gene_sets=mapped_sets,
                min_size=2,
                max_size=5000,
                permutation_num=200,
                outdir=None,
                no_plot=True,
                seed=int(seed),
                threads=1,
                verbose=False,
            )
        res = pre.res2d
        if res is not None and not res.empty:
            out_rows = []
            for _, row in res.iterrows():
                pw = str(row.get("Term", ""))
                nes = float(row.get("NES", np.nan))
                pval = float(row.get("NOM p-val", row.get("p-val", np.nan)))
                fdr = float(row.get("FDR q-val", row.get("fdr", np.nan)))
                lead = str(row.get("Lead_genes", ""))
                ov_cnt = len([g for g in lead.split(";") if g.strip()])
                out_rows.append(
                    {
                        "pathway": pw,
                        "method": "gseapy_prerank_offline",
                        "nes": round(nes, 4) if not math.isnan(nes) else np.nan,
                        "pvalue": pval,
                        "gsea_perm_fdr": fdr,
                        "padj": fdr,
                        "overlap_count": ov_cnt,
                        "gene_set_size": len(mapped_sets.get(pw, [])),
                        "leading_genes": lead,
                    }
                )
            return pd.DataFrame(out_rows).sort_values("gsea_perm_fdr", ascending=True, na_position="last").reset_index(drop=True)
        fallback_reason = "gseapy.prerank 未返回有效通路条目"
    except Exception as exc:
        fallback_reason = f"gseapy.prerank 运行异常（{type(exc).__name__}: {exc}）"

    # 2) 纯离线超几何 ORA 兜底，并显式写入 warnings
    if warnings_list is not None:
        warnings_list.append(
            f"通路富集回退提醒：{fallback_reason}，已自动回退为纯离线超几何检验（offline_ora_hypergeom）完成通路富集。"
        )
    sig_mask = (de_df["padj"].fillna(1.0) < 0.1) & (de_df["log2FoldChange"].fillna(0.0).abs() > 0.5)
    sig_genes = set(de_df.loc[sig_mask, "gene"].astype(str).tolist())
    if len(sig_genes) < 3:
        sig_genes = set(de_df.reindex(de_df["log2FoldChange"].abs().sort_values(ascending=False).index)["gene"].head(15).astype(str))
    bg_size = max(len(all_genes), 1)
    n_sig = len(sig_genes)

    rows = []
    pvals = []
    for pw, gs in mapped_sets.items():
        gs_set = set(gs)
        overlap = sorted(sig_genes & gs_set)
        k = len(overlap)
        pval = float(stats.hypergeom.sf(k - 1, bg_size, len(gs_set), n_sig)) if k > 0 else 1.0
        pvals.append(pval)
        rows.append(
            {
                "pathway": pw,
                "method": "offline_ora_hypergeom",
                "nes": np.nan,
                "pvalue": pval,
                "gsea_perm_fdr": np.nan,
                "padj": np.nan,
                "overlap_count": k,
                "gene_set_size": len(gs_set),
                "leading_genes": ";".join(overlap),
            }
        )
    if rows:
        padjs = bh_fdr(pvals)
        for r, q in zip(rows, padjs, strict=True):
            r["padj"] = float(q)
    return pd.DataFrame(rows).sort_values("padj", ascending=True).reset_index(drop=True)


def _compute_sc_member_gene_directions(
    de_df: pd.DataFrame,
    *,
    gmt_path: Path | None,
    pw_df: pd.DataFrame | None,
    selected_genes: list[str] | None,
    target_celltype: str,
) -> tuple[pd.DataFrame, int]:
    """基于真实差异结果计算通路/特征基因集全部成员方向与显著反向成员数，产出 member_gene_directions.csv。"""
    cols = [
        "pathway",
        "gene",
        "effect",
        "direction",
        "p_value",
        "opposes_pathway_direction",
        "missing_rate",
    ]
    if de_df is None or de_df.empty or "gene" not in de_df.columns:
        return pd.DataFrame(columns=cols), 0

    de_lookup: dict[str, tuple[float, float]] = {}
    for _, r in de_df.iterrows():
        g = str(r["gene"])
        lfc = pd.to_numeric(r.get("log2FoldChange", np.nan), errors="coerce")
        pv = pd.to_numeric(r.get("pvalue", np.nan), errors="coerce")
        de_lookup[g.upper()] = (
            float(lfc) if pd.notna(lfc) else float("nan"),
            float(pv) if pd.notna(pv) else float("nan"),
        )
    upper_to_real = {str(g).upper(): str(g) for g in de_df["gene"].astype(str).tolist()}

    sets_with_sign: list[tuple[str, list[str], float]] = []
    if gmt_path is not None and pw_df is not None and not pw_df.empty:
        gene_sets = _parse_gmt(gmt_path)
        for _, prow in pw_df.iterrows():
            pw_name = str(prow.get("pathway", ""))
            raw_members = gene_sets.get(pw_name, [])
            if not raw_members:
                continue
            nes_val = pd.to_numeric(prow.get("nes", np.nan), errors="coerce")
            if pd.notna(nes_val) and math.isfinite(float(nes_val)) and abs(float(nes_val)) > 1e-12:
                pw_sign = 1.0 if float(nes_val) > 0.0 else -1.0
            else:
                lfcs = [
                    de_lookup[g.upper()][0]
                    for g in raw_members
                    if g.upper() in de_lookup and math.isfinite(de_lookup[g.upper()][0])
                ]
                med = float(np.median(lfcs)) if lfcs else 0.0
                pw_sign = 1.0 if med > 1e-12 else (-1.0 if med < -1e-12 else 0.0)
            sets_with_sign.append((pw_name, raw_members, pw_sign))
    elif selected_genes:
        lfcs = [
            de_lookup[g.upper()][0]
            for g in selected_genes
            if g.upper() in de_lookup and math.isfinite(de_lookup[g.upper()][0])
        ]
        med = float(np.median(lfcs)) if lfcs else 0.0
        pw_sign = 1.0 if med > 1e-12 else (-1.0 if med < -1e-12 else 0.0)
        sets_with_sign.append((f"signature:{target_celltype}", list(selected_genes), pw_sign))

    rows: list[dict[str, Any]] = []
    for pw_name, members, pw_sign in sets_with_sign:
        for g in members:
            gu = str(g).upper()
            if gu in de_lookup:
                eff, pv = de_lookup[gu]
                real_g = upper_to_real.get(gu, str(g))
                miss = 0.0 if math.isfinite(eff) else 1.0
            else:
                eff, pv = float("nan"), float("nan")
                real_g = str(g)
                miss = 1.0
            if math.isfinite(eff) and abs(eff) > 1e-12:
                direction = "positive" if eff > 0.0 else "negative"
            else:
                direction = "neutral"
            opposes = bool(pw_sign != 0.0 and math.isfinite(eff) and (eff * pw_sign < -1e-12))
            rows.append(
                {
                    "pathway": pw_name,
                    "gene": real_g,
                    "effect": round(eff, 6) if math.isfinite(eff) else np.nan,
                    "direction": direction,
                    "p_value": pv if math.isfinite(pv) else np.nan,
                    "opposes_pathway_direction": opposes,
                    "missing_rate": miss,
                }
            )

    mem_df = pd.DataFrame(rows, columns=cols)
    if mem_df.empty:
        return mem_df, 0
    n_sig_opposing = int(
        (
            mem_df["opposes_pathway_direction"].astype(bool)
            & (pd.to_numeric(mem_df["p_value"], errors="coerce").fillna(1.0) < 0.05)
        ).sum()
    )
    return mem_df, n_sig_opposing


def _run_pseudobulk_de(
    adata: ad.AnnData,
    *,
    target_celltype: str,
    patient_col: str,
    group_col: str | None,
    control_group: str | None,
    case_group: str | None,
    pair_col: str | None,
    batch_col: str | None,
    min_cells_per_patient: int,
    gmt_path: Path | None,
    seed: int,
    tables_dir: Path,
    figures_dir: Path,
    warnings_list: list[str],
    selected_genes: list[str] | None = None,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """目标亚群内按 (patient_id, group) 聚合原始整数计数，保护配对设计并自动分流 PyDESeq2 / 探索模式。"""
    generated_tables: list[str] = []
    generated_figures: list[dict[str, Any]] = []

    sub = adata[adata.obs["cell_type"].astype(str) == target_celltype]
    if sub.n_obs == 0:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_TARGET_SUBSET",
            reason=f"目标细胞类型 `{target_celltype}` 中无可用细胞。",
            suggestion="请检查 `--target-celltype` 配置后重试。",
        )

    # 若未指定分组或缺少分组列，直接退回纯描述模式
    if not group_col or group_col not in sub.obs.columns:
        return (
            {
                "pseudobulk_mode": "exploratory_only",
                "reason": "未指定组间比较分组列（`--group-col`），仅完成图谱聚类、注释与特征基因提取。",
                "n_control_patients": 0,
                "n_case_patients": 0,
                "n_unique_patients": 0,
                "n_pseudobulk_samples": 0,
                "n_paired_patients": 0,
                "batch_confounded": False,
                "paired_design_used": False,
            },
            generated_tables,
            generated_figures,
        )

    # 真实组间推断禁止自动挑前两组：传入 --group-col 时必须同时显式传互斥的 --control-group 与 --case-group
    ctrl = _clean_str(control_group)
    case = _clean_str(case_group)
    if not ctrl or not case:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="EXPLICIT_GROUPS_REQUIRED",
            reason=(
                f"指定组间比较列 `--group-col {group_col}` 时，必须同时显式传入 `--control-group` 与 `--case-group`，"
                "严禁隐式自动挑选排序前两组（防止把排在首位的 Unknown/Other 混作对照组）。"
            ),
            suggestion="请显式补充 `--control-group <对照组>` 与 `--case-group <病例组>` 参数后重试。",
            details={"group_col": group_col, "control_group": control_group, "case_group": case_group},
        )
    if ctrl == case:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="OVERLAPPING_GROUPS",
            reason=f"指定的 `--control-group`（`{ctrl}`）与 `--case-group`（`{case}`）完全相同，严禁重叠分组比较。",
            suggestion="请为 `--control-group` 与 `--case-group` 指定两个互斥的不同分组取值后重试。",
            details={"group_col": group_col, "group_value": ctrl},
        )

    # 统一清洗分组列：缺失值归为 "NA" 并去除首尾空白，计数统计与聚合匹配使用同一结果
    def _clean_group_series(series: pd.Series) -> pd.Series:
        return series.map(lambda v: "NA" if pd.isna(v) else (str(v).strip() or "NA"))

    all_group_series = _clean_group_series(adata.obs[group_col])
    sub_group_series = _clean_group_series(sub.obs[group_col])
    group_value_counts_cells = {str(k): int(v) for k, v in all_group_series.value_counts(dropna=False).items()}
    target_group_value_counts_cells = {str(k): int(v) for k, v in sub_group_series.value_counts(dropna=False).items()}
    selected_group_set = {ctrl, case}
    excluded_groups = sorted(g for g in group_value_counts_cells if g not in selected_group_set)
    excluded_cells_mask = ~all_group_series.isin(selected_group_set)
    excluded_target_cells_mask = ~sub_group_series.isin(selected_group_set)
    excluded_cells_total = int(excluded_cells_mask.sum())
    excluded_target_cells = int(excluded_target_cells_mask.sum())
    excluded_patients_total = (
        int(adata.obs.loc[excluded_cells_mask, patient_col].astype(str).nunique())
        if excluded_cells_total > 0
        else 0
    )
    if excluded_groups:
        warnings_list.append(
            f"非比较分组自动排除提醒：分组列 `{group_col}` 中存在未列入本次比较（{case} vs {ctrl}）的其他取值"
            f"（{', '.join(excluded_groups)}），已自动排除 {excluded_patients_total} 例患者 / {excluded_cells_total} 个细胞"
            f"（其中目标亚群 {excluded_target_cells} 个细胞），严禁混入对照组或病例组。"
        )

    counts_csr = sparse.csr_matrix(sub.layers["counts"], dtype=np.float64)
    _validate_raw_counts_matrix(counts_csr, 'layers["counts"]')
    genes = sub.var_names.astype(str).tolist()
    patients_arr = sub.obs[patient_col].astype(str).values
    groups_arr = sub_group_series.to_numpy(dtype=str)

    # 关键防错：按 (patient_id, group) 聚合原始整数计数，严禁把同一患者跨组的配对细胞静默混并
    pb_rows: list[np.ndarray] = []
    pb_meta_rows: list[dict[str, Any]] = []
    patients_below_min = 0
    multi_batch_patient_ids: set[str] = set()

    for pid in sorted(pd.unique(patients_arr).tolist()):
        p_mask = patients_arr == pid
        for g_val in (ctrl, case):
            pg_mask = p_mask & (groups_arr == g_val)
            n_cells = int(pg_mask.sum())
            if n_cells == 0:
                continue
            if n_cells < min_cells_per_patient:
                patients_below_min += 1
                continue
            summed = np.rint(np.asarray(counts_csr[pg_mask].sum(axis=0)).ravel()).astype(np.int64)
            pb_sample_id = f"{pid}__{g_val}"
            pb_rows.append(summed)
            m_row: dict[str, Any] = {
                "pb_sample_id": pb_sample_id,
                "patient_id": pid,
                "n_cells": n_cells,
                group_col: g_val,
            }
            if batch_col and batch_col in sub.obs.columns:
                b_series = sub.obs.loc[pg_mask, batch_col].astype(str).str.strip()
                valid_b = sorted({b for b in b_series.tolist() if b and b.lower() not in {"na", "nan", "none"}})
                if len(valid_b) > 1:
                    multi_batch_patient_ids.add(pid)
                m_row[batch_col] = str(b_series.mode().iloc[0])
                m_row["multi_batch_within_group"] = len(valid_b) > 1
            if pair_col and pair_col in sub.obs.columns:
                m_row[pair_col] = str(sub.obs.loc[pg_mask, pair_col].astype(str).mode().iloc[0])
            pb_meta_rows.append(m_row)

    if multi_batch_patient_ids:
        # 隐私保护：云端摘要 warnings 仅输出脱敏聚合计数，严禁包含任何个体 patient_id
        warnings_list.append(
            f"同患者同组跨多批次提醒：共有 {len(multi_batch_patient_ids)} 例患者在同一分组内跨越多个测序批次"
            "（已标注主批次并聚合，完整样本对应关系请查阅本地输出目录底表）。"
        )

    pb_meta = pd.DataFrame(pb_meta_rows)
    if pb_meta.empty:
        raise SingleCellError(
            exit_code=EXIT_DATA,
            error_code="NO_PATIENTS_FOR_PSEUDOBULK",
            reason=f"目标亚群 `{target_celltype}` 中没有任何患者-分组组合达到最少细胞数门槛（{min_cells_per_patient} 个细胞）。",
            suggestion="请适当调低 `--min-cells-per-patient` 或检查目标亚群注释是否准确。",
        )

    pb_counts = pd.DataFrame(pb_rows, index=pb_meta["pb_sample_id"].values, columns=genes)
    pb_meta = pb_meta.set_index("pb_sample_id")

    # 分别统计对照组与病例组的独立患者数，并计算真实去重独立患者总数与跨两组配对患者数
    n_ctrl = int(pb_meta.loc[pb_meta[group_col] == ctrl, "patient_id"].nunique())
    n_case = int(pb_meta.loc[pb_meta[group_col] == case, "patient_id"].nunique())
    n_unique_patients = int(pb_meta["patient_id"].nunique())
    paired_patient_ids = sorted(
        str(pid)
        for pid, grp_cnt in pb_meta.groupby("patient_id")[group_col].nunique().items()
        if int(grp_cnt) >= 2
    )
    n_paired_patients = len(paired_patient_ids)

    # R05：若同时存在 >=3 对跨组配对患者与单侧非配对患者（部分重叠），仅保留成对子集走配对设计，严禁混入非独立观测
    if n_paired_patients >= 3 and n_unique_patients > n_paired_patients:
        n_unpaired_dropped = n_unique_patients - n_paired_patients
        pb_meta = pb_meta.loc[pb_meta["patient_id"].isin(paired_patient_ids)].copy()
        pb_counts = pb_counts.loc[pb_meta.index].copy()
        n_ctrl = int(pb_meta.loc[pb_meta[group_col] == ctrl, "patient_id"].nunique())
        n_case = int(pb_meta.loc[pb_meta[group_col] == case, "patient_id"].nunique())
        n_unique_patients = int(pb_meta["patient_id"].nunique())
        warnings_list.append(
            f"部分配对子集筛选提醒：检测到 {n_paired_patients} 例跨组配对患者与 {n_unpaired_dropped} 例单侧非配对患者并存，"
            "为避免违背样本独立性假设，已自动仅保留成对患者子集运行配对差异分析（~ _bds_pair + _bds_group）。"
        )

    batch_confounded = _is_batch_completely_confounded(pb_meta, group_col, batch_col)

    # 在进入 PyDESeq2 之前前置评估配对设计的最终完整性，严禁跨组重复患者静默回退独立样本检验
    paired_used = False
    design_formula = "~ _bds_group"
    effective_pair_col: str | None = None
    pair_invalid_reason = ""
    if pair_col:
        if pair_col not in pb_meta.columns:
            pair_invalid_reason = f"指定的配对列 `{pair_col}` 在目标亚群元数据中不存在"
        else:
            effective_pair_col = pair_col
    elif n_paired_patients >= 3:
        # 同一患者同时存在 control 与 case 样本（>=3 对）时自动以 patient_id 作为配对因子
        effective_pair_col = "patient_id"

    if effective_pair_col is not None:
        pair_vals = pb_meta[effective_pair_col].map(_clean_str)
        has_missing_pair = bool((pair_vals == "").any())
        if has_missing_pair:
            pair_invalid_reason = f"配对列 `{effective_pair_col}` 存在缺失值，无法构造完整配对设计"
        else:
            pb_pair_groups = pb_meta.assign(_tmp_pair=pair_vals)
            pair_group_counts = pb_pair_groups.groupby("_tmp_pair")[group_col].nunique()
            per_pair_group_sizes = pb_pair_groups.groupby(["_tmp_pair", group_col]).size()
            n_complete_pairs = int((pair_group_counts == 2).sum())
            n_unique_pairs = int(pair_vals.nunique())
            all_pairs_complete = bool((pair_group_counts == 2).all()) and bool((per_pair_group_sizes == 1).all())
            if all_pairs_complete and n_complete_pairs >= 3 and (len(pb_meta) - n_unique_pairs - 1) >= 2:
                design_formula = "~ _bds_pair + _bds_group"
                paired_used = True
            else:
                pair_invalid_reason = (
                    f"配对列 `{effective_pair_col}` 未满足完整跨组配对要求"
                    f"（完整跨组配对数 {n_complete_pairs} 对，需 >= 3 对且每对精确横跨对照组与病例组）"
                )

    # 判断是否需要自动降级为 exploratory_only
    degrade_reasons: list[str] = []
    if 0 < n_paired_patients < 3:
        overlap_msg = (
            f"目标亚群 `{target_celltype}` 中存在 {n_paired_patients} 例跨组重复患者，配对数不足 3 对，"
            "既不能按独立样本检验也不满足配对 PyDESeq2 最少 3 对前提"
        )
        degrade_reasons.append(overlap_msg)
        warnings_list.append(f"跨组重复患者降级提醒：{overlap_msg}，已自动降级为 exploratory_only 且不输出正式 P 值。")
    elif n_paired_patients > 0 and not paired_used:
        # P0-1 最终门禁：只要存在跨组重复患者且配对设计未真正生效，严禁回退 ~ _bds_group 独立样本 PyDESeq2
        fallback_block_msg = (
            f"目标亚群 `{target_celltype}` 存在 {n_paired_patients} 例跨组重复患者，"
            f"但配对设计未能生效（{pair_invalid_reason or '配对条件不完整'}），严禁回退为独立样本检验"
        )
        degrade_reasons.append(fallback_block_msg)
        warnings_list.append(f"配对完整性门禁降级提醒：{fallback_block_msg}，已降级为 exploratory_only 且不输出正式 P 值。")
    if n_ctrl < 3 or n_case < 3:
        degrade_reasons.append(
            f"目标亚群 `{target_celltype}` 内达标独立患者数不足（{ctrl} 组 {n_ctrl} 例，{case} 组 {n_case} 例，均需 >= 3 例）"
        )
    if batch_confounded:
        degrade_reasons.append(
            f"分组 `{group_col}` 与批次 `{batch_col}` 完全重合，无法区分真实生物学差异与批次效应"
        )

    if degrade_reasons:
        # 探索描述模式（退出码 0，严禁产出 pseudobulk_de.csv，pvalue/padj 强制 NaN）
        lib_sizes = np.maximum(pb_counts.sum(axis=1).values.astype(np.float64), 1.0)
        log_cpm = np.log2((pb_counts.values / lib_sizes[:, None]) * 1e6 + 1.0)
        ctrl_mask = (pb_meta[group_col] == ctrl).values
        case_mask = (pb_meta[group_col] == case).values
        mean_ctrl = log_cpm[ctrl_mask].mean(axis=0) if ctrl_mask.any() else np.full(len(genes), np.nan)
        mean_case = log_cpm[case_mask].mean(axis=0) if case_mask.any() else np.full(len(genes), np.nan)
        trend_lfc = mean_case - mean_ctrl

        exp_df = pd.DataFrame(
            {
                "gene": genes,
                "mean_control_log2cpm": np.round(mean_ctrl, 4),
                "mean_case_log2cpm": np.round(mean_case, 4),
                "log2_fold_change_trend": np.round(trend_lfc, 4),
                "pvalue": np.nan,
                "padj": np.nan,
                "note": "exploratory_only_no_group_pvalues",
            }
        ).sort_values(by="log2_fold_change_trend", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

        exp_csv = tables_dir / "pseudobulk_exploratory.csv"
        _write_csv(exp_csv, exp_df)
        generated_tables.append("tables/pseudobulk_exploratory.csv")

        # 绘制探索性趋势图（明确标示无组间 P 值）
        fig_info = _plot_exploratory_trend(exp_df, target_celltype, ctrl, case, figures_dir)
        generated_figures.append(fig_info)

        return (
            {
                "pseudobulk_mode": "exploratory_only",
                "reason": "；".join(degrade_reasons) + "。已自动切换为探索描述模式，仅输出表达趋势与图谱，不输出组间 P 值或 FDR。",
                "n_control_patients": n_ctrl,
                "n_case_patients": n_case,
                "n_unique_patients": n_unique_patients,
                "n_pseudobulk_samples": int(len(pb_meta)),
                "n_paired_patients": n_paired_patients,
                "patients_below_min_cells": patients_below_min,
                "batch_confounded": batch_confounded,
                "paired_design_used": False,
                "n_genes_tested": int(len(exp_df)),
                "group_value_counts": group_value_counts_cells,
                "target_group_value_counts": target_group_value_counts_cells,
                "excluded_groups": excluded_groups,
                "excluded_cells_other_groups": excluded_cells_total,
                "excluded_target_cells_other_groups": excluded_target_cells,
                "excluded_patients_other_groups": excluded_patients_total,
            },
            generated_tables,
            generated_figures,
        )

    # 正式患者级 PyDESeq2 差异分析
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    keep_genes = (pb_counts.sum(axis=0) >= 5) & ((pb_counts > 0).sum(axis=0) >= 2)
    counts_for_de = pb_counts.loc[:, keep_genes].copy()
    if counts_for_de.shape[1] < 2:
        counts_for_de = pb_counts.loc[:, pb_counts.sum(axis=0) > 0].copy()

    design_meta = pd.DataFrame(index=pb_meta.index)
    design_meta["_bds_group"] = pd.Categorical(
        pb_meta[group_col].astype(str), categories=[ctrl, case], ordered=False
    )
    if paired_used and effective_pair_col is not None:
        design_meta["_bds_pair"] = pb_meta[effective_pair_col].map(_clean_str)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            dds = DeseqDataSet(
                counts=counts_for_de,
                metadata=design_meta,
                design=design_formula,
                ref_level=["_bds_group", ctrl],
                quiet=True,
                n_cpus=1,
            )
            dds.deseq2()
        except Exception:
            dds = DeseqDataSet(
                counts=counts_for_de,
                metadata=design_meta,
                design=design_formula,
                ref_level=["_bds_group", ctrl],
                size_factors_fit_type="poscounts",
                quiet=True,
                n_cpus=1,
            )
            dds.deseq2()

        ds = DeseqStats(
            dds,
            contrast=["_bds_group", case, ctrl],
            quiet=True,
            n_cpus=1,
        )
        ds.summary()

    res_df = ds.results_df.copy()
    res_df.insert(0, "gene", res_df.index.astype(str))
    res_df = res_df.reset_index(drop=True)
    # 如有部分极低计数基因 padj 为 NaN，保留真实 NA，同时确保有效检验基因已产出 padj
    if res_df["padj"].isna().all() and res_df["pvalue"].notna().any():
        valid_p = res_df["pvalue"].notna()
        res_df.loc[valid_p, "padj"] = bh_fdr(res_df.loc[valid_p, "pvalue"].to_numpy(dtype=np.float64))

    res_df = res_df.sort_values(by=["padj", "pvalue"], ascending=[True, True], na_position="last").reset_index(drop=True)
    de_csv = tables_dir / "pseudobulk_de.csv"
    _write_csv(de_csv, res_df)
    generated_tables.append("tables/pseudobulk_de.csv")

    vol_fig = _plot_volcano(res_df, target_celltype, ctrl, case, figures_dir)
    generated_figures.append(vol_fig)

    n_sig_up = int(((res_df["padj"].fillna(1.0) < 0.05) & (res_df["log2FoldChange"].fillna(0.0) > 0.5)).sum())
    n_sig_dn = int(((res_df["padj"].fillna(1.0) < 0.05) & (res_df["log2FoldChange"].fillna(0.0) < -0.5)).sum())

    pw_summary: dict[str, Any] | None = None
    pw_df: pd.DataFrame | None = None
    if gmt_path is not None:
        pw_df = _run_offline_enrichment(res_df, gmt_path, seed=seed, warnings_list=warnings_list)
        pw_csv = tables_dir / "pathway_enrichment.csv"
        _write_csv(pw_csv, pw_df)
        generated_tables.append("tables/pathway_enrichment.csv")
        pw_summary = {
            "n_pathways_tested": int(len(pw_df)),
            "top_pathways": pw_df["pathway"].head(5).astype(str).tolist() if not pw_df.empty else [],
        }

    # 有真实差异结果时计算全部成员基因方向与显著反向成员数，产出 tables/member_gene_directions.csv 并真实回填审计值
    mem_dir_df, n_sig_opposing = _compute_sc_member_gene_directions(
        res_df,
        gmt_path=gmt_path,
        pw_df=pw_df,
        selected_genes=selected_genes,
        target_celltype=target_celltype,
    )
    mem_dir_path = tables_dir / "member_gene_directions.csv"
    _write_csv(mem_dir_path, mem_dir_df)
    member_table_written = mem_dir_path.is_file()
    generated_tables.append("tables/member_gene_directions.csv")

    if pw_df is not None and not pw_df.empty:
        pw_fig = _plot_pathway_bubble(
            pw_df,
            target_celltype,
            figures_dir,
            omitted_opposing_members=0 if member_table_written else n_sig_opposing,
            n_significant_opposing_members=n_sig_opposing,
        )
        generated_figures.append(pw_fig)

    pb_info: dict[str, Any] = {
        "pseudobulk_mode": "pydeseq2",
        "comparison": f"{case} vs {ctrl}",
        "design_formula": design_formula,
        "paired_design_used": paired_used,
        "n_control_patients": n_ctrl,
        "n_case_patients": n_case,
        "n_unique_patients": n_unique_patients,
        "n_pseudobulk_samples": int(len(pb_meta)),
        "n_paired_patients": n_paired_patients,
        "patients_below_min_cells": patients_below_min,
        "batch_confounded": False,
        "n_genes_tested": int(len(res_df)),
        "n_sig_up_padj005": n_sig_up,
        "n_sig_down_padj005": n_sig_dn,
        "top_up_genes": res_df.loc[res_df["log2FoldChange"] > 0, "gene"].head(8).astype(str).tolist(),
        "group_value_counts": group_value_counts_cells,
        "target_group_value_counts": target_group_value_counts_cells,
        "excluded_groups": excluded_groups,
        "excluded_cells_other_groups": excluded_cells_total,
        "excluded_target_cells_other_groups": excluded_target_cells,
        "excluded_patients_other_groups": excluded_patients_total,
        "member_gene_directions_summary": {
            "n_members_evaluated": int(len(mem_dir_df)),
            "n_opposing_direction": int(mem_dir_df["opposes_pathway_direction"].sum()) if not mem_dir_df.empty else 0,
            "n_significant_opposing_p005": int(n_sig_opposing),
        },
    }
    if pw_summary is not None:
        pb_info["pathway_enrichment"] = pw_summary

    return pb_info, generated_tables, generated_figures


# ---------------------------------------------------------------------------
# 统一学术风格图表绘制（300 dpi PNG + 可编辑 SVG）
# ---------------------------------------------------------------------------


def _plot_marker_dotplot(
    adata: ad.AnnData,
    markers_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    # 每个簇精选最多 3 个代表性标志基因
    chosen_genes: list[str] = []
    for _, grp in markers_df.groupby("cluster", sort=False):
        for g in grp["gene"].head(3).astype(str).tolist():
            if g not in chosen_genes:
                chosen_genes.append(g)
    chosen_genes = chosen_genes[:18]

    cell_types = sorted(adata.obs["cell_type"].astype(str).unique().tolist())
    x_csr = sparse.csr_matrix(adata.X, dtype=np.float32)
    gene_to_idx = {g: i for i, g in enumerate(adata.var_names.astype(str))}
    valid_genes = [g for g in chosen_genes if g in gene_to_idx]
    col_indices = [gene_to_idx[g] for g in valid_genes]

    mean_mat = np.zeros((len(cell_types), len(valid_genes)), dtype=np.float64)
    pct_mat = np.zeros((len(cell_types), len(valid_genes)), dtype=np.float64)
    ct_vals = adata.obs["cell_type"].astype(str).values

    for i, ct in enumerate(cell_types):
        sub_x = x_csr[ct_vals == ct][:, col_indices]
        if sub_x.shape[0] > 0:
            mean_mat[i] = np.asarray(sub_x.mean(axis=0)).ravel()
            pct_mat[i] = np.asarray((sub_x > 0).sum(axis=0)).ravel() / float(sub_x.shape[0])

    fig_w = max(7.2, 0.48 * len(valid_genes) + 2.4)
    fig_h = max(3.8, 0.72 * len(cell_types) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    xs, ys, sizes, colors = [], [], [], []
    for i in range(len(cell_types)):
        for j in range(len(valid_genes)):
            xs.append(j)
            ys.append(i)
            sizes.append(max(18.0, pct_mat[i, j] * 260.0))
            colors.append(mean_mat[i, j])

    sc = ax.scatter(xs, ys, s=sizes, c=colors, cmap="YlGnBu", edgecolors="#2C3E50", linewidths=0.5)
    ax.set_xticks(range(len(valid_genes)))
    ax.set_xticklabels(valid_genes, rotation=45, ha="right")
    ax.set_yticks(range(len(cell_types)))
    ax.set_yticklabels(cell_types)
    ax.set_title("Cluster Canonical Marker Dot Plot")
    ax.set_xlabel("Marker Genes")
    ax.set_ylabel("Annotated Cell Types")
    ax.grid(axis="both", linestyle=":", alpha=0.35)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.82)
    cbar.set_label("Mean log1p Expr")
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, "cluster_markers_dotplot", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": "cluster_markers_dotplot",
        "title": "Cluster Canonical Marker Dot Plot",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/cluster_markers.csv",
        "audit": {
            "source_data": "tables/cluster_markers.csv",
            "source_is_private": False,
            "clipped_significant_points": 0,
            "plotted_color_categories": ["Mean log1p Expr"],
            "legend_color_categories": ["Mean log1p Expr"],
            "x_axis_units": ["marker_gene"],
            "omitted_opposing_members": 0,
        },
    }


def _plot_volcano(
    de_df: pd.DataFrame,
    target_celltype: str,
    ctrl: str,
    case: str,
    figures_dir: Path,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    df = de_df.copy()
    df["lfc"] = pd.to_numeric(df["log2FoldChange"], errors="coerce").fillna(0.0)
    df["q"] = pd.to_numeric(df["padj"], errors="coerce").fillna(1.0).clip(lower=1e-300)
    df["neg_log10_q"] = -np.log10(df["q"])

    up = (df["q"] < 0.05) & (df["lfc"] > 0.5)
    dn = (df["q"] < 0.05) & (df["lfc"] < -0.5)
    ns = ~(up | dn)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.scatter(df.loc[ns, "lfc"], df.loc[ns, "neg_log10_q"], s=20, c="#95A5A6", alpha=0.65, label=f"NS (n={int(ns.sum())})")
    ax.scatter(df.loc[up, "lfc"], df.loc[up, "neg_log10_q"], s=28, c=HIGH_LOW_COLORS["high"], alpha=0.85, label=f"Up in {case} (n={int(up.sum())})")
    ax.scatter(df.loc[dn, "lfc"], df.loc[dn, "neg_log10_q"], s=28, c=HIGH_LOW_COLORS["low"], alpha=0.85, label=f"Down in {case} (n={int(dn.sum())})")

    ax.axvline(0.5, color="#7F8C8D", linestyle="--", linewidth=0.8)
    ax.axvline(-0.5, color="#7F8C8D", linestyle="--", linewidth=0.8)
    ax.axhline(-math.log10(0.05), color="#7F8C8D", linestyle="--", linewidth=0.8)

    top_label = df.loc[up | dn].sort_values("q").head(8)
    for _, row in top_label.iterrows():
        ax.annotate(
            str(row["gene"]),
            (float(row["lfc"]), float(row["neg_log10_q"])),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
            color="#1B2631",
        )

    ax.set_xlabel(f"log2 Fold Change ({case} vs {ctrl})")
    ax.set_ylabel("-log10(BH-FDR)")
    ax.set_title(f"Patient-Level Pseudobulk DE ({target_celltype})")
    ax.legend(loc="upper right")
    fig.tight_layout()

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    sig_df_sub = df.loc[up | dn]
    clipped_sig = int(
        (
            (sig_df_sub["lfc"] < xlim[0])
            | (sig_df_sub["lfc"] > xlim[1])
            | (sig_df_sub["neg_log10_q"] < ylim[0])
            | (sig_df_sub["neg_log10_q"] > ylim[1])
        ).sum()
    )

    saved = save_figure(fig, figures_dir, "pseudobulk_volcano", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    cats = ["NS", f"Up in {case}", f"Down in {case}"]
    return {
        "id": "pseudobulk_volcano",
        "title": f"Patient-Level Pseudobulk DE ({target_celltype})",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/pseudobulk_de.csv",
        "audit": {
            "source_data": "tables/pseudobulk_de.csv",
            "source_is_private": False,
            "clipped_significant_points": clipped_sig,
            "plotted_color_categories": cats,
            "legend_color_categories": cats,
            "x_axis_units": ["log2_fold_change"],
            "omitted_opposing_members": 0,
        },
    }


def _plot_exploratory_trend(
    exp_df: pd.DataFrame,
    target_celltype: str,
    ctrl: str,
    case: str,
    figures_dir: Path,
) -> dict[str, Any]:
    from matplotlib.patches import Patch

    apply_academic_style(font_size=10.0)
    top_df = exp_df.head(15).iloc[::-1]
    vals = top_df["log2_fold_change_trend"].astype(float)

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    colors = [HIGH_LOW_COLORS["high"] if v >= 0 else HIGH_LOW_COLORS["low"] for v in vals]
    ax.barh(top_df["gene"].astype(str), vals, color=colors, alpha=0.85)
    ax.axvline(0.0, color="#2C3E50", linewidth=0.9)
    ax.set_xlabel(f"log2(CPM+1) Mean Difference ({case} - {ctrl})")
    ax.set_ylabel("Top Variable Genes")
    ax.set_title(f"Exploratory Trend Only — No Group P-values ({target_celltype})")

    plotted_cats: list[str] = []
    legend_handles: list[Patch] = []
    if bool((vals >= 0).any()):
        plotted_cats.append("Positive trend")
        legend_handles.append(Patch(facecolor=HIGH_LOW_COLORS["high"], alpha=0.85, label="Positive trend"))
    if bool((vals < 0).any()):
        plotted_cats.append("Negative trend")
        legend_handles.append(Patch(facecolor=HIGH_LOW_COLORS["low"], alpha=0.85, label="Negative trend"))
    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right")
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, "pseudobulk_exploratory_trend", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": "pseudobulk_exploratory_trend",
        "title": f"Exploratory Expression Trend ({target_celltype}, No P-values)",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/pseudobulk_exploratory.csv",
        "audit": {
            "source_data": "tables/pseudobulk_exploratory.csv",
            "source_is_private": False,
            "clipped_significant_points": 0,
            "plotted_color_categories": plotted_cats,
            "legend_color_categories": plotted_cats,
            "x_axis_units": ["log2_cpm_diff"],
            "omitted_opposing_members": 0,
        },
    }


def _plot_pathway_bubble(
    pw_df: pd.DataFrame,
    target_celltype: str,
    figures_dir: Path,
    *,
    omitted_opposing_members: int = 0,
    n_significant_opposing_members: int | None = None,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    top_pw = pw_df.head(12).iloc[::-1].copy()
    is_gsea_perm = bool(
        (
            "method" in top_pw.columns
            and top_pw["method"].astype(str).str.contains("gseapy_prerank", case=False, na=False).any()
        )
        or (
            "gsea_perm_fdr" in top_pw.columns
            and pd.to_numeric(top_pw["gsea_perm_fdr"], errors="coerce").notna().any()
        )
    )
    if is_gsea_perm and "gsea_perm_fdr" in top_pw.columns:
        fdr_series = pd.to_numeric(top_pw["gsea_perm_fdr"], errors="coerce").fillna(
            pd.to_numeric(top_pw.get("padj", 1.0), errors="coerce")
        )
        fdr_axis_label = "-log10(gsea_perm_fdr)"
    else:
        fdr_series = pd.to_numeric(top_pw["padj"], errors="coerce")
        fdr_axis_label = "-log10(gsea_perm_fdr)" if is_gsea_perm else "-log10(BH-FDR)"

    top_pw["neg_log10_q"] = -np.log10(fdr_series.fillna(1.0).clip(lower=1e-20))
    nes_numeric = pd.to_numeric(top_pw["nes"], errors="coerce")

    fig, ax = plt.subplots(figsize=(7.2, max(4.0, 0.45 * len(top_pw) + 1.8)))
    # 严禁在同一 X 轴混画 NES 与 -log10(FDR)：仅当全部条目 NES 非空时用 NES，否则统一用 -log10(FDR)
    use_nes = bool(len(top_pw) > 0 and nes_numeric.notna().all())
    if use_nes:
        x_vals = nes_numeric.astype(float)
        x_label = "Normalized Enrichment Score (NES)"
        x_unit = "nes"
    else:
        x_vals = top_pw["neg_log10_q"].astype(float)
        x_label = fdr_axis_label
        x_unit = "neg_log10_fdr"

    sizes = np.clip(top_pw["overlap_count"].astype(float) * 28.0, 40.0, 320.0)
    sc = ax.scatter(x_vals, range(len(top_pw)), s=sizes, c=top_pw["neg_log10_q"], cmap="viridis", edgecolors="#1B2631", linewidths=0.6)
    ax.set_yticks(range(len(top_pw)))
    ax.set_yticklabels(top_pw["pathway"].astype(str))
    ax.axvline(0.0, color="#7F8C8D", linestyle="--", linewidth=0.8)
    ax.set_xlabel(x_label)
    ax.set_title(f"Offline Pathway Enrichment ({target_celltype})")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.82)
    cbar.set_label(fdr_axis_label)
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, "pathway_enrichment_bubble", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": "pathway_enrichment_bubble",
        "title": f"Offline Pathway Enrichment ({target_celltype})",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/pathway_enrichment.csv",
        "audit": {
            "source_data": "tables/pathway_enrichment.csv",
            "source_is_private": False,
            "clipped_significant_points": 0,
            "plotted_color_categories": [fdr_axis_label],
            "legend_color_categories": [fdr_axis_label],
            "x_axis_units": [x_unit],
            "n_significant_opposing_members": int(
                n_significant_opposing_members
                if n_significant_opposing_members is not None
                else omitted_opposing_members
            ),
            "omitted_opposing_members": int(omitted_opposing_members),
        },
    }


def _plot_cross_patient_signature(
    sig_df: pd.DataFrame,
    target_celltype: str,
    min_patient_fraction: float,
    figures_dir: Path,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    passed_df = sig_df.loc[sig_df["selected"]]
    none_passed = passed_df.empty
    top_df = sig_df.head(10).iloc[::-1] if none_passed else passed_df.head(15).iloc[::-1]
    cat_label = "Exploratory candidates" if none_passed else "Consistent signature"

    fig, ax = plt.subplots(figsize=(7.2, max(4.0, 0.36 * len(top_df) + 1.8)))
    bars = ax.barh(
        top_df["gene"].astype(str),
        top_df["median_patient_lfc"].astype(float),
        color="#95A5A6" if none_passed else ACADEMIC_PALETTE[0],
        alpha=0.88,
        label=cat_label,
    )
    for bar, frac in zip(bars, top_df["patient_up_fraction"].astype(float), strict=True):
        ax.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2.0,
            f"{frac * 100:.0f}% pts",
            va="center",
            fontsize=8,
            color="#2C3E50",
        )
    ax.set_xlabel("Median Within-Patient log2FC (Target vs Other)")
    ax.set_ylabel("Candidate Genes" if none_passed else "Consistent Signature Genes")
    if none_passed:
        plot_title = (
            f"No Gene Passed Cross-Patient Consistency "
            f"({target_celltype}, >= {min_patient_fraction * 100:.0f}% pts) — Exploratory Candidates Only"
        )
        meta_title = f"No Gene Passed Cross-Patient Consistency ({target_celltype}, Exploratory Only)"
    else:
        plot_title = f"Cross-Patient Consistent Signature ({target_celltype}, >= {min_patient_fraction * 100:.0f}% pts)"
        meta_title = f"Cross-Patient Consistent Signature ({target_celltype})"
    ax.set_title(plot_title)
    if len(top_df) > 0:
        ax.legend(loc="lower right")
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, "signature_consistency", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    cats = [cat_label] if len(top_df) > 0 else []
    return {
        "id": "signature_consistency",
        "title": meta_title,
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/signature_genes.csv",
        "audit": {
            "source_data": "tables/signature_genes.csv",
            "source_is_private": False,
            "clipped_significant_points": 0,
            "plotted_color_categories": cats,
            "legend_color_categories": cats,
            "x_axis_units": ["median_within_patient_log2fc"],
            "omitted_opposing_members": 0,
        },
    }


# ---------------------------------------------------------------------------
# run 子命令主流程
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace, raw_argv: list[str]) -> int:
    # 前置真实组间推断显式分组硬门禁：传 --group-col 时必须同时传入互斥的 --control-group 与 --case-group
    if args.group_col and _clean_str(args.group_col):
        ctrl_clean = _clean_str(args.control_group)
        case_clean = _clean_str(args.case_group)
        if not ctrl_clean or not case_clean:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="EXPLICIT_GROUPS_REQUIRED",
                reason=(
                    f"指定 `--group-col {args.group_col}` 进行组间差异比较时，必须同时显式传入 `--control-group` 与 `--case-group`，"
                    "严禁隐式自动挑选前两组。"
                ),
                suggestion="请显式补充 `--control-group <对照组>` 与 `--case-group <病例组>` 参数后重试。",
                details={"group_col": args.group_col},
            )
        if ctrl_clean == case_clean:
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="OVERLAPPING_GROUPS",
                reason=f"指定的对照组（`{ctrl_clean}`）与病例组（`{case_clean}`）完全相同，严禁重叠分组比较。",
                suggestion="请为 `--control-group` 与 `--case-group` 指定两个互斥的不同分组取值后重试。",
                details={"group_col": args.group_col, "group_value": ctrl_clean},
            )

    input_path = Path(args.input)
    meta_path = Path(args.metadata)
    out_dir = Path(args.output_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"

    # 前置安全门禁：所有输出目录与输入路径均执行逐级 lstat 拒绝 symlink
    _assert_safe_write_target(out_dir, "输出目录（--output-dir）")
    _assert_safe_write_target(tables_dir, "底表输出目录（tables）")
    _assert_safe_write_target(figures_dir, "图表输出目录（figures）")
    _assert_safe_input_path(input_path, "单细胞输入（--input）")
    _assert_safe_input_path(meta_path, "患者/样本元数据（--metadata）")

    # 前置校验输入存在（强制 ID/分组/批次/配对列按字符串读入，严禁吞掉前导零）
    meta_df = _read_table(
        meta_path,
        "患者/样本元数据",
        explicit_str_cols=[c for c in (args.patient_col, args.group_col, args.batch_col, args.pair_col) if c],
    )
    markers_dict = _load_markers_dict(Path(args.markers_file) if args.markers_file else None)
    overrides = _load_annotation_overrides(Path(args.annotation_overrides) if args.annotation_overrides else None)
    gmt_path = Path(args.gmt) if args.gmt else None
    if gmt_path is not None:
        _assert_safe_input_path(gmt_path, "离线基因集文件（--gmt）")
        if not gmt_path.is_file():
            raise SingleCellError(
                exit_code=EXIT_DATA,
                error_code="GMT_FILE_NOT_FOUND",
                reason=f"找不到离线基因集文件：{gmt_path}",
                suggestion="请核对 `--gmt` 路径是否正确后重试。",
            )

    # 1. 加载与双重去重
    adata, dedup_stats, input_hashes = _load_inputs_with_dedup(
        input_path=input_path,
        meta_df=meta_df,
        patient_col=args.patient_col,
        group_col=args.group_col,
        batch_col=args.batch_col,
        pair_col=args.pair_col,
    )
    input_hashes.append({"path": str(meta_path), "sha256": _sha256_file(meta_path)})

    warnings_list: list[str] = []
    if int(dedup_stats.get("non_gene_expression_features_filtered", 0)) > 0:
        warnings_list.append(
            f"10x 非基因表达特征过滤提醒：已自动过滤 {dedup_stats['non_gene_expression_features_filtered']} 个非 Gene Expression 特征"
            "（如 Antibody Capture / CRISPR），仅保留 Gene Expression 行进入下游表达与差异分析。"
        )
    if int(dedup_stats.get("unmatched_barcode_cells_dropped", 0)) > 0:
        warnings_list.append(
            f"未匹配条形码剔除提醒：共有 {dedup_stats['unmatched_barcode_cells_dropped']} 个细胞无法匹配到有效患者编号，"
            "已自动排除并严禁并入虚拟患者参与患者级检验。"
        )

    # 2. 稀疏自适应质控
    adata, qc_stats = _sparse_qc_filter(adata, warnings_list)

    # 3. 稀疏归一化、PCA、纯 BSD 聚类
    _sparse_normalize_log1p(adata)
    cluster_method_used, n_clusters = _cluster_cells(
        adata,
        method=args.cluster_method,
        resolution=float(args.resolution),
        seed=int(args.seed),
    )

    # 4. 标志基因计算、辅助注释（Unknown 保底）与人工覆盖
    markers_df, auto_annotations, final_annotations = _annotate_and_find_markers(
        adata, markers_dict, overrides
    )

    # 选择目标细胞类型
    if args.target_celltype:
        target_ct = args.target_celltype.strip()
        avail_cts = adata.obs["cell_type"].astype(str).unique().tolist()
        if target_ct not in avail_cts:
            ci_map = {c.lower(): c for c in avail_cts}
            if target_ct.lower() in ci_map:
                target_ct = ci_map[target_ct.lower()]
    else:
        ct_counts = adata.obs["cell_type"].astype(str).value_counts()
        non_unknown = [c for c in ct_counts.index.tolist() if c != "Unknown"]
        target_ct = non_unknown[0] if non_unknown else ct_counts.index[0]

    # 5. 跨患者一致性特征基因提取
    sig_df, selected_genes, sig_stats = _extract_cross_patient_signature(
        adata,
        target_celltype=target_ct,
        patient_col=args.patient_col,
        min_cells_per_patient=int(args.min_cells_per_patient),
        min_patient_fraction=float(args.min_patient_fraction),
        warnings_list=warnings_list,
    )

    # 6. 创建输出目录并写出基础表与图
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(tables_dir / "cluster_markers.csv", markers_df)
    _write_csv(tables_dir / "signature_genes.csv", sig_df)
    _write_json(
        out_dir / "signature_genes.json",
        {
            "schema_version": "1.0",
            "target_celltype": target_ct,
            "signature_status": sig_stats["signature_status"],
            "signature_scope": sig_stats["signature_scope"],
            "min_patient_fraction": float(args.min_patient_fraction),
            "n_patients_evaluated": sig_stats["n_patients_evaluated"],
            "n_selected_genes": len(selected_genes),
            "genes": selected_genes,
        },
    )

    all_tables = [
        "tables/scrna_attrition.csv",
        "tables/cluster_markers.csv",
        "tables/signature_genes.csv",
    ]
    sig_fig = _plot_cross_patient_signature(sig_df, target_ct, float(args.min_patient_fraction), figures_dir)
    all_figures = [
        _plot_marker_dotplot(adata, markers_df, figures_dir),
        sig_fig,
    ]

    # 7. 逐亚群患者级 Pseudobulk 差异与可选离线通路富集
    pb_info, pb_tables, pb_figures = _run_pseudobulk_de(
        adata,
        target_celltype=target_ct,
        patient_col=args.patient_col,
        group_col=args.group_col,
        control_group=args.control_group,
        case_group=args.case_group,
        pair_col=args.pair_col,
        batch_col=args.batch_col,
        min_cells_per_patient=int(args.min_cells_per_patient),
        gmt_path=gmt_path,
        seed=int(args.seed),
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        warnings_list=warnings_list,
        selected_genes=selected_genes,
    )
    if gmt_path is None and isinstance(pb_info.get("member_gene_directions_summary"), dict):
        n_sig_opp_sc = int(pb_info["member_gene_directions_summary"].get("n_significant_opposing_p005", 0))
        member_table_written = (tables_dir / "member_gene_directions.csv").is_file()
        if isinstance(sig_fig.get("audit"), dict):
            sig_fig["audit"]["n_significant_opposing_members"] = n_sig_opp_sc
            sig_fig["audit"]["omitted_opposing_members"] = (
                0 if member_table_written else n_sig_opp_sc
            )
            if member_table_written:
                sig_fig["audit"]["member_directions_table"] = "tables/member_gene_directions.csv"
    all_tables.extend(pb_tables)
    all_figures.extend(pb_figures)

    # 8. 写出完整损耗追踪表 tables/scrna_attrition.csv
    target_cells = int((adata.obs["cell_type"].astype(str) == target_ct).sum())
    attrition_rows = [
        {
            "stage": "initial_records",
            "description": "输入清单原始记录条数",
            "count": dedup_stats["initial_records"],
            "unit": "records",
        },
        {
            "stage": "initial_matrix_units",
            "description": "路径与内容 SHA-256 双重去重后独立矩阵单元数",
            "count": dedup_stats["initial_matrix_units"],
            "unit": "matrix_units",
        },
        {
            "stage": "initial_patients",
            "description": "去重后独立患者人数",
            "count": dedup_stats["initial_patients"],
            "unit": "patients",
        },
        {
            "stage": "cells_before_qc",
            "description": "质控前总细胞数",
            "count": qc_stats["cells_before_qc"],
            "unit": "cells",
        },
        {
            "stage": "cells_after_qc",
            "description": "质控后保留有效细胞数",
            "count": qc_stats["cells_after_qc"],
            "unit": "cells",
        },
        {
            "stage": "target_celltype_cells",
            "description": f"目标亚群（{target_ct}）保留细胞数",
            "count": target_cells,
            "unit": "cells",
        },
        {
            "stage": "pseudobulk_eligible_patients",
            "description": "目标亚群达标进入患者级比较的去重独立患者总数",
            "count": int(pb_info.get("n_unique_patients", 0)),
            "unit": "patients",
        },
        {
            "stage": "pseudobulk_samples",
            "description": "目标亚群按（患者×分组）聚合的 Pseudobulk 样本单元总数",
            "count": int(pb_info.get("n_pseudobulk_samples", 0)),
            "unit": "samples",
        },
    ]
    _write_csv(tables_dir / "scrna_attrition.csv", pd.DataFrame(attrition_rows))

    attrition_dict = {
        **dedup_stats,
        **qc_stats,
        "target_celltype_cells": target_cells,
        "n_control_patients": int(pb_info.get("n_control_patients", 0)),
        "n_case_patients": int(pb_info.get("n_case_patients", 0)),
        "pseudobulk_eligible_patients": int(pb_info.get("n_unique_patients", 0)),
        "pseudobulk_samples": int(pb_info.get("n_pseudobulk_samples", 0)),
    }

    celltype_counts = {
        str(k): int(v) for k, v in adata.obs["cell_type"].astype(str).value_counts().items()
    }

    params_dict = {
        "cluster_method": cluster_method_used,
        "resolution": float(args.resolution),
        "target_celltype": target_ct,
        "group_col": args.group_col,
        "control_group": args.control_group,
        "case_group": args.case_group,
        "patient_col": args.patient_col,
        "pair_col": args.pair_col,
        "batch_col": args.batch_col,
        "min_cells_per_patient": int(args.min_cells_per_patient),
        "min_patient_fraction": float(args.min_patient_fraction),
        "seed": int(args.seed),
    }

    run_meta = {
        "schema_version": "1.0",
        "run_id": f"singlecell_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "tool": "singlecell.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": int(args.seed),
        "seed": int(args.seed),
        "command_argv": ["scripts/singlecell.py", *raw_argv],
        "params": params_dict,
        "parameters": params_dict,
        "input_files": input_hashes,
        "warnings": warnings_list,
        "attrition": attrition_dict,
        "cluster_annotations": {
            "auto": auto_annotations,
            "overrides_applied": overrides,
            "final": final_annotations,
        },
        "pseudobulk": pb_info,
        "tables": all_tables,
        "figures": all_figures,
    }
    _write_json(out_dir / "run_meta.json", run_meta)

    agent_summary = {
        "ok": True,
        "schema_version": "1.0",
        "tool": "singlecell.py",
        "dedup_and_attrition": attrition_dict,
        "non_gene_expression_features_filtered": int(dedup_stats.get("non_gene_expression_features_filtered", 0)),
        "unmatched_barcode_cells_dropped": int(dedup_stats.get("unmatched_barcode_cells_dropped", 0)),
        "warnings": warnings_list,
        "cluster_method": cluster_method_used,
        "n_clusters": n_clusters,
        "cell_type_counts": celltype_counts,
        "unknown_clusters_present": "Unknown" in celltype_counts,
        "overrides_applied": overrides,
        "target_celltype": target_ct,
        "signature_status": sig_stats["signature_status"],
        "signature_scope": sig_stats["signature_scope"],
        "signature": {
            **sig_stats,
            "top_genes": selected_genes[:20],
        },
        "pseudobulk": pb_info,
        "outputs": {
            "run_meta": str(out_dir / "run_meta.json"),
            "signature_genes_json": str(out_dir / "signature_genes.json"),
            "tables": all_tables,
            "figures": [f["png"] for f in all_figures],
        },
    }
    _write_json(out_dir / "scrna_agent_summary.json", agent_summary)

    plain = (
        f"单细胞分析完成：去重后纳入 {dedup_stats['initial_matrix_units']} 份矩阵 / "
        f"{dedup_stats['initial_patients']} 例独立患者，质控保留 {qc_stats['cells_after_qc']} 个细胞，"
        f"目标亚群 `{target_ct}` 提取跨患者一致特征基因 {len(selected_genes)} 个，"
        f"患者级差异模式：{pb_info['pseudobulk_mode']}。"
    )
    return _emit_success(agent_summary, bool(args.json), plain)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_parser() -> FriendlyArgumentParser:
    parser = FriendlyArgumentParser(
        prog="singlecell.py",
        description="bio-discovery-suite 低内存单细胞分析、跨患者一致性特征提取与逐亚群患者级差异工具。",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="执行单细胞质控、稀疏聚类、注释、特征提取与患者级 Pseudobulk 差异")
    p_run.add_argument("--input", required=True, help="单细胞输入（.h5ad、10x 目录或 manifest_samples.csv）")
    p_run.add_argument("--metadata", required=True, help="患者/样本临床与分组元数据表（CSV/TSV/XLSX）")
    p_run.add_argument("--output-dir", required=True, help="分析结果输出目录")
    p_run.add_argument("--cluster-method", default="louvain", choices=["louvain", "leiden"], help="聚类算法（默认纯 BSD louvain）")
    p_run.add_argument("--resolution", type=float, default=0.8, help="聚类分辨率（默认 0.8）")
    p_run.add_argument("--markers-file", default=None, help="自定义经典标志基因文件（JSON/CSV）")
    p_run.add_argument("--annotation-overrides", default=None, help="人工注释覆盖表（CSV/XLSX）")
    p_run.add_argument("--target-celltype", default=None, help="目标研究细胞类型名称")
    p_run.add_argument("--group-col", default=None, help="组间比较分组列名")
    p_run.add_argument("--control-group", default=None, help="对照组名称")
    p_run.add_argument("--case-group", default=None, help="实验/病例组名称")
    p_run.add_argument("--patient-col", default="patient_id", help="独立患者编号列名（默认 patient_id）")
    p_run.add_argument("--pair-col", default=None, help="同患者配对列名（可选）")
    p_run.add_argument("--batch-col", default=None, help="测序批次/研究来源列名（用于检测完全重合）")
    p_run.add_argument("--gmt", default=None, help="本地离线通路基因集 .gmt 文件路径")
    p_run.add_argument("--min-cells-per-patient", type=int, default=10, help="目标亚群每位患者最少细胞数（默认 10）")
    p_run.add_argument("--min-patient-fraction", type=float, default=0.6, help="跨患者一致性最低同向上调比例（默认 0.6）")
    p_run.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    p_run.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出至 stdout")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = "--json" in raw_argv
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
        wants_json = bool(getattr(args, "json", wants_json))
        if args.subcommand == "run":
            return cmd_run(args, raw_argv)
        raise SingleCellError(
            exit_code=EXIT_ARG,
            error_code="UNKNOWN_SUBCOMMAND",
            reason=f"未知子命令：{args.subcommand}",
            suggestion="请使用 `run` 子命令执行单细胞分析。",
        )
    except SingleCellError as exc:
        return _emit_error(exc, wants_json)
    except PlottingError as exc:
        err = SingleCellError(
            exit_code=exc.exit_code,
            error_code=exc.error_code,
            reason=exc.reason,
            suggestion=exc.suggestion,
            details=exc.details,
        )
        return _emit_error(err, wants_json)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_OK
    except Exception as exc:
        err = SingleCellError(
            exit_code=EXIT_INTERNAL,
            error_code="INTERNAL_ERROR",
            reason=f"单细胞分析过程中发生未预期内部错误：{type(exc).__name__}: {exc}",
            suggestion="请检查输入矩阵维度、元数据格式及磁盘权限后重试。",
            details={"exception_type": type(exc).__name__},
        )
        return _emit_error(err, wants_json)


if __name__ == "__main__":
    sys.exit(main())
