#!/usr/bin/env python3
"""bio-discovery-suite 跨平台独立队列验证评分与三类临床结局回归工具。

严格遵循 `.devflow/INTERFACE.md` §6.1 与 §6.4 对外契约：
- 统一 5 档退出码（0 / 2 / 20 / 40 / 50）、双段式中文大白话报错与全产物脱敏；
- 支持 CSV/TSV/Parquet 或 GDC 多样本 STAR-Counts TSV 目录，支持 `--gene-map` 跨平台映射与
  Ensembl 版本号自动剥离；
- 严格基因覆盖率双门槛（<50% 预警，<--min-coverage 默认 30% 或 <--min-matched-genes 默认 5 直接阻断返回 20）；
- 防同患者多病程混并（未传 `--stage-col` + `--baseline-stage` 筛选直接拦截返回 20）；
  支持 `--exclude-baseline-event-col` 剔除初诊已发生事件病例并在损耗中记录；
- 严禁遍历基因或穷举最佳切点，按真实临床终点严格分治：
  1) `time_to_event`：允许全事件无删失，连续单因素 Cox（HR/95% CI/BH-FDR/Schoenfeld PH）+
     预设分位 KM 图 + EPV >= 10 多因素自动降级；
  2) `binary`：连续逻辑回归（OR/95% CI/BH-FDR/ROC-AUC）+ 分组分布/ROC 图 + 少数类 EPV >= 10 降级，
     严禁借用总生存时间跑 Cox 或输出 HR；
  3) `continuous`：Spearman 秩相关 + 线性回归 OLS（Beta/95% CI/BH-FDR）+ 散点回归图；
- 摘要必含非空中文 `interpretation_caveat` 因果边界声明。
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# 复用同目录 plotting.py 的统一学术风格、300 dpi+SVG 出图与脱敏辅助，以及 _stats_core 纯 numpy+scipy 统计核
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _stats_core import (  # noqa: E402
    approx_partial_spearman,
    bh_fdr,
    compute_design_collinearity,
    family_bh_fdr,
    fit_logistic_analytic,
    fit_ols_with_hc3,
    ols_prediction_band,
    roc_auc_and_curve,
)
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
                raise ValidationError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_FILE_NOT_FOUND",
                    reason=f"找不到所需的{label}文件或目录：{path.name}",
                    suggestion=f"请核对{label}路径是否正确且目标存在后重试。",
                    details={"label": label},
                ) from exc
            return
        if stat.S_ISLNK(st.st_mode):
            raise ValidationError(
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
# 常量与固定因果边界声明
# ---------------------------------------------------------------------------

MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "unknown", "missing", "not reported", "--", "-"}
)

HTSEQ_STAT_PREFIX = "__"
GDC_STAT_ROWS: frozenset[str] = frozenset(
    {"N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"}
)


def _is_stat_summary_row(series: pd.Series) -> pd.Series:
    """精确识别 GDC 4 项统计杂行与 HTSeq `__*` 汇总行，绝不误杀 `N_` 开头合法基因。"""
    s = series.astype(str).str.strip()
    return s.isin(GDC_STAT_ROWS) | s.str.startswith(HTSEQ_STAT_PREFIX)

ENSEMBL_VERSION_RE = re.compile(r"^(ENS[A-Z]*\d+)\.\d+$", re.IGNORECASE)

# 内置高危人类双义基因别名对（即使目标符号在矩阵中缺失，亦严禁将独立官方符号静默映射合并）
AMBIGUOUS_HUMAN_ALIAS_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("PRG3", "AIFM2"),
        ("PRG3", "FSP1"),
        ("COX2", "PTGS2"),
        ("COX1", "PTGS1"),
        ("MT-CO2", "PTGS2"),
        ("MT-CO1", "PTGS1"),
        ("FSP1", "S100A4"),
        ("FSP1", "AIFM2"),
    }
)

# 合法技术探针 / 平台编号识别（芯片探针、Ensembl、RefSeq、Agilent、纯数字 Entrez ID 等）
TECH_ID_RE = re.compile(
    r"^(?:"
    r"ILMN_\d+"
    r"|ENS[A-Z]*\d+(?:\.\d+)?"
    r"|NM_\d+(?:\.\d+)?|NR_\d+(?:\.\d+)?|XM_\d+(?:\.\d+)?|XR_\d+(?:\.\d+)?"
    r"|A_\d+_P\d+"
    r"|PROBE[_-]?\w+"
    r"|P_[A-Za-z0-9_]+"
    r"|\d+"
    r"|.+(?:_[asx])?_at$"
    r")$",
    re.IGNORECASE,
)


def _import_lifelines() -> tuple[Any, Any, Any, Any, Any, Any]:
    """仅在 time_to_event 终点时延迟导入 lifelines，缺失时返回退出码 2（OPTIONAL_DEPENDENCY_MISSING）。"""
    try:
        from lifelines import CoxPHFitter, KaplanMeierFitter
        from lifelines.statistics import (
            TimeTransformers,
            logrank_test,
            multivariate_logrank_test,
            proportional_hazard_test,
        )
    except (ModuleNotFoundError, ImportError) as exc:
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="OPTIONAL_DEPENDENCY_MISSING",
            reason=(
                "运行时间-事件生存分析（`--endpoint-type time_to_event`）需要可选依赖包 `lifelines`，"
                "但当前运行环境尚未安装该包。"
            ),
            suggestion=(
                "请在当前 Python 环境中运行 `pip install lifelines` 安装生存分析依赖后重试；"
                "若分析二分类或连续临床终点，可直接改用 `--endpoint-type binary` 或 `continuous`。"
            ),
            details={"missing_package": "lifelines", "endpoint_type": "time_to_event"},
        ) from exc
    return (
        CoxPHFitter,
        KaplanMeierFitter,
        logrank_test,
        multivariate_logrank_test,
        proportional_hazard_test,
        TimeTransformers,
    )

STAGE_COL_CANDIDATES: tuple[str, ...] = (
    "stage",
    "disease_stage",
    "sample_type",
    "tissue_type",
    "tumor_stage",
    "lesion_type",
    "timepoint",
    "visit",
)

POSITIVE_TOKENS: frozenset[str] = frozenset(
    {"1", "1.0", "true", "yes", "y", "dead", "deceased", "event", "metastasis", "metastatic", "positive", "present", "是", "阳性"}
)
NEGATIVE_TOKENS: frozenset[str] = frozenset(
    {"0", "0.0", "false", "no", "n", "alive", "living", "censored", "none", "negative", "absent", "否", "阴性"}
)

INTERPRETATION_CAVEAT = (
    "方法学解释边界：组织水平 Bulk 表达特征评分升高仅反映该基因程序在整体组织中的相对表达增强，"
    "不能直接证明对应细胞亚群绝对数量增加，也不能直接确立因果机制；"
    "请结合细胞来源定位与独立实验证据综合评估。"
)


# ---------------------------------------------------------------------------
# 异常与双段式中文报错
# ---------------------------------------------------------------------------


class ValidationError(Exception):
    """带退出码与双段式大白话说明的验证分析异常。"""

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


def _emit_error(err: ValidationError, as_json: bool) -> int:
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
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="INVALID_ARGUMENTS",
            reason=f"命令行参数不完整或格式有误：{message}",
            suggestion="请运行 `python scripts/validation.py run --help` 检查必填参数后重试。",
            details={"parser_message": message},
        )


# ---------------------------------------------------------------------------
# 通用读取、哈希与落盘辅助
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_path(path: Path) -> str:
    _assert_safe_input_path(path, f"输入路径（{path.name}）")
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
                raise ValidationError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_SYMLINK_FORBIDDEN",
                    reason=f"安全门禁拦截了目录 `{path.name}` 中的符号链接子项 `{entry.name}`。",
                    suggestion="请移除目录中的符号链接文件或子目录后重试。",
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
    return ""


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


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in MISSING_TOKENS else s


def _strip_ensembl_version(gene_id: str) -> str:
    m = ENSEMBL_VERSION_RE.match(gene_id.strip())
    return m.group(1) if m else gene_id.strip()


def _detect_col(df: pd.DataFrame, explicit: str | None, candidates: tuple[str, ...]) -> str | None:
    if explicit:
        if explicit in df.columns:
            return explicit
        lower_map = {c.lower(): c for c in df.columns}
        if explicit.lower() in lower_map:
            return lower_map[explicit.lower()]
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="MISSING_METADATA_COLUMN",
            reason=f"临床元数据中找不到指定列 `{explicit}`（现有列：{', '.join(df.columns)}）。",
            suggestion="请核对列名拼写是否与临床表格一致后重试。",
            details={"requested_col": explicit},
        )
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _read_metadata(path: Path, *, explicit_str_cols: list[str] | None = None) -> pd.DataFrame:
    _assert_safe_input_path(path, "临床元数据")
    if not path.is_file():
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="METADATA_NOT_FOUND",
            reason=f"找不到临床元数据文件：{path}",
            suggestion="请确认 `--metadata` 路径正确且文件存在后重试。",
        )
    str_col_targets = {
        "sample_id",
        "sample",
        "barcode",
        "geo_accession",
        "file_name",
        "filename",
        "patient_id",
        "case_id",
        "submitter_id",
        "patient",
        "cohort_id",
        *STAGE_COL_CANDIDATES,
    }
    for c in explicit_str_cols or []:
        if c and c.strip():
            str_col_targets.add(c.strip().lower())

    ext = path.suffix.lower()
    try:
        if ext in {".xlsx", ".xls"}:
            header_df = pd.read_excel(path, nrows=0)
            dtype_map = {col: str for col in header_df.columns if str(col).strip().lower() in str_col_targets}
            return pd.read_excel(path, dtype=dtype_map or None)
        sep = "\t" if ext in {".tsv", ".tab"} else None
        if sep is None:
            with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
                first_line = fh.readline()
            sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
        header_df = pd.read_csv(path, sep=sep, nrows=0, encoding="utf-8-sig")
        dtype_map = {col: str for col in header_df.columns if str(col).strip().lower() in str_col_targets}
        return pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=dtype_map or None)
    except Exception as exc:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="METADATA_READ_FAILED",
            reason=f"读取临床元数据 {path.name} 失败：{exc}",
            suggestion="请检查文件格式是否为标准 CSV/TSV/XLSX 且未损坏。",
        ) from exc


def _load_signature_genes(sig_path: Path) -> list[str]:
    _assert_safe_input_path(sig_path, "特征基因")
    if not sig_path.is_file():
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="SIGNATURE_NOT_FOUND",
            reason=f"找不到特征基因文件：{sig_path}",
            suggestion="请确认 `--signature` 路径正确（支持 JSON/CSV/TSV/TXT）。",
        )
    ext = sig_path.suffix.lower()
    genes: list[str] = []
    try:
        if ext == ".json":
            payload = json.loads(sig_path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                raw_list = payload
            elif isinstance(payload, dict):
                raw_list = None
                for key in ("genes", "signature_genes", "selected_genes", "markers"):
                    if isinstance(payload.get(key), list):
                        raw_list = payload[key]
                        break
                if raw_list is None:
                    raise ValueError("JSON 字典中缺少 genes / signature_genes 列表字段")
            else:
                raise ValueError("JSON 顶层须为列表或字典")
            for item in raw_list:
                if isinstance(item, dict):
                    g = _clean_str(item.get("gene") or item.get("symbol"))
                else:
                    g = _clean_str(item)
                if g:
                    genes.append(g)
        elif ext in {".csv", ".tsv", ".tab"}:
            sep = "\t" if ext in {".tsv", ".tab"} else ","
            df = pd.read_csv(sig_path, sep=sep, encoding="utf-8-sig")
            sel_col = next((c for c in df.columns if str(c).strip().lower() == "selected"), None)
            if sel_col is not None:
                sel = df[sel_col].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
                if not sel.any():
                    raise ValidationError(
                        exit_code=EXIT_DATA,
                        error_code="NO_SELECTED_SIGNATURE_GENES",
                        reason=(
                            f"特征基因表 {sig_path.name} 包含 `{sel_col}` 筛选列，但所有基因均为未选中（False），"
                            "没有任何通过上游一致性门槛的特征基因，严禁静默把未选中基因送入验证。"
                        ),
                        suggestion="请返回单细胞发现阶段检查跨患者一致性结果，确认是否有可靠特征基因后再启动独立验证（若确实无可靠特征，应诚实中止）。",
                        details={"n_rows": int(len(df)), "n_selected": 0},
                    )
                df = df.loc[sel]
            g_col = next((c for c in ("gene", "symbol", "gene_symbol", "feature") if c in df.columns), df.columns[0])
            genes = [_clean_str(x) for x in df[g_col].tolist() if _clean_str(x)]
        else:
            for line in sig_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                t = line.strip()
                if t and not t.startswith("#"):
                    genes.append(t.split()[0])
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INVALID_SIGNATURE_FILE",
            reason=f"无法解析特征基因文件 {sig_path.name}：{exc}",
            suggestion="请提供合法的 `signature_genes.json`、CSV（含 gene 列）或每行一个基因的 TXT 文件。",
        ) from exc

    deduped = list(dict.fromkeys(genes))
    if not deduped:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_SIGNATURE",
            reason=f"特征基因文件 {sig_path.name} 中没有任何有效基因。",
            suggestion="请确认特征基因列表非空后重新运行验证。",
        )
    return deduped


# ---------------------------------------------------------------------------
# Bulk 表达矩阵读取（含 GDC STAR-Counts 目录与 --gene-map 映射）
# ---------------------------------------------------------------------------


def _parse_single_gdc_star_file(tsv_path: Path, norm_col: str) -> tuple[pd.Series, int]:
    opener = gzip.open if tsv_path.suffix.lower() == ".gz" else open
    data_lines: list[str] = []
    with opener(tsv_path, "rt", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            data_lines.append(line)
    if len(data_lines) < 2:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INVALID_GDC_TSV",
            reason=f"GDC STAR-Counts 文件 {tsv_path.name} 内容为空或缺少表头。",
            suggestion="请确认 GDC 文件下载完整后重试。",
        )
    df = pd.read_csv(io.StringIO("".join(data_lines)), sep="\t", dtype=str)
    if norm_col not in df.columns:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="MISSING_GDC_NORM_COL",
            reason=f"GDC 文件 {tsv_path.name} 中不存在指定标准化列 `{norm_col}`（可用列：{', '.join(df.columns)}）。",
            suggestion="请通过 `--norm-col` 指定真实存在的表达列（如 `tpm_unstranded` 或 `fpkm_unstranded`）。",
        )
    id_col = "gene_id" if "gene_id" in df.columns else df.columns[0]
    mask_stat = _is_stat_summary_row(df[id_col])
    skipped = int(mask_stat.sum())
    df_g = df.loc[~mask_stat].copy()

    if "gene_name" in df_g.columns:
        keys = df_g["gene_name"].fillna("").astype(str).str.strip()
        fallback = df_g[id_col].astype(str).str.strip()
        keys = keys.where(keys != "", fallback)
    else:
        keys = df_g[id_col].astype(str).str.strip()

    vals = pd.to_numeric(df_g[norm_col], errors="coerce")
    ser = pd.Series(vals.values, index=keys.values)
    if ser.index.duplicated().any():
        ser = ser.groupby(level=0).mean()
    return ser, skipped


def _load_bulk_matrix(
    matrix_path: Path,
    meta_df: pd.DataFrame,
    sample_col: str,
    norm_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    _assert_safe_input_path(matrix_path, "表达矩阵")

    if matrix_path.is_dir():
        tsv_files: list[Path] = []
        for p in sorted(matrix_path.iterdir()):
            if p.name.startswith("."):
                continue
            if p.is_symlink() or stat.S_ISLNK(os.lstat(p).st_mode):
                raise ValidationError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_SYMLINK_FORBIDDEN",
                    reason=f"安全门禁拦截了 GDC 表达矩阵目录 `{matrix_path.name}` 中的符号链接文件 `{p.name}`。",
                    suggestion="请移除目录内的符号链接，改用真实常规 TSV 文件后重试。",
                    details={"dir": matrix_path.name, "symlink_file": p.name},
                )
            if p.is_file() and p.suffix.lower() in {".tsv", ".txt", ".gz"}:
                tsv_files.append(p)
        if not tsv_files:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_GDC_DIR",
                reason=f"目录 {matrix_path.name} 中未发现任何 STAR-Counts TSV 文件。",
                suggestion="请确认 GDC 多样本 TSV 文件已放入该目录中。",
            )
        fname_to_sid: dict[str, str] = {}
        file_col = _detect_col(meta_df, None, ("file_name", "filename", "matrix_file", "tsv_file"))
        if file_col:
            for _, row in meta_df.iterrows():
                fn = _clean_str(row.get(file_col))
                sid = _clean_str(row.get(sample_col))
                if fn and sid:
                    fname_to_sid[Path(fn).name] = sid

        known_sids = set(meta_df[sample_col].astype(str).str.strip().tolist())
        series_map: dict[str, pd.Series] = {}
        total_skipped = 0
        for fp in tsv_files:
            sid = fname_to_sid.get(fp.name)
            if not sid:
                for cand in sorted(known_sids, key=len, reverse=True):
                    if fp.name.startswith(cand):
                        sid = cand
                        break
            if not sid:
                sid = fp.name.split(".")[0]
            ser, n_skip = _parse_single_gdc_star_file(fp, norm_col)
            series_map[sid] = ser
            total_skipped += n_skip
        merged = pd.DataFrame(series_map)
        return merged, {
            "input_mode": "gdc_star_counts_dir",
            "n_source_files": len(tsv_files),
            "norm_col": norm_col,
            "skipped_stat_rows": total_skipped,
        }

    ext = matrix_path.suffix.lower()
    try:
        if ext == ".parquet":
            df = pd.read_parquet(matrix_path)
            if not isinstance(df.index, pd.RangeIndex):
                mat = df.copy()
            else:
                mat = df.set_index(df.columns[0])
        else:
            sep = "\t" if ext in {".tsv", ".tab"} else None
            if sep is None:
                opener = gzip.open if ext == ".gz" else open
                with opener(matrix_path, "rt", encoding="utf-8-sig", errors="replace") as fh:
                    first = next((ln for ln in fh if ln.strip() and not ln.startswith("#")), "")
                sep = "\t" if first.count("\t") > first.count(",") else ","
            df = pd.read_csv(matrix_path, sep=sep, comment="#", encoding="utf-8-sig")
            gene_col = df.columns[0]
            df = df.loc[~_is_stat_summary_row(df[gene_col])].copy()
            mat = df.set_index(gene_col)
    except Exception as exc:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="MATRIX_READ_FAILED",
            reason=f"读取表达矩阵 {matrix_path.name} 失败：{exc}",
            suggestion="请确认矩阵为标准 CSV/TSV/Parquet 文件（首列为基因或探针，其余列为样本表达值）。",
        ) from exc

    if mat.empty or mat.shape[1] < 2:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="MALFORMED_MATRIX",
            reason=f"表达矩阵 {matrix_path.name} 维度异常（{mat.shape[0]} 基因 × {mat.shape[1]} 样本）。",
            suggestion="请检查文件分隔符及首列基因名格式后重试。",
        )

    for c in mat.columns:
        mat[c] = pd.to_numeric(mat[c], errors="coerce")
    return mat, {"input_mode": "single_matrix_file", "n_source_files": 1}


def _apply_gene_map_and_normalize_index(
    mat: pd.DataFrame,
    gene_map_path: Path | None,
    warnings_list: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, dict[str, Any]], dict[str, set[str]]]:
    """剥离 Ensembl 版本号并安全应用 --gene-map（阻断一对多冲突、高危双义别名与目标已存在别名污染）。"""
    raw_ids = [str(g).strip() for g in mat.index]
    stripped_ids = [_strip_ensembl_version(g) for g in raw_ids]
    n_stripped = sum(1 for a, b in zip(raw_ids, stripped_ids, strict=True) if a != b)

    orig_matrix_upper = {s.upper() for s in stripped_ids}
    audit_rows: list[dict[str, Any]] = []
    blocked_by_target: dict[str, set[str]] = {}
    row_used_fallback: list[bool] = [False] * len(raw_ids)
    mapped_ids = list(stripped_ids)
    n_mapped_by_table = 0
    n_ambiguous_blocked = 0
    n_target_present_skipped = 0

    if gene_map_path is not None:
        _assert_safe_input_path(gene_map_path, "跨平台基因映射表")
        if not gene_map_path.is_file():
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="GENE_MAP_NOT_FOUND",
                reason=f"找不到跨平台基因映射表：{gene_map_path}",
                suggestion="请检查 `--gene-map` 路径是否正确后重试。",
            )
        sep = "\t" if gene_map_path.suffix.lower() in {".tsv", ".tab"} else ","
        gm_df = pd.read_csv(gene_map_path, sep=sep, encoding="utf-8-sig")
        if gm_df.shape[1] < 2:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="INVALID_GENE_MAP",
                reason=f"基因映射表 {gene_map_path.name} 至少需要两列（原探针/Ensembl ID 与标准基因名）。",
                suggestion="请确认 `--gene-map` 包含源 ID 列与目标基因符号列后重试。",
            )
        col_lookup = {c.lower(): c for c in gm_df.columns}
        src_col = next(
            (
                col_lookup[c]
                for c in (
                    "source_id",
                    "probe",
                    "probe_id",
                    "ensembl",
                    "ensembl_id",
                    "source",
                    "from",
                    "id",
                )
                if c in col_lookup
            ),
            gm_df.columns[0],
        )
        remaining_cols = [c for c in gm_df.columns if c != src_col]
        rem_lookup = {c.lower(): c for c in remaining_cols}
        dst_col = next(
            (
                rem_lookup[c]
                for c in ("gene_symbol", "symbol", "gene", "hgnc_symbol", "target", "to")
                if c in rem_lookup
            ),
            remaining_cols[0],
        )

        # 1) 严格检测一对多冲突（同一源 ID 映射到多个不同目标基因符号 -> 直接拦截返回 20）
        targets_by_norm_src: dict[str, set[str]] = {}
        raw_src_label: dict[str, str] = {}
        lookup: dict[str, str] = {}
        for _, row in gm_df.iterrows():
            s = _clean_str(row.get(src_col))
            t = _clean_str(row.get(dst_col))
            if not s or not t:
                continue
            s_strip = _strip_ensembl_version(s)
            norm_key = s_strip.upper()
            targets_by_norm_src.setdefault(norm_key, set()).add(t.upper())
            raw_src_label.setdefault(norm_key, s)
            lookup[s] = t
            lookup[s_strip] = t
            lookup[s.upper()] = t
            lookup[norm_key] = t

        conflict_keys = sorted(k for k, tgts in targets_by_norm_src.items() if len(tgts) > 1)
        if conflict_keys:
            examples = [
                f"{raw_src_label[k]} -> {'/'.join(sorted(targets_by_norm_src[k]))}"
                for k in conflict_keys[:5]
            ]
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="AMBIGUOUS_GENE_MAP",
                reason=(
                    f"跨平台基因映射表 `{gene_map_path.name}` 存在 {len(conflict_keys)} 个一对多冲突源 ID"
                    f"（例如：{'; '.join(examples)}），严禁静默覆盖或取最后一行。"
                ),
                suggestion="请清理 `--gene-map` 中的一对多歧义条目，确保每个探针或源 ID 仅映射到唯一官方基因符号后重试。",
                details={"n_conflicted_sources": len(conflict_keys), "examples": examples},
            )

        # 2) 按原矩阵逐行安全应用映射：阻断高危双义别名与目标已存在时的普通符号别名污染
        new_ids: list[str] = []
        for idx_i, (orig, stripped) in enumerate(zip(raw_ids, stripped_ids, strict=True)):
            hit = (
                lookup.get(orig)
                or lookup.get(stripped)
                or lookup.get(orig.upper())
                or lookup.get(stripped.upper())
            )
            if not hit:
                new_ids.append(stripped)
                continue

            orig_u = stripped.upper()
            tgt_u = hit.upper()
            is_tech = bool(TECH_ID_RE.match(orig) or TECH_ID_RE.match(stripped))
            tgt_present = tgt_u in orig_matrix_upper

            if (orig_u, tgt_u) in AMBIGUOUS_HUMAN_ALIAS_PAIRS:
                new_ids.append(stripped)
                n_ambiguous_blocked += 1
                blocked_by_target.setdefault(tgt_u, set()).add("ambiguous_blocked")
                audit_rows.append(
                    {
                        "source_id": orig,
                        "target_symbol": hit,
                        "is_technical_id": is_tech,
                        "target_present_in_matrix": tgt_present,
                        "status": "ambiguous_blocked",
                        "note": f"高危双义人类基因别名（{orig} -> {hit}）已强制阻断，保留原符号",
                    }
                )
                if warnings_list is not None:
                    warnings_list.append(
                        f"高危双义基因别名阻断提醒：已拦截 `{orig} -> {hit}` 的歧义映射（ambiguous_blocked），"
                        "保留原基因符号，避免跨基因误合并污染。"
                    )
            elif (not is_tech) and (orig_u != tgt_u) and tgt_present:
                new_ids.append(stripped)
                n_target_present_skipped += 1
                blocked_by_target.setdefault(tgt_u, set()).add("target_already_present_skipped")
                audit_rows.append(
                    {
                        "source_id": orig,
                        "target_symbol": hit,
                        "is_technical_id": is_tech,
                        "target_present_in_matrix": tgt_present,
                        "status": "target_already_present_skipped",
                        "note": f"目标官方符号 {hit} 已存在于原始表达矩阵中，跳过非探针别名 {orig}",
                    }
                )
                if warnings_list is not None:
                    warnings_list.append(
                        f"别名合并防污染提醒：目标官方基因 `{hit}` 已存在于原始矩阵，已跳过非探针别名 `{orig} -> {hit}`（target_already_present_skipped）。"
                    )
            else:
                new_ids.append(hit)
                n_mapped_by_table += 1
                is_alias_fallback = (not is_tech) and (orig_u != tgt_u)
                row_used_fallback[idx_i] = is_alias_fallback
                audit_rows.append(
                    {
                        "source_id": orig,
                        "target_symbol": hit,
                        "is_technical_id": is_tech,
                        "target_present_in_matrix": tgt_present,
                        "status": "mapped_probe" if is_tech else ("mapped_identity" if orig_u == tgt_u else "mapped_alias"),
                        "note": "合法技术探针/ID 映射" if is_tech else "唯一映射通过",
                    }
                )
        mapped_ids = new_ids

    # 记录聚合前每个目标符号对应的原始行/探针溯源
    provenance: dict[str, dict[str, Any]] = {}
    for orig, final_g, fb in zip(raw_ids, mapped_ids, row_used_fallback, strict=True):
        rec = provenance.setdefault(
            final_g,
            {"raw_symbols": [], "used_fallback": False, "raw_probe_count": 0},
        )
        rec["raw_symbols"].append(orig)
        rec["raw_probe_count"] += 1
        rec["used_fallback"] = bool(rec["used_fallback"] or fb)

    out = mat.copy()
    out.index = mapped_ids
    n_before_collapse = int(len(out))
    if out.index.duplicated().any():
        out = out.groupby(level=0).mean()

    audit_df = pd.DataFrame(
        audit_rows,
        columns=[
            "source_id",
            "target_symbol",
            "is_technical_id",
            "target_present_in_matrix",
            "status",
            "note",
        ],
    )
    map_info = {
        "n_ensembl_versions_stripped": int(n_stripped),
        "n_mapped_via_gene_map": int(n_mapped_by_table),
        "n_ambiguous_aliases_blocked": int(n_ambiguous_blocked),
        "n_target_present_aliases_skipped": int(n_target_present_skipped),
        "n_probes_before_collapse": n_before_collapse,
        "n_unique_genes_after_collapse": int(len(out)),
    }
    return out, map_info, audit_df, provenance, blocked_by_target


def _match_signature_with_thresholds(
    mat: pd.DataFrame,
    sig_genes: list[str],
    *,
    min_coverage: float,
    min_matched_genes: int,
    gene_provenance: dict[str, dict[str, Any]] | None = None,
    blocked_by_target: dict[str, set[str]] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, Any], list[str]]:
    """执行跨平台基因匹配与覆盖率双门槛核查（<50% 预警，低于硬门槛返回 20）。"""
    exact_set = set(mat.index.astype(str))
    upper_map = {str(g).upper(): str(g) for g in mat.index}
    prov_map = gene_provenance or {}
    blocked_map = blocked_by_target or {}

    rows: list[dict[str, Any]] = []
    matched_matrix_genes: list[str] = []
    for g in sig_genes:
        g_strip = _strip_ensembl_version(g)
        if g in exact_set:
            hit = g
            method = "exact"
        elif g_strip in exact_set:
            hit = g_strip
            method = "ensembl_stripped"
        elif g_strip.upper() in upper_map:
            hit = upper_map[g_strip.upper()]
            method = "case_insensitive"
        else:
            hit = ""
            method = "unmatched"

        is_valid_match = False
        gene_std = float("nan")
        if hit:
            row_vals = pd.to_numeric(mat.loc[hit], errors="coerce").to_numpy(dtype=np.float64)
            finite_vals = row_vals[np.isfinite(row_vals)]
            miss_rate = float(1.0 - len(finite_vals) / max(len(row_vals), 1))
            if len(finite_vals) == 0:
                method = "all_missing_excluded"
                miss_rate = 1.0
            else:
                gene_std = float(np.nanstd(finite_vals))
                if gene_std <= 1e-12:
                    method = "constant_excluded"
                else:
                    is_valid_match = True
                    matched_matrix_genes.append(hit)
        else:
            miss_rate = 1.0

        prov = prov_map.get(hit, {}) if hit else {}
        raw_syms = prov.get("raw_symbols") or ([hit] if hit else [])
        raw_probe_count = int(prov.get("raw_probe_count", 1 if hit else 0)) if hit else 0
        used_fallback = bool(
            (method in {"case_insensitive", "ensembl_stripped"})
            or bool(prov.get("used_fallback", False))
        )
        blocked_statuses = blocked_map.get(g_strip.upper()) or blocked_map.get(g.upper())
        conflict_status = ";".join(sorted(blocked_statuses)) if blocked_statuses else "none"

        rows.append(
            {
                "signature_gene": g,
                "matched": is_valid_match,
                "matched_matrix_gene": hit if is_valid_match else "",
                "match_method": method,
                "missing_rate": round(miss_rate, 4),
                "matched_raw_symbol": ";".join(raw_syms) if hit else "",
                "used_fallback": used_fallback,
                "raw_probe_count": raw_probe_count,
                "std": round(gene_std, 6) if math.isfinite(gene_std) else np.nan,
                "usable": is_valid_match,
                "conflict_status": conflict_status,
            }
        )

    matched_unique = list(dict.fromkeys(matched_matrix_genes))
    n_total = len(sig_genes)
    n_matched = len(matched_unique)
    coverage = n_matched / float(max(n_total, 1))
    summary_df = pd.DataFrame(rows)

    if coverage < float(min_coverage) or n_matched < int(min_matched_genes):
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INSUFFICIENT_GENE_COVERAGE",
            reason=(
                f"跨平台特征基因覆盖率未达最低要求：共 {n_total} 个特征基因，仅匹配到 {n_matched} 个"
                f"（覆盖率 {coverage * 100:.1f}%），低于最低门槛（覆盖率 >= {min_coverage * 100:.0f}% 且至少匹配 {min_matched_genes} 个基因），"
                "强行评分会导致结果严重失真，已阻断。"
            ),
            suggestion=(
                "请检查是否缺少 `--gene-map` 跨平台探针/Ensembl 映射表、核对基因命名版本与物种是否一致，"
                "或更换基因覆盖度更高的独立验证队列（如确认原平台芯片探针确实缺失，应诚实中止该队列验证）。"
            ),
            details={
                "n_signature_total": n_total,
                "n_matched": n_matched,
                "coverage": round(coverage, 4),
                "min_coverage": float(min_coverage),
                "min_matched_genes": int(min_matched_genes),
            },
        )

    warnings_list: list[str] = []
    if coverage < 0.5:
        warn_msg = (
            f"基因覆盖率偏低预警：特征基因共 {n_total} 个，当前匹配 {n_matched} 个（覆盖率 {coverage * 100:.1f}% < 50%），"
            "跨平台验证评分仅反映部分基因程序，解读结果时请务必谨慎并注明局限。"
        )
        warnings_list.append(warn_msg)
        sys.stderr.write(redact_text(f"[LOW_COVERAGE_WARNING] {warn_msg}\n"))
        sys.stderr.flush()

    cov_info = {
        "n_signature_total": n_total,
        "n_matched": n_matched,
        "coverage": round(coverage, 4),
        "coverage_warning": coverage < 0.5,
    }
    return summary_df, matched_unique, cov_info, warnings_list


# ---------------------------------------------------------------------------
# 患者对齐、防同患者多病程混并与初诊已发生事件剔除
# ---------------------------------------------------------------------------


def _parse_binary_series(series: pd.Series, col_name: str, *, allow_missing: bool = False) -> pd.Series:
    out = []
    invalid_count = 0
    for raw in series.tolist():
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            if allow_missing:
                out.append(np.nan)
                continue
            out.append(np.nan)
            continue
        s = str(raw).strip().lower()
        if s in MISSING_TOKENS:
            out.append(np.nan)
        elif s in POSITIVE_TOKENS:
            out.append(1.0)
        elif s in NEGATIVE_TOKENS:
            out.append(0.0)
        else:
            parsed_num = False
            try:
                num = float(s)
                if math.isfinite(num) and num in (0.0, 1.0):
                    out.append(float(num))
                    parsed_num = True
            except ValueError:
                pass
            if not parsed_num:
                invalid_count += 1
                out.append(np.nan)
    if invalid_count > 0:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INVALID_BINARY_CODING",
            reason=(
                f"列 `{col_name}` 存在 {invalid_count} 条无法识别的二分类编码记录"
                "（出于隐私保护要求，报错不回显原始临床文本）。"
            ),
            suggestion=f"请在本地临床原表中核对 `{col_name}` 列并规范为 0/1（或 Yes/No、True/False）后再运行验证。",
            details={"column": col_name, "invalid_count": invalid_count},
        )
    return pd.Series(out, index=series.index, dtype=float)


def _canonicalize_outcome_value(raw: Any) -> str:
    """将临床结局值归一化为可比对键（优先按数值归一化，使 '0' 与 '0.00'、'1' 与 '1.00' 等价）。"""
    cleaned = _clean_str(raw)
    if not cleaned:
        return ""
    try:
        num = float(cleaned)
        if math.isfinite(num):
            if num == 0.0:
                return "0"
            if num == 1.0:
                return "1"
            return f"num:{num:.6g}"
    except ValueError:
        pass
    low = cleaned.lower()
    if low in POSITIVE_TOKENS:
        return "1"
    if low in NEGATIVE_TOKENS:
        return "0"
    return f"str:{low}"


def _align_patients_and_filter(
    mat: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    sample_col: str,
    patient_col: str,
    stage_col: str | None,
    baseline_stage: str | None,
    exclude_baseline_event_col: str | None,
    unit_col: str | None = None,
    outcome_cols: list[str] | None = None,
    warnings_list: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """样本对齐、防缺失 ID 混并、防同患者多病程混并、初诊已发生事件剔除与患者级折叠。"""
    df = meta_df.copy()
    initial_meta_rows = int(len(df))

    # 严禁先 .astype(str) 把 NaN 变成字面量 "nan"：先保留原始空值并精准清洗
    df[sample_col] = df[sample_col].map(_clean_str)
    mat_cols = set(mat.columns.astype(str))
    df = df.loc[df[sample_col].isin(mat_cols)].copy()
    n_after_sample_match = int(len(df))
    if df.empty:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="NO_MATCHED_SAMPLES",
            reason=f"表达矩阵列名与临床元数据 `{sample_col}` 列没有任何匹配的样本。",
            suggestion="请检查 `--sample-col` 是否指向正确的样本编号列，以及样本命名格式是否与表达矩阵一致。",
        )

    # 识别并剔除缺失 patient_id 的记录，严禁将多条空值并成同一虚拟患者 "nan"
    cleaned_pids = df[patient_col].map(_clean_str)
    missing_pid_mask = cleaned_pids == ""
    n_missing_pid = int(missing_pid_mask.sum())
    if n_missing_pid > 0:
        df = df.loc[~missing_pid_mask].copy()
        cleaned_pids = cleaned_pids.loc[~missing_pid_mask]
        if warnings_list is not None:
            warnings_list.append(
                f"缺失患者编号剔除提醒：共有 {n_missing_pid} 条样本缺少有效 `{patient_col}` 编号，"
                "已自动剔除以防将缺失值合并为同一虚拟患者。"
            )
    if df.empty:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="ALL_PATIENT_IDS_MISSING",
            reason=f"剔除缺失 `{patient_col}` 的记录后没有剩余任何有效患者样本。",
            suggestion=f"请在本地临床元数据中补全 `{patient_col}` 患者编号列后重试。",
            details={"missing_patient_id_dropped": n_missing_pid},
        )
    df[patient_col] = cleaned_pids

    # 防同患者多病程混并检查
    n_removed_non_baseline = 0
    if stage_col and baseline_stage:
        real_stage_col = _detect_col(df, stage_col, STAGE_COL_CANDIDATES)
        assert real_stage_col is not None
        keep_stage = df[real_stage_col].astype(str).str.strip().str.lower() == baseline_stage.strip().lower()
        n_removed_non_baseline = int((~keep_stage).sum())
        df = df.loc[keep_stage].copy()
        if df.empty:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_AFTER_BASELINE_STAGE_FILTER",
                reason=f"按 `{real_stage_col} == {baseline_stage}` 筛选基线病程后未保留任何样本。",
                suggestion="请核对 `--baseline-stage` 的取值拼写是否与临床表一致。",
            )
    else:
        # 自动检测同患者是否含多个不同病程
        check_cols: list[str] = []
        if stage_col:
            resolved = _detect_col(df, stage_col, STAGE_COL_CANDIDATES)
            if resolved:
                check_cols.append(resolved)
        for cand in STAGE_COL_CANDIDATES:
            c = _detect_col(df, None, (cand,))
            if c and c not in check_cols:
                check_cols.append(c)

        for col in check_cols:
            per_pt_stages = df.groupby(patient_col)[col].apply(
                lambda s: sorted({_clean_str(x).lower() for x in s if _clean_str(x)})
            )
            multi_pts = per_pt_stages[per_pt_stages.map(len) > 1]
            if not multi_pts.empty:
                raise ValidationError(
                    exit_code=EXIT_DATA,
                    error_code="MULTI_STAGE_SAME_PATIENT_FORBIDDEN",
                    reason=(
                        f"检测到 {len(multi_pts)} 位患者在列 `{col}` 中同时包含多个不同病程样本"
                        "（例如原发灶与复发/转移灶并存），严禁直接平均混并进同一临床验证队列。"
                    ),
                    suggestion=(
                        f"请显式传入 `--stage-col {col} --baseline-stage <基线取值>`"
                        "（例如 `--baseline-stage primary`）筛选单一基线病程后重新运行。"
                    ),
                    details={"stage_col": col, "n_conflicted_patients": int(len(multi_pts))},
                )

    # 剔除初诊已发生事件病例（如 GSE21257 初诊已转移）：先按患者核查该列是否存在 1/0 冲突，再整患者剔除
    n_excluded_baseline_event = 0
    if exclude_baseline_event_col:
        real_excl_col = _detect_col(df, exclude_baseline_event_col, (exclude_baseline_event_col,))
        assert real_excl_col is not None
        excl_flags = _parse_binary_series(df[real_excl_col], real_excl_col, allow_missing=True)
        # 严禁先删 =1 行掩盖冲突：先按 patient_col 核查同一患者是否同时存在 1 与 0（报错严禁泄露个体 patient_id 与原值）
        conflict_pts = 0
        for _pid, grp_idx in df.groupby(patient_col, sort=False).groups.items():
            pt_flags = excl_flags.loc[grp_idx].dropna().unique().tolist()
            if len(pt_flags) > 1:
                conflict_pts += 1
        if conflict_pts > 0:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="CONFLICTING_PATIENT_OUTCOME",
                reason=(
                    f"检测到 {conflict_pts} 例患者在初诊事件剔除列 `{real_excl_col}` 中同时存在互相冲突的非空记录，"
                    "严禁静默删行或双计入队列。"
                ),
                suggestion=(
                    f"请在本地临床原表中核对 `{real_excl_col}` 列的冲突病例并统一为一致状态后重试"
                    "（出于隐私隔离要求，终端报错不展示具体患者编号及原始临床取值）。"
                ),
                details={"column": real_excl_col, "conflict_patient_count": conflict_pts},
            )
        excluded_pids = set(df.loc[excl_flags == 1.0, patient_col].tolist())
        n_excluded_baseline_event = len(excluded_pids)
        df = df.loc[~df[patient_col].isin(excluded_pids)].copy()
        if df.empty:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_AFTER_BASELINE_EVENT_EXCLUSION",
                reason=f"按 `{real_excl_col}` 剔除初诊已发生事件病例后队列为空。",
                suggestion="请检查 `--exclude-baseline-event-col` 列编码是否准确。",
            )

    # 解剖部位 / 侧别 / 纵向访视层级防混并门禁（显式传入 --unit-col 且同患者含多部位时直接拦截返回 20）
    if unit_col:
        real_unit_col = _detect_col(df, unit_col, (unit_col,))
        assert real_unit_col is not None
        per_pt_units = df.groupby(patient_col)[real_unit_col].apply(
            lambda s: sorted({_clean_str(x).lower() for x in s if _clean_str(x)})
        )
        multi_unit_pts = per_pt_units[per_pt_units.map(len) > 1]
        if not multi_unit_pts.empty:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="MULTI_UNIT_PATIENT_COLLAPSE_BLOCKED",
                reason=(
                    f"检测到 {len(multi_unit_pts)} 例患者在解剖部位/访视列 `{real_unit_col}` 中同时包含多个不同单位样本"
                    "（如左右眼/左右肺/脑区或纵向多次访视），严禁静默求平均折叠为单条患者记录。"
                ),
                suggestion=(
                    f"请先按 `{real_unit_col}` 筛选单一解剖部位或单一访视时间点后再运行独立验证，"
                    "或改用患者随机效应混合模型建模。"
                ),
                details={
                    "unit_col": real_unit_col,
                    "n_multi_unit_patients": int(len(multi_unit_pts)),
                },
            )

    # 按独立患者折叠（同病程多技术重复取表达均值；严格核查临床结局列是否存在非空冲突，首行空则回填唯一非空值）
    resolved_outcome_cols: list[str] = []
    for oc in outcome_cols or []:
        if oc:
            real_oc = _detect_col(df, oc, (oc,))
            if real_oc and real_oc not in resolved_outcome_cols:
                resolved_outcome_cols.append(real_oc)

    patient_expr_map: dict[str, pd.Series] = {}
    patient_meta_rows: list[dict[str, Any]] = []
    n_duplicate_tech_samples = 0
    conflict_counts_by_col: dict[str, int] = {}

    for pid, grp in df.groupby(patient_col, sort=False):
        sids = grp[sample_col].tolist()
        if len(sids) > 1:
            n_duplicate_tech_samples += len(sids) - 1
            patient_expr_map[str(pid)] = mat[sids].mean(axis=1)
        else:
            patient_expr_map[str(pid)] = mat[sids[0]]

        row_dict = grp.iloc[0].to_dict()
        if len(grp) > 1:
            # 复核关键临床结局列在同患者多条重复行之间是否完全一致（报错严禁泄露个体 patient_id 与原值）
            for col in resolved_outcome_cols:
                non_empty_pairs = [
                    (raw_val, _canonicalize_outcome_value(raw_val))
                    for raw_val in grp[col].tolist()
                    if _clean_str(raw_val)
                ]
                unique_keys = {k for _, k in non_empty_pairs}
                if len(unique_keys) > 1:
                    conflict_counts_by_col[col] = conflict_counts_by_col.get(col, 0) + 1
                    continue
                if len(unique_keys) == 1 and not _clean_str(row_dict.get(col)):
                    # 首行为空但同患者另一条记录有唯一非空值，回填该唯一非空值
                    row_dict[col] = non_empty_pairs[0][0]
            # 对其余非结局列（如协变量）若首行为空也温和回填首个非空值
            for col in grp.columns:
                if col in resolved_outcome_cols or _clean_str(row_dict.get(col)):
                    continue
                for v in grp[col].tolist():
                    if _clean_str(v):
                        row_dict[col] = v
                        break

        row_dict[patient_col] = str(pid)
        patient_meta_rows.append(row_dict)

    if conflict_counts_by_col:
        first_col = next(iter(conflict_counts_by_col))
        total_conflict_pts = max(conflict_counts_by_col.values())
        cols_desc = "、".join(f"`{c}`({cnt} 例)" for c, cnt in conflict_counts_by_col.items())
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="CONFLICTING_PATIENT_OUTCOME",
            reason=(
                f"检测到同病程多样本患者在临床结局列存在互相冲突的非空取值：{cols_desc}，"
                "严禁静默覆盖或猜测。"
            ),
            suggestion=(
                "请在本地临床原表中核对并修正冲突病例，或先运行 `cohort.py template` 生成中文补表人工确认后重试"
                "（出于隐私隔离要求，终端报错不展示具体患者编号及原始临床取值）。"
            ),
            details={
                "column": first_col,
                "conflict_patient_count": total_conflict_pts,
                "conflicts_by_column": conflict_counts_by_col,
            },
        )

    pt_expr = pd.DataFrame(patient_expr_map)
    pt_meta = pd.DataFrame(patient_meta_rows).reset_index(drop=True)

    attrition = {
        "initial_metadata_rows": initial_meta_rows,
        "matched_samples_in_matrix": n_after_sample_match,
        "missing_patient_id_dropped": n_missing_pid,
        "removed_non_baseline_stage_samples": n_removed_non_baseline,
        "excluded_baseline_event_patients": n_excluded_baseline_event,
        "collapsed_same_stage_replicate_samples": n_duplicate_tech_samples,
        "eligible_unique_patients": int(len(pt_meta)),
    }
    return pt_expr, pt_meta, attrition


# ---------------------------------------------------------------------------
# 患者级连续评分（zscore / ssgsea）
# ---------------------------------------------------------------------------


def _compute_ssgsea_fallback(expr_df: pd.DataFrame, sig_genes: list[str], alpha: float = 0.25) -> pd.Series:
    """纯 numpy 离线单样本秩加权 GSEA（Barbie 2009 公式）稳健兜底实现。"""
    n_genes = expr_df.shape[0]
    in_set = np.array([g in set(sig_genes) for g in expr_df.index], dtype=bool)
    n_in = int(in_set.sum())
    n_out = max(n_genes - n_in, 1)
    scores: dict[str, float] = {}
    for col in expr_df.columns:
        vals = expr_df[col].fillna(0.0).values.astype(np.float64)
        order = np.argsort(-vals)
        ranks = np.arange(n_genes, 0, -1, dtype=np.float64)
        ordered_in = in_set[order]
        w_in = np.where(ordered_in, ranks ** alpha, 0.0)
        denom = float(w_in.sum()) or 1.0
        step_in = w_in / denom
        step_out = np.where(~ordered_in, 1.0 / n_out, 0.0)
        es = float(np.sum(np.cumsum(step_in - step_out)))
        scores[str(col)] = es
    return pd.Series(scores)


def _compute_patient_scores(
    pt_expr: pd.DataFrame,
    matched_genes: list[str],
    *,
    method: str,
    split_rule: str,
    seed: int,
    expression_scale: str = "auto",
    warnings_list: list[str] | None = None,
) -> tuple[pd.Series, pd.Series, bool]:
    """计算每位独立患者的连续特征评分及预设分位分组（遵循显式 --expression-scale，严禁穷举最佳切点）。"""
    vals_all = pt_expr.values.astype(np.float64)
    finite_vals = vals_all[np.isfinite(vals_all)]
    log2_transformed = False
    work_expr = pt_expr.copy()

    scale_mode = (expression_scale or "auto").strip().lower()
    if scale_mode == "linear":
        work_expr = np.log2(work_expr.clip(lower=0.0) + 1.0)
        log2_transformed = True
    elif scale_mode == "log2":
        log2_transformed = False
    elif scale_mode == "unknown":
        # 未知尺度严禁隐式自动 log2(x+1) 转换，并显式记录 scale_unknown 告警
        log2_transformed = False
        if warnings_list is not None:
            warnings_list.append(
                "表达尺度未声明提醒（scale_unknown）：当前 `--expression-scale unknown`，"
                "已禁止隐式自动 log2(x+1) 转换，请勿将特征差异解读为精确倍数变化，建议核实平台尺度后显式声明 `log2` 或 `linear`。"
            )
    else:
        if finite_vals.size > 0 and float(np.nanmin(finite_vals)) >= 0.0 and float(np.nanmax(finite_vals)) > 100.0:
            work_expr = np.log2(work_expr.clip(lower=0.0) + 1.0)
            log2_transformed = True
            if warnings_list is not None:
                warnings_list.append(
                    "表达尺度自动推断提醒（scale_inferred_log2）：当前 `--expression-scale auto` 检测到表达矩阵最大值 > 100 且非负，"
                    "已自动执行 log2(x+1) 变换；请核实上游平台真实表达尺度并在正式分析中显式声明 `--expression-scale linear` 或 `log2`。"
                )

    if method == "ssgsea":
        try:
            import gseapy as gp

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = gp.ssgsea(
                    data=work_expr.fillna(0.0),
                    gene_sets={"signature": matched_genes},
                    min_size=1,
                    max_size=100000,
                    outdir=None,
                    no_plot=True,
                    seed=int(seed),
                    threads=1,
                    verbose=False,
                )
            res2d = res.res2d
            scores = None
            for cand_col in ("NES", "ES"):
                if cand_col not in res2d.columns:
                    continue
                raw_scores = pd.Series(
                    pd.to_numeric(res2d[cand_col], errors="coerce").values,
                    index=res2d["Name"].astype(str).values,
                ).reindex(work_expr.columns.astype(str))
                vals_arr = raw_scores.values.astype(np.float64)
                if np.isfinite(vals_arr).all() and float(np.std(vals_arr)) > 1e-12:
                    scores = raw_scores
                    break
            if scores is None:
                scores = _compute_ssgsea_fallback(work_expr, matched_genes)
        except Exception:
            scores = _compute_ssgsea_fallback(work_expr, matched_genes)
        # 清理任何潜在的非有限值
        if not np.isfinite(scores.values.astype(np.float64)).all():
            scores = _compute_ssgsea_fallback(work_expr, matched_genes)
    else:
        sub = work_expr.loc[matched_genes].astype(np.float64)
        row_mean = sub.mean(axis=1)
        row_std = sub.std(axis=1, ddof=0).replace(0.0, np.nan)
        z = sub.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0.0)
        scores = z.mean(axis=0)

    scores.name = "signature_score"

    # 预设分位分组（median / tertile，绝不搜索最佳切点）
    if split_rule == "tertile":
        q33, q67 = np.nanpercentile(scores.values, [33.3333, 66.6667])
        groups = pd.Series(
            np.where(scores.values >= q67, "High", np.where(scores.values <= q33, "Low", "Mid")),
            index=scores.index,
            name="score_group",
        )
    else:
        med = float(np.nanmedian(scores.values))
        groups = pd.Series(
            np.where(scores.values >= med, "High", "Low"),
            index=scores.index,
            name="score_group",
        )

    return scores, groups, log2_transformed


# ---------------------------------------------------------------------------
# 协变量编码辅助与三类临床终点统计模型
# ---------------------------------------------------------------------------


def _prepare_covariates_with_sources(
    df: pd.DataFrame,
    covariate_names: list[str],
) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """将指定协变量编码为干净数值设计矩阵（剔除零方差常量列），并精确返回每个编码列对应的原始列名。"""
    if not covariate_names:
        return pd.DataFrame(index=df.index), [], {}
    pieces: list[pd.DataFrame] = []
    col_to_source: dict[str, str] = {}
    for col in covariate_names:
        real_col = _detect_col(df, col, (col,))
        assert real_col is not None
        ser = df[real_col]
        num = pd.to_numeric(ser, errors="coerce")
        non_missing_cnt = int(ser.map(lambda x: bool(_clean_str(x))).sum())
        if pd.api.types.is_numeric_dtype(ser) or (
            non_missing_cnt >= 3 and int(num.notna().sum()) >= max(3, int(math.ceil(0.8 * non_missing_cnt)))
        ):
            pieces.append(pd.DataFrame({real_col: num}, index=df.index))
            col_to_source[real_col] = real_col
        else:
            clean_cat = ser.map(lambda x: _clean_str(x) or np.nan)
            dummies = pd.get_dummies(clean_cat, prefix=real_col, drop_first=True, dtype=float)
            # 缺失行置为 NaN 以便完整病例统计准确
            dummies.loc[clean_cat.isna(), :] = np.nan
            for dcol in dummies.columns:
                col_to_source[str(dcol)] = real_col
            pieces.append(dummies)
    cov_df = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=df.index)
    valid_cols = [c for c in cov_df.columns if cov_df[c].dropna().nunique() >= 2]
    valid_sources = {c: col_to_source[c] for c in valid_cols if c in col_to_source}
    return cov_df[valid_cols], valid_cols, valid_sources


def _prepare_covariates(
    df: pd.DataFrame,
    covariate_names: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """将指定协变量编码为干净数值设计矩阵（剔除零方差常量列）。"""
    cov_df, valid_cols, _ = _prepare_covariates_with_sources(df, covariate_names)
    return cov_df, valid_cols


def _apply_separate_bh_fdr(
    res_df: pd.DataFrame,
    *,
    p_col: str = "p_value",
    fdr_col: str = "bh_fdr",
) -> pd.DataFrame:
    """将单因素主模型族与多因素校正模型族分别独立做 BH-FDR，严禁把嵌套模型混入同一多重检验族。"""
    out = res_df.copy()
    if p_col not in out.columns:
        return out
    uni_mask = out["model"].astype(str).str.startswith("univariate_")
    mv_mask = out["model"].astype(str).str.startswith("multivariate_")
    other_mask = ~(uni_mask | mv_mask)
    for mask in (uni_mask, mv_mask, other_mask):
        if mask.any():
            pvals = pd.to_numeric(out.loc[mask, p_col], errors="coerce").to_numpy(dtype=np.float64)
            out.loc[mask, fdr_col] = bh_fdr(pvals)
    return out


def _load_family_pvalues(path: Path) -> list[float]:
    """读取同检验族已有原始 P 值汇总（CSV/TSV/JSON），严格保留空值/NaN 失败项计入总分母。"""
    if not path.is_file():
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="FAMILY_PVALUES_FILE_NOT_FOUND",
            reason=f"找不到检验族 P 值汇总文件：{path}",
            suggestion="请核对 `--family-pvalues-file` 路径是否正确后重试。",
        )

    def _to_p_or_nan(val: Any) -> float:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return float("nan")
        s = _clean_str(val)
        if not s:
            return float("nan")
        try:
            v = float(s)
        except ValueError:
            return float("nan")
        return float(np.clip(v, 0.0, 1.0)) if math.isfinite(v) else float("nan")

    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FAMILY_PVALUES_FILE",
                reason=f"无法解析 JSON 格式的检验族 P 值文件 `{path.name}`：{exc}",
                suggestion="请提供合法 JSON 数组（如 `[0.01, null, 0.25]`）或含 `p_values`/`pvalues`/`tests` 键的对象。",
            ) from exc
        raw_list: Any = None
        if isinstance(obj, list):
            raw_list = obj
        elif isinstance(obj, dict):
            for key in ("p_values", "pvalues", "tests", "results", "items"):
                if isinstance(obj.get(key), list):
                    raw_list = obj[key]
                    break
        if not isinstance(raw_list, list):
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FAMILY_PVALUES_FILE",
                reason=f"JSON 检验族文件 `{path.name}` 缺少可解析的 P 值列表。",
                suggestion="请将 JSON 设为 P 值数组，或提供 `{\"p_values\": [...]}` 结构。",
            )
        out_p: list[float] = []
        for item in raw_list:
            if isinstance(item, dict):
                pval_entry = None
                for k in ("p_value", "pvalue", "raw_p", "p", "hc3_p_value"):
                    if k in item:
                        pval_entry = item[k]
                        break
                out_p.append(_to_p_or_nan(pval_entry))
            else:
                out_p.append(_to_p_or_nan(item))
        return out_p

    sep = "\t" if suffix in {".tsv", ".tab"} else ","
    try:
        fam_df = pd.read_csv(
            path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
    except Exception as exc:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INVALID_FAMILY_PVALUES_FILE",
            reason=f"无法读取检验族 P 值表 `{path.name}`：{exc}",
            suggestion="请提供标准 UTF-8 编码的 CSV/TSV 或 JSON 文件。",
        ) from exc
    if fam_df.empty:
        return []
    p_col = _detect_col(fam_df, None, ("p_value", "pvalue", "raw_p", "p", "hc3_p_value"))
    if p_col is None:
        if fam_df.shape[1] == 1:
            p_col = str(fam_df.columns[0])
        else:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FAMILY_PVALUES_FILE",
                reason=f"检验族 P 值表 `{path.name}` 缺少可识别的 P 值列（当前列：{', '.join(map(str, fam_df.columns))}）。",
                suggestion="请在表中提供名为 `p_value` / `pvalue` / `raw_p` / `p` 的列后重试。",
            )
    return [_to_p_or_nan(v) for v in fam_df[p_col].tolist()]


def _apply_family_bh_fdr(
    res_df: pd.DataFrame,
    *,
    family_size: int,
    external_pvalues: list[float] | None,
) -> pd.DataFrame:
    """按候选检验族规模或同族已有 P 值列表（含失败项分母）为每行计算 family_n_tests 与 family_bh_fdr。"""
    out = res_df.copy()
    fam_ns: list[int] = []
    fam_qs: list[float] = []
    for _, row in out.iterrows():
        raw_p = pd.to_numeric(row.get("p_value", np.nan), errors="coerce")
        p_val = float(raw_p) if pd.notna(raw_p) else float("nan")
        if external_pvalues is not None:
            m_n, q_v = family_bh_fdr(
                p_val,
                family_size=family_size,
                family_pvalues=[p_val, *external_pvalues],
                includes_current=True,
            )
        else:
            m_n, q_v = family_bh_fdr(p_val, family_size=family_size, family_pvalues=None)
        fam_ns.append(int(m_n))
        fam_qs.append(float(q_v) if math.isfinite(q_v) else np.nan)
    out["family_n_tests"] = fam_ns
    out["family_bh_fdr"] = fam_qs
    return out


def _warn_collinearity_if_needed(
    *,
    design_cond_number: float,
    vif: float,
    model_label: str,
    warnings_list: list[str],
) -> None:
    """高 VIF (>5.0) 或病态条件数 (>30.0 / Inf) 仅写入中文告警，严禁自动删变量。"""
    vif_high = (not math.isfinite(vif)) or vif > 5.0
    cond_high = (not math.isfinite(design_cond_number)) or design_cond_number > 30.0
    if vif_high or cond_high:
        vif_str = "Inf" if not math.isfinite(vif) else f"{vif:.2f}"
        cond_str = "Inf" if not math.isfinite(design_cond_number) else f"{design_cond_number:.2f}"
        warnings_list.append(
            f"多变量共线性告警（VIF/条件数）：{model_label} 标准化预测矩阵条件数 design_cond_number={cond_str}、"
            f"主特征 VIF={vif_str}（阈值 VIF > 5.0 或条件数 > 30.0）；按统计规范仅告警、严禁自动删除协变量，"
            "请结合临床背景核查主特征与协变量的共线性并谨慎解读校正后效应量。"
        )


def _fit_cox_with_audit(
    df: pd.DataFrame,
    *,
    duration_col: str,
    event_col: str,
    model_label: str,
    CoxPHFitter: Any,
    warnings_list: list[str],
) -> tuple[Any, float, bool]:
    """捕获收敛警告拟合 CoxPH，仅在数值奇异/不收敛时按规回退 penalizer 并显式留痕告警。"""
    cph = None
    penalizer_used = 0.0
    cox_converged = False
    fallback_trigger_reason = ""

    for pen in (0.0, 1e-3, 1e-2, 0.1):
        try:
            candidate = CoxPHFitter(penalizer=pen) if pen > 0.0 else CoxPHFitter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                candidate.fit(df, duration_col=duration_col, event_col=event_col)

            conv_warn_msgs = [
                str(w.message)
                for w in caught
                if "convergence" in w.category.__name__.lower()
                or any(
                    tok in str(w.message).lower()
                    for tok in ("converg", "collinear", "singular", "delta", "invert", "matrix")
                )
            ]
            params_arr = candidate.params_.to_numpy(dtype=np.float64)
            se_arr = candidate.standard_errors_.to_numpy(dtype=np.float64)
            finite_ok = bool(
                np.all(np.isfinite(params_arr))
                and np.all(np.isfinite(se_arr))
                and np.all(se_arr > 0.0)
                and float(np.max(np.abs(params_arr))) < 25.0
            )
            if finite_ok and not conv_warn_msgs:
                cph = candidate
                penalizer_used = float(pen)
                cox_converged = True
                break
            cph = candidate
            penalizer_used = float(pen)
            cox_converged = False
            if pen == 0.0:
                fallback_trigger_reason = (
                    conv_warn_msgs[0][:160] if conv_warn_msgs else "参数或标准误发散/奇异"
                )
        except Exception as exc:
            if pen == 0.0:
                fallback_trigger_reason = f"{type(exc).__name__}: {str(exc)[:140]}"
            continue

    if cph is None:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="COX_FIT_FAILED",
            reason=f"{model_label} 在多次惩罚回退后仍无法拟合，可能存在严重共线或完全分离。",
            suggestion="请检查协变量是否存在完全共线或零事件分层后重试。",
            details={"model": model_label},
        )

    if penalizer_used > 0.0:
        warnings_list.append(
            f"Cox 惩罚回退降级提醒：{model_label} 无惩罚拟合触发数值异常（{fallback_trigger_reason or '共线性/奇异矩阵'}），"
            f"已回退 L2 惩罚拟合（penalizer={penalizer_used}，cox_converged={cox_converged}），请谨慎解读效应量与置信区间。"
        )
    if not cox_converged:
        warnings_list.append(
            f"Cox 收敛告警：{model_label} 拟合未稳定收敛（cox_converged=False，penalizer={penalizer_used}），"
            "请复核事件数、共线性与随访分布，严禁直接作为确证结论。"
        )
    return cph, penalizer_used, cox_converged


def _compute_cox_ph_diagnostics(
    cph: Any,
    df: pd.DataFrame,
    *,
    proportional_hazard_test: Any,
    TimeTransformers: Any,
    warnings_list: list[str] | None = None,
    model_label: str = "Cox 回归",
) -> dict[str, Any]:
    """计算逐项 Schoenfeld PH 检验、ph_status 分类与真实 Grambsch-Therneau 联合得分全局检验 P 值。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ph_res = proportional_hazard_test(cph, df, time_transform="rank")

    p_series = pd.to_numeric(ph_res.summary["p"], errors="coerce")
    valid_ps = p_series.dropna().to_numpy(dtype=np.float64)
    ph_min_term_p = float(np.min(valid_ps)) if valid_ps.size > 0 else float("nan")

    feat_p = (
        float(p_series.loc["signature_score"])
        if "signature_score" in p_series.index and pd.notna(p_series.loc["signature_score"])
        else float("nan")
    )
    cov_ps = [
        float(v)
        for k, v in p_series.items()
        if str(k) != "signature_score" and pd.notna(v) and math.isfinite(float(v))
    ]
    feat_viol = bool(math.isfinite(feat_p) and feat_p < 0.05)
    cov_viol = bool(any(p < 0.05 for p in cov_ps))

    # 真实 Grambsch-Therneau 联合得分全局 PH 检验：T_global = u^T (d * V)^(-1) u / sum((g - g_bar)^2) ~ chi2(df)
    ph_global_p = float("nan")
    ph_global_error = ""
    try:
        param_names = list(cph.params_.index)
        scaled_resids = cph.compute_residuals(df, kind="scaled_schoenfeld")
        R_scaled = scaled_resids[param_names].to_numpy(dtype=np.float64)
        rank_fn = TimeTransformers().get("rank")
        times = rank_fn(cph.durations, cph.event_observed, cph.weights)[cph.event_observed.values]
        g = np.asarray(times, dtype=np.float64)
        g_c = g - float(np.mean(g))
        denom = float(np.dot(g_c, g_c))
        d_events = float(cph.event_observed.sum())
        V = cph.variance_matrix_.loc[param_names, param_names].to_numpy(dtype=np.float64)
        if denom > 1e-15 and d_events > 0.0 and R_scaled.shape[0] == g_c.size:
            u = g_c @ R_scaled
            cov_mat = d_events * V
            df_global = int(np.linalg.matrix_rank(cov_mat))
            if df_global > 0:
                cov_pinv = np.linalg.pinv(cov_mat)
                t_global = float((u @ cov_pinv @ u) / denom)
                if math.isfinite(t_global):
                    ph_global_p = float(stats.chi2.sf(max(t_global, 0.0), df=df_global))
    except Exception as exc:
        ph_global_p = float("nan")
        ph_global_error = f"{type(exc).__name__}: {exc}"
        if warnings_list is not None:
            warnings_list.append(
                f"全局比例风险检验异常提醒：{model_label} 联合得分全局 PH 计算失败（{ph_global_error}），"
                "ph_global_p 已置 NaN，请结合逐项 PH 检验与 Schoenfeld 残差图复核。"
            )

    global_viol = bool(math.isfinite(ph_global_p) and ph_global_p < 0.05)
    if feat_viol and cov_viol:
        ph_status = "violated_both"
    elif feat_viol:
        ph_status = "violated_feat"
    elif cov_viol:
        ph_status = "violated_cov"
    elif global_viol:
        ph_status = "violated_global"
    else:
        ph_status = "ok"
    ph_violated = bool(feat_viol or cov_viol or global_viol)

    return {
        "ph_pvalue": round(ph_min_term_p, 4) if math.isfinite(ph_min_term_p) else np.nan,
        "ph_violated": ph_violated,
        "ph_min_term_p": ph_min_term_p,
        "ph_global_p": ph_global_p,
        "ph_status": ph_status,
        "ph_global_error": ph_global_error,
    }


def _run_time_to_event(
    pt_df: pd.DataFrame,
    *,
    endpoint_name: str,
    time_col: str,
    event_col: str,
    covariates: list[str],
    split_rule: str,
    figures_dir: Path,
    warnings_list: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, int]]:
    """时间-事件结局：延迟导入 lifelines，单因素/多因素 Cox + 真全局 PH 检验 + 惩罚留痕 + KM 图。"""
    (
        CoxPHFitter,
        KaplanMeierFitter,
        logrank_test,
        multivariate_logrank_test,
        proportional_hazard_test,
        TimeTransformers,
    ) = _import_lifelines()

    t_col = _detect_col(pt_df, time_col, (time_col,))
    e_col = _detect_col(pt_df, event_col, (event_col,))
    assert t_col is not None and e_col is not None

    work = pt_df.copy()
    work["_time"] = pd.to_numeric(work[t_col], errors="coerce")
    work["_event"] = _parse_binary_series(work[e_col], e_col, allow_missing=True)
    non_positive_mask = work["_time"].notna() & (work["_time"] <= 0)
    n_non_positive_time = int(non_positive_mask.sum())
    missing_outcome_mask = (~non_positive_mask) & (
        work["_time"].isna() | work["_event"].isna() | work["signature_score"].isna()
    )
    n_missing_outcome = int(missing_outcome_mask.sum())
    if n_non_positive_time > 0:
        warnings_list.append(
            f"随访时间剔除提醒：共有 {n_non_positive_time} 例患者随访时间 <= 0（含 time == 0），"
            "已按生存分析规范剔除，因此 `validation_results.csv` 建模人数少于 `patient_scores.csv` 评分人数。"
        )
    work = work.loc[work["_time"].notna() & (work["_time"] > 0) & work["_event"].notna() & work["signature_score"].notna()].copy()

    n_valid = int(len(work))
    n_events = int((work["_event"] == 1.0).sum())
    n_censored = n_valid - n_events
    if n_valid < 5 or n_events < 3:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INSUFFICIENT_SURVIVAL_EVENTS",
            reason=f"有效生存分析患者数（{n_valid}）或事件数（{n_events}）过少，无法拟合稳健 Cox 回归。",
            suggestion="请核对时间列（需 > 0）与事件列编码（0/1）是否正确，或更换事件数更充足的独立验证队列。",
            details={"n_valid": n_valid, "n_events": n_events},
        )
    _check_zero_score_variance(work, warnings_list, endpoint_name)

    # 1) 单因素连续评分 Cox（支持全事件 0 删失正常拟合）
    uni_df = work[["_time", "_event", "signature_score"]].copy()
    cph_uni, pen_uni, conv_uni = _fit_cox_with_audit(
        uni_df,
        duration_col="_time",
        event_col="_event",
        model_label="单因素 Cox 回归",
        CoxPHFitter=CoxPHFitter,
        warnings_list=warnings_list,
    )
    s_uni = cph_uni.summary.loc["signature_score"]
    ph_uni = _compute_cox_ph_diagnostics(
        cph_uni,
        uni_df,
        proportional_hazard_test=proportional_hazard_test,
        TimeTransformers=TimeTransformers,
        warnings_list=warnings_list,
        model_label="单因素 Cox 回归",
    )
    if ph_uni["ph_status"] != "ok":
        warnings_list.append(
            f"比例风险假设违背提醒：单因素 Cox 检验状态为 `{ph_uni['ph_status']}`"
            f"（ph_min_term_p={ph_uni['ph_min_term_p']:.4g}，ph_global_p={ph_uni['ph_global_p']:.4g}），"
            "请谨慎解读恒定 HR 假设或改用分层/时变模型复核。"
        )

    uni_cond, uni_vif = compute_design_collinearity(
        uni_df[["signature_score"]].to_numpy(dtype=np.float64), feature_idx=0
    )
    rows: list[dict[str, Any]] = [
        {
            "endpoint": endpoint_name,
            "endpoint_type": "time_to_event",
            "model": "univariate_cox",
            "n_patients": n_valid,
            "n_events": n_events,
            "n_censored": n_censored,
            "hr": round(float(s_uni["exp(coef)"]), 4),
            "ci_lower": round(float(s_uni["exp(coef) lower 95%"]), 4),
            "ci_upper": round(float(s_uni["exp(coef) upper 95%"]), 4),
            "p_value": float(s_uni["p"]),
            "bh_fdr": np.nan,
            "ph_pvalue": ph_uni["ph_pvalue"],
            "ph_violated": ph_uni["ph_violated"],
            "ph_min_term_p": ph_uni["ph_min_term_p"],
            "ph_global_p": ph_uni["ph_global_p"],
            "ph_status": ph_uni["ph_status"],
            "penalizer_used": pen_uni,
            "cox_converged": conv_uni,
            "concordance_index": round(float(cph_uni.concordance_index_), 4),
            "design_cond_number": float(uni_cond),
            "vif": float(uni_vif),
            "covariates_adjusted": "",
        }
    ]

    # 2) 多因素 Cox 与 EPV >= 10 自动降级门禁
    mv_status: dict[str, Any] = {
        "requested": bool(covariates),
        "executed": False,
        "downgraded_to_univariate": False,
        "epv": None,
        "reason": "未指定协变量，仅执行连续评分单因素 Cox 回归。",
    }
    if covariates:
        cov_df, cov_cols = _prepare_covariates(work, covariates)
        n_predictors = 1 + len(cov_cols)
        mv_data = pd.concat([work[["_time", "_event", "signature_score"]], cov_df], axis=1).dropna()
        n_mv_events = int((mv_data["_event"] == 1.0).sum())
        epv = n_mv_events / float(max(n_predictors, 1))
        mv_status["epv"] = round(epv, 2)
        mv_status["n_complete_patients"] = int(len(mv_data))
        mv_status["n_complete_events"] = n_mv_events
        mv_status["n_predictors"] = n_predictors

        if epv >= 10.0 and len(cov_cols) > 0:
            cph_mv, pen_mv, conv_mv = _fit_cox_with_audit(
                mv_data,
                duration_col="_time",
                event_col="_event",
                model_label="多因素 Cox 回归",
                CoxPHFitter=CoxPHFitter,
                warnings_list=warnings_list,
            )
            s_mv = cph_mv.summary.loc["signature_score"]
            ph_mv = _compute_cox_ph_diagnostics(
                cph_mv,
                mv_data,
                proportional_hazard_test=proportional_hazard_test,
                TimeTransformers=TimeTransformers,
                warnings_list=warnings_list,
                model_label="多因素 Cox 回归",
            )
            if ph_mv["ph_status"] != "ok":
                warnings_list.append(
                    f"比例风险假设违背提醒：多因素 Cox 检验状态为 `{ph_mv['ph_status']}`"
                    f"（ph_min_term_p={ph_mv['ph_min_term_p']:.4g}，ph_global_p={ph_mv['ph_global_p']:.4g}），"
                    "请谨慎解读恒定 HR 假设或改用分层/时变模型复核。"
                )
            mv_cond, mv_vif = compute_design_collinearity(
                mv_data[["signature_score", *cov_cols]].to_numpy(dtype=np.float64), feature_idx=0
            )
            _warn_collinearity_if_needed(
                design_cond_number=mv_cond,
                vif=mv_vif,
                model_label="多因素 Cox 回归",
                warnings_list=warnings_list,
            )
            rows.append(
                {
                    "endpoint": endpoint_name,
                    "endpoint_type": "time_to_event",
                    "model": "multivariate_cox",
                    "n_patients": int(len(mv_data)),
                    "n_events": n_mv_events,
                    "n_censored": int(len(mv_data) - n_mv_events),
                    "hr": round(float(s_mv["exp(coef)"]), 4),
                    "ci_lower": round(float(s_mv["exp(coef) lower 95%"]), 4),
                    "ci_upper": round(float(s_mv["exp(coef) upper 95%"]), 4),
                    "p_value": float(s_mv["p"]),
                    "bh_fdr": np.nan,
                    "ph_pvalue": ph_mv["ph_pvalue"],
                    "ph_violated": ph_mv["ph_violated"],
                    "ph_min_term_p": ph_mv["ph_min_term_p"],
                    "ph_global_p": ph_mv["ph_global_p"],
                    "ph_status": ph_mv["ph_status"],
                    "penalizer_used": pen_mv,
                    "cox_converged": conv_mv,
                    "concordance_index": round(float(cph_mv.concordance_index_), 4),
                    "design_cond_number": float(mv_cond),
                    "vif": float(mv_vif),
                    "covariates_adjusted": ",".join(cov_cols),
                }
            )
            mv_status["executed"] = True
            mv_status["reason"] = f"完整病例事件数 {n_mv_events}，平均每个变量事件数 EPV = {epv:.1f} >= 10，已完成多因素 Cox 校正。"
        else:
            mv_status["downgraded_to_univariate"] = True
            mv_status["reason"] = (
                f"共同完整病例仅含 {n_mv_events} 例事件，但模型含评分与协变量共 {n_predictors} 项，"
                f"事件数与变量数之比 EPV = {epv:.2f} < 10。强行拟合多因素 Cox 易导致参数过拟合失真，"
                "已按统计学规范自动降级为单因素 Cox 模型。"
            )

    res_df = _apply_separate_bh_fdr(pd.DataFrame(rows))

    # 3) 预设分位 KM 曲线图
    fig_info = _plot_km_curve(
        work,
        res_df.iloc[0],
        endpoint_name,
        split_rule,
        figures_dir,
        KaplanMeierFitter=KaplanMeierFitter,
        logrank_test=logrank_test,
        multivariate_logrank_test=multivariate_logrank_test,
    )
    outcome_attrition = {
        "non_positive_time_dropped": n_non_positive_time,
        "outcome_missing_dropped": n_missing_outcome,
        "final_modeled_patients": n_valid,
    }
    return res_df, mv_status, fig_info, outcome_attrition


def _format_ratio(val: float) -> float:
    """格式化 OR / CI 比率值：对 < 1e-4 的非零正值保留 4 位有效数字，避免 round(..., 4) 抹成 0.0。"""
    if not math.isfinite(val):
        return float(val)
    if val == 0.0:
        return 0.0
    if abs(val) < 1e-4:
        return float(f"{val:.4g}")
    return round(float(val), 4)


def _fit_logistic_robust(
    y: np.ndarray, x_df: pd.DataFrame
) -> dict[str, Any]:
    """拟合连续逻辑回归（纯 numpy+scipy 解析导数/LP 分离检测/完整 J Sigma J^T 协方差反算）。"""
    fit = fit_logistic_analytic(y, x_df, score_col="signature_score", l2_lambda=0.05)
    beta = float(fit["beta"])
    ci_lo_log = float(fit["log_ci_lower"])
    ci_hi_log = float(fit["log_ci_upper"])

    # 先在原始 log-odds 尺度完成 CI 计算，保留原始 log_or/log_ci，再防溢出裁剪取 exp 保证单调不穿 1
    clip_bound = 20.0
    if math.isfinite(beta) and math.isfinite(ci_lo_log) and math.isfinite(ci_hi_log):
        or_clipped = bool(
            abs(beta) > clip_bound or abs(ci_lo_log) > clip_bound or abs(ci_hi_log) > clip_bound
        )
        or_val = _format_ratio(float(math.exp(float(np.clip(beta, -clip_bound, clip_bound)))))
        ci_lo = _format_ratio(float(math.exp(float(np.clip(ci_lo_log, -clip_bound, clip_bound)))))
        ci_hi = _format_ratio(float(math.exp(float(np.clip(ci_hi_log, -clip_bound, clip_bound)))))
    else:
        or_clipped = False
        or_val = float("nan")
        ci_lo = float("nan")
        ci_hi = float("nan")

    return {
        "or": or_val,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "log_or": round(beta, 6) if math.isfinite(beta) else float("nan"),
        "log_ci_lower": round(ci_lo_log, 6) if math.isfinite(ci_lo_log) else float("nan"),
        "log_ci_upper": round(ci_hi_log, 6) if math.isfinite(ci_hi_log) else float("nan"),
        "or_clipped": or_clipped,
        "p_value": float(fit["p_value"]),
        "pred_probs": fit["pred_probs"],
        "converged": bool(fit["converged"]),
        "grad_inf_norm": float(fit["grad_inf_norm"]),
        "hessian_cond": float(fit["hessian_cond"]),
        "design_rank": int(fit["design_rank"]),
        "design_full_rank": bool(fit["design_full_rank"]),
        "design_cond_number": float(fit["design_cond_number"]),
        "vif": float(fit["vif"]),
        "separation_detected": bool(fit["separation_detected"]),
        "used_l2_fallback": bool(fit["used_l2_fallback"]),
        "penalizer_used": float(fit["penalizer_used"]),
        "inference_note": str(fit["inference_note"]),
    }


def _check_zero_score_variance(work: pd.DataFrame, warnings_list: list[str], label: str) -> None:
    """检查进入最终临床建模子集的特征评分是否存在零方差，若是则写入明确警告。"""
    vals = pd.to_numeric(work["signature_score"], errors="coerce").to_numpy(dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0 or float(np.nanstd(finite)) <= 1e-12:
        warnings_list.append(
            f"特征评分零方差提醒：进入最终 `{label}` 临床建模的有效患者子集中，`signature_score` 方差为 0（全部取值相同），"
            "模型无法有效区分风险梯度，请核查队列缺失格局或样本筛选条件。"
        )


def _run_binary(
    pt_df: pd.DataFrame,
    *,
    endpoint_name: str,
    event_col: str,
    covariates: list[str],
    figures_dir: Path,
    warnings_list: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, int]]:
    """二分类结局：纯 numpy+scipy 解析逻辑回归（OR/95% CI/BH-FDR/ROC-AUC/分离检测）+ EPV>=10 降级。"""
    e_col = _detect_col(pt_df, event_col, (event_col,))
    assert e_col is not None

    work = pt_df.copy()
    work["_y"] = _parse_binary_series(work[e_col], e_col, allow_missing=True)
    n_missing_outcome = int((work["_y"].isna() | work["signature_score"].isna()).sum())
    work = work.loc[work["_y"].notna() & work["signature_score"].notna()].copy()

    n_valid = int(len(work))
    n_pos = int((work["_y"] == 1.0).sum())
    n_neg = n_valid - n_pos
    n_minority = min(n_pos, n_neg)
    if n_valid < 6 or n_minority < 2:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INSUFFICIENT_BINARY_CLASSES",
            reason=f"二分类结局有效样本不足（阳性 {n_pos} 例、阴性 {n_neg} 例，每类至少需 2 例）。",
            suggestion="请核对 `--event-col` 编码（0/1）并确认队列同时包含两类结局患者。",
            details={"n_pos": n_pos, "n_neg": n_neg},
        )

    _check_zero_score_variance(work, warnings_list, endpoint_name)
    y_arr = work["_y"].values.astype(int)
    fit_u = _fit_logistic_robust(y_arr, work[["signature_score"]])
    if fit_u["used_l2_fallback"]:
        warnings_list.append(
            f"逻辑回归稳健回退提醒：单因素逻辑回归检测到完全/准完全分离或海森矩阵病态"
            f"（separation_detected={fit_u['separation_detected']}），已自动改用标准化 L2 惩罚极大似然估计"
            f"（penalizer={fit_u['penalizer_used']}，不惩罚截距）以避免 OR 系数发散，解读宽置信区间时请保持谨慎。"
        )
    pred_u = fit_u["pred_probs"]
    pt_df.loc[work.index, "pred_prob"] = pred_u
    auc_u, fpr_u, tpr_u, _ = roc_auc_and_curve(y_arr, pred_u)
    raw_auc_u, _, _, _ = roc_auc_and_curve(y_arr, work["signature_score"].values)

    rows: list[dict[str, Any]] = [
        {
            "endpoint": endpoint_name,
            "endpoint_type": "binary",
            "model": "univariate_logistic",
            "n_patients": n_valid,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "or": fit_u["or"],
            "ci_lower": fit_u["ci_lower"],
            "ci_upper": fit_u["ci_upper"],
            "log_or": fit_u["log_or"],
            "log_ci_lower": fit_u["log_ci_lower"],
            "log_ci_upper": fit_u["log_ci_upper"],
            "or_clipped": fit_u["or_clipped"],
            "p_value": fit_u["p_value"],
            "bh_fdr": np.nan,
            "roc_auc": round(auc_u, 4) if math.isfinite(auc_u) else np.nan,
            "apparent_roc_auc": round(auc_u, 4) if math.isfinite(auc_u) else np.nan,
            "auc_evaluation_scope": "apparent_in_sample",
            "raw_score_auc": round(raw_auc_u, 4) if math.isfinite(raw_auc_u) else np.nan,
            "converged": fit_u["converged"],
            "grad_inf_norm": fit_u["grad_inf_norm"],
            "hessian_cond": fit_u["hessian_cond"],
            "design_rank": fit_u["design_rank"],
            "design_full_rank": fit_u["design_full_rank"],
            "design_cond_number": fit_u["design_cond_number"],
            "vif": fit_u["vif"],
            "separation_detected": fit_u["separation_detected"],
            "used_l2_fallback": fit_u["used_l2_fallback"],
            "penalizer_used": fit_u["penalizer_used"],
            "inference_note": fit_u["inference_note"],
            "covariates_adjusted": "",
        }
    ]

    mv_status: dict[str, Any] = {
        "requested": bool(covariates),
        "executed": False,
        "downgraded_to_univariate": False,
        "epv": None,
        "reason": "未指定协变量，仅执行连续评分单因素逻辑回归。",
    }
    if covariates:
        cov_df, cov_cols = _prepare_covariates(work, covariates)
        n_predictors = 1 + len(cov_cols)
        mv_data = pd.concat([work[["_y", "signature_score"]], cov_df], axis=1).dropna()
        n_mv_min = int(min((mv_data["_y"] == 1.0).sum(), (mv_data["_y"] == 0.0).sum()))
        epv = n_mv_min / float(max(n_predictors, 1))
        mv_status["epv"] = round(epv, 2)
        mv_status["n_complete_patients"] = int(len(mv_data))
        mv_status["n_minority_events"] = n_mv_min
        mv_status["n_predictors"] = n_predictors

        if epv >= 10.0 and len(cov_cols) > 0:
            y_mv = mv_data["_y"].values.astype(int)
            fit_m = _fit_logistic_robust(y_mv, mv_data[["signature_score", *cov_cols]])
            if fit_m["used_l2_fallback"]:
                warnings_list.append(
                    f"逻辑回归稳健回退提醒：多因素逻辑回归检测到完全/准完全分离或海森矩阵病态"
                    f"（separation_detected={fit_m['separation_detected']}），已自动改用标准化 L2 惩罚极大似然估计"
                    f"（penalizer={fit_m['penalizer_used']}，不惩罚截距）。"
                )
            _warn_collinearity_if_needed(
                design_cond_number=fit_m["design_cond_number"],
                vif=fit_m["vif"],
                model_label="多因素逻辑回归",
                warnings_list=warnings_list,
            )
            auc_m, _, _, _ = roc_auc_and_curve(y_mv, fit_m["pred_probs"])
            raw_auc_m, _, _, _ = roc_auc_and_curve(y_mv, mv_data["signature_score"].values)
            rows.append(
                {
                    "endpoint": endpoint_name,
                    "endpoint_type": "binary",
                    "model": "multivariate_logistic",
                    "n_patients": int(len(mv_data)),
                    "n_positive": int((mv_data["_y"] == 1.0).sum()),
                    "n_negative": int((mv_data["_y"] == 0.0).sum()),
                    "or": fit_m["or"],
                    "ci_lower": fit_m["ci_lower"],
                    "ci_upper": fit_m["ci_upper"],
                    "log_or": fit_m["log_or"],
                    "log_ci_lower": fit_m["log_ci_lower"],
                    "log_ci_upper": fit_m["log_ci_upper"],
                    "or_clipped": fit_m["or_clipped"],
                    "p_value": fit_m["p_value"],
                    "bh_fdr": np.nan,
                    "roc_auc": round(auc_m, 4) if math.isfinite(auc_m) else np.nan,
                    "apparent_roc_auc": round(auc_m, 4) if math.isfinite(auc_m) else np.nan,
                    "auc_evaluation_scope": "apparent_in_sample",
                    "raw_score_auc": round(raw_auc_m, 4) if math.isfinite(raw_auc_m) else np.nan,
                    "converged": fit_m["converged"],
                    "grad_inf_norm": fit_m["grad_inf_norm"],
                    "hessian_cond": fit_m["hessian_cond"],
                    "design_rank": fit_m["design_rank"],
                    "design_full_rank": fit_m["design_full_rank"],
                    "design_cond_number": fit_m["design_cond_number"],
                    "vif": fit_m["vif"],
                    "separation_detected": fit_m["separation_detected"],
                    "used_l2_fallback": fit_m["used_l2_fallback"],
                    "penalizer_used": fit_m["penalizer_used"],
                    "inference_note": fit_m["inference_note"],
                    "covariates_adjusted": ",".join(cov_cols),
                }
            )
            mv_status["executed"] = True
            mv_status["reason"] = f"少数类样本数 {n_mv_min}，EPV = {epv:.1f} >= 10，已完成多因素逻辑回归校正。"
        else:
            mv_status["downgraded_to_univariate"] = True
            mv_status["reason"] = (
                f"二分类结局少数类样本仅 {n_mv_min} 例，变量共 {n_predictors} 项，"
                f"EPV = {epv:.2f} < 10，已自动降级为单因素逻辑回归，避免模型过拟合。"
            )

    res_df = _apply_separate_bh_fdr(pd.DataFrame(rows))

    fig_info = _plot_binary_outcome(work, res_df.iloc[0], fpr_u, tpr_u, endpoint_name, figures_dir)
    outcome_attrition = {
        "outcome_missing_dropped": n_missing_outcome,
        "final_modeled_patients": n_valid,
    }
    return res_df, mv_status, fig_info, outcome_attrition


def _run_continuous(
    pt_df: pd.DataFrame,
    *,
    endpoint_name: str,
    value_col: str,
    covariates: list[str],
    figures_dir: Path,
    warnings_list: list[str],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, int]]:
    """连续临床严重度结局：Spearman 秩相关 + OLS+HC3（含验秩与高杠杆保护）+ 近似偏 Spearman。"""
    v_col = _detect_col(pt_df, value_col, (value_col,))
    assert v_col is not None

    work = pt_df.copy()
    work["_val"] = pd.to_numeric(work[v_col], errors="coerce")
    n_missing_outcome = int((work["_val"].isna() | work["signature_score"].isna()).sum())
    work = work.loc[work["_val"].notna() & work["signature_score"].notna()].copy()

    n_valid = int(len(work))
    if n_valid < 5:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="INSUFFICIENT_CONTINUOUS_SAMPLES",
            reason=f"连续临床指标 `{v_col}` 的有效患者数仅 {n_valid} 例（至少需 5 例），无法建立稳健回归模型。",
            suggestion="请检查 `--value-col` 是否为数值列且缺失值比例未过高。",
        )
    _check_zero_score_variance(work, warnings_list, endpoint_name)

    y_uni = work["_val"].to_numpy(dtype=np.float64)
    x_uni = work["signature_score"].to_numpy(dtype=np.float64)
    rho, sp_p = stats.spearmanr(x_uni, y_uni)
    X_uni = np.column_stack([np.ones(n_valid, dtype=np.float64), x_uni])
    ols_u = fit_ols_with_hc3(y_uni, X_uni, feature_idx=1)

    if not ols_u["design_full_rank"] or not ols_u["hc3_valid"]:
        warnings_list.append(
            f"连续回归稳健推断失效提醒：单因素线性模型设计矩阵秩亏或存在高杠杆样本"
            f"（design_full_rank={ols_u['design_full_rank']}，max_leverage={ols_u['max_leverage']:.4g}），"
            "已将失效的 HC3 标准误、置信区间与 P 值置为 NaN，严禁输出虚假有效推断。"
        )

    def _r4(v: float) -> float:
        return round(float(v), 4) if math.isfinite(float(v)) else np.nan

    rows: list[dict[str, Any]] = [
        {
            "endpoint": endpoint_name,
            "endpoint_type": "continuous",
            "model": "univariate_linear",
            "n_patients": n_valid,
            "spearman_rho": _r4(float(rho)),
            "spearman_p": float(sp_p),
            "beta": _r4(ols_u["beta"]),
            "se": float(ols_u["se"]),
            "ci_lower": _r4(ols_u["ci_lower"]),
            "ci_upper": _r4(ols_u["ci_upper"]),
            "p_value": float(ols_u["p_value"]),
            "bh_fdr": np.nan,
            "hc3_se": float(ols_u["hc3_se"]),
            "hc3_ci_lower": _r4(ols_u["hc3_ci_lower"]),
            "hc3_ci_upper": _r4(ols_u["hc3_ci_upper"]),
            "hc3_p_value": float(ols_u["hc3_p_value"]),
            "hc3_bh_fdr": np.nan,
            "design_rank": int(ols_u["design_rank"]),
            "design_full_rank": bool(ols_u["design_full_rank"]),
            "design_cond_number": float(ols_u["design_cond_number"]),
            "vif": float(ols_u["vif"]),
            "max_leverage": round(float(ols_u["max_leverage"]), 6) if math.isfinite(ols_u["max_leverage"]) else np.nan,
            "hc3_valid": bool(ols_u["hc3_valid"]),
            "partial_spearman_rho": np.nan,
            "partial_spearman_df": np.nan,
            "partial_spearman_ci_lower": np.nan,
            "partial_spearman_ci_upper": np.nan,
            "partial_spearman_p": np.nan,
            "partial_spearman_valid": False,
            "r_squared": _r4(ols_u["r_squared"]),
            "covariates_adjusted": "",
        }
    ]

    mv_status: dict[str, Any] = {
        "requested": bool(covariates),
        "executed": False,
        "downgraded_to_univariate": False,
        "samples_per_predictor": None,
        "reason": "未指定协变量，仅执行 Spearman 相关与单因素线性回归。",
    }
    if covariates:
        cov_df, cov_cols, cov_source_map = _prepare_covariates_with_sources(work, covariates)
        n_predictors = 1 + len(cov_cols)
        mv_data = pd.concat([work[["_val", "signature_score"]], cov_df], axis=1).dropna()
        spp = len(mv_data) / float(max(n_predictors, 1))
        mv_status["samples_per_predictor"] = round(spp, 2)
        mv_status["n_complete_patients"] = int(len(mv_data))
        mv_status["n_predictors"] = n_predictors

        if spp >= 10.0 and len(cov_cols) > 0:
            y_mv = mv_data["_val"].to_numpy(dtype=np.float64)
            x_mv = mv_data["signature_score"].to_numpy(dtype=np.float64)
            mv_rho, mv_sp_p = stats.spearmanr(x_mv, y_mv)
            X_mv = np.column_stack(
                [
                    np.ones(len(mv_data), dtype=np.float64),
                    mv_data[["signature_score", *cov_cols]].to_numpy(dtype=np.float64),
                ]
            )
            ols_m = fit_ols_with_hc3(y_mv, X_mv, feature_idx=1)

            if not ols_m["design_full_rank"]:
                warnings_list.append(
                    f"多因素连续回归共线性秩亏提醒：设计矩阵共 {ols_m['p']} 列但实际秩仅 {ols_m['design_rank']}（design_full_rank=False），"
                    "存在多变量完全共线，已将 hc3_valid 置为 False 且将失效的 HC3 统计量置为 NaN，严禁输出虚假有效 P 值。"
                )
            elif not ols_m["hc3_valid"]:
                warnings_list.append(
                    f"多因素连续回归高杠杆失效提醒：完整病例最大杠杆 max_leverage={ols_m['max_leverage']:.6f} >= 1-1e-8"
                    "（常见于单例哑变量导致 h_i=1 使 HC3 分母为零），已将 hc3_valid 置为 False 且将 HC3 统计量置为 NaN。"
                )
            _warn_collinearity_if_needed(
                design_cond_number=float(ols_m["design_cond_number"]),
                vif=float(ols_m["vif"]),
                model_label="多因素连续回归",
                warnings_list=warnings_list,
            )

            # 按编码列到原始列名的精确映射提取活跃协变量，严禁前缀猜测以防同名/前缀碰撞导致样本集不同源
            active_raw_cov_cols = list(
                dict.fromkeys(cov_source_map[c] for c in cov_cols if c in cov_source_map)
            )
            ps_res = approx_partial_spearman(
                x_mv,
                y_mv,
                work.loc[mv_data.index, active_raw_cov_cols],
            )
            if not ps_res["valid"]:
                warnings_list.append(
                    f"近似偏 Spearman 降级提醒：完整病例残差自由度不足（df={ps_res['df']}）或残差方差为零，"
                    "partial_spearman_valid 已置为 False。"
                )

            rows.append(
                {
                    "endpoint": endpoint_name,
                    "endpoint_type": "continuous",
                    "model": "multivariate_linear",
                    "n_patients": int(len(mv_data)),
                    "spearman_rho": _r4(float(mv_rho)),
                    "spearman_p": float(mv_sp_p),
                    "beta": _r4(ols_m["beta"]),
                    "se": float(ols_m["se"]),
                    "ci_lower": _r4(ols_m["ci_lower"]),
                    "ci_upper": _r4(ols_m["ci_upper"]),
                    "p_value": float(ols_m["p_value"]),
                    "bh_fdr": np.nan,
                    "hc3_se": float(ols_m["hc3_se"]),
                    "hc3_ci_lower": _r4(ols_m["hc3_ci_lower"]),
                    "hc3_ci_upper": _r4(ols_m["hc3_ci_upper"]),
                    "hc3_p_value": float(ols_m["hc3_p_value"]),
                    "hc3_bh_fdr": np.nan,
                    "design_rank": int(ols_m["design_rank"]),
                    "design_full_rank": bool(ols_m["design_full_rank"]),
                    "design_cond_number": float(ols_m["design_cond_number"]),
                    "vif": float(ols_m["vif"]),
                    "max_leverage": round(float(ols_m["max_leverage"]), 6) if math.isfinite(ols_m["max_leverage"]) else np.nan,
                    "hc3_valid": bool(ols_m["hc3_valid"]),
                    "partial_spearman_rho": _r4(ps_res["rho"]),
                    "partial_spearman_df": int(ps_res["df"]) if ps_res["valid"] else np.nan,
                    "partial_spearman_ci_lower": _r4(ps_res["ci_lower"]),
                    "partial_spearman_ci_upper": _r4(ps_res["ci_upper"]),
                    "partial_spearman_p": float(ps_res["p_value"]),
                    "partial_spearman_valid": bool(ps_res["valid"]),
                    "r_squared": _r4(ols_m["r_squared"]),
                    "covariates_adjusted": ",".join(cov_cols),
                }
            )
            mv_status["executed"] = True
            mv_status["reason"] = f"完整样本数 {len(mv_data)}，平均每变量样本数 {spp:.1f} >= 10，已完成多因素线性回归校正（含 HC3 与近似偏 Spearman）。"
        else:
            mv_status["downgraded_to_univariate"] = True
            mv_status["reason"] = (
                f"连续结局完整病例 {len(mv_data)} 例，每变量样本数仅 {spp:.1f} < 10，"
                "已自动降级为单因素线性回归以避免过拟合。"
            )

    res_df = _apply_separate_bh_fdr(pd.DataFrame(rows), p_col="p_value", fdr_col="bh_fdr")
    res_df = _apply_separate_bh_fdr(res_df, p_col="hc3_p_value", fdr_col="hc3_bh_fdr")

    fig_info = _plot_continuous_scatter(work, res_df.iloc[0], endpoint_name, figures_dir)
    outcome_attrition = {
        "outcome_missing_dropped": n_missing_outcome,
        "final_modeled_patients": n_valid,
    }
    return res_df, mv_status, fig_info, outcome_attrition


# ---------------------------------------------------------------------------
# 学术图表绘制（300 dpi PNG + 可编辑 SVG）
# ---------------------------------------------------------------------------


def _plot_km_curve(
    work: pd.DataFrame,
    uni_row: pd.Series,
    endpoint_name: str,
    split_rule: str,
    figures_dir: Path,
    *,
    KaplanMeierFitter: Any,
    logrank_test: Any,
    multivariate_logrank_test: Any,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))

    order = ["High", "Mid", "Low"] if split_rule == "tertile" else ["High", "Low"]
    present_groups = [g for g in order if (work["score_group"] == g).any()]
    color_map = {"High": HIGH_LOW_COLORS["high"], "Mid": ACADEMIC_PALETTE[4], "Low": HIGH_LOW_COLORS["low"]}

    for grp in present_groups:
        sub = work.loc[work["score_group"] == grp]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["_time"].values, event_observed=sub["_event"].values, label=f"{grp} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color_map.get(grp, ACADEMIC_PALETTE[0]), linewidth=2.0)

    # Log-rank 检验仅用于辅助展示预设分位差异
    if len(present_groups) == 2:
        g1 = work.loc[work["score_group"] == present_groups[0]]
        g2 = work.loc[work["score_group"] == present_groups[1]]
        lr_p = float(logrank_test(g1["_time"], g2["_time"], g1["_event"], g2["_event"]).p_value)
    elif len(present_groups) >= 3:
        lr_p = float(multivariate_logrank_test(work["_time"], work["score_group"], work["_event"]).p_value)
    else:
        lr_p = float("nan")

    annot = (
        f"Continuous Cox HR = {uni_row['hr']:.2f} "
        f"(95% CI: {uni_row['ci_lower']:.2f}–{uni_row['ci_upper']:.2f})\n"
        f"BH-FDR = {uni_row['bh_fdr']:.3g} | PH test p = {uni_row['ph_pvalue']:.3g}\n"
        f"Log-rank ({split_rule}) p = {lr_p:.3g}"
    )
    ax.text(
        0.03,
        0.05,
        annot,
        transform=ax.transAxes,
        fontsize=8.5,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9F9", "edgecolor": "#D5D8DC"},
    )
    ax.set_xlabel("Follow-up Time")
    ax.set_ylabel("Event-Free Probability")
    ax.set_title(f"Kaplan-Meier Survival Curve ({endpoint_name}, {split_rule} split)")
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="upper right")
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, f"km_{endpoint_name}", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": f"km_{endpoint_name}",
        "title": f"Kaplan-Meier Survival Curve ({endpoint_name})",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/validation_results.csv",
        "audit": {
            "source_data": "tables/patient_scores.csv",
            "source_is_private": True,
            "clipped_significant_points": 0,
            "plotted_color_categories": list(present_groups),
            "legend_color_categories": list(present_groups),
            "x_axis_units": ["follow_up_time"],
            "omitted_opposing_members": 0,
        },
    }


def _plot_binary_outcome(
    work: pd.DataFrame,
    uni_row: pd.Series,
    fpr: np.ndarray,
    tpr: np.ndarray,
    endpoint_name: str,
    figures_dir: Path,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.4))

    neg_scores = work.loc[work["_y"] == 0, "signature_score"].values
    pos_scores = work.loc[work["_y"] == 1, "signature_score"].values

    bp = ax1.boxplot(
        [neg_scores, pos_scores],
        tick_labels=[f"Negative\n(n={len(neg_scores)})", f"Positive\n(n={len(pos_scores)})"],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], [HIGH_LOW_COLORS["low"], HIGH_LOW_COLORS["high"]], strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    rng = np.random.default_rng(0)
    for idx_pos, vals, color in [(1, neg_scores, HIGH_LOW_COLORS["low"]), (2, pos_scores, HIGH_LOW_COLORS["high"])]:
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax1.scatter(idx_pos + jitter, vals, s=22, color=color, alpha=0.8, edgecolors="white", linewidths=0.4)
    ax1.set_ylabel("Signature Score")
    ax1.set_title(
        f"{endpoint_name}\nOR={uni_row['or']:.3g} ({uni_row['ci_lower']:.3g}–{uni_row['ci_upper']:.3g}), FDR={uni_row['bh_fdr']:.3g}"
    )

    dir_note = " (protective OR<1)" if float(uni_row["log_or"]) < 0 else ""
    ax2.plot(fpr, tpr, color=HIGH_LOW_COLORS["high"], linewidth=2.2, label=f"AUC = {uni_row['roc_auc']:.3f}{dir_note}")
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#7F8C8D", linewidth=1.0)
    ax2.set_xlabel("False Positive Rate (1 - Specificity)")
    ax2.set_ylabel("True Positive Rate (Sensitivity)")
    ax2.set_title(f"ROC Curve ({endpoint_name})")
    ax2.legend(loc="lower right")
    fig.tight_layout()

    saved = save_figure(fig, figures_dir, f"binary_{endpoint_name}", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": f"binary_{endpoint_name}",
        "title": f"Binary Outcome Association & ROC ({endpoint_name})",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/validation_results.csv",
        "audit": {
            "source_data": "tables/patient_scores.csv",
            "source_is_private": True,
            "clipped_significant_points": 0,
            "plotted_color_categories": ["Negative", "Positive"],
            "legend_color_categories": ["Negative", "Positive"],
            "x_axis_units": ["outcome_group_and_fpr"],
            "omitted_opposing_members": 0,
        },
    }


def _plot_continuous_scatter(
    work: pd.DataFrame,
    uni_row: pd.Series,
    endpoint_name: str,
    figures_dir: Path,
) -> dict[str, Any]:
    apply_academic_style(font_size=10.0)
    x = work["signature_score"].values.astype(np.float64)
    y = work["_val"].values.astype(np.float64)

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.scatter(
        x,
        y,
        s=34,
        color=ACADEMIC_PALETTE[0],
        alpha=0.82,
        edgecolors="white",
        linewidths=0.5,
        label="Patients",
    )

    # 纯 numpy+scipy 拟合直线与 95% 置信带
    x_grid = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    mean_pred, ci_lo, ci_hi = ols_prediction_band(x, y, x_grid, alpha=0.05)
    ax.plot(x_grid, mean_pred, color=HIGH_LOW_COLORS["high"], linewidth=2.0, label="OLS fit (95% CI)")
    ax.fill_between(
        x_grid,
        ci_lo,
        ci_hi,
        color=HIGH_LOW_COLORS["high"],
        alpha=0.16,
    )

    annot = (
        f"n = {int(uni_row['n_patients'])}\n"
        f"Spearman rho = {uni_row['spearman_rho']:.3f} (p = {uni_row['spearman_p']:.3g})\n"
        f"Linear Beta = {uni_row['beta']:.2f} (95% CI: {uni_row['ci_lower']:.2f}–{uni_row['ci_upper']:.2f})\n"
        f"BH-FDR = {uni_row['bh_fdr']:.3g}"
    )
    ax.text(
        0.04,
        0.96,
        annot,
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9F9", "edgecolor": "#D5D8DC"},
    )
    ax.set_xlabel("Signature Score")
    ax.set_ylabel(endpoint_name)
    ax.set_title(f"Continuous Clinical Severity Association ({endpoint_name})")
    ax.legend(loc="lower right")
    fig.tight_layout()

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    clipped_cnt = int(np.sum((x < xlim[0]) | (x > xlim[1]) | (y < ylim[0]) | (y > ylim[1])))

    saved = save_figure(fig, figures_dir, f"continuous_{endpoint_name}", formats=("png", "svg"), dpi=300)
    plt.close(fig)
    png_sha = _sha256_file(Path(saved["png"]))
    svg_sha = _sha256_file(Path(saved["svg"]))
    return {
        "id": f"continuous_{endpoint_name}",
        "title": f"Continuous Severity Association ({endpoint_name})",
        "png": f"figures/{Path(saved['png']).name}",
        "svg": f"figures/{Path(saved['svg']).name}",
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "vector_sha256": svg_sha,
        "source_table": "tables/validation_results.csv",
        "audit": {
            "source_data": "tables/patient_scores.csv",
            "source_is_private": True,
            "clipped_significant_points": clipped_cnt,
            "plotted_color_categories": ["Patients", "OLS fit (95% CI)"],
            "legend_color_categories": ["Patients", "OLS fit (95% CI)"],
            "x_axis_units": ["signature_score"],
            "omitted_opposing_members": 0,
        },
    }


def _compute_member_gene_directions(
    pt_expr: pd.DataFrame,
    pt_meta: pd.DataFrame,
    matched_genes: list[str],
    *,
    patient_col: str,
    endpoint_type: str,
    time_col: str | None,
    event_col: str | None,
    value_col: str | None,
    primary_result: dict[str, Any],
    log2_transformed: bool,
) -> tuple[pd.DataFrame, int]:
    """针对全部匹配特征成员基因计算与主临床终点的单基因方向、效应量与反向成员审计计数。"""
    # 确定主通路方向符号
    pathway_sign = 0.0
    if endpoint_type == "continuous":
        eff_main = primary_result.get("beta", np.nan)
        if not (isinstance(eff_main, (int, float)) and math.isfinite(float(eff_main))):
            eff_main = primary_result.get("spearman_rho", np.nan)
        if isinstance(eff_main, (int, float)) and math.isfinite(float(eff_main)) and float(eff_main) != 0.0:
            pathway_sign = 1.0 if float(eff_main) > 0.0 else -1.0
    elif endpoint_type == "binary":
        eff_main = primary_result.get("log_or", np.nan)
        if isinstance(eff_main, (int, float)) and math.isfinite(float(eff_main)) and float(eff_main) != 0.0:
            pathway_sign = 1.0 if float(eff_main) > 0.0 else -1.0
    else:
        hr_main = primary_result.get("hr", np.nan)
        if isinstance(hr_main, (int, float)) and math.isfinite(float(hr_main)) and float(hr_main) > 0.0:
            log_hr = math.log(float(hr_main))
            if abs(log_hr) > 1e-12:
                pathway_sign = 1.0 if log_hr > 0.0 else -1.0

    # 与评分保持一致的表达尺度
    sub_expr = pt_expr.loc[matched_genes].astype(np.float64).copy()
    if log2_transformed:
        sub_expr = np.log2(sub_expr.clip(lower=0.0) + 1.0)

    work = pt_meta.copy()
    pids_col = work[patient_col].astype(str)
    if endpoint_type == "continuous":
        v_col = _detect_col(work, value_col, (value_col,)) if value_col else None
        if v_col is None:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="MISSING_OUTCOME_COLUMN",
                reason=f"计算成员基因方向时找不到连续结局列 `{value_col}`。",
                suggestion="请检查 `--value-col` 是否存在于临床元数据表中。",
            )
        work["_outcome_y"] = pd.to_numeric(work[v_col], errors="coerce")
        valid_outcome = work["_outcome_y"].notna()
    elif endpoint_type == "binary":
        e_col = _detect_col(work, event_col, (event_col,)) if event_col else None
        if e_col is None:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="MISSING_OUTCOME_COLUMN",
                reason=f"计算成员基因方向时找不到二分类结局列 `{event_col}`。",
                suggestion="请检查 `--event-col` 是否存在于临床元数据表中。",
            )
        work["_outcome_y"] = _parse_binary_series(work[e_col], e_col, allow_missing=True)
        valid_outcome = work["_outcome_y"].notna()
    else:
        t_col = _detect_col(work, time_col, (time_col,)) if time_col else None
        e_col = _detect_col(work, event_col, (event_col,)) if event_col else None
        if t_col is None or e_col is None:
            raise ValidationError(
                exit_code=EXIT_DATA,
                error_code="MISSING_OUTCOME_COLUMN",
                reason=f"计算成员基因方向时找不到生存结局列（time=`{time_col}`，event=`{event_col}`）。",
                suggestion="请检查 `--time-col` 与 `--event-col` 是否存在于临床元数据表中。",
            )
        work["_outcome_t"] = pd.to_numeric(work[t_col], errors="coerce")
        work["_outcome_e"] = _parse_binary_series(work[e_col], e_col, allow_missing=True)
        valid_outcome = work["_outcome_t"].notna() & (work["_outcome_t"] > 0) & work["_outcome_e"].notna()

    work = work.loc[valid_outcome].copy()
    aligned_pids = pids_col.loc[work.index].tolist()
    n_total = len(aligned_pids)
    CoxPHFitter = _import_lifelines()[0] if endpoint_type == "time_to_event" else None

    rows: list[dict[str, Any]] = []
    for gene in matched_genes:
        g_series = sub_expr.loc[gene].reindex(aligned_pids)
        g_vals = g_series.to_numpy(dtype=np.float64)
        finite_mask = np.isfinite(g_vals)
        missing_rate = float(1.0 - np.mean(finite_mask)) if n_total > 0 else 1.0
        n_obs = int(np.sum(finite_mask))
        eff = float("nan")
        pval = float("nan")
        metric_name = (
            "beta" if endpoint_type == "continuous" else ("log_or" if endpoint_type == "binary" else "log_hr")
        )

        if n_obs >= 5 and float(np.nanstd(g_vals[finite_mask])) > 1e-12:
            g_c = g_vals[finite_mask]
            if endpoint_type == "continuous":
                y_c = work["_outcome_y"].to_numpy(dtype=np.float64)[finite_mask]
                X_g = np.column_stack([np.ones(n_obs, dtype=np.float64), g_c])
                fit_g = fit_ols_with_hc3(y_c, X_g, feature_idx=1)
                eff = float(fit_g["beta"])
                pval = float(fit_g["p_value"])
            elif endpoint_type == "binary":
                y_c = work["_outcome_y"].to_numpy(dtype=np.float64)[finite_mask]
                n_pos_g = int(np.sum(y_c > 0.5))
                n_neg_g = n_obs - n_pos_g
                if n_pos_g >= 2 and n_neg_g >= 2:
                    fit_g = fit_logistic_analytic(
                        y_c,
                        pd.DataFrame({"signature_score": g_c}),
                        score_col="signature_score",
                    )
                    eff = float(fit_g["beta"])
                    pval = float(fit_g["p_value"])
            else:
                t_c = work["_outcome_t"].to_numpy(dtype=np.float64)[finite_mask]
                e_c = work["_outcome_e"].to_numpy(dtype=np.float64)[finite_mask]
                if int(np.sum(e_c > 0.5)) >= 3 and CoxPHFitter is not None:
                    df_g = pd.DataFrame({"_t": t_c, "_e": e_c, "_g": g_c})
                    for pen in (0.0, 0.05):
                        try:
                            cph_g = CoxPHFitter(penalizer=pen) if pen > 0.0 else CoxPHFitter()
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                cph_g.fit(df_g, duration_col="_t", event_col="_e")
                            eff = float(cph_g.params_.loc["_g"])
                            pval = float(cph_g.summary.loc["_g", "p"])
                            if math.isfinite(eff) and math.isfinite(pval):
                                break
                        except Exception:
                            continue

        if math.isfinite(eff) and abs(eff) > 1e-12:
            direction = "positive" if eff > 0.0 else "negative"
        else:
            direction = "neutral"
        opposes = bool(
            pathway_sign != 0.0 and math.isfinite(eff) and (eff * pathway_sign < -1e-12)
        )
        rows.append(
            {
                "gene": str(gene),
                "effect_metric": metric_name,
                "effect": round(eff, 6) if math.isfinite(eff) else np.nan,
                "direction": direction,
                "p_value": pval if math.isfinite(pval) else np.nan,
                "opposes_pathway_direction": opposes,
                "missing_rate": round(missing_rate, 6),
                "n_patients": n_obs,
            }
        )

    mem_df = pd.DataFrame(
        rows,
        columns=[
            "gene",
            "effect_metric",
            "effect",
            "direction",
            "p_value",
            "opposes_pathway_direction",
            "missing_rate",
            "n_patients",
        ],
    )
    if mem_df.empty:
        return mem_df, 0
    n_sig_opposing = int(
        (
            mem_df["opposes_pathway_direction"].astype(bool)
            & (pd.to_numeric(mem_df["p_value"], errors="coerce").fillna(1.0) < 0.05)
        ).sum()
    )
    return mem_df, n_sig_opposing


# ---------------------------------------------------------------------------
# run 子命令主流程
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace, raw_argv: list[str]) -> int:
    if int(args.candidate_family_size) < 1:
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="INVALID_FAMILY_SIZE",
            reason=f"`--candidate-family-size` 必须为正整数（>= 1），当前值为 {args.candidate_family_size}。",
            suggestion="请传入 >= 1 的整数（如 `--candidate-family-size 20`）后重试。",
        )
    # 前置参数一致性检查
    if args.endpoint_type == "time_to_event" and (not args.time_col or not args.event_col):
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="MISSING_SURVIVAL_COLS",
            reason="时间-事件结局（`time_to_event`）必须同时指定 `--time-col` 和 `--event-col`。",
            suggestion="请补充生存时间列与事件状态列参数后重新运行。",
        )
    if args.endpoint_type == "binary" and not args.event_col:
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="MISSING_BINARY_EVENT_COL",
            reason="二分类结局（`binary`）必须指定 `--event-col`。",
            suggestion="请传入二分类结局列名（如 `--event-col met_5yr`）后重试。",
        )
    if args.endpoint_type == "continuous" and not args.value_col:
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="MISSING_CONTINUOUS_VALUE_COL",
            reason="连续临床指标结局（`continuous`）必须指定 `--value-col`。",
            suggestion="请传入连续结局数值列名（如 `--value-col severity`）后重试。",
        )

    if args.endpoint_type == "time_to_event":
        # 仅生存分析终点延迟校验 lifelines 依赖（缺失时返回退出码 2 / OPTIONAL_DEPENDENCY_MISSING）
        _import_lifelines()

    matrix_path = Path(args.matrix)
    meta_path = Path(args.metadata)
    sig_path = Path(args.signature)
    gene_map_path = Path(args.gene_map) if args.gene_map else None
    family_pvalues_path = Path(args.family_pvalues_file) if args.family_pvalues_file else None
    out_dir = Path(args.output_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"

    # 前置安全门禁：所有输出目录与输入路径执行逐级 lstat 拒绝 symlink
    _assert_safe_write_target(out_dir, "输出目录（--output-dir）")
    _assert_safe_write_target(tables_dir, "底表输出目录（tables）")
    _assert_safe_write_target(figures_dir, "图表输出目录（figures）")
    _assert_safe_input_path(matrix_path, "表达矩阵（--matrix）")
    _assert_safe_input_path(meta_path, "临床元数据（--metadata）")
    _assert_safe_input_path(sig_path, "特征基因（--signature）")
    if gene_map_path is not None:
        _assert_safe_input_path(gene_map_path, "跨平台基因映射表（--gene-map）")
    if family_pvalues_path is not None:
        _assert_safe_input_path(family_pvalues_path, "检验族 P 值汇总文件（--family-pvalues-file）")
    external_family_pvalues = (
        _load_family_pvalues(family_pvalues_path) if family_pvalues_path is not None else None
    )

    # 1. 读取元数据（强制 ID 与分期/部位列按字符串读入，严禁吞掉前导零）、特征基因与表达矩阵
    meta_df = _read_metadata(
        meta_path,
        explicit_str_cols=[
            c
            for c in (
                args.sample_col,
                args.patient_col,
                args.stage_col,
                args.unit_col,
                args.exclude_baseline_event_col,
            )
            if c
        ],
    )
    sample_col = _detect_col(meta_df, args.sample_col, ("sample_id", "sample", "barcode", "geo_accession", "file_name"))
    if not sample_col:
        raise ValidationError(
            exit_code=EXIT_DATA,
            error_code="MISSING_SAMPLE_COL",
            reason="临床元数据中未能自动识别样本编号列。",
            suggestion="请通过 `--sample-col` 显式指定样本编号列名后重试。",
        )
    detected_patient_col = _detect_col(
        meta_df, args.patient_col, ("patient_id", "case_id", "submitter_id", "patient")
    )
    patient_col = detected_patient_col or sample_col
    patient_identity_unverified = bool(
        (detected_patient_col is None) and (not bool(args.assume_one_sample_per_patient))
    )

    warnings_list: list[str] = []
    if patient_identity_unverified:
        warnings_list.append(
            f"患者身份未核实告警：临床元数据未检测到独立患者编号列（当前暂借样本列 `{sample_col}` 替代），"
            "且未显式传入 `--assume-one-sample-per-patient` 声明一患一样本；结果仅限探索参考，请核实是否存在同患者多样本重复。"
        )
    sig_genes = _load_signature_genes(sig_path)
    raw_mat, mat_info = _load_bulk_matrix(matrix_path, meta_df, sample_col, norm_col=args.norm_col)
    norm_mat, map_info, gene_map_audit_df, gene_provenance, blocked_by_target = (
        _apply_gene_map_and_normalize_index(raw_mat, gene_map_path, warnings_list=warnings_list)
    )

    # 2. 先执行患者对齐、防同患者多病程/多部位混并、同患者结局冲突检查与初诊已发生事件剔除
    outcome_check_cols = [
        c
        for c in (
            args.time_col if args.endpoint_type == "time_to_event" else None,
            args.event_col if args.endpoint_type in {"time_to_event", "binary"} else None,
            args.value_col if args.endpoint_type == "continuous" else None,
            args.exclude_baseline_event_col,
        )
        if c
    ]
    pt_expr, pt_meta, attrition = _align_patients_and_filter(
        norm_mat,
        meta_df,
        sample_col=sample_col,
        patient_col=patient_col,
        stage_col=args.stage_col,
        baseline_stage=args.baseline_stage,
        exclude_baseline_event_col=args.exclude_baseline_event_col,
        unit_col=args.unit_col,
        outcome_cols=outcome_check_cols,
        warnings_list=warnings_list,
    )

    # 3. 在患者纳排折叠后的实际分析矩阵（pt_expr）上执行有效基因匹配与覆盖率双门槛核查（不达标直接返回 20）
    match_df, matched_genes, cov_info, cov_warnings = _match_signature_with_thresholds(
        pt_expr,
        sig_genes,
        min_coverage=float(args.min_coverage),
        min_matched_genes=int(args.min_matched_genes),
        gene_provenance=gene_provenance,
        blocked_by_target=blocked_by_target,
    )
    warnings_list.extend(cov_warnings)

    # 4. 患者级连续评分（遵循显式 --expression-scale）
    scores, groups, log2_transformed = _compute_patient_scores(
        pt_expr,
        matched_genes,
        method=args.score_method,
        split_rule=args.split_rule,
        seed=int(args.seed),
        expression_scale=args.expression_scale,
        warnings_list=warnings_list,
    )
    pt_meta["signature_score"] = pt_meta[patient_col].map(scores).astype(float)
    pt_meta["score_group"] = pt_meta[patient_col].map(groups).astype(str)

    # 5. 解析协变量列表并按三类终点严格分治
    covariates = [c.strip() for c in (args.covariates or "").split(",") if c.strip()]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.endpoint_type == "time_to_event":
        res_df, mv_status, fig_info, outcome_attrition = _run_time_to_event(
            pt_meta,
            endpoint_name=args.endpoint_name,
            time_col=args.time_col,
            event_col=args.event_col,
            covariates=covariates,
            split_rule=args.split_rule,
            figures_dir=figures_dir,
            warnings_list=warnings_list,
        )
    elif args.endpoint_type == "binary":
        res_df, mv_status, fig_info, outcome_attrition = _run_binary(
            pt_meta,
            endpoint_name=args.endpoint_name,
            event_col=args.event_col,
            covariates=covariates,
            figures_dir=figures_dir,
            warnings_list=warnings_list,
        )
    else:
        res_df, mv_status, fig_info, outcome_attrition = _run_continuous(
            pt_meta,
            endpoint_name=args.endpoint_name,
            value_col=args.value_col,
            covariates=covariates,
            figures_dir=figures_dir,
            warnings_list=warnings_list,
        )
    attrition.update(outcome_attrition)

    # 5.5 统一计算主检验族 BH-FDR、区分单/多因素结果并产出全成员基因方向披露表
    res_df = _apply_family_bh_fdr(
        res_df,
        family_size=int(args.candidate_family_size),
        external_pvalues=external_family_pvalues,
    )
    uni_rows = res_df.loc[res_df["model"].astype(str).str.startswith("univariate_")]
    mv_rows = res_df.loc[res_df["model"].astype(str).str.startswith("multivariate_")]
    univariate_result: dict[str, Any] | None = (
        uni_rows.iloc[0].to_dict() if not uni_rows.empty else None
    )
    multivariate_result: dict[str, Any] | None = (
        mv_rows.iloc[0].to_dict() if not mv_rows.empty else None
    )
    if multivariate_result is not None:
        primary_result = dict(multivariate_result)
        primary_result["is_multivariate_adjusted"] = True
    else:
        primary_result = dict(univariate_result if univariate_result is not None else res_df.iloc[0].to_dict())
        primary_result["is_multivariate_adjusted"] = False

    member_dir_df, n_sig_opposing = _compute_member_gene_directions(
        pt_expr,
        pt_meta,
        matched_genes,
        patient_col=patient_col,
        endpoint_type=args.endpoint_type,
        time_col=args.time_col,
        event_col=args.event_col,
        value_col=args.value_col,
        primary_result=primary_result,
        log2_transformed=log2_transformed,
    )
    if n_sig_opposing > 0:
        warnings_list.append(
            f"反向成员基因披露提醒：检测到 {n_sig_opposing} 个特征成员基因与通路主方向显著相反（p < 0.05），"
            "完整逐基因方向与效应量已写入 `tables/member_gene_directions.csv`，请勿将其隐瞒并审慎解读通路整体方向。"
        )

    # 6. 写出标准底表
    score_cols_out = [patient_col, "signature_score", "score_group"]
    if args.endpoint_type == "binary" and "pred_prob" in pt_meta.columns:
        score_cols_out.append("pred_prob")
    for extra in (args.time_col, args.event_col, args.value_col):
        if extra and extra in pt_meta.columns and extra not in score_cols_out:
            # binary 模式绝不带入无关 time_col
            if args.endpoint_type == "binary" and extra == args.time_col:
                continue
            score_cols_out.append(extra)
    patient_scores_df = pt_meta[score_cols_out].copy()

    patient_scores_path = tables_dir / "patient_scores.csv"
    _write_csv(patient_scores_path, patient_scores_df)
    if os.name == "posix":
        try:
            os.chmod(patient_scores_path, 0o600)
        except OSError:
            pass
    _write_csv(tables_dir / "gene_matching_summary.csv", match_df)
    _write_csv(tables_dir / "gene_mapping_audit.csv", gene_map_audit_df)
    _write_csv(tables_dir / "validation_results.csv", res_df)
    member_dir_path = tables_dir / "member_gene_directions.csv"
    _write_csv(member_dir_path, member_dir_df)
    member_table_written = member_dir_path.is_file()
    if isinstance(fig_info.get("audit"), dict):
        fig_info["audit"]["n_significant_opposing_members"] = int(n_sig_opposing)
        fig_info["audit"]["omitted_opposing_members"] = (
            0 if member_table_written else int(n_sig_opposing)
        )
        if member_table_written:
            fig_info["audit"]["member_directions_table"] = "tables/member_gene_directions.csv"

    all_tables = [
        "tables/patient_scores.csv",
        "tables/gene_matching_summary.csv",
        "tables/gene_mapping_audit.csv",
        "tables/validation_results.csv",
        "tables/member_gene_directions.csv",
    ]
    all_figures = [fig_info]

    def _file_hash_entry(role: str, path_obj: Path) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "role": role,
            "path": str(path_obj),
            "sha256": _sha256_path(path_obj),
        }
        if path_obj.is_file():
            entry["size_bytes"] = int(path_obj.stat().st_size)
        return entry

    input_hashes = [
        _file_hash_entry("matrix", matrix_path),
        _file_hash_entry("metadata", meta_path),
        _file_hash_entry("signature", sig_path),
    ]
    if gene_map_path is not None:
        input_hashes.append(_file_hash_entry("gene_map", gene_map_path))
    if family_pvalues_path is not None:
        input_hashes.append(_file_hash_entry("family_pvalues", family_pvalues_path))

    expression_scale_status = (
        "scale_unknown" if args.expression_scale == "unknown" else args.expression_scale
    )
    scale_inferred_log2 = bool(args.expression_scale == "auto" and log2_transformed)
    single_test_unadjusted = bool(int(primary_result.get("family_n_tests", 1)) == 1)

    params_dict = {
        "endpoint_type": args.endpoint_type,
        "endpoint_name": args.endpoint_name,
        "score_method": args.score_method,
        "split_rule": args.split_rule,
        "covariates": covariates,
        "stage_col": args.stage_col,
        "baseline_stage": args.baseline_stage,
        "unit_col": args.unit_col,
        "expression_scale": args.expression_scale,
        "expression_scale_status": expression_scale_status,
        "scale_inferred_log2": scale_inferred_log2,
        "exclude_baseline_event_col": args.exclude_baseline_event_col,
        "assume_one_sample_per_patient": bool(args.assume_one_sample_per_patient),
        "candidate_family_size": int(args.candidate_family_size),
        "family_pvalues_file": str(family_pvalues_path) if family_pvalues_path is not None else None,
        "min_coverage": float(args.min_coverage),
        "min_matched_genes": int(args.min_matched_genes),
        "log2_transformed": log2_transformed,
        "seed": int(args.seed),
    }

    run_meta = {
        "schema_version": "1.0",
        "run_id": f"validation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "tool": "validation.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": int(args.seed),
        "seed": int(args.seed),
        "command_argv": ["scripts/validation.py", *raw_argv],
        "params": params_dict,
        "parameters": params_dict,
        "input_files": input_hashes,
        "matrix_info": {**mat_info, **map_info},
        "gene_coverage": cov_info,
        "warnings": warnings_list,
        "attrition": attrition,
        "multivariate_status": mv_status,
        "tables": all_tables,
        "figures": all_figures,
    }
    _write_json(out_dir / "run_meta.json", run_meta)

    agent_summary: dict[str, Any] = {
        "ok": True,
        "schema_version": "1.0",
        "tool": "validation.py",
        "endpoint_type": args.endpoint_type,
        "endpoint_name": args.endpoint_name,
        "expression_scale": args.expression_scale,
        "expression_scale_status": expression_scale_status,
        "scale_inferred_log2": scale_inferred_log2,
        "patient_identity_unverified": patient_identity_unverified,
        "single_test_unadjusted_across_family": single_test_unadjusted,
        "gene_coverage": cov_info,
        "warnings": warnings_list,
        "attrition": attrition,
        "score_method": args.score_method,
        "primary_result": primary_result,
        "univariate_result": univariate_result,
        "multivariate_result": multivariate_result,
        "all_models": res_df.to_dict(orient="records"),
        "multivariate_status": mv_status,
        "member_gene_directions_summary": {
            "n_members_evaluated": int(len(member_dir_df)),
            "n_opposing_direction": int(member_dir_df["opposes_pathway_direction"].sum()) if not member_dir_df.empty else 0,
            "n_significant_opposing_p005": int(n_sig_opposing),
        },
        "interpretation_caveat": INTERPRETATION_CAVEAT,
        "outputs": {
            "run_meta": str(out_dir / "run_meta.json"),
            "tables": all_tables,
            "figures": [fig_info["png"]],
        },
    }
    if args.endpoint_type == "binary":
        agent_summary["auc_evaluation_scope"] = "apparent_in_sample"
    _write_json(out_dir / "validation_agent_summary.json", agent_summary)

    plain = (
        f"独立队列验证完成（终点：{args.endpoint_name} [{args.endpoint_type}]）："
        f"特征基因匹配 {cov_info['n_matched']}/{cov_info['n_signature_total']} "
        f"（{cov_info['coverage'] * 100:.1f}%），纳入 {attrition['eligible_unique_patients']} 位独立患者。"
    )
    return _emit_success(agent_summary, bool(args.json), plain)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_parser() -> FriendlyArgumentParser:
    parser = FriendlyArgumentParser(
        prog="validation.py",
        description="bio-discovery-suite 跨平台基因覆盖率核查、患者级特征评分与三类临床结局验证工具。",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="执行跨平台验证评分与指定临床终点回归分析")
    p_run.add_argument("--matrix", required=True, help="表达矩阵文件（CSV/TSV/Parquet）或 GDC STAR-Counts TSV 目录")
    p_run.add_argument("--metadata", required=True, help="临床元数据表（CSV/TSV/XLSX）")
    p_run.add_argument("--signature", required=True, help="特征基因列表文件（JSON/CSV/TSV/TXT）")
    p_run.add_argument("--output-dir", required=True, help="验证结果输出目录")
    p_run.add_argument(
        "--endpoint-type",
        required=True,
        choices=["time_to_event", "binary", "continuous"],
        help="临床终点类型：time_to_event / binary / continuous",
    )
    p_run.add_argument("--endpoint-name", required=True, help="临床终点名称（如 OS / MFS / metastasis_5yr）")
    p_run.add_argument("--event-col", default=None, help="事件状态列名（time_to_event 与 binary 必填）")
    p_run.add_argument("--time-col", default=None, help="随访时间列名（仅 time_to_event 必填）")
    p_run.add_argument("--value-col", default=None, help="连续临床严重度指标列名（仅 continuous 必填）")
    p_run.add_argument("--norm-col", default="tpm_unstranded", help="GDC STAR-Counts 目录读取的标准化列名（默认 tpm_unstranded）")
    p_run.add_argument("--gene-map", default=None, help="跨平台探针/Ensembl ID 到基因符号的映射表（CSV/TSV）")
    p_run.add_argument("--sample-col", default=None, help="样本编号列名")
    p_run.add_argument("--patient-col", default=None, help="独立患者编号列名")
    p_run.add_argument("--stage-col", default=None, help="病程/采样阶段列名")
    p_run.add_argument("--baseline-stage", default=None, help="筛选保留的基线病程取值（须配合 --stage-col）")
    p_run.add_argument(
        "--unit-col",
        default=None,
        help="解剖部位、器官侧别（如左右眼/左右肺/脑区）或纵向访视列名（同患者多单位并存时直接拦截）",
    )
    p_run.add_argument(
        "--expression-scale",
        default="auto",
        choices=["auto", "log2", "linear", "unknown"],
        help="表达矩阵数值尺度声明（auto/log2/linear/unknown，默认 auto；unknown 禁止隐式自动 log2）",
    )
    p_run.add_argument("--exclude-baseline-event-col", default=None, help="剔除初诊已发生事件病例的标记列名")
    p_run.add_argument("--score-method", default="zscore", choices=["zscore", "ssgsea"], help="患者级连续评分方法（默认 zscore）")
    p_run.add_argument("--split-rule", default="median", choices=["median", "tertile"], help="KM 预设分位分组规则（默认 median）")
    p_run.add_argument("--covariates", default=None, help="多因素校正协变量（逗号分隔，遵循 EPV >= 10 门禁）")
    p_run.add_argument(
        "--candidate-family-size",
        type=int,
        default=1,
        help="预定义主检验族候选检验总数（默认 1；用于统一计算 family_bh_fdr）",
    )
    p_run.add_argument(
        "--family-pvalues-file",
        default=None,
        help="同检验族已有原始 P 值汇总文件路径（CSV/TSV/JSON，失败/空项保留在分母中）",
    )
    p_run.add_argument(
        "--assume-one-sample-per-patient",
        action="store_true",
        help="当元数据缺失患者列时，显式声明每条样本对应唯一独立患者（不传则标 patient_identity_unverified=True 并告警）",
    )
    p_run.add_argument("--min-coverage", type=float, default=0.3, help="最低基因匹配覆盖率门槛（默认 0.3）")
    p_run.add_argument("--min-matched-genes", type=int, default=5, help="最少匹配特征基因数门槛（默认 5）")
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
        raise ValidationError(
            exit_code=EXIT_ARG,
            error_code="UNKNOWN_SUBCOMMAND",
            reason=f"未知子命令：{args.subcommand}",
            suggestion="请使用 `run` 子命令执行独立队列验证分析。",
        )
    except ValidationError as exc:
        return _emit_error(exc, wants_json)
    except PlottingError as exc:
        err = ValidationError(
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
        err = ValidationError(
            exit_code=EXIT_INTERNAL,
            error_code="INTERNAL_ERROR",
            reason=f"独立队列验证过程中发生未预期内部错误：{type(exc).__name__}: {exc}",
            suggestion="请检查输入矩阵、临床列数据类型与磁盘权限后重试。",
            details={"exception_type": type(exc).__name__},
        )
        return _emit_error(err, wants_json)


if __name__ == "__main__":
    sys.exit(main())
