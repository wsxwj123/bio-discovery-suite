#!/usr/bin/env python3
"""bio-discovery-suite 队列筛选、安全断点下载、按需中文补表与按用途质量体检工具。

严格遵循 `.devflow/INTERFACE.md` §6.1 与 §6.2 对外契约：
- 统一 5 档退出码（0 / 2 / 20 / 40 / 50）与双段式中文大白话报错；
- 全产物（stdout / stderr / JSON / Markdown / Excel）执行环境变量与 URL 凭据脱敏；
- 仅读写用户指定目录，绝不修改原输入文件。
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
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

# ---------------------------------------------------------------------------
# 常量与退出码契约
# ---------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ARG = 2
EXIT_DATA = 20
EXIT_NET = 40
EXIT_INTERNAL = 50

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "eutils.ncbi.nlm.nih.gov",
        "ftp.ncbi.nlm.nih.gov",
        "api.gdc.cancer.gov",
        "www.ncbi.nlm.nih.gov",
        "www.ebi.ac.uk",
        "api.cellxgene.cziscience.com",
    }
)

SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "NCBI_API_KEY",
    "NCBI_EMAIL",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GH_TOKEN",
    "GITHUB_TOKEN",
)

URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_key|apikey|email|token|access_token)=)[^&\s\"'<>]+"
)
URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^/@\s\"'<>]+@")
PURE_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
SPREADSHEET_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")

PII_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "patient_name",
        "name",
        "full_name",
        "real_name",
        "id_card",
        "national_id",
        "ssn",
        "phone",
        "mobile",
        "telephone",
        "email",
        "address",
        "mrn",
        "hospital_id",
        "姓名",
        "患者姓名",
        "身份证号",
        "手机号",
        "电话",
        "住址",
    }
)

TCGA_PATIENT_RE = re.compile(r"^(TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4})(?:[-_.]|$)", re.IGNORECASE)
TARGET_PATIENT_RE = re.compile(
    r"^(TARGET-[A-Za-z0-9]{2}-[A-Za-z0-9]{6})(?:[-_.]|$)", re.IGNORECASE
)
TARGET_PREFIX_RE = re.compile(r"^TARGET-", re.IGNORECASE)

SERIES_MATRIX_MAX_HEADER_LINES = 50_000
SERIES_MATRIX_MAX_HEADER_BYTES = 50 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB 流式分块

MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "unknown", "missing", "not reported", "nr", "--", "-"}
)

CLINICAL_CHECK_FIELDS: tuple[str, ...] = (
    "treatment_status",
    "metastasis_at_diagnosis",
    "stage",
    "disease_stage",
    "sample_type",
    "tissue_type",
    "os_months",
    "os_event",
    "survival_time",
    "vital_status",
    "clinical_outcome",
    "endpoint",
)

CLINICAL_CONFLICT_FIELDS: tuple[str, ...] = (
    "treatment_status",
    "metastasis_at_diagnosis",
    "os_months",
    "os_event",
    "survival_time",
    "vital_status",
    "sex",
    "gender",
    "age",
)

STAGE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "stage",
    "disease_stage",
    "sample_type",
    "tissue_type",
    "tumor_stage",
    "lesion_type",
)

GDC_STAT_ROWS: frozenset[str] = frozenset(
    {"N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"}
)
CONTENT_RANGE_206_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
CONTENT_RANGE_416_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
PERCENT_HEX_RE = re.compile(r"%[0-9A-F]{2}")

CELL_SORTING_CHOICES: tuple[str, ...] = (
    "unsorted",
    "cd45_enriched",
    "epithelial_enriched",
    "stromal_enriched",
    "other",
    "unknown",
)
SEQUENCING_MATERIAL_CHOICES: tuple[str, ...] = ("whole_cell", "nuclei", "unknown")
TARGET_COMPARTMENT_CHOICES: tuple[str, ...] = (
    "malignant_epithelial",
    "immune",
    "stromal",
    "any",
)

# 明确已知的分选策略与目标腔室不兼容组合
_INCOMPATIBLE_SORTING_COMPARTMENTS: dict[str, frozenset[str]] = {
    "cd45_enriched": frozenset({"malignant_epithelial", "stromal"}),
    "epithelial_enriched": frozenset({"immune", "stromal"}),
    "stromal_enriched": frozenset({"malignant_epithelial", "immune"}),
}


def _evaluate_cell_sorting_audit(
    cell_sorting: str | None,
    sequencing_material: str | None,
    sorting_evidence: str | None,
    target_compartment: str | None,
) -> tuple[dict[str, Any], list[str]]:
    """执行单细胞分选策略与测序材料正交双维度核查，返回审计字典与中文告警列表。"""
    sorting = (cell_sorting or "unknown").strip().lower()
    if sorting not in CELL_SORTING_CHOICES:
        sorting = "unknown"
    material = (sequencing_material or "unknown").strip().lower()
    if material not in SEQUENCING_MATERIAL_CHOICES:
        material = "unknown"
    evidence = (sorting_evidence or "").strip()
    target = (target_compartment or "any").strip().lower()
    if target not in TARGET_COMPARTMENT_CHOICES:
        target = "any"

    warnings: list[str] = []
    incompatible_targets = _INCOMPATIBLE_SORTING_COMPARTMENTS.get(sorting, frozenset())
    if target in incompatible_targets:
        compartment_compatible: bool | None = False
        recommendation_status = "incompatible_compartment"
        warnings.append(
            f"单细胞分选腔室不兼容告警：当前分选策略为 `{sorting}`，"
            f"无法完整代表目标腔室 `{target}`，禁止推荐用于该腔室的标准验证；"
            "请换用未分选（unsorted）或与目标腔室一致的分选队列。"
        )
    elif sorting in {"unknown", "other"} or not evidence:
        compartment_compatible = None if (sorting == "unknown" and target != "any") else True
        recommendation_status = "exploratory_only"
        if sorting == "unknown":
            warnings.append(
                "单细胞分选策略未声明（unknown），无法排除流式分选（如 CD45+ 免疫富集）导致的腔室偏倚，"
                "单细胞用途最高仅标为探索性参考（exploratory_only）。"
            )
        elif not evidence:
            warnings.append(
                f"单细胞分选策略（{sorting}）未提供原论文或数据库证据来源（--sorting-evidence），"
                "单细胞用途最高仅标为探索性参考（exploratory_only）。"
            )
        else:
            warnings.append(
                "单细胞分选策略为其他定制分选（other），单细胞用途最高仅标为探索性参考（exploratory_only）。"
            )
    else:
        compartment_compatible = True
        recommendation_status = "standard"

    if material == "nuclei":
        warnings.append(
            "测序材料为单细胞核（nuclei / snRNA-seq），与分选策略正交共存；"
            "核内前体转录本比例与全细胞胞质 mRNA 存在系统差异，跨研究对比时须注明材料差异。"
        )

    audit = {
        "cell_sorting": sorting,
        "sequencing_material": material,
        "sorting_evidence": evidence,
        "target_compartment": target,
        "compartment_compatible": compartment_compatible,
        "recommendation_status": recommendation_status,
    }
    return audit, warnings


def _apply_sorting_audit_to_capabilities(
    capabilities: dict[str, dict[str, Any]],
    cell_sorting_audit: dict[str, Any],
) -> None:
    """将单细胞分选腔室核查结果同步作用于 capabilities['scrna']，实现前置降级或阻断。"""
    scrna_cap = capabilities.get("scrna")
    if not isinstance(scrna_cap, dict) or not scrna_cap.get("eligible"):
        return
    status = cell_sorting_audit.get("recommendation_status")
    sorting = cell_sorting_audit.get("cell_sorting")
    target = cell_sorting_audit.get("target_compartment")
    if status == "incompatible_compartment":
        scrna_cap["eligible"] = False
        scrna_cap["mode"] = "incompatible_compartment"
        scrna_cap["reason"] = (
            f"已阻断：当前单细胞队列分选策略为 `{sorting}`，与目标腔室 `{target}` 不兼容，"
            "禁止推荐用于该目标细胞程序的验证。"
        )
    elif status == "exploratory_only" and scrna_cap.get("mode") == "standard":
        scrna_cap["mode"] = "exploratory_only"
        scrna_cap["reason"] = (
            str(scrna_cap.get("reason", "")).rstrip("。")
            + "（因分选策略未知或缺少原论文/数据库证据来源，单细胞用途已降级为 exploratory_only）。"
        )


_CLEARANCE_SEVERITY: dict[str, int] = {
    "cleared": 0,
    "exploratory_only": 1,
    "blocked_incompatible_compartment": 2,
}


def _derive_scientific_clearance(cell_sorting_audit: dict[str, Any]) -> str:
    """将单细胞分选腔室核查结果映射为明确的科研放行状态。"""
    status = str(cell_sorting_audit.get("recommendation_status") or "").strip().lower()
    if status == "incompatible_compartment":
        return "blocked_incompatible_compartment"
    if status == "standard":
        return "cleared"
    return "exploratory_only"


def _merge_scientific_clearance(*levels: str) -> str:
    """综合多项质控维度，按最严格等级取交（blocked_incompatible_compartment > exploratory_only > cleared）。"""
    best = "cleared"
    for lvl in levels:
        if _CLEARANCE_SEVERITY.get(lvl, 1) > _CLEARANCE_SEVERITY.get(best, 0):
            best = lvl
    return best


def _compute_group_value_counts(series: pd.Series) -> dict[str, int]:
    """完整统计分组列全部唯一值频数（含 NA/Other/Unknown），空值统一归入 'NA'。"""
    counts: dict[str, int] = {}
    for val in series.tolist():
        if pd.isna(val):
            key = "NA"
        else:
            s = str(val).strip()
            key = s if s else "NA"
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# 异常、脱敏与统一双段式报错输出
# ---------------------------------------------------------------------------


class CohortError(Exception):
    """带退出码与双段式大白话说明的业务/协议异常。"""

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


def _collect_secret_literals() -> list[str]:
    """收集当前进程敏感环境变量的原值及大小写 URL 编码变体（按长度降序，防部分替换）。"""
    variants: set[str] = set()
    for var_name in SENSITIVE_ENV_VARS:
        raw = os.environ.get(var_name, "")
        if not raw or len(raw) < 3:
            continue
        variants.add(raw)
        for encoded in (
            urllib.parse.quote(raw, safe=""),
            urllib.parse.quote(raw),
            urllib.parse.quote_plus(raw),
        ):
            variants.add(encoded)
            variants.add(PERCENT_HEX_RE.sub(lambda m: m.group(0).lower(), encoded))
            variants.add(encoded.lower())
    return sorted(variants, key=len, reverse=True)


def redact_text(text: str) -> str:
    """对任意文本执行代理 URL 凭据、URL query 凭据与环境变量敏感值（含编码与大小写变体）全量脱敏。"""
    if not text:
        return text
    cleaned = URL_USERINFO_RE.sub(r"\1[REDACTED]@", text)
    cleaned = URL_QUERY_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    for secret in _collect_secret_literals():
        if len(secret) >= 6:
            cleaned = re.sub(re.escape(secret), "[REDACTED]", cleaned, flags=re.IGNORECASE)
        elif secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def redact_obj(obj: Any) -> Any:
    """递归脱敏 JSON 兼容对象中的所有字符串与字典键。"""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {redact_text(str(k)): redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_obj(item) for item in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _is_pii_column(col_name: str) -> bool:
    norm = col_name.strip().lower()
    if norm in PII_COLUMN_NAMES:
        return True
    return any(tok in norm for tok in ("patient_name", "real_name", "id_card", "phone", "姓名"))


def _emit_error(err: CohortError, as_json: bool) -> int:
    reason = redact_text(err.reason)
    suggestion = redact_text(err.suggestion)
    details = redact_obj(err.details)
    err_code = redact_text(err.error_code)

    stderr_msg = (
        f"[{err_code}] 原因：{reason}\n"
        f"下一步建议：{suggestion}\n"
    )
    sys.stderr.write(redact_text(stderr_msg))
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
    """将 argparse 参数错误转为退出码 2 的中文双段式报错。"""

    def error(self, message: str) -> None:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="INVALID_ARGUMENTS",
            reason=f"命令行参数不完整或格式有误：{message}",
            suggestion="请使用 `--help` 查看该子命令的必填参数与选项格式，补齐或修正后重试。",
            details={"parser_message": message},
        )


# ---------------------------------------------------------------------------
# 文件哈希、路径规范化与患者编号解析辅助
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_path_content_sha256(path: Path) -> str:
    """计算单个文件或矩阵目录（如 10x 目录）的确定性内容 SHA-256，严禁目录内含任何符号链接。"""
    try:
        root_st = os.lstat(path)
    except OSError as exc:
        raise FileNotFoundError(str(path)) from exc
    if stat.S_ISLNK(root_st.st_mode):
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="SYMLINK_FORBIDDEN",
            reason=f"安全门禁拦截了符号链接矩阵路径：`{path.name}`，严禁跟随符号链接计算哈希或读取内容。",
            suggestion="请将真实常规文件或目录放到合法位置并移除符号链接后重试。",
            details={"path": path.name},
        )
    if stat.S_ISREG(root_st.st_mode):
        return _sha256_file(path)
    if stat.S_ISDIR(root_st.st_mode):
        h = hashlib.sha256()
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
            dp = Path(dirpath)
            dirnames.sort()
            filenames.sort()
            for name in list(dirnames) + list(filenames):
                entry = dp / name
                try:
                    entry_st = os.lstat(entry)
                except OSError as exc:
                    raise CohortError(
                        exit_code=EXIT_DATA,
                        error_code="MATRIX_ENTRY_UNREADABLE",
                        reason=f"读取矩阵目录子项 `{name}` 状态失败：{exc}",
                        suggestion="请检查目录权限与文件完整性后重试。",
                    ) from exc
                if stat.S_ISLNK(entry_st.st_mode):
                    raise CohortError(
                        exit_code=EXIT_DATA,
                        error_code="SYMLINK_FORBIDDEN",
                        reason=f"安全门禁拦截了矩阵目录内的符号链接子项：`{name}`，严禁遍历符号链接。",
                        suggestion="请移除矩阵目录中的符号链接文件或子目录，使用真实常规文件后重试。",
                        details={"symlink_entry": name},
                    )
            for fname in filenames:
                if not fname.startswith("."):
                    files.append(dp / fname)
        files.sort(key=lambda p: p.relative_to(path).as_posix())
        for fp in files:
            rel = fp.relative_to(path).as_posix().encode("utf-8")
            h.update(rel)
            h.update(b"\x00")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            h.update(b"\x00")
        return h.hexdigest()
    raise FileNotFoundError(str(path))


def normalize_matrix_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """将相对/冗余矩阵路径规范化为绝对路径（如去除 `/./` 或 `..`）。"""
    p = Path(raw_path.strip())
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return Path(os.path.normpath(os.path.abspath(str(p))))


def _resolve_safe_matrix_path(raw_path: str, base_dir: Path | None = None) -> Path:
    """校验清单 `matrix_path`：相对路径禁止越出清单目录子树，且全部路径逐级 lstat 拒 symlink。"""
    stripped = raw_path.strip()
    raw_p = Path(stripped)
    norm_p = normalize_matrix_path(stripped, base_dir=base_dir)
    if not raw_p.is_absolute() and base_dir is not None:
        base_norm = _normalize_darwin_system_alias(
            Path(os.path.normpath(os.path.abspath(str(base_dir))))
        )
        target_norm = _normalize_darwin_system_alias(norm_p)
        if not target_norm.is_relative_to(base_norm):
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="MATRIX_PATH_OUT_OF_BOUNDS",
                reason=(
                    f"安全门禁拦截了越界相对矩阵路径 `{stripped}`："
                    "相对路径试图越出清单所在目录子树，存在目录穿越风险。"
                ),
                suggestion="请将矩阵文件置于清单所在目录或其子目录内，或显式检查清单中的 `matrix_path` 路径。",
                details={"raw_path": stripped},
            )
    _assert_safe_input_path(norm_p, norm_p.name)
    return norm_p


def _sanitize_spreadsheet_text(val: str) -> str:
    """中和 Excel 公式注入（CSV/XLSX injection）：非纯数字且（含前导空白/换行后）以危险字符开头时前缀单引号。"""
    if not val:
        return val
    stripped_ws = val.lstrip(" \t\r\n")
    starts_dangerous = val[0] in SPREADSHEET_FORMULA_PREFIXES or (
        bool(stripped_ws) and stripped_ws[0] in SPREADSHEET_FORMULA_PREFIXES
    )
    if not starts_dangerous:
        return val
    if val[0] not in ("\t", "\r", "\n") and PURE_NUMBER_RE.match(val.strip()):
        return val
    return f"'{val}"


def _tighten_posix_permissions(path: Path) -> None:
    """在 POSIX 系统上将含样本/临床明细的本地产物收紧为仅属主可读写（0o600）。"""
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _is_missing_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    s = str(val).strip()
    return s.lower() in MISSING_TOKENS


def _clean_str(val: Any) -> str:
    if _is_missing_value(val):
        return ""
    return str(val).strip()


def resolve_patient_id(
    raw_patient_id: str,
    raw_submitter_id: str,
    raw_sample_id: str,
) -> tuple[str, str, bool]:
    """依据 TCGA 12 位与 TARGET 16 位/官方 submitter_id 规则解析独立患者编号。

    返回 `(patient_id, rule_used, is_ambiguous)`。
    """
    candidates = [
        ("patient_id", _clean_str(raw_patient_id)),
        ("submitter_id", _clean_str(raw_submitter_id)),
        ("sample_id", _clean_str(raw_sample_id)),
    ]

    # 1) 优先识别 TARGET：严禁截断为 12 位，必须使用官方 submitter_id 或完整 16 位 TARGET-XX-XXXXXX
    for source_name, text in candidates:
        if not text:
            continue
        if TARGET_PREFIX_RE.match(text):
            m = TARGET_PATIENT_RE.match(text)
            if m:
                return m.group(1).upper(), f"target_16_from_{source_name}", False
            # 若官方 submitter_id 是非标准长度的 TARGET 病例号，按前 3 段保留，绝不截断为 12 位
            parts = text.split("-")
            if len(parts) >= 3:
                return "-".join(parts[:3]).upper(), f"target_submitter_from_{source_name}", False
            return text.upper(), f"target_raw_from_{source_name}", False

    # 2) 识别 TCGA：严格折叠为 12 位 TCGA-XX-XXXX
    for source_name, text in candidates:
        if not text:
            continue
        m = TCGA_PATIENT_RE.match(text)
        if m:
            return m.group(1).upper(), f"tcga_12_from_{source_name}", False

    # 3) 常规独立队列（GEO / 非肿瘤 / 院内队列等）
    if candidates[0][1]:
        return candidates[0][1], "explicit_patient_id", False
    if candidates[1][1]:
        return candidates[1][1], "submitter_id", False
    if candidates[2][1]:
        return candidates[2][1], "fallback_sample_id", True
    return "", "missing", True


def _normalize_darwin_system_alias(abs_path: Path) -> Path:
    """在 macOS 上将系统自带根别名（/var、/tmp、/etc）映射到 /private/*，避免误杀合法路径。"""
    if sys.platform != "darwin":
        return abs_path
    parts = abs_path.parts
    if len(parts) >= 2 and parts[0] == "/" and parts[1] in {"var", "tmp", "etc"}:
        return Path("/private", *parts[1:])
    return abs_path


def _assert_safe_input_path(path: Path, label: str, *, exit_code: int = EXIT_DATA) -> None:
    """读取输入文件或目录前逐级 lstat，拒绝沿符号链接（symlink）读取外部文件。"""
    abs_path = Path(os.path.normpath(os.path.abspath(str(path))))
    check_path = _normalize_darwin_system_alias(abs_path)
    cur = Path(check_path.anchor)
    for part in check_path.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise CohortError(
                exit_code=exit_code,
                error_code="INPUT_SYMLINK_FORBIDDEN",
                reason=f"安全门禁拦截了符号链接（symlink）输入路径：{label}（`{cur.name}`），严禁跟随符号链接读取外部数据。",
                suggestion="请改用真实常规文件路径（不含符号链接目录或文件）后重试。",
                details={"label": label, "symlink_segment": cur.name},
            )


def _assert_safe_write_target(path: Path, label: str, *, exit_code: int = EXIT_DATA) -> None:
    """写入目标文件前逐级 lstat，拒绝覆盖任何已存在的符号链接或经符号链接目录写入。"""
    abs_path = Path(os.path.normpath(os.path.abspath(str(path))))
    check_path = _normalize_darwin_system_alias(abs_path)
    anchor = Path(check_path.anchor)
    cur = anchor
    for part in check_path.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        except OSError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise CohortError(
                exit_code=exit_code,
                error_code="OUTPUT_SYMLINK_FORBIDDEN",
                reason=f"安全门禁拦截了对符号链接（symlink）路径的写入操作：{label}（`{cur.name}`），防止覆写外部文件。",
                suggestion="请移除目标路径及其父目录中的符号链接，改为真实常规目录后重试。",
                details={"label": label, "symlink_segment": cur.name},
            )


def _write_json(path: Path, data: Any) -> None:
    _assert_safe_write_target(path, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = redact_text(json.dumps(redact_obj(data), ensure_ascii=False, indent=2))
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")


def _write_text(path: Path, content: str) -> None:
    _assert_safe_write_target(path, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = redact_text(content).replace("\r\n", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)


# ---------------------------------------------------------------------------
# 输入解析：JSON / CSV / TSV / GEO Series Matrix
# ---------------------------------------------------------------------------


def _is_series_matrix_file(path: Path) -> bool:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            for _ in range(15):
                line = fh.readline()
                if not line:
                    break
                if line.startswith("!Series_") or line.startswith("!Sample_"):
                    return True
    except OSError:
        return False
    return False


def _parse_geo_series_matrix(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """流式读取 GEO Series Matrix 头部（限 50,000 行 / 50 MB），提取队列与样本元数据。"""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    series_meta: dict[str, str] = {}
    sample_fields: dict[str, list[str]] = {}
    char_rows: list[list[str]] = []

    line_count = 0
    byte_count = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line_count += 1
            byte_count += len(line.encode("utf-8", errors="replace"))
            if line_count > SERIES_MATRIX_MAX_HEADER_LINES or byte_count > SERIES_MATRIX_MAX_HEADER_BYTES:
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="SERIES_MATRIX_HEADER_TOO_LARGE",
                    reason=f"GEO Series Matrix 文件 {path.name} 头部超过安全上限（50,000 行或 50 MB），已中止读取以防内存溢出。",
                    suggestion="请确认该文件是否为标准 GEO Series Matrix 文件，或先导出精简后的临床元数据 CSV 后再筛选。",
                    details={"file": path.name, "lines_read": line_count, "bytes_read": byte_count},
                )
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("!series_matrix_table_begin"):
                break
            if stripped.startswith("!Series_"):
                parts = stripped.split("\t", 1)
                key = parts[0].lstrip("!")
                val = parts[1].strip().strip('"') if len(parts) > 1 else ""
                if key not in series_meta:
                    series_meta[key] = val
                elif key == "Series_type" and val:
                    series_meta[key] = f"{series_meta[key]} ; {val}"
            elif stripped.startswith("!Sample_"):
                parts = stripped.split("\t")
                key = parts[0].lstrip("!")
                vals = [v.strip().strip('"') for v in parts[1:]]
                if key.startswith("Sample_characteristics"):
                    char_rows.append(vals)
                elif key not in sample_fields:
                    sample_fields[key] = vals

    cohort_id = series_meta.get("Series_geo_accession", path.stem)
    series_type_lower = series_meta.get("Series_type", "").lower()
    inferred_data_type = (
        "rnaseq_normalized"
        if ("high throughput sequencing" in series_type_lower or "rna-seq" in series_type_lower)
        else "microarray_normalized"
    )
    accessions = sample_fields.get("Sample_geo_accession", [])
    titles = sample_fields.get("Sample_title", [])
    organisms = sample_fields.get("Sample_organism_ch1", [])
    sources = sample_fields.get("Sample_source_name_ch1", [])

    n_samples = max(len(accessions), len(titles))
    records: list[dict[str, Any]] = []
    for idx in range(n_samples):
        sid = accessions[idx] if idx < len(accessions) else f"{cohort_id}_S{idx + 1}"
        rec: dict[str, Any] = {
            "cohort_id": cohort_id,
            "sample_id": sid,
            "patient_id": "",
            "submitter_id": titles[idx] if idx < len(titles) else sid,
            "data_type": inferred_data_type,
            "organism": organisms[idx] if idx < len(organisms) else "",
            "tissue_type": sources[idx] if idx < len(sources) else "",
            "source_note": f"{path.name}:SampleCol{idx + 1}",
            "_input_base_dir": str(path.parent),
            "_row_source": f"{path.name}:SampleCol{idx + 1}",
        }
        for c_row in char_rows:
            if idx < len(c_row) and ":" in c_row[idx]:
                ck, cv = c_row[idx].split(":", 1)
                ck_norm = re.sub(r"[^a-z0-9]+", "_", ck.strip().lower()).strip("_")
                if ck_norm and not _is_pii_column(ck_norm):
                    rec[ck_norm] = cv.strip()
        records.append(rec)
    cols = sorted({k for r in records for k in r if not k.startswith("_")})
    return records, cols


def _load_screen_input(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读取单个离线筛选输入文件（JSON / CSV / TSV / GEO Series Matrix）。"""
    _assert_safe_input_path(path, path.name)
    if not path.is_file():
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INPUT_NOT_FOUND",
            reason=f"找不到指定的输入文件：{path}",
            suggestion="请检查 `--input` 文件路径是否正确、文件是否已下载完成，然后重新运行。",
            details={"path": str(path)},
        )

    suffix_lower = path.suffix.lower()
    if suffix_lower == ".json":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="INVALID_JSON_INPUT",
                reason=f"无法解析 JSON 输入文件 {path.name}：{exc}",
                suggestion="请检查 JSON 语法是否合法（确保使用双引号且 UTF-8 编码）后重试。",
                details={"path": str(path)},
            ) from exc
        if isinstance(raw, dict):
            rows_raw = raw.get("records") or raw.get("samples") or raw.get("cohorts") or [raw]
        elif isinstance(raw, list):
            rows_raw = raw
        else:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="UNSUPPORTED_JSON_SHAPE",
                reason=f"输入 JSON 文件 {path.name} 顶层必须是对象或记录数组。",
                suggestion="请提供包含样本记录列表的 JSON、CSV 或 TSV 文件。",
                details={"path": str(path)},
            )
        records = []
        all_cols: set[str] = set()
        for idx, item in enumerate(rows_raw, 1):
            if not isinstance(item, dict):
                continue
            clean = {k: v for k, v in item.items() if not _is_pii_column(str(k))}
            all_cols.update(clean.keys())
            clean["_input_base_dir"] = str(path.parent)
            clean["_row_source"] = _clean_str(clean.get("source_note")) or f"{path.name}:Row{idx}"
            records.append(clean)
        return records, sorted(all_cols)

    if _is_series_matrix_file(path):
        return _parse_geo_series_matrix(path)

    # CSV / TSV
    sep = "\t" if suffix_lower in {".tsv", ".tab"} else None
    try:
        if sep is None:
            # 轻探首行决定分隔符
            opener = gzip.open if suffix_lower == ".gz" else open
            with opener(path, "rt", encoding="utf-8-sig", errors="replace") as fh:
                head_line = fh.readline()
            sep = "\t" if head_line.count("\t") > head_line.count(",") else ","
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INPUT_READ_FAILED",
            reason=f"读取表格文件 {path.name} 失败：{exc}",
            suggestion="请确认文件为 UTF-8 编码的 CSV/TSV 或标准 GEO Series Matrix 后重试。",
            details={"path": str(path)},
        ) from exc

    keep_cols = [c for c in df.columns if not _is_pii_column(str(c))]
    df_clean = df[keep_cols]
    records = []
    for idx, row in enumerate(df_clean.to_dict(orient="records"), 2):
        rec = dict(row)
        rec["_input_base_dir"] = str(path.parent)
        rec["_row_source"] = _clean_str(rec.get("source_note")) or f"{path.name}:Row{idx}"
        records.append(rec)
    return records, list(keep_cols)


# ---------------------------------------------------------------------------
# 网络白名单、代理兼容与安全重定向（供 download 与在线 screen 复用）
# ---------------------------------------------------------------------------


def validate_and_normalize_url(raw_url: str) -> tuple[str, bool]:
    """校验下载/查询 URL 的协议与官方 6 元域名白名单。

    仅对 `ftp://ftp.ncbi.nlm.nih.gov/...` 自动升级为 HTTPS；
    其他非 HTTPS、包含控制字符/空白/明文凭据/非法端口或不在白名单的域名一律以退出码 40 拦截。
    返回 `(normalized_url, upgraded_from_ftp)`。
    """
    if not raw_url or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw_url):
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="INVALID_URL_CHARACTERS",
            reason="下载地址包含非法换行符、空白字符或控制字符，存在请求头注入或解析绕过风险。",
            suggestion="请清理链接中的换行符与空白字符，仅提供干净的官方 HTTPS 地址后重试。",
            details={"url": redact_text(raw_url)},
        )

    url = raw_url
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()

    if not host:
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="INVALID_URL",
            reason=f"下载地址格式无效，未能识别主机名：{redact_text(url)}",
            suggestion="请提供完整的官方 HTTPS 下载地址（例如 NCBI GEO、GDC、ArrayExpress 或 CELLxGENE 官方链接）。",
            details={"url": redact_text(url)},
        )

    if "@" in parsed.netloc or parsed.username or parsed.password:
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="URL_CREDENTIALS_FORBIDDEN",
            reason="出于安全红线，禁止在下载链接中内嵌账号、密码或 `@` 用户信息段。",
            suggestion="请移除链接中的 `@` 及用户名/密码段，使用匿名官方只读 HTTPS 地址重试。",
            details={"host": host},
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="INVALID_URL_PORT",
            reason=f"下载地址中的端口号格式非法：{redact_text(str(exc))}",
            suggestion="请使用标准官方 HTTPS 默认端口（443）或省略端口号后重试。",
            details={"host": host},
        ) from exc

    upgraded = False
    if scheme == "ftp" and host == "ftp.ncbi.nlm.nih.gov":
        if port is not None:
            raise CohortError(
                exit_code=EXIT_NET,
                error_code="UNSUPPORTED_URL_PORT",
                reason=f"安全门禁拦截了非默认端口（{port}）的 FTP 下载地址。",
                suggestion="请省略自定义端口号，使用官方默认地址后重试。",
                details={"host": host, "port": port},
            )
        upgraded = True
        parsed = parsed._replace(scheme="https")
        url = urllib.parse.urlunparse(parsed)
        scheme = "https"

    if scheme != "https":
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="NON_HTTPS_BLOCKED",
            reason=f"安全门禁拦截了非加密协议（{scheme or '未知'}）：仅允许通过 HTTPS 访问官方公开数据库（仅 ftp://ftp.ncbi.nlm.nih.gov 可自动升级为 HTTPS）。",
            suggestion="请将链接改为 https:// 协议并确认指向官方白名单域名后再试。",
            details={"scheme": scheme, "host": host},
        )

    if port not in (None, 443):
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="UNSUPPORTED_URL_PORT",
            reason=f"安全门禁拦截了非常规 HTTPS 端口（{port}），仅允许默认端口 443。",
            suggestion="请移除自定义端口号或改为标准 443 端口后重试。",
            details={"host": host, "port": port},
        )

    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="DOMAIN_NOT_WHITELISTED",
            reason=f"安全门禁拦截了非官方白名单域名 `{host}`，防止访问不可信外部站点或泄露信息。",
            suggestion=(
                "仅允许访问以下 6 个官方公开生信域名："
                + "、".join(sorted(ALLOWED_DOWNLOAD_HOSTS))
                + "。请核实数据来源链接后重试。"
            ),
            details={"host": host, "allowed_hosts": sorted(ALLOWED_DOWNLOAD_HOSTS)},
        )

    return url, upgraded


def _strip_sensitive_query_params(url: str) -> str:
    """重定向跳转时剥离 URL 查询串中的敏感凭据参数。"""
    parsed = urllib.parse.urlparse(url)
    if not parsed.query:
        return url
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    safe_pairs = [
        (k, v)
        for k, v in pairs
        if k.lower() not in {"api_key", "apikey", "email", "token", "access_token"}
    ]
    return urllib.parse.urlunparse(parsed._replace(query=urllib.parse.urlencode(safe_pairs)))


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """逐跳复检协议与白名单，并在跨跳重定向时剥离敏感头与 URL 凭据。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validated_url, _ = validate_and_normalize_url(resolved)
        old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlparse(validated_url).hostname or "").lower()
        if new_host != old_host:
            validated_url = _strip_sensitive_query_params(validated_url)
        new_req = super().redirect_request(req, fp, code, msg, headers, validated_url)
        if new_req is not None:
            sensitive_hdrs = {"authorization", "proxy-authorization", "cookie"}
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in [k for k in hdr_map if k.lower() in sensitive_hdrs]:
                    hdr_map.pop(key, None)
        return new_req


def _build_safe_opener() -> urllib.request.OpenerDirector:
    """构造原生兼容系统代理与 Clash 代理（不拦截私网/198.18.x.x）的安全 opener。"""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(),
        SafeRedirectHandler(),
    )


# ---------------------------------------------------------------------------
# 子命令 1：screen（离线 / 在线队列筛选、患者去重与用途分级）
# ---------------------------------------------------------------------------


def _infer_capabilities(
    data_types: set[str],
    unique_patients: int,
    has_outcome: bool,
) -> dict[str, dict[str, Any]]:
    """按用途分级输出队列可用能力，拒绝一票否决。"""
    joined = " ".join(sorted(data_types)).lower()
    is_scrna = any(k in joined for k in ("scrna", "single_cell", "10x", "h5ad"))
    is_raw_counts = any(k in joined for k in ("raw_count", "counts", "star_count")) and not any(
        k in joined for k in ("tpm", "fpkm", "microarray", "normalized")
    )
    is_bulk = any(
        k in joined for k in ("bulk", "microarray", "rna_seq", "rnaseq", "tpm", "fpkm", "normalized")
    )

    scrna_cap = {
        "eligible": is_scrna,
        "mode": "exploratory_only" if (is_scrna and unique_patients < 6) else ("standard" if is_scrna else "not_applicable"),
        "reason": (
            "包含单细胞计数矩阵，可用于细胞聚类与标志基因图谱分析"
            + ("（当前独立患者较少，组间差异将自动按探索描述模式处理）" if unique_patients < 6 else "。")
            if is_scrna
            else "该队列不是单细胞测序数据，不适用于单细胞分析。"
        ),
    }

    bulk_de_cap = {
        "eligible": bool(is_bulk and is_raw_counts and not is_scrna),
        "mode": "standard" if (is_bulk and is_raw_counts and not is_scrna) else "blocked",
        "reason": (
            "具备原始整数计数矩阵，满足基于原始计数的差异表达建模前提。"
            if (is_bulk and is_raw_counts and not is_scrna)
            else "当前不是 Bulk 原始整数计数矩阵（如为 TPM/芯片标准化值或单细胞数据），禁止直接跑原始计数差异模型。"
        ),
    }

    bulk_score_cap = {
        "eligible": bool(is_bulk and not is_scrna),
        "mode": "standard" if (is_bulk and not is_scrna) else "not_applicable",
        "reason": (
            "可用于跨平台基因特征评分与患者分层验证（不论原始计数、TPM 还是芯片标准化矩阵均可放行评分）。"
            if (is_bulk and not is_scrna)
            else "该队列为单细胞表达矩阵，建议在单细胞管道中提取特征后再到独立 Bulk 队列验证。"
        ),
    }

    clinical_cap = {
        "eligible": has_outcome,
        "mode": "standard" if has_outcome else "missing_outcome",
        "reason": (
            "包含临床结局/随访字段，体检通过后可开展对应类型的临床结局关联验证。"
            if has_outcome
            else "未检测到完整的临床随访或结局字段，仍可做表达或图谱分析，仅暂缓临床结局验证。"
        ),
    }

    return {
        "scrna": scrna_cap,
        "bulk_de": bulk_de_cap,
        "bulk_score": bulk_score_cap,
        "clinical_outcome": clinical_cap,
    }


def _query_online_sources(query: str, sources: list[str], organism: str) -> list[dict[str, Any]]:
    """在线只读查询官方白名单库（GEO / GDC），兼容系统与 Clash 代理。"""
    opener = _build_safe_opener()
    records: list[dict[str, Any]] = []
    api_key = os.environ.get("NCBI_API_KEY", "").strip()
    email = os.environ.get("NCBI_EMAIL", "").strip()

    for src in sources:
        src_l = src.strip().lower()
        if src_l == "geo":
            term = f"{query} AND {organism}[Organism]" if organism else query
            params: dict[str, str] = {
                "db": "gds",
                "term": f"{term} AND gse[Entry Type]",
                "retmode": "json",
                "retmax": "10",
            }
            if api_key:
                params["api_key"] = api_key
            if email:
                params["email"] = email
            esearch_url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
                + urllib.parse.urlencode(params)
            )
            url_ok, _ = validate_and_normalize_url(esearch_url)
            try:
                with opener.open(url_ok, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception as exc:
                raise CohortError(
                    exit_code=EXIT_NET,
                    error_code="ONLINE_QUERY_FAILED",
                    reason=f"查询 NCBI GEO 公开索引失败：{redact_text(str(exc))}",
                    suggestion="请检查网络连接或本地代理设置，或先在离线模式下通过 `--input` 传入本地队列清单。",
                    details={"source": "geo"},
                ) from exc
            id_list = data.get("esearchresult", {}).get("idlist", [])
            for gid in id_list:
                records.append(
                    {
                        "record_type": "study_hit",
                        "cohort_id": f"GDS_{gid}",
                        "study_id": f"GDS_{gid}",
                        "sample_id": "",
                        "patient_id": "",
                        "submitter_id": "",
                        "data_type": "geo_online_hit",
                        "source_note": "NCBI_GEO_esearch",
                        "_row_source": "NCBI_GEO_esearch",
                    }
                )
        elif src_l == "gdc":
            gdc_params = urllib.parse.urlencode({"size": "10", "format": "JSON"})
            gdc_url = f"https://api.gdc.cancer.gov/projects?{gdc_params}"
            url_ok, _ = validate_and_normalize_url(gdc_url)
            try:
                with opener.open(url_ok, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
            except Exception as exc:
                raise CohortError(
                    exit_code=EXIT_NET,
                    error_code="ONLINE_QUERY_FAILED",
                    reason=f"查询 GDC 公开项目目录失败：{redact_text(str(exc))}",
                    suggestion="请检查网络连接或代理配置，或改用 `--offline --input` 读取本地队列元数据。",
                    details={"source": "gdc"},
                ) from exc
            hits = data.get("data", {}).get("hits", [])
            q_lower = query.lower()
            for hit in hits:
                pid = str(hit.get("project_id", ""))
                name = str(hit.get("name", ""))
                if q_lower in pid.lower() or q_lower in name.lower():
                    records.append(
                        {
                            "record_type": "study_hit",
                            "cohort_id": pid,
                            "study_id": pid,
                            "sample_id": "",
                            "patient_id": "",
                            "submitter_id": "",
                            "data_type": "gdc_project_hit",
                            "source_note": "GDC_API_projects",
                            "_row_source": "GDC_API_projects",
                        }
                    )
        else:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="UNSUPPORTED_SOURCE",
                reason=f"不支持的在线检索来源：`{src}`（当前仅支持 geo、gdc）。",
                suggestion="请将 `--sources` 设为 `geo`、`gdc` 或 `geo,gdc`，或使用 `--offline --input` 筛选本地队列。",
                details={"source": src},
            )
    return records


def cmd_screen(args: argparse.Namespace) -> int:
    input_paths: list[Path] = []
    if args.input:
        for group in args.input:
            for item in group:
                input_paths.append(Path(item))

    if not input_paths and not args.query:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="MISSING_SCREEN_SOURCE",
            reason="执行队列筛选时未提供本地输入文件（`--input`）也未提供在线检索词（`--query`）。",
            suggestion="请使用 `--input <csv/tsv/json/series_matrix>` 指定离线队列文件，或提供 `--query` 与 `--sources`。",
        )

    if args.offline and args.query and not input_paths:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="OFFLINE_QUERY_CONFLICT",
            reason="同时启用了 `--offline` 与在线 `--query` 但未提供本地 `--input` 文件，离线模式下禁止联网查询。",
            suggestion="请提供 `--input <本地文件>` 进行离线筛选，或移除 `--offline` 后再联网查询公开库。",
        )

    all_records: list[dict[str, Any]] = []
    present_columns: set[str] = set()
    for p in input_paths:
        recs, cols = _load_screen_input(p)
        all_records.extend(recs)
        present_columns.update(cols)

    if args.query and not args.offline:
        sources = [s.strip() for s in (args.sources or "geo,gdc").split(",") if s.strip()]
        online_recs = _query_online_sources(args.query, sources, args.organism or "")
        all_records.extend(online_recs)

    if not all_records:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_SCREEN_INPUT",
            reason="输入文件中未解析到任何有效样本或队列记录。",
            suggestion="请核对输入表格是否为空、表头是否完整后重试。",
        )

    out_dir = Path(args.output_dir)
    _assert_safe_write_target(out_dir, out_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 按 cohort_id 分组分析
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_records:
        cid = _clean_str(rec.get("cohort_id")) or "DEFAULT_COHORT"
        grouped[cid].append(rec)

    patient_to_cohorts: dict[str, set[str]] = defaultdict(set)
    cohort_results: list[dict[str, Any]] = []
    all_ambiguities: list[dict[str, Any]] = []
    global_unique_patients: set[str] = set()
    has_any_scrna_cohort = False
    merged_sorting_warnings: list[str] = []

    cell_sorting_audit, raw_sorting_warnings = _evaluate_cell_sorting_audit(
        getattr(args, "cell_sorting", "unknown"),
        getattr(args, "sequencing_material", "unknown"),
        getattr(args, "sorting_evidence", ""),
        getattr(args, "target_compartment", "any"),
    )
    explicit_sorting_args = (
        cell_sorting_audit["cell_sorting"] != "unknown"
        or cell_sorting_audit["sequencing_material"] != "unknown"
        or bool(cell_sorting_audit["sorting_evidence"])
        or cell_sorting_audit["target_compartment"] != "any"
    )

    for cohort_id, recs in grouped.items():
        cohort_cols = {
            k for r in recs for k in r.keys() if not k.startswith("_") and not _is_pii_column(k)
        }
        data_types: set[str] = set()
        patients_set: set[str] = set()
        patient_rules: dict[str, str] = {}

        # 单细胞矩阵路径 + SHA-256 双重去重
        seen_norm_paths: dict[str, str] = {}  # norm_path -> sha256
        seen_hashes: dict[str, dict[str, Any]] = {}  # sha256 -> unit info
        dup_by_path = 0
        dup_by_hash = 0
        matrix_record_count = 0

        # 冲突与病程追踪
        patient_field_vals: dict[str, dict[str, list[tuple[str, str, str]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        patient_stages: dict[str, set[str]] = defaultdict(set)

        is_scrna_cohort = any(
            any(k in _clean_str(r.get("data_type")).lower() for k in ("scrna", "single_cell", "10x", "h5ad"))
            for r in recs
        )
        if is_scrna_cohort:
            has_any_scrna_cohort = True

        # 逐队列独立分选策略解析（优先读取该队列记录中的显式字段，无则回退 CLI 参数）
        def _first_nonempty(
            field_name: str,
            fallback: str,
            *,
            _recs: list[dict[str, Any]] = recs,
        ) -> str:
            for rec_item in _recs:
                v = _clean_str(rec_item.get(field_name))
                if v:
                    return v
            return fallback

        cohort_has_explicit_sorting = any(
            bool(_clean_str(rec_item.get(fn)))
            for rec_item in recs
            for fn in ("cell_sorting", "sequencing_material", "sorting_evidence", "target_compartment")
        )
        sorting_applies_to_cohort = is_scrna_cohort or cohort_has_explicit_sorting
        if sorting_applies_to_cohort:
            cohort_sorting_audit, cohort_sorting_warnings = _evaluate_cell_sorting_audit(
                _first_nonempty("cell_sorting", getattr(args, "cell_sorting", "unknown")),
                _first_nonempty("sequencing_material", getattr(args, "sequencing_material", "unknown")),
                _first_nonempty("sorting_evidence", getattr(args, "sorting_evidence", "")),
                _first_nonempty("target_compartment", getattr(args, "target_compartment", "any")),
            )
            for w in cohort_sorting_warnings:
                if w not in merged_sorting_warnings:
                    merged_sorting_warnings.append(w)
        else:
            cohort_sorting_audit = {
                "applicable": False,
                "cell_sorting": "not_applicable",
                "sequencing_material": "not_applicable",
                "sorting_evidence": "",
                "target_compartment": "any",
                "compartment_compatible": None,
                "recommendation_status": "not_applicable",
            }

        has_any_outcome = False
        cohort_ambiguities: list[dict[str, Any]] = []
        study_hit_count = 0

        for r in recs:
            dt = _clean_str(r.get("data_type"))
            if dt:
                data_types.add(dt)
            is_study_hit = (
                _clean_str(r.get("record_type")).lower() == "study_hit"
                or dt.lower() in {"geo_online_hit", "gdc_project_hit"}
            )
            if is_study_hit:
                study_hit_count += 1
                continue

            sid = _clean_str(r.get("sample_id")) or _clean_str(r.get("submitter_id"))
            pid, rule, pid_ambig = resolve_patient_id(
                r.get("patient_id", ""),
                r.get("submitter_id", ""),
                r.get("sample_id", ""),
            )
            row_src = _clean_str(r.get("_row_source")) or cohort_id

            if pid:
                patients_set.add(pid)
                patient_rules[pid] = rule
                patient_to_cohorts[pid].add(cohort_id)
                global_unique_patients.add(pid)
            if pid_ambig:
                cohort_ambiguities.append(
                    {
                        "cohort_id": cohort_id,
                        "sample_id": sid,
                        "patient_id": pid,
                        "field": "patient_id",
                        "issue_type": "unconfirmed_patient_id",
                        "raw_value": _clean_str(r.get("patient_id")),
                        "source": row_src,
                        "note": "原表缺少明确患者编号，当前暂用样本编号占位，请人工核对是否多样本属于同一患者。",
                    }
                )

            # 矩阵去重
            raw_mpath = _clean_str(r.get("matrix_path"))
            if raw_mpath:
                matrix_record_count += 1
                base_dir = Path(r["_input_base_dir"]) if r.get("_input_base_dir") else None
                norm_p = _resolve_safe_matrix_path(raw_mpath, base_dir=base_dir)
                norm_display = str(norm_p)
                norm_key = os.path.normcase(norm_display)
                if norm_key in seen_norm_paths:
                    dup_by_path += 1
                else:
                    if norm_p.exists():
                        sha = compute_path_content_sha256(norm_p)
                    else:
                        sha = f"MISSING::{hashlib.sha256(norm_key.encode('utf-8')).hexdigest()}"
                    seen_norm_paths[norm_key] = sha
                    if sha in seen_hashes:
                        dup_by_hash += 1
                        seen_hashes[sha]["alias_samples"].append(sid)
                    else:
                        seen_hashes[sha] = {
                            "matrix_path": norm_display,
                            "sha256": sha,
                            "patient_ids": [pid] if pid else [],
                            "alias_samples": [sid],
                        }
                    if pid and pid not in seen_hashes[sha]["patient_ids"]:
                        seen_hashes[sha]["patient_ids"].append(pid)

            # 临床结局存在性判定
            if not _is_missing_value(r.get("os_months")) or not _is_missing_value(r.get("os_event")) or not _is_missing_value(r.get("clinical_outcome")):
                has_any_outcome = True

            # 同患者多病程追踪
            for scol in STAGE_COLUMN_CANDIDATES:
                if scol in r and not _is_missing_value(r.get(scol)):
                    patient_stages[pid].add(_clean_str(r.get(scol)).lower())

            # 缺失与冲突字段记录
            for field in CLINICAL_CHECK_FIELDS:
                if field not in cohort_cols:
                    continue
                val = _clean_str(r.get(field))
                if not val:
                    # 单细胞队列无生存列时，若整列 os_months/os_event 均为空，不算临床歧义
                    if is_scrna_cohort and field in {"os_months", "os_event", "survival_time", "vital_status"}:
                        continue
                    cohort_ambiguities.append(
                        {
                            "cohort_id": cohort_id,
                            "sample_id": sid,
                            "patient_id": pid,
                            "field": field,
                            "issue_type": "missing",
                            "raw_value": "",
                            "source": row_src,
                            "note": f"字段 `{field}` 缺失，请核对原论文或附表补齐，严禁猜测。",
                        }
                    )
                elif field in CLINICAL_CONFLICT_FIELDS and pid:
                    patient_field_vals[pid][field].append((val, sid, row_src))

        # 检查同患者字段值冲突
        for pid, fdict in patient_field_vals.items():
            for field, entries in fdict.items():
                distinct_vals = sorted({e[0] for e in entries})
                if len(distinct_vals) > 1:
                    for val, sid, row_src in entries:
                        cohort_ambiguities.append(
                            {
                                "cohort_id": cohort_id,
                                "sample_id": sid,
                                "patient_id": pid,
                                "field": field,
                                "issue_type": "conflict",
                                "raw_value": val,
                                "source": row_src,
                                "note": f"同一患者 `{pid}` 在不同记录中 `{field}` 存在冲突值（{' vs '.join(distinct_vals)}），请人工核对确认。",
                            }
                        )

        # 检查同患者多病程记录
        multi_stage_patients = sorted(pid for pid, st in patient_stages.items() if len(st) > 1)
        for pid in multi_stage_patients:
            cohort_ambiguities.append(
                {
                    "cohort_id": cohort_id,
                    "sample_id": "",
                    "patient_id": pid,
                    "field": "disease_stage",
                    "issue_type": "multi_stage_same_patient",
                    "raw_value": " / ".join(sorted(patient_stages[pid])),
                    "source": cohort_id,
                    "note": "同一患者包含不同病程样本（如原发与复发/转移），严禁直接平均混并，请明确分析对象。",
                }
            )

        unique_matrix_units = len(seen_hashes) if matrix_record_count > 0 else 0
        capabilities = _infer_capabilities(data_types, len(patients_set), has_any_outcome)
        if sorting_applies_to_cohort:
            _apply_sorting_audit_to_capabilities(capabilities, cohort_sorting_audit)
        all_ambiguities.extend(cohort_ambiguities)
        cohort_record_type = "study_hit" if (study_hit_count > 0 and study_hit_count == len(recs)) else "sample"
        cohort_clearance = (
            _derive_scientific_clearance(cohort_sorting_audit)
            if sorting_applies_to_cohort
            else "cleared"
        )

        cohort_results.append(
            {
                "cohort_id": cohort_id,
                "record_type": cohort_record_type,
                "data_types": sorted(data_types),
                "initial_records": len(recs),
                "initial_matrix_units": unique_matrix_units,
                "unique_matrix_units": unique_matrix_units,
                "duplicate_matrices_by_path": dup_by_path,
                "duplicate_matrices_by_hash": dup_by_hash,
                "initial_patients": len(patients_set),
                "unique_patients": len(patients_set),
                "patient_ids": sorted(patients_set),
                "patient_id_rules": sorted(set(patient_rules.values())),
                "multi_stage_patients": multi_stage_patients,
                "matrix_units": list(seen_hashes.values()),
                "cell_sorting_audit": cohort_sorting_audit,
                "scientific_clearance": cohort_clearance,
                "capabilities": capabilities,
                "ambiguity_count": len(cohort_ambiguities),
                "has_ambiguity": len(cohort_ambiguities) > 0,
            }
        )

    cross_cohort_duplicates = sorted(
        pid for pid, cset in patient_to_cohorts.items() if len(cset) > 1
    )
    sorting_warnings = (
        merged_sorting_warnings
        if merged_sorting_warnings
        else (raw_sorting_warnings if (has_any_scrna_cohort or explicit_sorting_args) else [])
    )

    screening_result = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline": bool(args.offline),
        "n_cohorts": len(cohort_results),
        "total_records": len(all_records),
        "unique_patients": len(global_unique_patients),
        "cross_cohort_duplicate_patients": cross_cohort_duplicates,
        "has_ambiguity": len(all_ambiguities) > 0,
        "ambiguity_count": len(all_ambiguities),
        "cell_sorting_audit": cell_sorting_audit,
        "warnings": sorting_warnings,
        "cohorts": cohort_results,
        "ambiguities": all_ambiguities,
    }

    # 脱敏汇总：不含任何个体明细（移除 patient_ids 与 ambiguities 明细行，仅保留计数与能力分级）
    agent_cohorts = [
        {
            "cohort_id": c["cohort_id"],
            "record_type": c["record_type"],
            "data_types": c["data_types"],
            "initial_records": c["initial_records"],
            "initial_matrix_units": c["initial_matrix_units"],
            "unique_matrix_units": c["unique_matrix_units"],
            "duplicate_matrices_by_path": c["duplicate_matrices_by_path"],
            "duplicate_matrices_by_hash": c["duplicate_matrices_by_hash"],
            "initial_patients": c["initial_patients"],
            "unique_patients": c["unique_patients"],
            "patient_id_rules": c["patient_id_rules"],
            "multi_stage_patient_count": len(c["multi_stage_patients"]),
            "cell_sorting_audit": c["cell_sorting_audit"],
            "scientific_clearance": c["scientific_clearance"],
            "capabilities": c["capabilities"],
            "ambiguity_count": c["ambiguity_count"],
            "has_ambiguity": c["has_ambiguity"],
        }
        for c in cohort_results
    ]
    agent_summary = {
        "ok": True,
        "schema_version": "1.0",
        "n_cohorts": len(agent_cohorts),
        "total_records": len(all_records),
        "unique_patients": len(global_unique_patients),
        "cross_cohort_duplicate_count": len(cross_cohort_duplicates),
        "has_ambiguity": len(all_ambiguities) > 0,
        "ambiguity_count": len(all_ambiguities),
        "cell_sorting_audit": cell_sorting_audit,
        "warnings": sorting_warnings,
        "cohorts": agent_cohorts,
        "outputs": {
            "screening_result": str(out_dir / "screening_result.json"),
            "agent_summary": str(out_dir / "cohort_agent_summary.json"),
            "report_md": str(out_dir / "cohort_screening_report.md"),
        },
    }

    # 生成中文大白话筛选报告
    md_lines = [
        "# 候选队列筛选与用途分级报告",
        "",
        f"- 筛选队列数：**{len(cohort_results)}** 个",
        f"- 原始样本记录数：**{len(all_records)}** 条",
        f"- 去重后独立患者总数：**{len(global_unique_patients)}** 例",
        f"- 跨队列重复患者数：**{len(cross_cohort_duplicates)}** 例",
        f"- 单细胞分选与测序材料核查：分选=`{cell_sorting_audit['cell_sorting']}` ｜ 测序材料=`{cell_sorting_audit['sequencing_material']}` ｜ 目标腔室=`{cell_sorting_audit['target_compartment']}` ｜ 建议状态=`{cell_sorting_audit['recommendation_status']}`",
        f"- 是否需要生成人工临床核对补表：**{'是（检测到缺失或冲突字段）' if all_ambiguities else '否（临床字段干净完整）'}**",
        "",
    ]
    if sorting_warnings:
        md_lines.append("## 分选腔室与测序材料核查告警")
        md_lines.append("")
        for w in sorting_warnings:
            md_lines.append(f"- {w}")
        md_lines.append("")
    md_lines.extend(["## 各队列按用途分级结果", ""])
    for c in cohort_results:
        md_lines.append(f"### {c['cohort_id']}")
        md_lines.append(
            f"- 原始记录：{c['initial_records']} 条；独立患者：{c['unique_patients']} 例；"
            f"唯一矩阵单元：{c['unique_matrix_units']} 份"
            f"（路径去重 {c['duplicate_matrices_by_path']} 条，内容 SHA-256 去重 {c['duplicate_matrices_by_hash']} 条）"
        )
        for cap_name, cap_info in c["capabilities"].items():
            status = "可用" if cap_info["eligible"] else "不适用/拦截"
            md_lines.append(f"  - `{cap_name}`：**{status}** — {cap_info['reason']}")
        if c["ambiguity_count"] > 0:
            md_lines.append(
                f"- 临床核对提示：发现 **{c['ambiguity_count']}** 处缺失或冲突项，建议运行 `cohort.py template --only-if-ambiguous` 生成中文核对表。"
            )
        md_lines.append("")

    screening_out = out_dir / "screening_result.json"
    _write_json(screening_out, screening_result)
    _tighten_posix_permissions(screening_out)
    _write_json(out_dir / "cohort_agent_summary.json", agent_summary)
    _write_text(out_dir / "cohort_screening_report.md", "\n".join(md_lines) + "\n")

    plain = (
        f"队列筛选完成：共 {len(cohort_results)} 个队列、{len(global_unique_patients)} 位独立患者，"
        f"临床歧义 {len(all_ambiguities)} 处。产物已保存至 {out_dir}。"
    )
    return _emit_success(agent_summary, bool(args.json), plain)


# ---------------------------------------------------------------------------
# 子命令 2：download（白名单 HTTPS、代理兼容、1 MB 分块 Range 断点续传）
# ---------------------------------------------------------------------------


def _derive_safe_filename(url: str, fallback_idx: int) -> str:
    parsed = urllib.parse.urlparse(url)
    base = Path(urllib.parse.unquote(parsed.path)).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not base:
        base = f"download_{fallback_idx:03d}.dat"
    return base


def _download_single_url(
    raw_url: str,
    out_dir: Path,
    *,
    filename: str | None,
    max_bytes: int | None,
    resume: bool,
    idx: int,
) -> dict[str, Any]:
    url, upgraded = validate_and_normalize_url(raw_url)
    fname = filename or _derive_safe_filename(url, idx)
    # 防止 filename 含路径穿越
    fname = Path(fname).name
    if not fname or fname in {".", ".."}:
        fname = f"download_{idx:03d}.dat"

    final_path = out_dir / fname
    part_path = out_dir / f"{fname}.part"
    _assert_safe_write_target(out_dir, out_dir.name)
    _assert_safe_write_target(final_path, final_path.name)
    _assert_safe_write_target(part_path, part_path.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_size = 0
    if resume and part_path.is_file():
        existing_size = part_path.stat().st_size

    headers = {"User-Agent": "bio-discovery-suite/0.1.0 (read-only academic client)"}
    if resume and existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    opener = _build_safe_opener()
    req = urllib.request.Request(url, headers=headers, method="GET")

    resumed_used = False
    try:
        with opener.open(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            final_resp_url = resp.geturl()
            validate_and_normalize_url(final_resp_url)

            if status == 206 and resume and existing_size > 0:
                cr_header = (resp.headers.get("Content-Range") or "").strip()
                cr_match = CONTENT_RANGE_206_RE.match(cr_header)
                cr_start = int(cr_match.group(1)) if cr_match else -1
                cr_end = int(cr_match.group(2)) if cr_match else -1
                if not cr_match or cr_start != existing_size or cr_end < cr_start:
                    raise CohortError(
                        exit_code=EXIT_NET,
                        error_code="INVALID_CONTENT_RANGE",
                        reason=(
                            f"断点续传校验失败：服务器返回的 HTTP 206 `Content-Range`（`{cr_header or '缺失'}`）"
                            f"区间非法或与本地已下载偏移量（{existing_size} 字节）不一致，直接拼接会导致文件损坏。"
                        ),
                        suggestion=f"请删除未完成的临时文件 `{part_path.name}` 后重新发起完整下载。",
                        details={"expected_start": existing_size, "content_range": cr_header},
                    )
                resumed_used = True
                mode = "ab"
                written = existing_size
            else:
                mode = "wb"
                written = 0

            content_len = resp.headers.get("Content-Length")
            if max_bytes is not None and content_len and content_len.isdigit():
                expected_total = written + int(content_len)
                if expected_total > max_bytes:
                    raise CohortError(
                        exit_code=EXIT_NET,
                        error_code="DOWNLOAD_SIZE_EXCEEDED",
                        reason=f"远端文件预计大小（{expected_total / (1024**3):.2f} GB）超过当前设定的下载上限。",
                        suggestion="请确认是否确实需要下载该超大文件；如确需下载，请适当调大 `--max-download-gb` 参数后重试。",
                        details={"expected_bytes": expected_total, "max_bytes": max_bytes},
                    )

            with part_path.open(mode) as fh:
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if max_bytes is not None and written > max_bytes:
                        fh.close()
                        part_path.unlink(missing_ok=True)
                        raise CohortError(
                            exit_code=EXIT_NET,
                            error_code="DOWNLOAD_SIZE_EXCEEDED",
                            reason=f"下载流字节数已超过设定的大小上限（{max_bytes / (1024**3):.2f} GB），已安全中止并清理临时文件。",
                            suggestion="请确认目标链接是否正确，或提高 `--max-download-gb` 后重试。",
                            details={"written_bytes": written, "max_bytes": max_bytes},
                        )
                    fh.write(chunk)
    except CohortError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and resume and existing_size > 0 and part_path.is_file():
            cr_header = (exc.headers.get("Content-Range") if exc.headers else "") or ""
            cr_match = CONTENT_RANGE_416_RE.match(cr_header.strip())
            if cr_match and int(cr_match.group(1)) == existing_size:
                if max_bytes is not None and existing_size > max_bytes:
                    raise CohortError(
                        exit_code=EXIT_NET,
                        error_code="DOWNLOAD_SIZE_EXCEEDED",
                        reason=f"已存在的断点文件大小（{existing_size / (1024**3):.2f} GB）超过当前设定的下载上限。",
                        suggestion="请确认目标文件是否符合预期，或调大 `--max-download-gb` 参数后重试。",
                        details={"existing_size": existing_size, "max_bytes": max_bytes},
                    ) from exc
                resumed_used = True
            else:
                raise CohortError(
                    exit_code=EXIT_NET,
                    error_code="DOWNLOAD_RANGE_MISMATCH",
                    reason=(
                        f"断点续传收到 HTTP 416，且服务器未确认本地 `.part` 大小（{existing_size} 字节）与远端总大小一致"
                        f"（Content-Range: `{cr_header or '缺失'}`），已阻止把可能截断或过期的临时文件当成完整文件。"
                    ),
                    suggestion=f"请删除临时文件 `{part_path.name}` 后不带 `--resume` 重新下载。",
                    details={"existing_size": existing_size, "content_range": cr_header},
                ) from exc
        else:
            raise CohortError(
                exit_code=EXIT_NET,
                error_code="DOWNLOAD_HTTP_ERROR",
                reason=f"下载官方数据时服务器返回 HTTP {exc.code}：{redact_text(str(exc.reason))}",
                suggestion="请核对数据链接或 accession 是否存在、稍后重试，或加上 `--resume` 继续断点下载。",
                details={"http_status": exc.code, "url": redact_text(url)},
            ) from exc
    except Exception as exc:
        raise CohortError(
            exit_code=EXIT_NET,
            error_code="DOWNLOAD_NETWORK_ERROR",
            reason=f"下载文件时发生网络中断或连接异常：{redact_text(str(exc))}",
            suggestion="请检查网络连接或本地代理状态，使用 `--resume` 可从已下载的 `.part` 断点继续。",
            details={"url": redact_text(url)},
        ) from exc

    part_path.replace(final_path)
    sha = _sha256_file(final_path)
    size_bytes = final_path.stat().st_size
    return {
        "url": redact_text(url),
        "upgraded_from_ftp": upgraded,
        "local_path": str(final_path),
        "size_bytes": size_bytes,
        "sha256": sha,
        "resumed": resumed_used,
    }


def cmd_download(args: argparse.Namespace) -> int:
    url_specs: list[tuple[str, str | None]] = []
    if args.url:
        for group in args.url:
            for u in group:
                url_specs.append((u, None))

    if args.urls_file:
        uf = Path(args.urls_file)
        _assert_safe_input_path(uf, uf.name)
        if not uf.is_file():
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="URLS_FILE_NOT_FOUND",
                reason=f"找不到下载清单文件：{uf}",
                suggestion="请检查 `--urls-file` 路径是否正确后重试。",
                details={"path": str(uf)},
            )
        try:
            raw = json.loads(uf.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="INVALID_URLS_FILE",
                reason=f"解析下载清单 JSON 失败：{exc}",
                suggestion="请确保 `--urls-file` 为合法 JSON 数组（字符串列表或含 `url` 字段的对象列表）。",
            ) from exc
        if isinstance(raw, dict):
            raw = raw.get("urls") or raw.get("items") or []
        if not isinstance(raw, list):
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="INVALID_URLS_FILE",
                reason="下载清单 JSON 内容必须是列表。",
                suggestion="请将需要下载的官方 HTTPS 链接放入 JSON 数组中。",
            )
        for item in raw:
            if isinstance(item, str):
                url_specs.append((item, None))
            elif isinstance(item, dict) and item.get("url"):
                url_specs.append((str(item["url"]), item.get("filename")))

    if not url_specs:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="NO_DOWNLOAD_URLS",
            reason="未指定任何需要下载的链接。",
            suggestion="请通过 `--url <官方HTTPS链接>` 或 `--urls-file <urls.json>` 指定至少一个下载地址。",
        )

    # 先全量校验全部 URL（保证非法域名/非 HTTPS 立即返回 40 且不产生脏文件）
    for raw_url, _ in url_specs:
        validate_and_normalize_url(raw_url)

    max_bytes = (
        int(float(args.max_download_gb) * (1024**3))
        if args.max_download_gb is not None
        else None
    )
    out_dir = Path(args.output_dir)
    used_names: set[str] = set()
    items: list[dict[str, Any]] = []
    for idx, (raw_url, fname) in enumerate(url_specs, 1):
        norm_url, _ = validate_and_normalize_url(raw_url)
        resolved_fname = Path(fname).name if fname else _derive_safe_filename(norm_url, idx)
        if not resolved_fname or resolved_fname in {".", ".."}:
            resolved_fname = f"download_{idx:03d}.dat"
        if os.path.normcase(resolved_fname) in used_names:
            p_obj = Path(resolved_fname)
            suffixes = p_obj.suffixes
            if len(suffixes) >= 2 and suffixes[-1].lower() == ".gz":
                ext = "".join(suffixes[-2:])
                stem = resolved_fname[: -len(ext)]
            else:
                ext = p_obj.suffix
                stem = p_obj.stem
            candidate = f"{stem}_{idx:02d}{ext}"
            extra = idx
            while os.path.normcase(candidate) in used_names:
                extra += 1
                candidate = f"{stem}_{extra:02d}{ext}"
            resolved_fname = candidate
        used_names.add(os.path.normcase(resolved_fname))
        items.append(
            _download_single_url(
                raw_url,
                out_dir,
                filename=resolved_fname,
                max_bytes=max_bytes,
                resume=bool(args.resume),
                idx=idx,
            )
        )

    manifest = {
        "ok": True,
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_files": len(items),
        "items": items,
    }
    manifest_path = out_dir / "download_manifest.json"
    _write_json(manifest_path, manifest)

    payload = {
        **manifest,
        "manifest_path": str(manifest_path),
    }
    plain = f"已完成 {len(items)} 个官方文件下载，清单已写入 {manifest_path}。"
    return _emit_success(payload, bool(args.json), plain)


# ---------------------------------------------------------------------------
# 子命令 3：template（按需生成中文临床核对补表，严禁猜填与泄露隐私）
# ---------------------------------------------------------------------------


def cmd_template(args: argparse.Namespace) -> int:
    screening_path = Path(args.screening)
    _assert_safe_input_path(screening_path, screening_path.name)
    if not screening_path.is_file():
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="SCREENING_FILE_NOT_FOUND",
            reason=f"找不到筛选结果文件：{screening_path}",
            suggestion="请先运行 `cohort.py screen` 生成 `screening_result.json`，再将其路径传给 `--screening`。",
            details={"path": str(screening_path)},
        )

    try:
        screening = json.loads(screening_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INVALID_SCREENING_JSON",
            reason=f"无法读取筛选结果 JSON：{exc}",
            suggestion="请重新运行 `cohort.py screen` 生成完整的 `screening_result.json`。",
        ) from exc

    ambiguities = screening.get("ambiguities") or []
    has_ambiguity = bool(screening.get("has_ambiguity")) or len(ambiguities) > 0

    missing_count = sum(1 for a in ambiguities if a.get("issue_type") == "missing")
    conflict_count = sum(1 for a in ambiguities if a.get("issue_type") == "conflict")
    other_count = len(ambiguities) - missing_count - conflict_count
    ambiguous_cohorts = sorted({str(a.get("cohort_id", "")) for a in ambiguities if a.get("cohort_id")})

    out_path = Path(args.output)

    if args.only_if_ambiguous and not has_ambiguity:
        payload = {
            "ok": True,
            "generated": False,
            "reason": "当前候选队列的临床与样本映射字段完整且无冲突，无需人工补表。",
            "ambiguous_cohorts_count": 0,
            "ambiguous_rows_count": 0,
            "missing_fields_count": 0,
            "conflict_fields_count": 0,
            "other_issues_count": 0,
            "output_path": None,
        }
        return _emit_success(
            payload,
            bool(args.json),
            "当前队列临床字段完整无歧义，已按 `--only-if-ambiguous` 跳过生成 Excel 补表。",
        )

    _assert_safe_write_target(out_path, out_path.name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()

    # 工作表 1：填表说明（请先看）
    ws_guide = wb.active
    ws_guide.title = "填表说明（请先看）"
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    title_font = Font(color="1F4E79", bold=True, size=13)
    blank_fill = PatternFill(start_color="FFF9DB", end_color="FFF9DB", fill_type="solid")

    ws_guide["A1"] = "临床与样本信息人工核对表 — 填写说明"
    ws_guide["A1"].font = title_font
    guide_rows = [
        ("1. 为什么生成本表", "系统在筛选公开队列时检测到部分临床字段缺失、同患者记录值冲突或患者编号待确认。"),
        ("2. 填写原则（重要）", "请对照原论文正文或附表，在《样本与临床信息核对表》黄色留空列【人工核对后确认值（留空待填）】中填入核实结果；确实查不到的请继续留空，切勿猜测。"),
        ("3. 请勿改动保护列", "队列编号、样本编号、患者编号、原始记录值与记录出处仅作溯源对照，请不要修改或删行。"),
        ("4. 常见标准编码", "生存或二分类结局请统一填 0（未发生/删失）或 1（已发生事件）；初诊是否已转移请填 Yes 或 No；治疗史请注明 naive / treated。"),
        ("5. 隐私提醒", "本表仅在本地离线核对使用，请勿将包含个人姓名或隐私信息的原表直接上传或粘贴到云端对话中。"),
    ]
    ws_guide.append(["项目", "说明"])
    for cell in ws_guide[2]:
        cell.fill = header_fill
        cell.font = header_font
    for item, desc in guide_rows:
        ws_guide.append([redact_text(item), redact_text(desc)])
    ws_guide.column_dimensions["A"].width = 24
    ws_guide.column_dimensions["B"].width = 88
    for row in ws_guide.iter_rows(min_row=2, max_row=ws_guide.max_row):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    # 工作表 2：样本与临床信息核对表
    ws_data = wb.create_sheet(title="样本与临床信息核对表")
    headers = [
        "队列编号",
        "样本编号",
        "患者编号",
        "需核对字段",
        "歧义类型",
        "原始记录值",
        "记录出处",
        "人工核对后确认值（留空待填）",
        "核对说明与提示",
    ]
    ws_data.append(headers)
    for cell in ws_data[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    issue_label_map = {
        "missing": "字段缺失（请查原论文补齐）",
        "conflict": "同患者记录冲突（请核实唯一真值）",
        "unconfirmed_patient_id": "患者编号未确认（请核实是否重复采样）",
        "multi_stage_same_patient": "同患者多病程记录（请明确基线对象）",
    }

    if ambiguities:
        for item in ambiguities:
            raw_val = _clean_str(item.get("raw_value"))
            row_vals = [
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("cohort_id")))),
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("sample_id")))),
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("patient_id")))),
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("field")))),
                _sanitize_spreadsheet_text(
                    issue_label_map.get(str(item.get("issue_type", "")), str(item.get("issue_type", "")))
                ),
                _sanitize_spreadsheet_text(redact_text(raw_val)) if raw_val else None,  # 缺失值严格留空
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("source")))),
                None,  # 人工核对后确认值：严格留空，严禁 AI 猜填
                _sanitize_spreadsheet_text(redact_text(_clean_str(item.get("note")))),
            ]
            ws_data.append(row_vals)
            cur_row = ws_data.max_row
            for col_idx in range(1, len(row_vals) + 1):
                cell = ws_data.cell(row=cur_row, column=col_idx)
                if isinstance(cell.value, str):
                    cell.data_type = "s"
            ws_data.cell(row=cur_row, column=8).fill = blank_fill
    else:
        # 非 --only-if-ambiguous 模式下生成空白核对框架行
        ws_data.append(["", "", "", "", "无已检出歧义（人工抽查备用）", None, "", None, "可按需补充核对记录"])
        ws_data.cell(row=2, column=8).fill = blank_fill

    col_widths = [18, 22, 22, 22, 28, 20, 32, 28, 46]
    for col_idx, width in enumerate(col_widths, 1):
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        ws_data.column_dimensions[col_letter].width = width
    for row in ws_data.iter_rows(min_row=2, max_row=ws_data.max_row):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws_data.freeze_panes = "A2"

    wb.save(out_path)
    _tighten_posix_permissions(out_path)

    # 严格隐私保护：stdout 仅含汇总计数，不含任何样本编号或患者姓名
    payload = {
        "ok": True,
        "generated": True,
        "output_path": str(out_path),
        "ambiguous_cohorts_count": len(ambiguous_cohorts),
        "ambiguous_rows_count": len(ambiguities),
        "missing_fields_count": missing_count,
        "conflict_fields_count": conflict_count,
        "other_issues_count": other_count,
    }
    plain = (
        f"已生成中文临床核对补表（共 {len(ambiguous_cohorts)} 个队列、{len(ambiguities)} 条待核对记录，"
        f"其中缺失 {missing_count} 条、冲突 {conflict_count} 条），文件保存至 {out_path}。"
    )
    return _emit_success(payload, bool(args.json), plain)


# ---------------------------------------------------------------------------
# 子命令 4：qc（按用途分级体检、GDC STAR-Counts 拼表、去重核查与临床结局校验）
# ---------------------------------------------------------------------------


def _read_metadata_table(path: Path) -> pd.DataFrame:
    _assert_safe_input_path(path, path.name)
    if not path.is_file():
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="METADATA_NOT_FOUND",
            reason=f"找不到临床/样本元数据文件：{path}",
            suggestion="请检查 `--metadata` 参数路径是否正确后重试。",
            details={"path": str(path)},
        )
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    try:
        # 强制按字符串读取，防止纯数字样本/患者编号（如 "01" 与 "1"）被吞掉前导零误合并
        df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    except Exception as exc:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="METADATA_READ_FAILED",
            reason=f"读取元数据表格 {path.name} 失败：{exc}",
            suggestion="请确认元数据表为标准 UTF-8 编码的 CSV 或 TSV 文件后重试。",
        ) from exc
    if df.empty:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_METADATA",
            reason=f"元数据表格 {path.name} 不包含任何样本行。",
            suggestion="请提供包含有效样本与患者记录的元数据表。",
        )
    # 剔除直接个人隐私列
    keep_cols = [c for c in df.columns if not _is_pii_column(str(c))]
    return df[keep_cols].copy()


def _detect_col(df: pd.DataFrame, preferred: str | None, fallbacks: tuple[str, ...]) -> str | None:
    if preferred:
        if preferred in df.columns:
            return preferred
        lower_map = {str(c).lower(): str(c) for c in df.columns}
        if preferred.lower() in lower_map:
            return lower_map[preferred.lower()]
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="MISSING_REQUIRED_COLUMN",
            reason=f"元数据表中找不到指定的列 `{preferred}`（当前表头为：{', '.join(map(str, df.columns[:12]))}）。",
            suggestion=f"请核对列名拼写，或通过命令行参数指定表中真实存在的列名替代 `{preferred}`。",
            details={"missing_column": preferred},
        )
    lower_map = {str(c).lower(): str(c) for c in df.columns}
    for cand in fallbacks:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _is_stat_summary_gene(series: pd.Series) -> pd.Series:
    """精确识别 GDC STAR-Counts 的 4 条统计杂行与 HTSeq `__*` 杂行，不误删以 `N_` 开头的合法基因。"""
    s = series.astype(str).str.strip()
    return s.isin(GDC_STAT_ROWS) | s.str.startswith("__")


def _parse_single_gdc_star_file(
    tsv_path: Path, value_col: str, *, dup_agg: str = "sum"
) -> tuple[pd.Series, int]:
    """解析单个 GDC STAR-Counts TSV 文件，跳过 `#` 注释行与精确统计杂行。"""
    opener = gzip.open if tsv_path.suffix.lower() == ".gz" else open
    data_lines: list[str] = []
    with opener(tsv_path, "rt", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            data_lines.append(line)
    if len(data_lines) < 2:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INVALID_GDC_TSV",
            reason=f"GDC STAR-Counts 文件 {tsv_path.name} 内容为空或缺少表头。",
            suggestion="请确认该 TSV 文件下载完整且未损坏。",
            details={"file": tsv_path.name},
        )
    df = pd.read_csv(io.StringIO("".join(data_lines)), sep="\t", dtype=str)
    if value_col not in df.columns:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="MISSING_GDC_VALUE_COL",
            reason=f"GDC STAR-Counts 文件 {tsv_path.name} 中不存在列 `{value_col}`（可用列：{', '.join(df.columns)}）。",
            suggestion="请通过 `--count-col`（例如 `unstranded`）或 `--norm-col`（例如 `tpm_unstranded`）指定真实存在的数值列。",
            details={"file": tsv_path.name, "requested_col": value_col},
        )
    id_col = "gene_id" if "gene_id" in df.columns else df.columns[0]
    mask_stat = _is_stat_summary_gene(df[id_col])
    skipped_stats = int(mask_stat.sum())
    df_genes = df.loc[~mask_stat].copy()

    if "gene_name" in df_genes.columns:
        gene_keys = df_genes["gene_name"].fillna("").astype(str).str.strip()
        fallback_ids = df_genes[id_col].astype(str).str.split(".").str[0]
        gene_keys = gene_keys.where(gene_keys != "", fallback_ids)
    else:
        gene_keys = df_genes[id_col].astype(str).str.split(".").str[0]

    vals = pd.to_numeric(df_genes[value_col], errors="coerce")
    series = pd.Series(vals.values, index=gene_keys.values)
    # 重复基因名合并：原始计数求和，标准化表达值（TPM/FPKM）取均值
    if series.index.duplicated().any():
        if dup_agg == "mean":
            series = series.groupby(level=0).mean()
        else:
            series = series.groupby(level=0).sum()
    return series, skipped_stats


def _load_bulk_matrix(
    matrix_path: Path,
    meta_df: pd.DataFrame,
    sample_col: str | None,
    *,
    purpose: str,
    count_col: str | None,
    norm_col: str | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """读取单文件表达矩阵或 GDC 多样本 STAR-Counts TSV 目录。"""
    _assert_safe_input_path(matrix_path, matrix_path.name)
    if not matrix_path.exists():
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="MATRIX_NOT_FOUND",
            reason=f"找不到表达矩阵文件或目录：{matrix_path}",
            suggestion="请核对 `--matrix` 路径是否正确后重新运行体检。",
            details={"path": str(matrix_path)},
        )

    if matrix_path.is_dir():
        tsv_files: list[Path] = []
        for p in sorted(matrix_path.iterdir()):
            try:
                p_st = os.lstat(p)
            except OSError as exc:
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="MATRIX_ENTRY_UNREADABLE",
                    reason=f"读取目录子项 `{p.name}` 状态失败：{exc}",
                    suggestion="请检查 GDC 目录文件权限后重试。",
                ) from exc
            if stat.S_ISLNK(p_st.st_mode):
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="SYMLINK_FORBIDDEN",
                    reason=f"安全门禁拦截了 GDC 表达矩阵目录中的符号链接子项：`{p.name}`，严禁跟随符号链接读取外部文件。",
                    suggestion="请移除目录中的符号链接，改为真实常规 TSV 文件后重试。",
                    details={"symlink_entry": p.name},
                )
            if (
                stat.S_ISREG(p_st.st_mode)
                and not p.name.startswith(".")
                and p.suffix.lower() in {".tsv", ".txt", ".gz"}
            ):
                tsv_files.append(p)
        if not tsv_files:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_GDC_DIR",
                reason=f"目录 {matrix_path.name} 中未找到任何 STAR-Counts TSV 文件。",
                suggestion="请确认 GDC 计数文件已解压或放置在该目录内（扩展名为 `.tsv` / `.tsv.gz`）。",
                details={"dir": str(matrix_path)},
            )
        target_col = (
            (count_col or "unstranded")
            if purpose == "bulk_de"
            else (norm_col or count_col or "tpm_unstranded")
        )
        # 建立文件名 -> sample_id 映射
        fname_to_sid: dict[str, str] = {}
        file_col = _detect_col(meta_df, None, ("file_name", "filename", "matrix_file", "tsv_file"))
        if file_col and sample_col and sample_col in meta_df.columns:
            for _, row in meta_df.iterrows():
                fn = _clean_str(row.get(file_col))
                sid = _clean_str(row.get(sample_col))
                if fn and sid:
                    fname_to_sid[Path(fn).name] = sid

        known_sids = (
            set(meta_df[sample_col].astype(str).str.strip().tolist())
            if sample_col and sample_col in meta_df.columns
            else set()
        )

        series_map: dict[str, pd.Series] = {}
        total_skipped_stats = 0
        dup_agg = "sum" if purpose == "bulk_de" else "mean"
        for fp in tsv_files:
            sid = fname_to_sid.get(fp.name)
            if not sid:
                # 尝试按已知 sample_id 前缀匹配
                for cand in sorted(known_sids, key=len, reverse=True):
                    if fp.name.startswith(cand):
                        sid = cand
                        break
            if not sid:
                sid = fp.name.split(".")[0]
            s, n_skip = _parse_single_gdc_star_file(fp, target_col, dup_agg=dup_agg)
            series_map[sid] = s
            total_skipped_stats += n_skip

        merged = pd.DataFrame(series_map)
        info = {
            "input_mode": "gdc_star_counts_dir",
            "n_source_files": len(tsv_files),
            "selected_column": target_col,
            "skipped_stat_rows_total": total_skipped_stats,
        }
        return merged, info

    # 单文件矩阵
    sep = "\t" if matrix_path.suffix.lower() in {".tsv", ".tab"} else None
    try:
        if sep is None:
            opener = gzip.open if matrix_path.suffix.lower() == ".gz" else open
            with opener(matrix_path, "rt", encoding="utf-8-sig", errors="replace") as fh:
                first_line = ""
                for line in fh:
                    if not line.startswith("#") and line.strip():
                        first_line = line
                        break
            sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
        df = pd.read_csv(matrix_path, sep=sep, comment="#", encoding="utf-8-sig")
    except Exception as exc:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="MATRIX_READ_FAILED",
            reason=f"读取表达矩阵 {matrix_path.name} 失败：{exc}",
            suggestion="请确认矩阵为标准 CSV/TSV 格式且首列为基因名、其余列为样本表达值。",
        ) from exc

    if df.shape[1] < 2 or df.empty:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="MALFORMED_MATRIX",
            reason=f"表达矩阵 {matrix_path.name} 维度异常（{df.shape[0]} 行 × {df.shape[1]} 列），缺少基因或样本列。",
            suggestion="请检查文件分隔符是否为逗号或制表符，并确保至少包含 1 列基因名与 1 列样本数据。",
        )

    gene_col = df.columns[0]
    df = df.loc[~_is_stat_summary_gene(df[gene_col])].copy()
    mat = df.set_index(gene_col)
    for col in mat.columns:
        mat[col] = pd.to_numeric(mat[col], errors="coerce")
    return mat, {"input_mode": "single_matrix_file", "n_source_files": 1}


def _check_matrix_is_raw_counts(mat: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
    arr = mat.to_numpy(dtype=float, copy=False)
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    has_non_finite = (n_nan + n_inf) > 0
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return False, {
            "reason_tag": "no_finite_values",
            "n_finite": 0,
            "n_nan": n_nan,
            "n_inf": n_inf,
            "has_non_finite": has_non_finite,
        }
    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    frac_non_integer = float(np.mean(np.abs(finite - np.rint(finite)) > 1e-6))
    has_negative = min_val < -1e-9
    is_counts = (not has_non_finite) and (not has_negative) and (frac_non_integer == 0.0)
    return is_counts, {
        "n_finite": int(finite.size),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "has_non_finite": has_non_finite,
        "min_value": round(min_val, 4),
        "max_value": round(max_val, 4),
        "non_integer_fraction": round(frac_non_integer, 6),
        "has_negative": has_negative,
    }


def _check_batch_confounding(
    df: pd.DataFrame, group_col: str | None, batch_col: str | None
) -> bool:
    if not group_col or not batch_col:
        return False
    sub = df[[group_col, batch_col]].dropna()
    if sub.empty:
        return False
    ct = pd.crosstab(sub[group_col], sub[batch_col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return False
    # 若每个批次只出现于单一分组，则分组与批次完全重合
    return bool((ct.gt(0).sum(axis=0) <= 1).all())


def _qc_scrna(
    args: argparse.Namespace,
    meta_df: pd.DataFrame,
    patient_col: str | None,
) -> dict[str, Any]:
    matrix_arg = Path(args.matrix) if args.matrix else None
    manifest_df: pd.DataFrame | None = None
    manifest_base: Path | None = None

    if matrix_arg is not None:
        _assert_safe_input_path(matrix_arg, matrix_arg.name)
        if not matrix_arg.exists():
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="SCRNA_INPUT_NOT_FOUND",
                reason=f"找不到单细胞输入路径：{matrix_arg}",
                suggestion="请检查 `--matrix` 是否指向有效的 `.h5ad`、10x 目录或 `manifest_samples.csv` 清单。",
            )
        if matrix_arg.is_file() and matrix_arg.suffix.lower() in {".csv", ".tsv"}:
            sep = "\t" if matrix_arg.suffix.lower() == ".tsv" else ","
            cand = pd.read_csv(
                matrix_arg, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig"
            )
            if "matrix_path" in cand.columns:
                manifest_df = cand
                manifest_base = matrix_arg.parent
    elif "matrix_path" in meta_df.columns:
        manifest_df = meta_df
        manifest_base = Path(args.metadata).parent

    if manifest_df is not None:
        seen_paths: dict[str, str] = {}
        seen_hashes: dict[str, dict[str, Any]] = {}
        dup_path = 0
        dup_hash = 0
        missing_paths: list[str] = []
        patients: set[str] = set()

        pcol = patient_col if (patient_col and patient_col in manifest_df.columns) else (
            "patient_id" if "patient_id" in manifest_df.columns else None
        )
        for _, row in manifest_df.iterrows():
            raw_p = _clean_str(row.get("matrix_path"))
            pid = _clean_str(row.get(pcol)) if pcol else ""
            if pid:
                patients.add(pid)
            if not raw_p:
                continue
            norm_p = _resolve_safe_matrix_path(raw_p, base_dir=manifest_base)
            norm_display = str(norm_p)
            key = os.path.normcase(norm_display)
            if key in seen_paths:
                dup_path += 1
                continue
            if not norm_p.exists():
                missing_paths.append(norm_display)
                continue
            sha = compute_path_content_sha256(norm_p)
            seen_paths[key] = sha
            if sha in seen_hashes:
                dup_hash += 1
            else:
                seen_hashes[sha] = {"matrix_path": norm_display, "sha256": sha}

        if missing_paths:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="SCRNA_MATRIX_MISSING",
                reason=f"单细胞清单中有 {len(missing_paths)} 份矩阵路径不存在，无法继续质控。",
                suggestion="请核对清单中 `matrix_path` 列的文件/目录路径是否正确后再运行体检。",
                details={"missing_count": len(missing_paths)},
            )
        if not seen_hashes:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="SCRNA_NO_VALID_MATRICES",
                reason="单细胞清单中未找到任何有效的矩阵路径。",
                suggestion="请确保清单 `matrix_path` 列指向已下载的 10x 目录或 `.h5ad` 文件。",
            )
        return {
            "purpose": "scrna",
            "initial_records": int(len(manifest_df)),
            "initial_matrix_units": int(len(seen_hashes)),
            "unique_matrix_units": int(len(seen_hashes)),
            "duplicate_matrices_by_path": dup_path,
            "duplicate_matrices_by_hash": dup_hash,
            "initial_patients": int(len(patients)),
            "unique_patients": int(len(patients)),
            "warnings": [],
        }

    # 单文件或 10x 目录；若未传 --matrix，允许仅基于元数据执行单细胞样本盘点与分选策略核查
    unique_patients = (
        int(meta_df[patient_col].dropna().astype(str).nunique())
        if patient_col and patient_col in meta_df.columns
        else int(len(meta_df))
    )
    if matrix_arg is None:
        return {
            "purpose": "scrna",
            "initial_records": int(len(meta_df)),
            "initial_matrix_units": 0,
            "unique_matrix_units": 0,
            "duplicate_matrices_by_path": 0,
            "duplicate_matrices_by_hash": 0,
            "initial_patients": unique_patients,
            "unique_patients": unique_patients,
            "warnings": ["未提供 `--matrix` 路径，本次仅完成单细胞元数据盘点与分选/测序材料核查。"],
        }
    sha = compute_path_content_sha256(matrix_arg)
    return {
        "purpose": "scrna",
        "initial_records": int(len(meta_df)),
        "initial_matrix_units": 1,
        "unique_matrix_units": 1,
        "duplicate_matrices_by_path": 0,
        "duplicate_matrices_by_hash": 0,
        "initial_patients": unique_patients,
        "unique_patients": unique_patients,
        "matrix_sha256": sha,
        "warnings": [],
    }


def _parse_binary_01_series(series: pd.Series, col_name: str) -> pd.Series:
    """严格校验二分类/生存事件编码为 {0, 1}，拦截 {1, 2} 等异常编码且不回显原始文本。"""
    non_null = series.dropna()
    valid_vals: list[int] = []
    invalid_count = 0
    for raw in non_null:
        s = str(raw).strip()
        if s == "":
            continue
        if s in {"0", "0.0"}:
            valid_vals.append(0)
        elif s in {"1", "1.0"}:
            valid_vals.append(1)
        else:
            invalid_count += 1

    if invalid_count > 0:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INVALID_EVENT_CODING",
            reason=(
                f"结局列 `{col_name}` 中检测到 {invalid_count} 条非标准的 0/1 编码记录，"
                "常见隐患是把 1/2 编码或非标准化备注文本直接当成 0/1 送入统计模型，会导致方向或删失解释完全错误。"
            ),
            suggestion=(
                f"请先在本地核对原论文或数据字典，将 `{col_name}` 统一转换为标准二元编码（0=未发生/删失，1=已发生事件）后重新体检。"
            ),
            details={"column": col_name, "invalid_count": invalid_count},
        )
    return pd.Series(valid_vals, dtype=int)


def _collapse_patient_outcomes(
    df: pd.DataFrame,
    patient_col: str | None,
    *,
    time_vals: pd.Series | None = None,
    event_vals: pd.Series | None = None,
    cont_vals: pd.Series | None = None,
) -> tuple[pd.DataFrame, int]:
    """按去重独立患者折叠结局记录：同患者值一致折叠为 1 例，值冲突直接返回 20 拦截（不泄患者原值）。"""
    work = pd.DataFrame(index=df.index)
    if time_vals is not None:
        work["_time"] = time_vals
    if event_vals is not None:
        work["_event"] = event_vals
    if cont_vals is not None:
        work["_value"] = cont_vals

    if not patient_col or patient_col not in df.columns:
        return work.reset_index(drop=True), 0

    pids = df[patient_col].where(df[patient_col].notna(), "").astype(str).str.strip()
    valid_pid_mask = pids != ""
    work = work.loc[valid_pid_mask].copy()
    work["_pid"] = pids.loc[valid_pid_mask]

    n_conflicts = 0
    dedup_rows: list[dict[str, Any]] = []
    for _, grp in work.groupby("_pid", sort=False):
        conflict = False
        row_out: dict[str, Any] = {}
        if "_time" in grp.columns:
            t_arr = grp["_time"].to_numpy(dtype=float)
            if not np.allclose(t_arr, t_arr[0], rtol=0.0, atol=1e-9):
                conflict = True
            row_out["_time"] = float(t_arr[0])
        if "_event" in grp.columns:
            e_arr = grp["_event"].to_numpy(dtype=int)
            if not np.all(e_arr == e_arr[0]):
                conflict = True
            row_out["_event"] = int(e_arr[0])
        if "_value" in grp.columns:
            v_arr = grp["_value"].to_numpy(dtype=float)
            if not np.allclose(v_arr, v_arr[0], rtol=0.0, atol=1e-9):
                conflict = True
            row_out["_value"] = float(v_arr[0])
        if conflict:
            n_conflicts += 1
        else:
            dedup_rows.append(row_out)

    if n_conflicts > 0:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="CONFLICTING_PATIENT_OUTCOME",
            reason=(
                f"临床结局体检检测到 {n_conflicts} 位患者的多条记录之间存在结局数值冲突，"
                "无法自动合并为唯一患者级临床结局。"
            ),
            suggestion="请先在本地核对原表或使用 `cohort.py template` 人工确认冲突患者的唯一结局值后再重新体检。",
            details={"conflict_patient_count": n_conflicts},
        )
    dropped_dup_rows = int(len(work) - len(dedup_rows))
    return pd.DataFrame(dedup_rows), dropped_dup_rows


def _qc_clinical_outcome(
    args: argparse.Namespace,
    meta_df: pd.DataFrame,
    patient_col: str | None,
) -> dict[str, Any]:
    endpoint_type = (args.endpoint_type or "").strip().lower()
    if not endpoint_type:
        if args.time_col and args.event_col:
            endpoint_type = "time_to_event"
        elif args.value_col and not args.event_col:
            endpoint_type = "continuous"
        elif args.event_col:
            endpoint_type = "binary"
        else:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="MISSING_ENDPOINT_TYPE",
                reason="执行临床结局体检时未指定 `--endpoint-type`，也无法从参数推断结局类型。",
                suggestion="请明确传入 `--endpoint-type`（`time_to_event`、`binary` 或 `continuous`）及对应列名参数。",
            )

    if endpoint_type not in {"time_to_event", "binary", "continuous"}:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="INVALID_ENDPOINT_TYPE",
            reason=f"不支持的临床结局类型：`{endpoint_type}`。",
            suggestion="请将 `--endpoint-type` 设为 `time_to_event`（生存/时间-事件）、`binary`（二分类）或 `continuous`（连续严重度指标）。",
        )

    warnings: list[str] = []
    if patient_col and patient_col in meta_df.columns:
        non_empty_pids = meta_df[patient_col].dropna().astype(str).str.strip()
        n_patients = int(non_empty_pids[non_empty_pids != ""].nunique())
        if n_patients == 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NO_VALID_PATIENTS",
                reason=f"临床元数据表的患者编号列 `{patient_col}` 全部为空，未检测到任何有效独立患者。",
                suggestion="请补齐患者编号列（或检查 `--patient-col` 参数是否指向正确列名）后重新体检。",
                details={"patient_col": patient_col},
            )
    else:
        n_patients = int(len(meta_df))

    covariates_summary: dict[str, Any] = {}
    if args.covariates:
        covs = [c.strip() for c in args.covariates.split(",") if c.strip()]
        for cov in covs:
            if cov not in meta_df.columns:
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="MISSING_COVARIATE_COLUMN",
                    reason=f"元数据表中找不到协变量列 `{cov}`。",
                    suggestion="请检查 `--covariates` 列名拼写是否与临床表表头一致。",
                    details={"covariate": cov},
                )
            covariates_summary[cov] = {
                "non_missing": int(meta_df[cov].notna().sum()),
                "missing": int(meta_df[cov].isna().sum()),
            }

    if endpoint_type == "time_to_event":
        time_col = _detect_col(meta_df, args.time_col, ("os_months", "os_time", "time", "followup_time"))
        event_col = _detect_col(meta_df, args.event_col, ("os_event", "event", "status"))
        if not time_col or not event_col:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="MISSING_SURVIVAL_COLUMNS",
                reason="时间-事件（`time_to_event`）结局体检需要同时提供随访时间列与结局事件列。",
                suggestion="请通过 `--time-col` 和 `--event-col` 指定对应的列名。",
            )

        raw_time = pd.to_numeric(meta_df[time_col], errors="coerce")
        valid_time_mask = meta_df[time_col].notna() & (meta_df[time_col].astype(str).str.strip() != "")
        bad_non_numeric = int((valid_time_mask & raw_time.isna()).sum())
        if bad_non_numeric > 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NON_NUMERIC_SURVIVAL_TIME",
                reason=f"随访时间列 `{time_col}` 中存在 {bad_non_numeric} 条无法解析为数字的记录。",
                suggestion=f"请清理 `{time_col}` 列中的非数字文字或单位后缀（统一为纯数字天数/月数/年数）后重试。",
                details={"time_col": time_col, "bad_count": bad_non_numeric},
            )

        neg_count = int((raw_time < 0).sum())
        if neg_count > 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NEGATIVE_SURVIVAL_TIME",
                reason=f"随访时间列 `{time_col}` 中检测到 {neg_count} 条小于 0 的负随访时间，违背时间-事件生存分析前提。",
                suggestion="请回查原始临床表核对日期计算方向或录入错误，修正负时间后再进行体检。",
                details={"time_col": time_col, "negative_count": neg_count},
            )

        # 先整列核查事件编码合法性，防止脏编码混入
        _parse_binary_01_series(meta_df[event_col], event_col)
        event_non_empty = meta_df[event_col].notna() & (
            meta_df[event_col].astype(str).str.strip() != ""
        )
        complete_mask = raw_time.notna() & event_non_empty
        complete_sub = meta_df.loc[complete_mask]
        complete_events_raw = _parse_binary_01_series(complete_sub[event_col], event_col)
        complete_events_indexed = pd.Series(complete_events_raw.values, index=complete_sub.index, dtype=int)

        dedup_df, n_dup_collapsed = _collapse_patient_outcomes(
            complete_sub,
            patient_col,
            time_vals=raw_time.loc[complete_mask],
            event_vals=complete_events_indexed,
        )
        if n_dup_collapsed > 0:
            warnings.append(
                f"检测到同患者重复记录，已按独立患者折叠 {n_dup_collapsed} 条重复行后再计算事件数与 EPV。"
            )
        if dedup_df.empty:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NO_VALID_PATIENTS",
                reason="剔除缺失患者编号或缺失随访/事件的记录后，不存在任何有效独立患者，无法开展生存分析。",
                suggestion="请检查患者编号列、随访时间列与事件列的完整性后重新体检。",
            )
        n_complete = int(len(dedup_df))
        if n_complete < 2:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="INSUFFICIENT_SURVIVAL_RECORDS",
                reason=f"同时具备有效随访时间与事件编码的完整独立患者仅 {n_complete} 例，不足以开展生存分析。",
                suggestion="请检查随访时间列与事件列的缺失情况，补齐临床信息后再试。",
            )

        n_events = int(dedup_df["_event"].sum())
        n_censored = int((dedup_df["_event"] == 0).sum())
        if n_events == 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="ZERO_EVENTS",
                reason=f"事件列 `{event_col}` 中已发生事件数（1）为 0，全为删失样本，无法估计风险比（HR）。",
                suggestion="请核对结局编码是否反置，或改用其他包含有效临床事件的验证队列。",
            )
        if n_censored == 0:
            warnings.append(
                "当前队列为全事件无删失数据（删失数=0），可正常开展 Cox 与 KM 生存分析，但解读时请注意无删失随访特征。"
            )

        unit = args.time_unit or "auto"
        if unit == "auto":
            t_low = time_col.lower()
            if "day" in t_low:
                unit = "days"
            elif "month" in t_low:
                unit = "months"
            elif "year" in t_low:
                unit = "years"
            else:
                unit = "unspecified"

        return {
            "purpose": "clinical_outcome",
            "endpoint_type": "time_to_event",
            "time_col": time_col,
            "event_col": event_col,
            "time_unit": unit,
            "unique_patients": n_patients,
            "complete_records": n_complete,
            "n_events": n_events,
            "n_censored": n_censored,
            "all_events_no_censoring": n_censored == 0,
            "max_covariates_epv10": max(0, (n_events // 10) - 1),
            "covariates": covariates_summary,
            "warnings": warnings,
        }

    if endpoint_type == "binary":
        event_col = _detect_col(
            meta_df, args.event_col or args.value_col, ("event", "outcome", "label", "metastasis")
        )
        if not event_col:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="MISSING_BINARY_COLUMN",
                reason="二分类（`binary`）结局体检需要指定结局列（`--event-col`）。",
                suggestion="请通过 `--event-col` 指定编码为 0/1 的二分类临床结局列。",
            )
        _parse_binary_01_series(meta_df[event_col], event_col)
        event_non_empty = meta_df[event_col].notna() & (
            meta_df[event_col].astype(str).str.strip() != ""
        )
        bin_sub = meta_df.loc[event_non_empty]
        bin_events_raw = _parse_binary_01_series(bin_sub[event_col], event_col)
        bin_events_indexed = pd.Series(bin_events_raw.values, index=bin_sub.index, dtype=int)
        dedup_bin, n_dup_collapsed = _collapse_patient_outcomes(
            bin_sub, patient_col, event_vals=bin_events_indexed
        )
        if n_dup_collapsed > 0:
            warnings.append(
                f"检测到同患者重复记录，已按独立患者折叠 {n_dup_collapsed} 条重复行后再计算正负例与 EPV。"
            )
        if dedup_bin.empty:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NO_VALID_PATIENTS",
                reason="剔除缺失患者编号或缺失结局的记录后，不存在任何有效独立患者，无法开展二分类回归。",
                suggestion="请检查患者编号列与结局事件列的完整性后重新体检。",
            )
        n_pos = int((dedup_bin["_event"] == 1).sum())
        n_neg = int((dedup_bin["_event"] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="SINGLE_CLASS_BINARY",
                reason=f"二分类结局列 `{event_col}` 仅包含单一类别（阳性={n_pos}，阴性={n_neg}），无法拟合逻辑回归或计算 ROC-AUC。",
                suggestion="请核对病例筛选条件是否误删了对照组或病例组，确保同时包含 0 和 1 两类样本。",
            )
        minority = min(n_pos, n_neg)
        return {
            "purpose": "clinical_outcome",
            "endpoint_type": "binary",
            "event_col": event_col,
            "unique_patients": n_patients,
            "complete_records": int(len(dedup_bin)),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "minority_class_count": minority,
            "max_covariates_epv10": max(0, (minority // 10) - 1),
            "covariates": covariates_summary,
            "warnings": warnings,
        }

    # continuous
    val_col = _detect_col(meta_df, args.value_col, ("severity", "score", "value"))
    if not val_col:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="MISSING_CONTINUOUS_COLUMN",
            reason="连续临床指标（`continuous`）体检需要指定数值列（`--value-col`）。",
            suggestion="请通过 `--value-col` 指定连续临床严重度指标所在列名。",
        )
    raw_cont = pd.to_numeric(meta_df[val_col], errors="coerce")
    cont_mask = raw_cont.notna()
    dedup_cont, n_dup_collapsed = _collapse_patient_outcomes(
        meta_df.loc[cont_mask], patient_col, cont_vals=raw_cont.loc[cont_mask]
    )
    if n_dup_collapsed > 0:
        warnings.append(
            f"检测到同患者重复记录，已按独立患者折叠 {n_dup_collapsed} 条重复行后再统计连续临床指标。"
        )
    if dedup_cont.empty:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="NO_VALID_PATIENTS",
            reason="剔除缺失患者编号或缺失数值的记录后，不存在任何有效独立患者，无法开展连续指标分析。",
            suggestion="请检查患者编号列与连续结局数值列的完整性后重新体检。",
        )
    vals = dedup_cont["_value"]
    if len(vals) < 3 or float(vals.std(ddof=0)) <= 1e-12:
        raise CohortError(
            exit_code=EXIT_DATA,
            error_code="INVALID_CONTINUOUS_OUTCOME",
            reason=f"连续指标列 `{val_col}` 有效独立患者不足 3 例或数值完全相同（无变异），无法开展相关与回归分析。",
            suggestion="请检查该列是否存在大量缺失、非数字文本或筛选过窄导致数值恒定。",
        )
    return {
        "purpose": "clinical_outcome",
        "endpoint_type": "continuous",
        "value_col": val_col,
        "unique_patients": n_patients,
        "complete_records": int(len(vals)),
        "max_covariates_epv10": max(0, (int(len(vals)) // 10) - 1),
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std(ddof=1)), 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
        "covariates": covariates_summary,
        "warnings": warnings,
    }


def cmd_qc(args: argparse.Namespace) -> int:
    purpose = args.purpose
    meta_path = Path(args.metadata)
    meta_df = _read_metadata_table(meta_path)
    sample_col = _detect_col(meta_df, args.sample_col, ("sample_id", "sample", "gsm", "id"))
    patient_col = _detect_col(meta_df, args.patient_col, ("patient_id", "case_id", "submitter_id"))
    group_col = _detect_col(meta_df, args.group_col, ()) if args.group_col else None
    batch_col = _detect_col(meta_df, args.batch_col, ()) if args.batch_col else None

    out_dir = Path(args.output_dir)

    if purpose == "scrna":
        qc_body = _qc_scrna(args, meta_df, patient_col)
    elif purpose == "clinical_outcome":
        qc_body = _qc_clinical_outcome(args, meta_df, patient_col)
    elif purpose in {"bulk_de", "bulk_score"}:
        if not args.matrix:
            raise CohortError(
                exit_code=EXIT_ARG,
                error_code="MISSING_BULK_MATRIX",
                reason=f"执行 `{purpose}` 体检必须提供 `--matrix` 表达矩阵文件或 GDC STAR-Counts 目录。",
                suggestion="请补充 `--matrix <路径>` 后重新运行体检。",
            )
        mat, load_info = _load_bulk_matrix(
            Path(args.matrix),
            meta_df,
            sample_col,
            purpose=purpose,
            count_col=args.count_col,
            norm_col=args.norm_col,
        )
        is_raw_counts, num_stats = _check_matrix_is_raw_counts(mat)
        if num_stats.get("n_finite", 0) == 0:
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="EMPTY_MATRIX_VALUES",
                reason="表达矩阵中没有任何有效数值（全为空值或非数字）。",
                suggestion="请检查矩阵格式与数值列是否正确后再试。",
            )

        if purpose == "bulk_de" and not is_raw_counts:
            if num_stats.get("has_non_finite"):
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="NON_FINITE_MATRIX_FOR_BULK_DE",
                    reason=(
                        f"检测到当前表达矩阵包含缺失值（NaN={num_stats.get('n_nan', 0)}）"
                        f"或无穷值（inf={num_stats.get('n_inf', 0)}），"
                        "不满足原始整数计数差异表达模型（如 PyDESeq2）的完整性前提。"
                    ),
                    suggestion=(
                        "请先核查表达矩阵中缺失值或无穷值的来源并修正为完整非负整数 counts；"
                        "若该矩阵仅用于特征评分，可改用 `--purpose bulk_score`。"
                    ),
                    details=num_stats,
                )
            raise CohortError(
                exit_code=EXIT_DATA,
                error_code="NON_INTEGER_MATRIX_FOR_BULK_DE",
                reason=(
                    "检测到当前表达矩阵包含小数或负值（属于 TPM/FPKM/芯片 log2 等已标准化表达值），"
                    "不能直接送入基于原始整数计数的差异表达模型（如 PyDESeq2），否则方差估计和 P 值会严重失真。"
                ),
                suggestion=(
                    "如果该队列用于跨平台特征评分与临床验证，请改用 `--purpose bulk_score` 放行；"
                    "如果确需做 Bulk 差异表达，请改用原始整数 counts 矩阵或 GDC STAR-Counts 目录并指定 `--count-col unstranded`。"
                ),
                details=num_stats,
            )

        mat_samples = [str(c).strip() for c in mat.columns]
        if sample_col and sample_col in meta_df.columns:
            meta_samples = [str(x).strip() for x in meta_df[sample_col].dropna().tolist()]
            matched_samples = sorted(set(mat_samples) & set(meta_samples))
            if not matched_samples:
                raise CohortError(
                    exit_code=EXIT_DATA,
                    error_code="ZERO_SAMPLE_OVERLAP",
                    reason="表达矩阵中的样本列名与元数据表中的样本编号完全没有交集，无法对齐样本。",
                    suggestion="请核对 `--sample-col` 是否选对，并检查矩阵表头与元数据中的样本命名格式是否一致。",
                    details={
                        "n_matrix_samples": len(mat_samples),
                        "n_metadata_samples": len(meta_samples),
                    },
                )
            matched_meta = meta_df[meta_df[sample_col].astype(str).str.strip().isin(matched_samples)]
        else:
            matched_samples = mat_samples
            matched_meta = meta_df

        unique_patients = (
            int(matched_meta[patient_col].dropna().astype(str).nunique())
            if patient_col and patient_col in matched_meta.columns
            else len(matched_samples)
        )

        warnings: list[str] = []
        group_counts: dict[str, int] = {}
        if group_col and group_col in matched_meta.columns:
            if patient_col and patient_col in matched_meta.columns:
                g_series = matched_meta.groupby(group_col)[patient_col].nunique()
            else:
                g_series = matched_meta.groupby(group_col).size()
            group_counts = {str(k): int(v) for k, v in g_series.items()}
            if any(v < 3 for v in group_counts.values()):
                warnings.append("存在分组独立患者数不足 3 例，后续差异分析将自动降级为探索描述模式（不出 P 值）。")

        batch_confounded = _check_batch_confounding(matched_meta, group_col, batch_col)
        if batch_confounded:
            warnings.append("检测到分组变量与批次变量完全重合，无法区分真实生物学差异与批次效应。")

        qc_body = {
            "purpose": purpose,
            **load_info,
            "n_genes": int(mat.shape[0]),
            "n_matrix_samples": len(mat_samples),
            "n_matched_samples": len(matched_samples),
            "unique_patients": unique_patients,
            "is_raw_integer_counts": is_raw_counts,
            "numeric_summary": num_stats,
            "group_patient_counts": group_counts,
            "batch_completely_confounded": batch_confounded,
            "warnings": warnings,
        }
    else:
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="UNSUPPORTED_QC_PURPOSE",
            reason=f"不支持的体检用途：`{purpose}`。",
            suggestion="请将 `--purpose` 设为 `scrna`、`bulk_de`、`bulk_score` 或 `clinical_outcome`。",
        )

    cell_sorting_audit, sorting_warnings = _evaluate_cell_sorting_audit(
        getattr(args, "cell_sorting", "unknown"),
        getattr(args, "sequencing_material", "unknown"),
        getattr(args, "sorting_evidence", ""),
        getattr(args, "target_compartment", "any"),
    )
    explicit_sorting_args = (
        cell_sorting_audit["cell_sorting"] != "unknown"
        or cell_sorting_audit["sequencing_material"] != "unknown"
        or bool(cell_sorting_audit["sorting_evidence"])
        or cell_sorting_audit["target_compartment"] != "any"
    )
    qc_body["cell_sorting_audit"] = cell_sorting_audit
    if purpose == "scrna" and sorting_warnings:
        existing_warnings = list(qc_body.get("warnings", []))
        for w in sorting_warnings:
            if w not in existing_warnings:
                existing_warnings.append(w)
        qc_body["warnings"] = existing_warnings

    if "batch_completely_confounded" not in qc_body and group_col and batch_col:
        if group_col in meta_df.columns and batch_col in meta_df.columns:
            bc = _check_batch_confounding(meta_df, group_col, batch_col)
            qc_body["batch_completely_confounded"] = bc
            if bc:
                existing_warnings = list(qc_body.get("warnings", []))
                bc_warn = "检测到分组变量与批次变量完全重合，无法区分真实生物学差异与批次效应。"
                if bc_warn not in existing_warnings:
                    existing_warnings.append(bc_warn)
                qc_body["warnings"] = existing_warnings

    clearance_candidates: list[str] = ["cleared"]
    if purpose == "scrna" or explicit_sorting_args:
        clearance_candidates.append(_derive_scientific_clearance(cell_sorting_audit))
    if qc_body.get("batch_completely_confounded"):
        clearance_candidates.append("exploratory_only")
    scientific_clearance = _merge_scientific_clearance(*clearance_candidates)

    group_value_counts: dict[str, int] | None = None
    if group_col and group_col in meta_df.columns:
        group_value_counts = _compute_group_value_counts(meta_df[group_col])
        qc_body["group_value_counts"] = group_value_counts

    _assert_safe_write_target(out_dir, out_dir.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_report = {
        "ok": True,
        "execution_ok": True,
        "scientific_clearance": scientific_clearance,
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **qc_body,
    }
    agent_summary: dict[str, Any] = {
        "ok": True,
        "execution_ok": True,
        "scientific_clearance": scientific_clearance,
        "schema_version": "1.0",
        "purpose": purpose,
        "unique_patients": qc_body.get("unique_patients"),
        "cell_sorting_audit": cell_sorting_audit,
        "warnings": qc_body.get("warnings", []),
        "summary": {k: v for k, v in qc_body.items() if k not in {"matrix_units"}},
        "outputs": {
            "qc_report": str(out_dir / "qc_report.json"),
            "agent_summary": str(out_dir / "qc_agent_summary.json"),
            "qc_summary_md": str(out_dir / "qc_summary.md"),
        },
    }
    if group_value_counts is not None:
        agent_summary["group_value_counts"] = group_value_counts

    clearance_md_labels = {
        "cleared": "脚本执行完成；科研放行状态：**通过（cleared）**",
        "exploratory_only": "脚本执行完成；科研放行状态：**仅限探索性参考（exploratory_only）**",
        "blocked_incompatible_compartment": "脚本执行完成；科研放行状态：**已阻断·分选腔室不兼容（blocked_incompatible_compartment）**",
    }
    md_lines = [
        f"# 数据质量体检报告（用途：{purpose}）",
        "",
        f"- 体检结论：{clearance_md_labels.get(scientific_clearance, scientific_clearance)}",
        f"- 有效独立患者数：**{qc_body.get('unique_patients', '未统计')}**",
    ]
    if "n_genes" in qc_body:
        md_lines.append(
            f"- 表达矩阵规模：**{qc_body['n_genes']}** 个基因 × **{qc_body['n_matched_samples']}** 个对齐样本"
            f"（来源模式：`{qc_body.get('input_mode')}`）"
        )
    if "n_events" in qc_body:
        md_lines.append(
            f"- 生存结局统计：完整病例 **{qc_body['complete_records']}** 例，"
            f"发生事件 **{qc_body['n_events']}** 例，删失 **{qc_body['n_censored']}** 例，"
            f"按 EPV≥10 最多可纳入 **{qc_body['max_covariates_epv10']}** 个多因素协变量。"
        )
    if "n_positive" in qc_body:
        md_lines.append(
            f"- 二分类结局统计：阳性 **{qc_body['n_positive']}** 例，阴性 **{qc_body['n_negative']}** 例，"
            f"按少数类 EPV≥10 最多可纳入 **{qc_body['max_covariates_epv10']}** 个协变量。"
        )
    if qc_body.get("warnings"):
        md_lines.append("")
        md_lines.append("## 注意事项与预警")
        for w in qc_body["warnings"]:
            md_lines.append(f"- {w}")

    _write_json(out_dir / "qc_report.json", qc_report)
    _write_json(out_dir / "qc_agent_summary.json", agent_summary)
    _write_text(out_dir / "qc_summary.md", "\n".join(md_lines) + "\n")

    plain = f"用途 `{purpose}` 数据体检通过，产物已输出至 {out_dir}。"
    return _emit_success(agent_summary, bool(args.json), plain)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_parser() -> FriendlyArgumentParser:
    parser = FriendlyArgumentParser(
        prog="cohort.py",
        description="bio-discovery-suite 队列筛选、官方白名单断点下载、按需中文核对补表与按用途质量体检工具。",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # screen
    p_screen = sub.add_parser("screen", help="离线或在线筛选候选队列，完成患者映射、矩阵去重与用途分级")
    p_screen.add_argument("--input", action="append", nargs="+", help="本地队列元数据路径（JSON/CSV/TSV/GEO Series Matrix）")
    p_screen.add_argument("--query", help="在线只读检索关键词（仅查询官方白名单库）")
    p_screen.add_argument("--sources", default="geo,gdc", help="在线检索库，逗号分隔（默认 geo,gdc）")
    p_screen.add_argument("--output-dir", required=True, help="输出目录")
    p_screen.add_argument("--organism", default="Homo sapiens", help="物种过滤（默认 Homo sapiens）")
    p_screen.add_argument("--offline", action="store_true", help="强制离线模式，仅读取本地 --input")
    p_screen.add_argument(
        "--cell-sorting",
        default="unknown",
        choices=CELL_SORTING_CHOICES,
        help="单细胞分选策略（默认 unknown）",
    )
    p_screen.add_argument(
        "--sequencing-material",
        default="unknown",
        choices=SEQUENCING_MATERIAL_CHOICES,
        help="单细胞测序材料：全细胞或单细胞核（默认 unknown）",
    )
    p_screen.add_argument(
        "--sorting-evidence",
        default="",
        help="分选策略的原论文或公开库方法学来源说明",
    )
    p_screen.add_argument(
        "--target-compartment",
        default="any",
        choices=TARGET_COMPARTMENT_CHOICES,
        help="拟验证的目标细胞腔室（默认 any）",
    )
    p_screen.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出到 stdout")

    # download
    p_dl = sub.add_parser("download", help="从官方白名单 HTTPS 站点流式断点续传下载数据")
    p_dl.add_argument("--url", action="append", nargs="+", help="官方下载链接（可重复传入）")
    p_dl.add_argument("--urls-file", help="包含下载链接列表的 JSON 文件路径")
    p_dl.add_argument("--output-dir", required=True, help="下载保存目录")
    p_dl.add_argument("--max-download-gb", type=float, default=None, help="单文件最大允许体积（GB）")
    p_dl.add_argument("--resume", action="store_true", help="启用 HTTP Range 从 .part 断点续传")
    p_dl.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出到 stdout")

    # template
    p_tpl = sub.add_parser("template", help="按需生成中文临床与样本信息核对 Excel 补表（严禁 AI 猜填）")
    p_tpl.add_argument("--screening", required=True, help="screen 子命令产出的 screening_result.json 路径")
    p_tpl.add_argument("--output", required=True, help="输出的中文 .xlsx 补表路径")
    p_tpl.add_argument(
        "--only-if-ambiguous",
        action="store_true",
        help="仅在检测到临床缺失/冲突歧义时才生成 Excel 补表，干净队列跳过生成",
    )
    p_tpl.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出到 stdout")

    # qc
    p_qc = sub.add_parser("qc", help="按分析用途分级执行数据质量体检（不修改原输入文件）")
    p_qc.add_argument(
        "--purpose",
        required=True,
        choices=("scrna", "bulk_de", "bulk_score", "clinical_outcome"),
        help="目标分析用途",
    )
    p_qc.add_argument("--matrix", help="表达矩阵文件、GDC STAR-Counts 目录、10x 目录或单细胞清单")
    p_qc.add_argument("--metadata", required=True, help="临床与样本元数据表格（CSV/TSV）")
    p_qc.add_argument("--output-dir", required=True, help="体检产物输出目录")
    p_qc.add_argument("--count-col", help="GDC STAR-Counts 原始计数列名（默认 unstranded）")
    p_qc.add_argument("--norm-col", help="GDC STAR-Counts 标准化表达列名（默认 tpm_unstranded）")
    p_qc.add_argument("--sample-col", help="样本编号列名")
    p_qc.add_argument("--patient-col", help="患者编号列名")
    p_qc.add_argument("--group-col", help="分组列名")
    p_qc.add_argument("--batch-col", help="批次/来源列名")
    p_qc.add_argument(
        "--endpoint-type",
        choices=("time_to_event", "binary", "continuous"),
        help="临床结局类型（clinical_outcome 用途）",
    )
    p_qc.add_argument("--time-col", help="随访时间列名")
    p_qc.add_argument("--event-col", help="结局事件列名（0/1 编码）")
    p_qc.add_argument("--value-col", help="连续临床严重度指标列名")
    p_qc.add_argument(
        "--time-unit",
        default="auto",
        choices=("auto", "days", "months", "years"),
        help="随访时间单位",
    )
    p_qc.add_argument("--covariates", help="拟校正协变量列名（逗号分隔）")
    p_qc.add_argument(
        "--cell-sorting",
        default="unknown",
        choices=CELL_SORTING_CHOICES,
        help="单细胞分选策略（默认 unknown）",
    )
    p_qc.add_argument(
        "--sequencing-material",
        default="unknown",
        choices=SEQUENCING_MATERIAL_CHOICES,
        help="单细胞测序材料：全细胞或单细胞核（默认 unknown）",
    )
    p_qc.add_argument(
        "--sorting-evidence",
        default="",
        help="分选策略的原论文或公开库方法学来源说明",
    )
    p_qc.add_argument(
        "--target-compartment",
        default="any",
        choices=TARGET_COMPARTMENT_CHOICES,
        help="拟验证的目标细胞腔室（默认 any）",
    )
    p_qc.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出到 stdout")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = "--json" in raw_argv
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
        wants_json = bool(getattr(args, "json", wants_json))
        if args.subcommand == "screen":
            return cmd_screen(args)
        if args.subcommand == "download":
            return cmd_download(args)
        if args.subcommand == "template":
            return cmd_template(args)
        if args.subcommand == "qc":
            return cmd_qc(args)
        raise CohortError(
            exit_code=EXIT_ARG,
            error_code="UNKNOWN_SUBCOMMAND",
            reason=f"未知子命令：{args.subcommand}",
            suggestion="请使用 screen、download、template 或 qc 之一。",
        )
    except CohortError as exc:
        return _emit_error(exc, wants_json)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_OK
        return code
    except Exception as exc:
        err = CohortError(
            exit_code=EXIT_INTERNAL,
            error_code="INTERNAL_ERROR",
            reason=f"运行过程中出现未预期内部错误：{type(exc).__name__}: {exc}",
            suggestion="请检查输入数据格式与磁盘权限后重试；如问题持续，请保留报错信息供排查。",
            details={"exception_type": type(exc).__name__},
        )
        return _emit_error(err, wants_json)


if __name__ == "__main__":
    sys.exit(main())
