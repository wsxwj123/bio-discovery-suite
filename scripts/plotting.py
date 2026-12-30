#!/usr/bin/env python3
"""bio-discovery-suite 统一学术出图辅助、一页纸中文研究报告与离线复核底包工具。

严格遵循 `.devflow/INTERFACE.md` §6.1 与 §6.5 对外契约：
- 提供色盲友好学术配色、`pdf.fonttype = 42` 字体设置与 300 dpi PNG + SVG/PDF 同步输出辅助；
- `report` 子命令执行强证据链校验、资产根目录越界与逐级 `lstat` symlink 拦截；
- 输出书面化五栏中文 `report.md`、离线自包含且全量 HTML 转义防 XSS 的 `report.html`、
  本地复核底包 `audit_bundle/`（严禁导出 `os.environ`）与脱敏摘要 `report_agent_summary.json`。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# 常量、配色盘与退出码契约
# ---------------------------------------------------------------------------

EXIT_OK = 0
EXIT_ARG = 2
EXIT_DATA = 20
EXIT_NET = 40
EXIT_INTERNAL = 50

# Okabe-Ito 色盲友好学术配色盘（顶刊风格，适合分类与分层曲线）
ACADEMIC_PALETTE: tuple[str, ...] = (
    "#0072B2",  # 深海蓝
    "#D55E00",  # 朱砂橙
    "#009E73",  # 碧青绿
    "#CC79A7",  # 丁香紫
    "#E69F00",  # 琥珀黄
    "#56B4E9",  # 天空蓝
    "#332288",  # 靛蓝
    "#7F7F7F",  # 中性灰
)

HIGH_LOW_COLORS: dict[str, str] = {
    "high": "#C0392B",
    "low": "#1F618D",
    "mid": "#2E86C1",
    "neutral": "#5D6D7E",
}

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
PERCENT_HEX_RE = re.compile(r"%[0-9A-F]{2}")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PNG_DATA_URI_RE = re.compile(
    r"^data:image/png;base64,(?=iVBORw0KGgo)(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$"
)

INDIVIDUAL_TABLE_FILENAME_TOKENS: tuple[str, ...] = (
    "patient_scores",
    "clinical",
    "metadata",
)
INDIVIDUAL_TABLE_COLUMN_NAMES: frozenset[str] = frozenset(
    {
        "patient_id",
        "sample_id",
        "patient_name",
        "barcode",
        "submitter_id",
        "case_id",
        "patient",
        "donor_id",
        "subject_id",
        "gsm",
        "geo_accession",
        "sample",
        "mrn",
        "hospital_id",
        "name",
        "full_name",
        "phone",
        "mobile",
        "email",
        "address",
        "id_card",
        "ssn",
        "dob",
        "birth_date",
        "姓名",
        "患者姓名",
        "身份证",
        "手机号",
        "电话",
        "住址",
        "住院号",
        "病案号",
        "患者编号",
        "样本编号",
        "病例号",
        "受试者编号",
        "患者id",
        "病人编号",
        "门诊号",
        "住院id",
    }
)
SUMMARY_TABLE_NAME_KEYWORDS: tuple[str, ...] = (
    "validation_results",
    "gene_matching_summary",
    "pseudobulk",
    "enrichment",
    "cluster_markers",
    "markers",
    "qc_summary",
    "summary_stats",
)
INDIVIDUAL_TABLE_PRIVACY_NOTE = (
    "（含患者个体级明细，按隐私隔离规则仅离线归档于本地 audit_bundle/tables/，主报告不展示行级明细）"
)
NON_SUMMARY_TABLE_PRIVACY_NOTE = (
    "（未命中汇总统计表白名单，按隐私最小暴露原则仅离线归档于本地 audit_bundle/tables/，主报告不展示行级明细）"
)

ALLOWED_VERDICTS: frozenset[str] = frozenset(
    {"confirmed", "exploratory", "inconclusive", "negative_stop"}
)

VERDICT_LABELS: dict[str, str] = {
    "confirmed": "已确认发现（满足主验证前提）",
    "exploratory": "探索性线索（需在更大独立队列中进一步验证）",
    "inconclusive": "证据不足 / 暂无法裁决（现有数据未获得可靠支持或不足以裁决，暂不建议直接投入湿实验）",
    "negative_stop": "阴性止损（合格队列未支持或已排除预设有效效应，不建议直接投入湿实验）",
}

ALLOWED_DELIVERY_MODES: tuple[str, ...] = ("compat", "draft", "formal")
DELIVERY_MODE_BANNERS: dict[str, str] = {
    "compat": "兼容模式·未经完整正式证据链核验",
    "draft": "草稿模式·待独立红队审稿",
    "formal": "正式模式·已通过独立只读对抗审计与底表锁定证据链核验",
}
STANDARD_REDTEAM_CHECKLIST_KEYS: tuple[str, ...] = (
    "gene_alias_no_conflict",
    "group_labels_explicit",
    "collinearity_and_hc3_checked",
    "treatment_interaction_and_scale",
    "cox_ph_and_fdr_checked",
    "logistic_convergence_and_separation",
    "composition_and_shared_genes_checked",
    "figure_fidelity_verified",
    "independent_redraw_and_full_sha256",
    "summary_table_and_sorting_verified",
)
ALLOWED_FDR_COLS: frozenset[str] = frozenset(
    {
        "bh_fdr",
        "padj",
        "q_value",
        "fdr",
        "hc3_bh_fdr",
        "family_bh_fdr",
        "gsea_perm_fdr",
    }
)
ALLOWED_BINDING_CATEGORIES: frozenset[str] = frozenset(
    {"confirmed", "exploratory", "inconclusive", "negative"}
)
ALLOWED_DIRECTIONS: frozenset[str] = frozenset({"positive", "negative", "neutral"})
DIRECTION_LABELS: dict[str, str] = {
    "positive": "正向效应",
    "negative": "负向效应",
    "neutral": "中性（位于无效值）",
}
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
RATIO_EFFECT_COL_RE = re.compile(
    r"(?:^|_)(?:or|hr|rr|irr|odds_ratio|hazard_ratio|risk_ratio|fold_change|fc)(?:_|$)",
    re.IGNORECASE,
)
STRONG_SIGNIFICANCE_RE = re.compile(
    r"(?:显著(?:正相关|负相关|相关|降低|升高|增加|减少|改善|恶化|差异|预测|高于|低于|优于|劣于|关联|延长|缩短|抑制|促进)"
    r"|(?:达|达到|具|具有)?统计学显著"
    r"|呈显著"
    r"|statistically\s+significant"
    r"|significantly\s+(?:associated|correlated|increased|decreased|higher|lower|improved|worse|reduced|elevated))",
    re.IGNORECASE,
)
NEGATION_TOKEN_RE = re.compile(
    r"(?:未|不|无|非|没|尚无|尚未|\bnot\b|\bno\b|\bnon-)",
    re.IGNORECASE,
)
ALLOWED_PARENT_DATA_SUFFIXES: frozenset[str] = frozenset(
    {".csv", ".tsv", ".tab", ".txt", ".json", ".parquet", ".h5ad", ".xlsx", ".xls", ".gz"}
)


# ---------------------------------------------------------------------------
# 可复用学术绘图样式与 300 dpi + 矢量图导出辅助（供 singlecell / validation 导入）
# ---------------------------------------------------------------------------


def apply_academic_style(*, font_size: float = 10.0) -> None:
    """配置统一学术绘图风格，确保无头 Linux 可用 Agg 后端且导出 PDF/SVG 字体可编辑。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 1.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": font_size - 1.0,
            "ytick.labelsize": font_size - 1.0,
            "legend.fontsize": font_size - 1.0,
            "legend.frameon": False,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "DejaVu Sans",
                "Arial",
                "PingFang SC",
                "Heiti SC",
                "Noto Sans CJK SC",
                "SimHei",
            ],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(
    fig: Any,
    out_dir: str | Path,
    stem: str,
    *,
    formats: tuple[str, ...] = ("png", "svg"),
    dpi: int = 300,
) -> dict[str, str]:
    """同步输出 300 dpi PNG 位图与可编辑矢量图（SVG/PDF），返回各格式路径字典。"""
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")

    target_dir = Path(out_dir)
    _assert_safe_write_target(target_dir, target_dir.name)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", stem).strip("_") or "figure"
    saved: dict[str, str] = {}
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = target_dir / f"{safe_stem}.{ext}"
        _assert_safe_write_target(out_path, out_path.name)
        save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            save_kwargs["dpi"] = max(int(dpi), 300)
        fig.savefig(out_path, format=ext, **save_kwargs)
        saved[ext] = str(out_path)
    return saved


# ---------------------------------------------------------------------------
# 异常、全产物脱敏与双段式大白话报错
# ---------------------------------------------------------------------------


class PlottingError(Exception):
    """带退出码与双段式大白话说明的报告/资产门禁异常。"""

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
    """对任意文本执行代理 URL 凭据、URL query 凭据与环境变量敏感值（含编码与大小写变体）脱敏。"""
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


def _emit_error(err: PlottingError, as_json: bool) -> int:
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
        raise PlottingError(
            exit_code=EXIT_ARG,
            error_code="INVALID_ARGUMENTS",
            reason=f"命令行参数不完整或格式有误：{message}",
            suggestion="请运行 `python scripts/plotting.py report --help` 检查必填参数后重试。",
            details={"parser_message": message},
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_rel_posix_ref(raw_ref: str) -> str:
    """将跨平台相对路径中的反斜杠统一转为 POSIX '/' 并用 PurePosixPath 规范化。"""
    cleaned = str(raw_ref or "").strip().replace("\\", "/")
    if not cleaned:
        return ""
    norm = PurePosixPath(cleaned).as_posix()
    return "" if norm == "." else norm


def _compute_path_content_sha256(path: Path) -> str:
    """计算单文件或目录（如 10x / GDC 目录）的确定性内容 SHA-256，与 singlecell/validation 字节级一致且拒绝 symlink。"""
    _check_no_symlink_components(
        path, f"输入路径（{path.name}）", must_exist=True, error_code="ASSET_SYMLINK_FORBIDDEN"
    )
    st = os.lstat(path)
    if stat.S_ISREG(st.st_mode):
        return _sha256_file(path)
    if stat.S_ISDIR(st.st_mode):
        h = hashlib.sha256()
        all_entries = sorted(
            (p for p in path.rglob("*") if not p.name.startswith(".")),
            key=lambda p: p.relative_to(path).as_posix(),
        )
        for entry in all_entries:
            entry_st = os.lstat(entry)
            if stat.S_ISLNK(entry_st.st_mode):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="ASSET_SYMLINK_FORBIDDEN",
                    reason=f"安全门禁拦截了输入目录 `{path.name}` 内的符号链接子项 `{entry.name}`。",
                    suggestion="请移除输入目录中的符号链接文件或子目录，使用真实常规文件后重试。",
                    details={"dir": path.name, "symlink_entry": entry.name},
                )
        files = [p for p in all_entries if stat.S_ISREG(os.lstat(p).st_mode)]
        for fp in files:
            h.update(fp.relative_to(path).as_posix().encode("utf-8"))
            h.update(b"\x00")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            h.update(b"\x00")
        return h.hexdigest()
    raise PlottingError(
        exit_code=EXIT_DATA,
        error_code="INPUT_HASH_MISMATCH",
        reason=f"防篡改重核失败：输入路径 `{path.name}` 既非常规文件也非目录。",
        suggestion="请确认 `run_meta.json` 中记录的输入路径指向真实常规文件或数据目录。",
        details={"filename": path.name},
    )


# ---------------------------------------------------------------------------
# 资产安全门禁：越界检查 + 逐级 lstat 拒绝 symlink + 强证据链校验
# ---------------------------------------------------------------------------


def _normalize_darwin_system_alias(abs_path: Path) -> Path:
    """在 macOS 上将系统自带根别名（/var、/tmp、/etc）映射到 /private/*，不误杀合法路径。"""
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
    error_code: str = "ASSET_SYMLINK_FORBIDDEN",
) -> None:
    """从真实文件系统根向下逐级 os.lstat，拦截中间目录或末级文件为符号链接（symlink）。"""
    abs_path = Path(os.path.normpath(os.path.abspath(str(path))))
    check_path = _normalize_darwin_system_alias(abs_path)
    cur = Path(check_path.anchor)
    for part in check_path.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            if must_exist:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="ASSET_MISSING",
                    reason=f"找不到所需的{label}文件或目录：{path.name}",
                    suggestion="请确认上游分析已完整产出该文件，且路径配置无误后再重新生成报告。",
                    details={"asset_label": label, "path": str(path)},
                ) from exc
            return
        if stat.S_ISLNK(st.st_mode):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code=error_code,
                reason=f"安全门禁拦截了符号链接（symlink）路径：{label}（`{cur.name}`），严禁读取或覆写符号链接。",
                suggestion="请移除路径及其父目录中的符号链接，使用真实常规目录与文件后重试。",
                details={"asset_label": label, "symlink_segment": cur.name},
            )


def _assert_not_symlink_path(path: Path, label: str) -> None:
    _check_no_symlink_components(path, label, must_exist=True, error_code="ASSET_SYMLINK_FORBIDDEN")


def _assert_safe_write_target(path: Path, label: str) -> None:
    _check_no_symlink_components(path, label, must_exist=False, error_code="OUTPUT_SYMLINK_FORBIDDEN")


def _write_text_utf8(
    path: Path,
    content: str,
    label: str | None = None,
    *,
    redact: bool = True,
) -> None:
    _assert_safe_write_target(path, label or path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = redact_text(content) if redact else content
    normalized = text.replace("\r\n", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)


def _validate_asset_file(
    raw_ref: str,
    run_dir: Path,
    allowed_roots: list[Path],
    *,
    label: str,
) -> Path:
    """校验引用资产满足：① 位于 allowed_roots 子树内；② 逐级 lstat 无 symlink；③ 常规文件且非空。"""
    if not raw_ref or not isinstance(raw_ref, str):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_ASSET_REFERENCE",
            reason=f"{label}路径声明为空或格式非法。",
            suggestion="请检查上游 `run_meta.json` 中的 `tables` 与 `figures` 路径字段是否完整。",
        )

    norm_ref_str = raw_ref.strip().replace("\\", "/")
    ref_path = Path(norm_ref_str)
    if not ref_path.is_absolute():
        rel_posix = _normalize_rel_posix_ref(norm_ref_str)
        ref_path = Path(rel_posix) if rel_posix else Path(norm_ref_str)
    run_dir_real = Path(os.path.realpath(run_dir))

    # 计算不展开目标 symlink 的规范化词法路径，既兼容 macOS /var -> /private/var，又保留资产段内的 symlink
    if ref_path.is_absolute():
        lexical_candidate = _normalize_darwin_system_alias(Path(os.path.normpath(str(ref_path))))
        # 如果绝对路径前缀落在某个允许根目录的原始形式下，也兼容其 realpath 形式
        matched_root: Path | None = None
        for root_orig in allowed_roots:
            root_real = Path(os.path.realpath(root_orig))
            root_lex = _normalize_darwin_system_alias(
                Path(os.path.normpath(os.path.abspath(str(root_orig))))
            )
            if lexical_candidate.is_relative_to(root_real):
                matched_root = root_real
                break
            if lexical_candidate.is_relative_to(root_lex):
                rel = lexical_candidate.relative_to(root_lex)
                lexical_candidate = root_real / rel
                matched_root = root_real
                break
    else:
        lexical_candidate = Path(os.path.normpath(str(run_dir_real / ref_path)))
        matched_root = None
        for root_orig in allowed_roots:
            root_real = Path(os.path.realpath(root_orig))
            if lexical_candidate.is_relative_to(root_real):
                matched_root = root_real
                break
        if matched_root is None or not os.path.lexists(lexical_candidate):
            for root_orig in allowed_roots:
                root_real = Path(os.path.realpath(root_orig))
                alt_cand = Path(os.path.normpath(str(root_real / ref_path)))
                if alt_cand.is_relative_to(root_real) and os.path.lexists(alt_cand):
                    lexical_candidate = alt_cand
                    matched_root = root_real
                    break

    if matched_root is None:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="ASSET_PATH_OUT_OF_BOUNDS",
            reason=(
                f"安全门禁拦截了越界{label}路径 `{raw_ref}`：目标不在允许的资产根目录内，"
                "存在目录穿越风险，已中止报告生成。"
            ),
            suggestion="请确保 `run_meta.json` 引用的底表和图表均位于运行目录或 `--allowed-asset-root` 子树内。",
            details={"raw_ref": raw_ref, "label": label},
        )

    # 从 matched_root 向下逐级执行 os.lstat，拒绝任何一级目录或文件为 symlink
    rel_parts = lexical_candidate.relative_to(matched_root).parts
    cur = matched_root
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="ASSET_MISSING",
                reason=f"证据链核验失败：缺少上游引用的{label}文件（`{raw_ref}`）。",
                suggestion="请先补齐缺失的统计底表或配套 PNG/SVG 图表，确保证据链完整后再生成报告。",
                details={"raw_ref": raw_ref, "label": label},
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="ASSET_SYMLINK_FORBIDDEN",
                reason=(
                    f"安全门禁拦截了符号链接（symlink）{label}（`{raw_ref}`）："
                    "路径中包含符号链接，禁止纳入报告或复核底包。"
                ),
                suggestion="请改用真实常规文件替换符号链接后重新运行报告生成。",
                details={"raw_ref": raw_ref, "symlink_segment": cur.name},
            )

    # 再次校验解析后的真实路径也位于允许根内，且为非空常规文件
    final_real = Path(os.path.realpath(lexical_candidate))
    if not final_real.is_relative_to(matched_root):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="ASSET_PATH_OUT_OF_BOUNDS",
            reason=f"安全门禁拦截了真实路径越界的{label}：`{raw_ref}`。",
            suggestion="请确保所有资产文件真实存放在允许的目录子树内。",
            details={"raw_ref": raw_ref},
        )

    final_st = os.lstat(lexical_candidate)
    if not stat.S_ISREG(final_st.st_mode) or final_st.st_size <= 0:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="ASSET_EMPTY_OR_INVALID",
            reason=f"证据链核验失败：{label}（`{raw_ref}`）为空文件或非常规文件。",
            suggestion="请重新运行上游计算脚本生成非空底表与图表后再汇总报告。",
            details={"raw_ref": raw_ref, "size_bytes": final_st.st_size},
        )
    return lexical_candidate


# ---------------------------------------------------------------------------
# report_spec.json 与 run_meta.json 契约校验
# ---------------------------------------------------------------------------


def _validate_summary_spec(spec_path: Path) -> dict[str, Any]:
    _assert_not_symlink_path(spec_path, "报告摘要规范（summary-spec）")
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_SUMMARY_SPEC",
            reason=f"无法解析报告规范 JSON 文件 {spec_path.name}：{exc}",
            suggestion="请检查 `--summary-spec` 文件是否为合法 UTF-8 JSON 格式后重试。",
        ) from exc

    if not isinstance(spec, dict):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_SUMMARY_SPEC",
            reason="报告规范 JSON 顶层必须是对象（字典）。",
            suggestion="请参照接口契约 §6.5 提供完整的 `report_spec.json`。",
        )

    required_str = ("project_title", "research_question", "verdict", "verdict_summary")
    for field in required_str:
        val = spec.get(field)
        if not isinstance(val, str) or not val.strip():
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="MISSING_SPEC_FIELD",
                reason=f"报告规范缺少必填非空字符串字段 `{field}`。",
                suggestion=f"请在 `report_spec.json` 中补齐 `{field}` 后重新运行。",
                details={"field": field},
            )

    verdict = spec["verdict"].strip()
    if verdict not in ALLOWED_VERDICTS:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_VERDICT",
            reason=f"报告裁决字段 `verdict` 取值 `{verdict}` 非法，仅允许 confirmed、exploratory、inconclusive 或 negative_stop。",
            suggestion="请将 `verdict` 设为 `confirmed`（已确认）、`exploratory`（探索线索）、`inconclusive`（证据不足/暂无法裁决）或 `negative_stop`（阴性止损）。",
            details={"verdict": verdict},
        )

    required_lists = (
        "confirmed_findings",
        "exploratory_clues",
        "negative_results",
        "limitations_and_confounders",
        "wetlab_priorities",
    )
    for field in required_lists:
        val = spec.get(field)
        if not isinstance(val, list):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_SPEC_LIST",
                reason=f"报告规范字段 `{field}` 必须是数组（列表）。",
                suggestion=f"请在 `report_spec.json` 中将 `{field}` 写成列表（阴性叫停时可为 `[]`）。",
                details={"field": field},
            )

    # 校验三类发现条目：支持纯字符串或带图绑定的字典 {"text": "...", "title"?: "...", "figure_id"?: "...", "figure_ids"?: [...]}
    for field in ("confirmed_findings", "exploratory_clues", "negative_results"):
        for idx, item in enumerate(spec[field], 1):
            if isinstance(item, str):
                continue
            if isinstance(item, dict):
                txt = item.get("text")
                if not isinstance(txt, str) or not txt.strip():
                    raise PlottingError(
                        exit_code=EXIT_DATA,
                        error_code="INVALID_FINDING_ITEM",
                        reason=f"报告规范 `{field}` 第 {idx} 项为对象格式，但缺少非空 `text` 文本内容。",
                        suggestion="请为每条结构化发现填写非空 `text`，或改写为纯字符串。",
                        details={"field": field, "index": idx},
                    )
                if "title" in item and item["title"] is not None and not isinstance(item["title"], str):
                    raise PlottingError(
                        exit_code=EXIT_DATA,
                        error_code="INVALID_FINDING_ITEM",
                        reason=f"报告规范 `{field}` 第 {idx} 项的 `title` 字段须为字符串。",
                        suggestion="请将 `title` 修改为简短中文标题字符串或移除该字段。",
                        details={"field": field, "index": idx},
                    )
                if "figure_id" in item and item["figure_id"] is not None and not isinstance(item["figure_id"], str):
                    raise PlottingError(
                        exit_code=EXIT_DATA,
                        error_code="INVALID_FINDING_ITEM",
                        reason=f"报告规范 `{field}` 第 {idx} 项的 `figure_id` 须为字符串。",
                        suggestion="请将 `figure_id` 设为对应图表 ID 字符串，或用 `figure_ids` 数组。",
                        details={"field": field, "index": idx},
                    )
                if "figure_ids" in item and item["figure_ids"] is not None:
                    fids = item["figure_ids"]
                    if not isinstance(fids, list) or not all(isinstance(x, str) and x.strip() for x in fids):
                        raise PlottingError(
                            exit_code=EXIT_DATA,
                            error_code="INVALID_FINDING_ITEM",
                            reason=f"报告规范 `{field}` 第 {idx} 项的 `figure_ids` 须为非空字符串数组。",
                            suggestion="请将 `figure_ids` 设为图表 ID 字符串列表，例如 `[\"km_OS\"]`。",
                            details={"field": field, "index": idx},
                        )
                continue
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FINDING_ITEM",
                reason=f"报告规范 `{field}` 第 {idx} 项格式非法，仅支持字符串或带 `text` 的对象。",
                suggestion="请将该项改为字符串，或 `{ \"text\": \"...\", \"figure_ids\": [\"...\"] }` 对象。",
                details={"field": field, "index": idx},
            )

    if verdict == "confirmed":
        has_non_empty_confirmed = any(
            (isinstance(x, str) and x.strip())
            or (isinstance(x, dict) and isinstance(x.get("text"), str) and x["text"].strip())
            for x in spec["confirmed_findings"]
        )
        if not has_non_empty_confirmed:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="CONFIRMED_WITHOUT_FINDINGS",
                reason=(
                    "报告规范将综合裁决设为 `confirmed`（已确认发现），但 `confirmed_findings` 中没有任何非空发现条目，"
                    "会导致报告第 1 节与第 2 节自相矛盾。"
                ),
                suggestion="请至少填写 1 条满足验证门槛的核心发现，或将 `verdict` 调整为 `exploratory` / `negative_stop` 后重试。",
                details={"verdict": verdict},
            )

    if len(spec["limitations_and_confounders"]) == 0:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="EMPTY_LIMITATIONS",
            reason="报告规范中 `limitations_and_confounders`（解释边界与局限）不能为空，任何生信研究均须如实说明方法学局限。",
            suggestion="请至少填写 1 条解释边界或混杂局限（如样本量、平台差异、组织评分不等同因果机制等）。",
        )

    if not isinstance(spec.get("figure_notes"), dict):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_FIGURE_NOTES",
            reason="报告规范字段 `figure_notes` 必须是按图 ID 映射的字典对象。",
            suggestion="请在 `report_spec.json` 中将 `figure_notes` 设为 `{}` 或 `{\"图ID\": \"大白话读图说明\"}`。",
        )

    if "figure_titles" in spec and spec["figure_titles"] is not None:
        if not isinstance(spec["figure_titles"], dict):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FIGURE_TITLES",
                reason="报告规范字段 `figure_titles` 必须是按图 ID 映射的中文图名对象。",
                suggestion="请将 `figure_titles` 设为 `{\"图ID\": \"中文图标题\"}` 或省略该字段。",
            )

    return spec


def _load_and_validate_runs(
    run_paths: list[Path],
    explicit_allowed_roots: list[Path],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """全量前置校验所有 run_meta.json 及其引用的底表与核心图，任一失败即抛异常不落盘。"""
    if not run_paths:
        raise PlottingError(
            exit_code=EXIT_ARG,
            error_code="NO_RUN_META_PROVIDED",
            reason="生成报告时未传入任何上游分析记录（`--runs`）。",
            suggestion="请通过 `--runs <run_meta.json>` 传入至少一个上游分析的运行元数据文件。",
        )

    # 先验证所有 run_meta.json 本身不是 symlink 且存在
    parsed_runs: list[tuple[Path, dict[str, Any]]] = []
    for rp in run_paths:
        _assert_not_symlink_path(rp, "上游运行记录（run_meta.json）")
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_RUN_META_JSON",
                reason=f"无法解析上游运行记录 {rp.name}：{exc}",
                suggestion="请确认该 `run_meta.json` 由上游计算脚本完整生成且未损坏。",
            ) from exc
        if not isinstance(data, dict):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_RUN_META_JSON",
                reason=f"上游运行记录 {rp.name} 顶层必须是 JSON 对象。",
                suggestion="请检查 `run_meta.json` 内容格式。",
            )
        parsed_runs.append((rp, data))

    # 确定允许资产根目录
    if explicit_allowed_roots:
        for r in explicit_allowed_roots:
            _assert_not_symlink_path(r, "允许资产根目录（--allowed-asset-root）")
        allowed_roots = list(explicit_allowed_roots)
    else:
        allowed_roots = [rp.parent for rp, _ in parsed_runs] + [output_dir]

    validated_runs: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for run_idx, (rp, data) in enumerate(parsed_runs, 1):
        run_dir = rp.parent
        run_id = str(data.get("run_id") or f"run_{run_idx:02d}")
        if run_id in seen_run_ids:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="DUPLICATE_RUN_ID",
                reason=f"上游运行记录中检测到重复的 `run_id`（`{run_id}`），无法唯一区分不同队列的图表与底表来源。",
                suggestion="请为每个上游 `run_meta.json` 设置唯一的 `run_id`（例如区分队列名称 `val_os_1`、`val_os_2`）后重新生成报告。",
                details={"duplicate_run_id": run_id},
            )
        seen_run_ids.add(run_id)

        # 校验底表
        raw_tables = data.get("tables") or []
        if not isinstance(raw_tables, list) or len(raw_tables) == 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="MISSING_RUN_TABLES",
                reason=f"上游运行记录 `{run_id}` 未声明任何统计底表（`tables` 为空），不满足证据链留痕要求。",
                suggestion="请确保上游脚本产出了非空统计底表并在 `run_meta.json` 的 `tables` 数组中登记。",
                details={"run_id": run_id},
            )
        validated_tables: list[dict[str, Any]] = []
        for t_entry in raw_tables:
            t_ref = t_entry.get("path") if isinstance(t_entry, dict) else t_entry
            t_path = _validate_asset_file(str(t_ref), run_dir, allowed_roots, label="统计底表")
            validated_tables.append(
                {
                    "ref": str(t_ref),
                    "source_path": t_path,
                    "size_bytes": t_path.stat().st_size,
                    "sha256": _sha256_file(t_path),
                }
            )

        # 校验核心图（必须同时具备非空 PNG 与 SVG/PDF 矢量图）
        raw_figures = data.get("figures") or []
        if not isinstance(raw_figures, list) or len(raw_figures) == 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="MISSING_RUN_FIGURES",
                reason=f"上游运行记录 `{run_id}` 未声明任何核心图表（`figures` 为空），无法组装图包报告。",
                suggestion="请确认上游脚本生成了配套的 300 dpi PNG 与 SVG/PDF 矢量图并在 `run_meta.json` 中登记。",
                details={"run_id": run_id},
            )

        validated_figures: list[dict[str, Any]] = []
        for f_idx, f_entry in enumerate(raw_figures, 1):
            if not isinstance(f_entry, dict):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INVALID_FIGURE_ENTRY",
                    reason=f"上游运行记录 `{run_id}` 的第 {f_idx} 项图表声明格式非法，须为包含 `png` 与 `svg`/`pdf` 的字典。",
                    suggestion="请将 `figures` 项规范为 `{\"id\": \"...\", \"png\": \"...\", \"svg\": \"...\"}`。",
                )
            fig_id = str(f_entry.get("id") or f"{run_id}_fig_{f_idx:02d}")
            png_ref = f_entry.get("png")
            vec_ref = f_entry.get("svg") or f_entry.get("pdf")
            vec_kind = "svg" if f_entry.get("svg") else ("pdf" if f_entry.get("pdf") else "")

            if not png_ref:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="MISSING_FIGURE_PNG",
                    reason=f"核心图 `{fig_id}` 缺少 300 dpi `.png` 位图声明。",
                    suggestion="每张核心图必须同时提供 `.png` 位图与 `.svg`/`.pdf` 可编辑矢量图。",
                    details={"figure_id": fig_id},
                )
            if not vec_ref:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="MISSING_FIGURE_VECTOR",
                    reason=f"核心图 `{fig_id}` 缺少配套的 `.svg` 或 `.pdf` 可编辑矢量图声明。",
                    suggestion="请补充对应 `.svg` 或 `.pdf` 矢量图路径后重新生成报告。",
                    details={"figure_id": fig_id},
                )

            png_path = _validate_asset_file(str(png_ref), run_dir, allowed_roots, label=f"核心图 {fig_id} (PNG)")
            with png_path.open("rb") as fh:
                png_header = fh.read(len(PNG_MAGIC))
            if png_header != PNG_MAGIC:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INVALID_PNG_FILE",
                    reason=(
                        f"证据链核验失败：核心图 `{fig_id}`（`{png_ref}`）不是合法的 PNG 位图文件"
                        "（文件头与标准 PNG 魔数不匹配）。"
                    ),
                    suggestion="请确认上游已生成真实有效的 300 dpi PNG 位图文件（而非文本或其他格式伪装）后重试。",
                    details={"figure_id": fig_id, "raw_ref": str(png_ref)},
                )
            vec_path = _validate_asset_file(
                str(vec_ref), run_dir, allowed_roots, label=f"核心图 {fig_id} ({vec_kind.upper()})"
            )

            validated_figures.append(
                {
                    "id": fig_id,
                    "png_ref": str(png_ref),
                    "png_path": png_path,
                    "png_sha256": _sha256_file(png_path),
                    "png_size_bytes": png_path.stat().st_size,
                    "vector_kind": vec_kind,
                    "vector_ref": str(vec_ref),
                    "vector_path": vec_path,
                    "vector_sha256": _sha256_file(vec_path),
                    "vector_size_bytes": vec_path.stat().st_size,
                    "recorded_png_sha256": f_entry.get("png_sha256"),
                    "recorded_svg_sha256": f_entry.get("svg_sha256"),
                    "recorded_pdf_sha256": f_entry.get("pdf_sha256"),
                    "recorded_vector_sha256": f_entry.get("vector_sha256"),
                    "audit": f_entry.get("audit"),
                }
            )

        validated_runs.append(
            {
                "run_idx": run_idx,
                "run_id": run_id,
                "meta_path": rp,
                "meta": data,
                "tables": validated_tables,
                "figures": validated_figures,
            }
        )

    return validated_runs


# ---------------------------------------------------------------------------
# formal 模式独立只读对抗审计、底表锁定事实卡与全量防篡改核验（契约 §5.2）
# ---------------------------------------------------------------------------


def _format_locked_number(val: float) -> str:
    """将底表有限数值格式化为人类可读且保留有效位数的字符串。"""
    if val == 0.0:
        return "0"
    abs_v = abs(val)
    if 1e-4 <= abs_v < 1e6:
        s = f"{val:.6f}".rstrip("0").rstrip(".")
        return "0" if s in {"", "-0"} else s
    return f"{val:.4e}"


def _is_ratio_effect_col(col_name: str) -> bool:
    """判定效应量列是否为比率型（OR/HR/RR/FC，以 1.0 为无效值），对数变换列归为差值型（以 0.0 为无效值）。"""
    c = col_name.strip().lower()
    if "log" in c:
        return False
    return bool(RATIO_EFFECT_COL_RE.search(c))


def _has_unnegated_strong_significance_claim(text: str) -> str | None:
    """检测自由文本中是否出现未被否定词修饰的强显著断言词，命中则返回匹配片段。"""
    if not text:
        return None
    for m in STRONG_SIGNIFICANCE_RE.finditer(text):
        prefix = text[max(0, m.start() - 12) : m.start()]
        clause_tail = re.split(r"[，。；;,.()（）\n]", prefix)[-1]
        if NEGATION_TOKEN_RE.search(clause_tail):
            continue
        return m.group(0)
    return None


def _compute_spec_summary_sha256(spec: dict[str, Any]) -> str:
    """计算候选报告核心摘要内容的确定性 64 位 SHA-256 指纹（排除时间戳与 fact_bindings 以稳定跨 draft/formal 重核）。"""
    canonical_fields = (
        "project_title",
        "research_question",
        "verdict",
        "verdict_summary",
        "confirmed_findings",
        "exploratory_clues",
        "negative_results",
        "limitations_and_confounders",
        "wetlab_priorities",
        "figure_notes",
        "figure_titles",
    )
    payload = {k: spec.get(k) for k in canonical_fields if k in spec}
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _parse_strict_bool_cell(val: Any) -> tuple[str, bool | str | None]:
    """严格解析底表布尔标记，区分空值('empty')、合法布尔('bool')与非法串('invalid')。"""
    if isinstance(val, bool):
        return ("bool", val)
    if val is None or pd.isna(val):
        return ("empty", None)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isnan(val):
            return ("empty", None)
        if val == 0:
            return ("bool", False)
        if val == 1:
            return ("bool", True)
        return ("invalid", str(val))
    s = str(val).strip()
    if not s:
        return ("empty", None)
    s_low = s.lower()
    if s_low in {"true", "yes", "1"}:
        return ("bool", True)
    if s_low in {"false", "no", "0"}:
        return ("bool", False)
    return ("invalid", s)


def _collect_row_model_validity_issues(row: Any, df_columns: Any) -> list[str]:
    """收集底表行中的模型收敛、秩亏、分离与惩罚回退等统计有效性失效项。"""
    cols = set(df_columns)
    invalid_reasons: list[str] = []

    for false_bad_col, label in (
        ("converged", "模型未收敛（converged=False）"),
        ("cox_converged", "Cox 模型未收敛（cox_converged=False）"),
        ("hc3_valid", "HC3 稳健标准误失效（hc3_valid=False）"),
        ("design_full_rank", "设计矩阵秩亏（design_full_rank=False）"),
    ):
        if false_bad_col in cols:
            kind, parsed = _parse_strict_bool_cell(row[false_bad_col])
            if kind == "bool" and parsed is False:
                invalid_reasons.append(label)
            elif kind == "invalid":
                invalid_reasons.append(f"模型有效性字段 `{false_bad_col}` 含无法解析为布尔的非法值")

    for true_bad_col, label in (
        ("used_l2_fallback", "触发了 L2 惩罚回退（used_l2_fallback=True）"),
        ("separation_detected", "检测到完全/准完全分离（separation_detected=True）"),
    ):
        if true_bad_col in cols:
            kind, parsed = _parse_strict_bool_cell(row[true_bad_col])
            if kind == "bool" and parsed is True:
                invalid_reasons.append(label)
            elif kind == "invalid":
                invalid_reasons.append(f"模型有效性字段 `{true_bad_col}` 含无法解析为布尔的非法值")

    if "penalizer_used" in cols:
        raw_pen = row["penalizer_used"]
        if raw_pen is None or isinstance(raw_pen, bool):
            invalid_reasons.append("惩罚项字段 `penalizer_used` 非有效非负有限数值")
        else:
            try:
                pen_val = float(raw_pen)
            except (TypeError, ValueError):
                invalid_reasons.append("惩罚项字段 `penalizer_used` 无法解析为非负有限数值")
            else:
                if not math.isfinite(pen_val) or pen_val < 0.0:
                    invalid_reasons.append("惩罚项字段 `penalizer_used` 为非有限值（NaN/Inf）或负值")
                elif pen_val > 0.0:
                    invalid_reasons.append(
                        f"使用了惩罚项回退（penalizer_used={_format_locked_number(pen_val)} > 0）"
                    )

    return invalid_reasons


def _check_confirmed_row_model_validity(
    row: Any,
    df_columns: Any,
    *,
    binding_id: str,
    table_ref: str,
) -> None:
    """formal 模式下对 confirmed 绑定命中行执行模型收敛与统计有效性硬拦截。"""
    invalid_reasons = _collect_row_model_validity_issues(row, df_columns)
    if invalid_reasons:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="MODEL_VALIDITY_FAILED",
            reason=(
                f"统计模型有效性硬拦截：绑定 `{binding_id}` 指向底表 `{table_ref}` 的确认行存在模型失效标记："
                + "；".join(invalid_reasons)
                + "，严禁直接签发为已确认发现（confirmed）。"
            ),
            suggestion="请排查共线性、高杠杆或分离问题并修正模型，或将该发现降级为探索性线索（exploratory）/ 证据不足（inconclusive）。",
            details={
                "binding_id": binding_id,
                "table": table_ref,
                "invalid_reasons": invalid_reasons,
            },
        )


def _normalize_reviewed_table_key(raw_key: str) -> str:
    """将 reviewed_table_hashes 的键规范化为 '{run_id}:{posix_rel_path}'。"""
    s = str(raw_key or "").strip()
    if ":" in s:
        rid, rel = s.split(":", 1)
        return f"{rid.strip()}:{_normalize_rel_posix_ref(rel)}"
    return _normalize_rel_posix_ref(s)


def _build_draft_review_manifest(
    validated_runs: list[dict[str, Any]],
    spec: dict[str, Any],
) -> dict[str, Any]:
    """draft 模式自动生成待审稿清单：推荐 fact_bindings、底表与图表 SHA-256、摘要指纹及 10 项规范红队模板。"""
    table_hashes: dict[str, str] = {}
    figure_hashes: dict[str, str] = {}
    recommended_bindings: list[dict[str, Any]] = []

    effect_priority = (
        "beta",
        "hr",
        "or",
        "log_or",
        "log2fc",
        "log2_fc",
        "log2foldchange",
        "nes",
        "effect",
        "spearman_rho",
        "coef",
    )
    fdr_priority = (
        "bh_fdr",
        "family_bh_fdr",
        "hc3_bh_fdr",
        "padj",
        "q_value",
        "fdr",
        "gsea_perm_fdr",
    )
    id_col_candidates = (
        "endpoint",
        "model",
        "analysis_type",
        "endpoint_type",
        "gene",
        "pathway",
        "term",
        "feature",
        "target",
        "comparison",
        "group",
    )
    has_confirmed_entries = any(
        (isinstance(x, str) and x.strip())
        or (isinstance(x, dict) and isinstance(x.get("text"), str) and x["text"].strip())
        for x in (spec.get("confirmed_findings") or [])
    )

    candidate_rows: list[tuple[int, float, dict[str, Any]]] = []
    for run in validated_runs:
        run_id = str(run["run_id"])
        for t in run["tables"]:
            rel_ref = _normalize_rel_posix_ref(str(t["ref"]))
            src_path: Path = t["source_path"]
            t_key = f"{run_id}:{rel_ref}"
            table_hashes[t_key] = str(t["sha256"]).lower()

            if src_path.suffix.lower() not in {".csv", ".tsv"}:
                continue
            inspected = _inspect_table_for_report(src_path, max_rows=1)
            if inspected.get("is_individual") or not inspected.get("is_whitelisted_summary"):
                continue

            sep = "\t" if src_path.suffix.lower() == ".tsv" else ","
            try:
                df = pd.read_csv(src_path, sep=sep, encoding="utf-8-sig")
            except Exception:
                continue
            if df.empty:
                continue

            lower_to_orig = {str(c).strip().lower(): str(c) for c in df.columns}
            effect_col = next((lower_to_orig[c] for c in effect_priority if c in lower_to_orig), None)
            available_fdr_cols = [lower_to_orig[c] for c in fdr_priority if c in lower_to_orig]
            if not effect_col or not available_fdr_cols:
                continue

            ci_lower_col = lower_to_orig.get("ci_lower") or lower_to_orig.get("hc3_ci_lower")
            ci_upper_col = lower_to_orig.get("ci_upper") or lower_to_orig.get("hc3_ci_upper")
            id_cols = [lower_to_orig[c] for c in id_col_candidates if c in lower_to_orig]
            if not id_cols:
                # 回退为非数值标识列（兼容 pandas StringDtype / PyArrow 字符串列）
                id_cols = [
                    str(c)
                    for c in df.columns
                    if str(c) not in {effect_col, *available_fdr_cols, ci_lower_col, ci_upper_col}
                    and (pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object)
                ][:3]
            if not id_cols:
                continue

            is_val_results = "validation_results" in src_path.name.lower()
            per_table_candidates: list[tuple[int, float, dict[str, Any]]] = []

            for _, row in df.iterrows():
                try:
                    eff_val = float(row[effect_col])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(eff_val):
                    continue

                chosen_fdr_col: str | None = None
                fdr_val = float("nan")
                for fc in available_fdr_cols:
                    try:
                        fv = float(row[fc])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv) and 0.0 <= fv <= 1.0:
                        chosen_fdr_col = fc
                        fdr_val = fv
                        break
                if chosen_fdr_col is None:
                    continue

                row_filter: dict[str, Any] = {}
                for ic in id_cols:
                    cell = row[ic]
                    if pd.notna(cell) and str(cell).strip():
                        row_filter[ic] = str(cell).strip()
                if not row_filter:
                    continue

                # 校验该 row_filter 严格唯一命中 1 行
                mask = pd.Series(True, index=df.index)
                for col_k, exp_v in row_filter.items():
                    mask &= df[col_k].map(lambda v, e=exp_v: _match_filter_cell(v, e))
                if int(mask.sum()) != 1:
                    continue

                is_ratio = _is_ratio_effect_col(effect_col)
                null_val = 1.0 if is_ratio else 0.0
                if eff_val > null_val:
                    direction = "positive"
                elif eff_val < null_val:
                    direction = "negative"
                else:
                    direction = "neutral"
                is_sig = bool(fdr_val < 0.05)
                row_model_valid = len(_collect_row_model_validity_issues(row, df.columns)) == 0

                binding_item: dict[str, Any] = {
                    "binding_id": "",
                    "finding_index": 0,
                    "finding_category": (
                        "confirmed"
                        if (is_sig and has_confirmed_entries and row_model_valid)
                        else "exploratory"
                    ),
                    "run_id": run_id,
                    "table": rel_ref,
                    "row_filter": row_filter,
                    "effect_col": effect_col,
                    "fdr_col": chosen_fdr_col,
                    "claimed_significant": is_sig,
                    "claimed_direction": direction,
                }
                if ci_lower_col and ci_upper_col:
                    try:
                        cl = float(row[ci_lower_col])
                        cu = float(row[ci_upper_col])
                        if math.isfinite(cl) and math.isfinite(cu):
                            binding_item["ci_lower_col"] = ci_lower_col
                            binding_item["ci_upper_col"] = ci_upper_col
                    except (TypeError, ValueError):
                        pass

                model_str = str(row_filter.get("model") or row_filter.get("analysis_type") or "").lower()
                base_rank = 0 if (is_val_results and "multivariate" in model_str) else (1 if is_val_results else 2)
                priority_rank = base_rank if row_model_valid else (base_rank + 10)
                per_table_candidates.append((priority_rank, fdr_val, binding_item))

            per_table_candidates.sort(key=lambda item: (item[0], item[1]))
            candidate_rows.extend(per_table_candidates[:10])

        for fig in run["figures"]:
            png_rel = _normalize_rel_posix_ref(str(fig["png_ref"]))
            vec_rel = _normalize_rel_posix_ref(str(fig["vector_ref"]))
            figure_hashes[f"{run_id}:{png_rel}"] = str(fig["png_sha256"]).lower()
            figure_hashes[f"{run_id}:{vec_rel}"] = str(fig["vector_sha256"]).lower()

    candidate_rows.sort(key=lambda item: (item[0], item[1]))
    for idx, (_, _, b_item) in enumerate(candidate_rows[:20], 1):
        b_item["binding_id"] = f"draft_fb_{idx:02d}"
        recommended_bindings.append(b_item)

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "delivery_mode": "draft",
        "reviewed_runs": [str(r["run_id"]) for r in validated_runs],
        "draft_summary_sha256": _compute_spec_summary_sha256(spec),
        "table_hashes": table_hashes,
        "figure_hashes": figure_hashes,
        "fact_bindings": recommended_bindings,
        "redteam_checklist_template": {k: False for k in STANDARD_REDTEAM_CHECKLIST_KEYS},
    }


def _validate_redteam_review(
    review_arg: str | None,
    validated_runs: list[dict[str, Any]],
    spec: dict[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    """formal 模式门禁 1：核验独立只读对抗审计记录、10 项规范键名、审后底表哈希与摘要指纹。"""
    if not review_arg or not str(review_arg).strip():
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="REDTEAM_REVIEW_REQUIRED",
            reason="正式模式（`--mode formal`）必须提供独立只读对抗审计记录（`--redteam-review <json>`），当前缺失该文件。",
            suggestion="请先通过 `--mode draft` 生成待审清单并完成独立只读对抗审计（10 项规范清零 PASS），再通过 `--redteam-review` 传入。",
        )

    rt_path = Path(review_arg)
    _check_no_symlink_components(
        rt_path,
        "独立对抗审计记录（redteam-review）",
        must_exist=False,
        error_code="ASSET_SYMLINK_FORBIDDEN",
    )
    if not rt_path.is_file():
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="REDTEAM_REVIEW_REQUIRED",
            reason=f"找不到指定的独立只读对抗审计记录文件：`{rt_path.name}`。",
            suggestion="请核对 `--redteam-review` 路径并确保独立审稿记录文件已真实生成。",
            details={"path": str(rt_path)},
        )

    try:
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="REDTEAM_REVIEW_FAILED",
            reason=f"无法解析独立对抗审计记录 JSON（`{rt_path.name}`）：{exc}",
            suggestion="请检查审计记录是否为合法 UTF-8 JSON 文件后重试。",
        ) from exc

    if not isinstance(rt, dict):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="REDTEAM_REVIEW_FAILED",
            reason="独立对抗审计记录 JSON 顶层必须是对象（字典）。",
            suggestion="请按规范生成包含 schema_version、reviewer_isolated、status、p0_open_count、reviewed_runs、reviewed_table_hashes 与 10 项标准 checklist 的审稿记录。",
        )

    failures: list[str] = []
    if rt.get("schema_version") != "1.0":
        failures.append(f"schema_version 须为 '1.0'（实际为 {rt.get('schema_version')!r}）")
    if rt.get("reviewer_isolated") is not True:
        failures.append("reviewer_isolated 必须严格为 true（须由独立只读审稿代理出具）")
    if rt.get("status") != "PASS":
        failures.append(f"status 必须为 'PASS'（实际为 {rt.get('status')!r}）")

    p0_open = rt.get("p0_open_count")
    if isinstance(p0_open, bool) or not isinstance(p0_open, int) or p0_open != 0:
        failures.append(f"p0_open_count 必须为整数 0（实际为 {p0_open!r}）")

    reviewed_runs = rt.get("reviewed_runs")
    required_run_ids = {str(r["run_id"]) for r in validated_runs}
    if not isinstance(reviewed_runs, list):
        failures.append("reviewed_runs 必须为数组")
    else:
        reviewed_set = {str(x) for x in reviewed_runs}
        missing_runs = sorted(required_run_ids - reviewed_set)
        if missing_runs:
            failures.append(f"reviewed_runs 未覆盖全部上游运行记录（缺少：{', '.join(missing_runs)}）")

    checklist = rt.get("checklist")
    if not isinstance(checklist, dict):
        failures.append("checklist 必须为包含 10 项规范核查结果的字典")
    else:
        missing_std_keys = [k for k in STANDARD_REDTEAM_CHECKLIST_KEYS if k not in checklist]
        if missing_std_keys:
            failures.append(
                f"checklist 缺少规范核查键名（不得以任意非规范键凑数）：{', '.join(missing_std_keys)}"
            )
        failed_std_keys = [
            k for k in STANDARD_REDTEAM_CHECKLIST_KEYS if k in checklist and checklist.get(k) is not True
        ]
        if failed_std_keys:
            failures.append(f"checklist 规范核查项未全部通过：{', '.join(failed_std_keys)}")
        other_failed = sorted(
            k for k, v in checklist.items() if k not in STANDARD_REDTEAM_CHECKLIST_KEYS and v is not True
        )
        if other_failed:
            failures.append(f"checklist 存在其他未通过项：{', '.join(other_failed)}")

    raw_reviewed_hashes = rt.get("reviewed_table_hashes")
    if not isinstance(raw_reviewed_hashes, dict) or len(raw_reviewed_hashes) == 0:
        failures.append("formal 模式下 reviewed_table_hashes 必须为非空底表 SHA-256 映射字典")

    if failures:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="REDTEAM_REVIEW_FAILED",
            reason="独立只读对抗审计未通过正式签发门禁：" + "；".join(failures) + "。",
            suggestion="请使用 `--mode draft` 生成的标准 10 项清单模板与底表哈希完成独立审稿并全部清零 PASS 后再运行 `--mode formal`。",
            details={"failures": failures},
        )

    # 审后底表防篡改校验：构建上游实际底表哈希映射（支持 '{run_id}:{rel_path}' 键）
    actual_table_hashes: dict[str, str] = {}
    bare_ref_to_keys: dict[str, list[str]] = {}
    for run in validated_runs:
        rid = str(run["run_id"])
        for t in run["tables"]:
            rel_norm = _normalize_rel_posix_ref(str(t["ref"]))
            full_key = f"{rid}:{rel_norm}"
            actual_table_hashes[full_key] = str(t["sha256"]).lower()
            bare_ref_to_keys.setdefault(rel_norm, []).append(full_key)

    reviewed_table_keys: set[str] = set()
    for raw_k, raw_sha in raw_reviewed_hashes.items():
        norm_k = _normalize_reviewed_table_key(str(raw_k))
        resolved_key: str | None = None
        if norm_k in actual_table_hashes:
            resolved_key = norm_k
        elif ":" not in norm_k:
            cands = bare_ref_to_keys.get(norm_k, [])
            if len(cands) == 1:
                resolved_key = cands[0]

        exp_sha = str(raw_sha or "").strip().lower()
        if resolved_key is None or not SHA256_HEX_RE.fullmatch(exp_sha):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="REDTEAM_HASH_MISMATCH",
                reason=(
                    f"审后防篡改重核失败：红队审计记录中的底表指纹条目 `{raw_k}` "
                    "未命中当前上游底表或 SHA-256 格式非法。"
                ),
                suggestion="请基于当前未修改的上游底表重新执行 `--mode draft` 与独立红队审稿后再签发正式报告。",
                details={"table_key": str(raw_k)},
            )
        if actual_table_hashes[resolved_key] != exp_sha:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="REDTEAM_HASH_MISMATCH",
                reason=(
                    f"审后篡改拦截：底表 `{resolved_key}` 当前 SHA-256 与红队审计记录中的已审哈希不一致，"
                    "底表在红队审稿完成后被修改过。"
                ),
                suggestion="严禁在独立红队审稿后改动底表；请恢复原底表或重新触发独立红队审稿后再运行 `--mode formal`。",
                details={"table_key": resolved_key},
            )
        reviewed_table_keys.add(resolved_key)

    # 若红队记录附带了 reviewed_figure_hashes，则逐项重核当前实际图表 SHA-256
    if "reviewed_figure_hashes" in rt and rt["reviewed_figure_hashes"] is not None:
        raw_fig_hashes = rt["reviewed_figure_hashes"]
        if not isinstance(raw_fig_hashes, dict) or len(raw_fig_hashes) == 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="REDTEAM_HASH_MISMATCH",
                reason="审后防篡改重核失败：红队审计记录中的 `reviewed_figure_hashes` 必须为非空映射字典。",
                suggestion="请基于 `--mode draft` 生成的 `figure_hashes` 重新完成独立红队审稿后再签发正式报告。",
                details={"field": "reviewed_figure_hashes"},
            )
        actual_figure_hashes: dict[str, str] = {}
        bare_fig_to_keys: dict[str, list[str]] = {}
        for run in validated_runs:
            rid = str(run["run_id"])
            for fig in run["figures"]:
                for ref_field, sha_field in (("png_ref", "png_sha256"), ("vector_ref", "vector_sha256")):
                    rel_norm = _normalize_rel_posix_ref(str(fig[ref_field]))
                    full_key = f"{rid}:{rel_norm}"
                    actual_figure_hashes[full_key] = str(fig[sha_field]).lower()
                    bare_fig_to_keys.setdefault(rel_norm, []).append(full_key)
        for raw_fk, raw_fsha in raw_fig_hashes.items():
            norm_fk = _normalize_reviewed_table_key(str(raw_fk))
            resolved_fk: str | None = None
            if norm_fk in actual_figure_hashes:
                resolved_fk = norm_fk
            elif ":" not in norm_fk:
                cands = bare_fig_to_keys.get(norm_fk, [])
                if len(cands) == 1:
                    resolved_fk = cands[0]
            exp_fsha = str(raw_fsha or "").strip().lower()
            if resolved_fk is None or not SHA256_HEX_RE.fullmatch(exp_fsha):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="REDTEAM_HASH_MISMATCH",
                    reason=(
                        f"审后防篡改重核失败：红队审计记录中的图表指纹条目 `{raw_fk}` "
                        "未命中当前上游图表或 SHA-256 格式非法。"
                    ),
                    suggestion="请基于当前未修改的上游图表重新执行 `--mode draft` 与独立红队审稿后再签发正式报告。",
                    details={"figure_key": str(raw_fk)},
                )
            if actual_figure_hashes[resolved_fk] != exp_fsha:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="REDTEAM_HASH_MISMATCH",
                    reason=(
                        f"审后篡改拦截：图表 `{resolved_fk}` 当前 SHA-256 与红队审计记录中的已审哈希不一致，"
                        "图表在红队审稿完成后被修改或替换过。"
                    ),
                    suggestion="严禁在独立红队审稿后改动图表；请恢复原图或重新触发独立红队审稿后再运行 `--mode formal`。",
                    details={"figure_key": resolved_fk},
                )

    # 若红队记录附带了 draft_summary_sha256，则重核候选报告摘要指纹
    if "draft_summary_sha256" in rt and rt["draft_summary_sha256"] is not None:
        exp_draft_sha = str(rt["draft_summary_sha256"]).strip().lower()
        actual_draft_sha = _compute_spec_summary_sha256(spec).lower()
        if not SHA256_HEX_RE.fullmatch(exp_draft_sha) or exp_draft_sha != actual_draft_sha:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="REDTEAM_HASH_MISMATCH",
                reason=(
                    "审后篡改拦截：当前 `report_spec.json` 的核心摘要内容指纹与红队审计记录中的 "
                    "`draft_summary_sha256` 不一致，报告结论在审稿后被改动。"
                ),
                suggestion="请将改动后的报告草稿重新提交独立红队审稿并更新 `draft_summary_sha256` 后再签发正式报告。",
                details={"field": "draft_summary_sha256"},
            )

    return rt, reviewed_table_keys


def _is_safe_direct_parent_dir(parent_dir: Path) -> bool:
    """判定目录是否适合作为单级直属数据文件豁免父目录（排除系统根、盘符根、家目录及公共临时目录根）。"""
    parent_real = Path(os.path.realpath(parent_dir))
    if parent_real.parent == parent_real:
        return False
    forbidden_reals: set[Path] = {
        Path(os.path.realpath("/")),
        Path(os.path.realpath(str(Path.home()))),
        Path(os.path.realpath(tempfile.gettempdir())),
        Path(tempfile.gettempdir()).resolve(),
    }
    for sys_tmp in ("/tmp", "/var/tmp"):
        if os.path.exists(sys_tmp):
            forbidden_reals.add(Path(os.path.realpath(sys_tmp)))
    return parent_real not in forbidden_reals


def _validate_formal_input_path_in_bounds(
    raw_ref: str,
    run_dir: Path,
    allowed_roots: list[Path],
    *,
    run_id: str,
    role: str,
    allow_direct_parent_data_file: bool = False,
) -> Path:
    """校验 formal 模式下 input_files[*].path 位于 allowed_roots 子树内、逐级无 symlink 且存在（文件或目录）。"""
    norm_ref_str = raw_ref.strip().replace("\\", "/")
    ref_path = Path(norm_ref_str)
    if not ref_path.is_absolute():
        rel_posix = _normalize_rel_posix_ref(norm_ref_str)
        ref_path = Path(rel_posix) if rel_posix else Path(norm_ref_str)
    safe_filename = ref_path.name or norm_ref_str
    run_dir_real = Path(os.path.realpath(run_dir))
    via_direct_parent = False

    if ref_path.is_absolute():
        lexical_candidate = _normalize_darwin_system_alias(Path(os.path.normpath(str(ref_path))))
        matched_root: Path | None = None
        for root_orig in allowed_roots:
            root_real = Path(os.path.realpath(root_orig))
            root_lex = _normalize_darwin_system_alias(
                Path(os.path.normpath(os.path.abspath(str(root_orig))))
            )
            if lexical_candidate.is_relative_to(root_real):
                matched_root = root_real
                break
            if lexical_candidate.is_relative_to(root_lex):
                rel = lexical_candidate.relative_to(root_lex)
                lexical_candidate = root_real / rel
                matched_root = root_real
                break
        if matched_root is None and allow_direct_parent_data_file:
            # 严格收紧的单级同目录数据文件豁免：
            # 仅允许绝对路径直接挂在 run_dir.parent 下（深度=1、非隐藏、数据后缀白名单、常规文件），
            # 严禁进入任何兄弟子目录、隐藏文件或公共临时/系统/家目录根。
            run_parent_real = Path(os.path.realpath(run_dir_real.parent))
            run_parent_lex = _normalize_darwin_system_alias(
                Path(os.path.normpath(os.path.abspath(str(run_dir.parent))))
            )
            if _is_safe_direct_parent_dir(run_parent_real):
                direct_cand: Path | None = None
                if lexical_candidate.parent == run_parent_real:
                    direct_cand = lexical_candidate
                elif lexical_candidate.parent == run_parent_lex:
                    direct_cand = run_parent_real / lexical_candidate.name
                if (
                    direct_cand is not None
                    and direct_cand.name
                    and not direct_cand.name.startswith(".")
                    and direct_cand.suffix.lower() in ALLOWED_PARENT_DATA_SUFFIXES
                ):
                    lexical_candidate = direct_cand
                    matched_root = run_parent_real
                    via_direct_parent = True
    else:
        lexical_candidate = Path(os.path.normpath(str(run_dir_real / ref_path)))
        matched_root = None
        for root_orig in allowed_roots:
            root_real = Path(os.path.realpath(root_orig))
            if lexical_candidate.is_relative_to(root_real):
                matched_root = root_real
                break
        if matched_root is None or not os.path.lexists(lexical_candidate):
            for root_orig in allowed_roots:
                root_real = Path(os.path.realpath(root_orig))
                alt_cand = Path(os.path.normpath(str(root_real / ref_path)))
                if alt_cand.is_relative_to(root_real) and os.path.lexists(alt_cand):
                    lexical_candidate = alt_cand
                    matched_root = root_real
                    break

    if matched_root is None:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="ASSET_PATH_OUT_OF_BOUNDS",
            reason=(
                f"安全门禁拦截了越界上游输入路径（运行 `{run_id}`，角色 `{role}`，文件名 `{safe_filename}`）："
                "目标不在允许的资产根目录内，严禁跨目录探测或读取外部文件。"
            ),
            suggestion="请确保上游输入文件位于运行目录内，或通过 `--allowed-asset-root` 显式授权其所在目录后重试。",
            details={"run_id": run_id, "role": role, "filename": safe_filename},
        )

    rel_parts = lexical_candidate.relative_to(matched_root).parts
    cur = matched_root
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INPUT_HASH_MISMATCH",
                reason=(
                    f"防篡改重核失败：上游运行 `{run_id}` 记录的输入文件/目录 `{safe_filename}` "
                    "不存在或已被移走。"
                ),
                suggestion="请恢复原始输入文件或重新运行上游计算脚本以重建一致的证据链。",
                details={"run_id": run_id, "role": role, "filename": safe_filename},
            ) from exc
        if stat.S_ISLNK(st.st_mode):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="ASSET_SYMLINK_FORBIDDEN",
                reason=(
                    f"安全门禁拦截了上游输入路径中的符号链接（运行 `{run_id}`，段 `{cur.name}`），"
                    "禁止纳入防篡改重核。"
                ),
                suggestion="请改用真实常规文件或目录替换符号链接后重新运行。",
                details={"run_id": run_id, "role": role, "symlink_segment": cur.name},
            )

    final_real = Path(os.path.realpath(lexical_candidate))
    if not final_real.is_relative_to(matched_root):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="ASSET_PATH_OUT_OF_BOUNDS",
            reason=(
                f"安全门禁拦截了真实路径越界的上游输入（运行 `{run_id}`，文件名 `{safe_filename}`）。"
            ),
            suggestion="请确保所有上游输入真实存放在允许的目录子树内。",
            details={"run_id": run_id, "role": role, "filename": safe_filename},
        )
    if via_direct_parent:
        final_st = os.lstat(lexical_candidate)
        if not stat.S_ISREG(final_st.st_mode) or final_real.parent != matched_root:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="ASSET_PATH_OUT_OF_BOUNDS",
                reason=(
                    f"安全门禁拦截了非单级常规数据文件的父目录输入（运行 `{run_id}`，文件名 `{safe_filename}`）。"
                ),
                suggestion="请通过 `--allowed-asset-root` 显式授权外部目录后重试。",
                details={"run_id": run_id, "role": role, "filename": safe_filename},
            )
    return lexical_candidate


def _validate_formal_runs_and_figure_audits(
    validated_runs: list[dict[str, Any]],
    allowed_roots: list[Path],
    *,
    allow_direct_parent_data_files: bool = False,
) -> None:
    """formal 模式门禁 3：全文件/目录输入 SHA-256 强制重核、图表 SHA-256 强制重核与保真度 audit 6 项硬校验。"""
    for run in validated_runs:
        run_id = str(run["run_id"])
        run_dir = run["meta_path"].parent
        meta = run["meta"]

        # 1) 强制校验 input_files 非空且逐项重算文件或目录完整 SHA-256（禁止缺字段绕过，且受 allowed_roots 约束）
        raw_inputs = meta.get("input_files")
        if not isinstance(raw_inputs, list) or len(raw_inputs) == 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INPUT_HASH_MISMATCH",
                reason=(
                    f"正式模式防篡改拦截：上游运行 `{run_id}` 的 `run_meta.json` 缺少非空 `input_files` 清单，"
                    "无法验证输入数据是否被事后篡改。"
                ),
                suggestion="请由 v0.2.0 及以上的上游计算脚本生成含完整 `input_files` 与 64 位 SHA-256 的 `run_meta.json`。",
                details={"run_id": run_id},
            )

        for idx, entry in enumerate(raw_inputs, 1):
            if not isinstance(entry, dict):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_HASH_MISMATCH",
                    reason=f"上游运行 `{run_id}` 的第 {idx} 项 `input_files` 条目格式非法（须为字典对象）。",
                    suggestion="请重新运行上游计算脚本生成规范的 `input_files` 记录。",
                    details={"run_id": run_id, "input_index": idx},
                )
            role = str(entry.get("role") or f"input_{idx:02d}").strip()
            rec_sha_raw = entry.get("sha256")
            raw_path = entry.get("path")
            rec_sha = str(rec_sha_raw or "").strip().lower()
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_HASH_MISMATCH",
                    reason=f"上游运行 `{run_id}` 的第 {idx} 项输入（角色 `{role}`）缺少有效路径，无法执行防篡改重算。",
                    suggestion="请在 `run_meta.json` 中完整记录输入文件或目录路径后再签发正式报告。",
                    details={"run_id": run_id, "role": role, "input_index": idx},
                )
            if not SHA256_HEX_RE.fullmatch(rec_sha):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_HASH_MISMATCH",
                    reason=(
                        f"上游运行 `{run_id}` 的第 {idx} 项输入（角色 `{role}`）缺少合法的 64 位小写十六进制 SHA-256，"
                        "正式模式禁止跳过输入完整性重核。"
                    ),
                    suggestion="请重新运行上游计算脚本生成完整的全文件/目录 SHA-256 记录后再签发正式报告。",
                    details={"run_id": run_id, "role": role, "input_index": idx},
                )

            p = _validate_formal_input_path_in_bounds(
                raw_path,
                run_dir,
                allowed_roots,
                run_id=run_id,
                role=role,
                allow_direct_parent_data_file=allow_direct_parent_data_files,
            )
            actual_sha = _compute_path_content_sha256(p).lower()
            if actual_sha != rec_sha:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INPUT_HASH_MISMATCH",
                    reason=(
                        f"防篡改重核拦截：上游运行 `{run_id}` 的输入 `{p.name}`（角色 `{role}`）内容 SHA-256 "
                        "与 `run_meta.json` 原始记录不一致，输入数据在计算完成后被修改过。"
                    ),
                    suggestion="严禁在事后改动上游输入数据；请使用未篡改的原始输入重新运行上游分析后再签发正式报告。",
                    details={"run_id": run_id, "role": role, "filename": p.name},
                )

        # 2) 强制重核每张核心图的 PNG 与矢量图 SHA-256（缺字段即拦截）及保真度 audit 字典
        for fig in run["figures"]:
            fig_id = str(fig["id"])

            rec_png = fig.get("recorded_png_sha256")
            rec_png_s = str(rec_png or "").strip().lower()
            if not SHA256_HEX_RE.fullmatch(rec_png_s) or rec_png_s != fig["png_sha256"].lower():
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FIGURE_HASH_MISMATCH",
                    reason=(
                        f"防篡改重核拦截：核心图 `{fig_id}`（运行 `{run_id}`）的 PNG 位图文件 SHA-256 "
                        "缺失、格式非法或与 `run_meta.json` 记录不一致。"
                    ),
                    suggestion="禁止省略哈希或手工替换成品图；请由上游计算脚本重新生成带完整 `png_sha256` 的图表与 `run_meta.json`。",
                    details={"run_id": run_id, "figure_id": fig_id, "kind": "png"},
                )

            vec_kind = fig["vector_kind"]
            rec_vec = (
                fig.get("recorded_svg_sha256")
                if vec_kind == "svg"
                else fig.get("recorded_pdf_sha256")
            )
            if rec_vec is None or str(rec_vec).strip() == "":
                rec_vec = fig.get("recorded_vector_sha256")
            rec_vec_s = str(rec_vec or "").strip().lower()
            if not SHA256_HEX_RE.fullmatch(rec_vec_s) or rec_vec_s != fig["vector_sha256"].lower():
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FIGURE_HASH_MISMATCH",
                    reason=(
                        f"防篡改重核拦截：核心图 `{fig_id}`（运行 `{run_id}`）的 {vec_kind.upper()} 矢量图 SHA-256 "
                        "缺失、格式非法或与 `run_meta.json` 记录不一致。"
                    ),
                    suggestion="请由上游计算脚本重新生成带完整矢量图哈希的配套 PNG 与矢量图后再签发正式报告。",
                    details={"run_id": run_id, "figure_id": fig_id, "kind": vec_kind},
                )

            audit = fig.get("audit")
            if not isinstance(audit, dict) or not audit:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FIGURE_AUDIT_MISSING",
                    reason=(
                        f"正式模式图表保真度拦截：上游运行 `{run_id}` 的核心图 `{fig_id}` 缺少 `audit` 保真度审计对象。"
                    ),
                    suggestion="请使用 v0.2.0 及以上的受控绘图脚本重新生成带完整 `audit` 字段的 `run_meta.json`。",
                    details={"run_id": run_id, "figure_id": fig_id},
                )

            violations: list[str] = []
            clipped = audit.get("clipped_significant_points")
            if isinstance(clipped, bool) or not isinstance(clipped, int) or clipped != 0:
                violations.append(f"存在被坐标轴裁切的显著数据点（clipped_significant_points={clipped!r}）")

            plotted_colors = audit.get("plotted_color_categories")
            legend_colors = audit.get("legend_color_categories")
            if plotted_colors is not None or legend_colors is not None:
                if not isinstance(plotted_colors, list) or not isinstance(legend_colors, list):
                    violations.append("plotted_color_categories 与 legend_color_categories 必须为数组")
                else:
                    missing_legend = sorted(
                        {str(x) for x in plotted_colors} - {str(x) for x in legend_colors}
                    )
                    if missing_legend:
                        violations.append(
                            f"图内使用的颜色类别未在图例中完整定义（缺少：{', '.join(missing_legend)}）"
                        )

            x_units = audit.get("x_axis_units")
            if x_units is not None:
                if not isinstance(x_units, list) or len(x_units) > 1:
                    violations.append(f"单图横轴混用多个不同量纲（x_axis_units={x_units!r}）")

            if (
                "heatmap_vmax" in audit
                and "data_abs_max" in audit
                and audit["heatmap_vmax"] is not None
                and audit["data_abs_max"] is not None
            ):
                try:
                    vmax = float(audit["heatmap_vmax"])
                    dmax = float(audit["data_abs_max"])
                except (TypeError, ValueError):
                    violations.append("热图色阶边界 heatmap_vmax / data_abs_max 非有效数值")
                else:
                    if not (math.isfinite(vmax) and math.isfinite(dmax)):
                        violations.append("热图色阶边界包含非有限值（NaN/Inf）")
                    elif vmax < dmax - 1e-12 and audit.get("explicit_clip_annotated") is not True:
                        violations.append(
                            f"热图色阶上限（{vmax}）小于真实数据绝对最大值（{dmax}）且未显式标注截断"
                        )

            omitted_opp = audit.get("omitted_opposing_members")
            if omitted_opp is not None:
                if isinstance(omitted_opp, bool) or not isinstance(omitted_opp, int) or omitted_opp != 0:
                    violations.append(f"存在被隐瞒未披露的反向成员基因（omitted_opposing_members={omitted_opp!r}）")

            src_data = audit.get("source_data")
            if isinstance(src_data, str) and src_data.strip():
                if Path(src_data.strip()).suffix.lower() in {".xlsx", ".xls"}:
                    violations.append(f"绘图可重绘源数据指向禁止的 Excel 文件（{src_data}），须改用 CSV/TSV")

            if violations:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FIGURE_FIDELITY_VIOLATION",
                    reason=(
                        f"图表保真度审计拦截：核心图 `{fig_id}`（运行 `{run_id}`）违反学术绘图保真度红线："
                        + "；".join(violations)
                        + "。"
                    ),
                    suggestion="请修正绘图脚本，确保不裁切显著点、图例覆盖全部颜色、横轴量纲统一、热图截断显式标注、不隐瞒反向成员并改用 CSV/TSV 可重绘源数据。",
                    details={"run_id": run_id, "figure_id": fig_id, "violations": violations},
                )


def _match_filter_cell(cell_val: Any, expected: Any) -> bool:
    """严格匹配 row_filter 单元格值，兼容字符串精确匹配与有限数值等价匹配。"""
    if pd.isna(cell_val):
        return expected is None or str(expected).strip() == ""
    s_cell = str(cell_val).strip()
    s_exp = str(expected).strip()
    if s_cell == s_exp:
        return True
    try:
        f_cell = float(s_cell)
        f_exp = float(s_exp)
        if math.isfinite(f_cell) and math.isfinite(f_exp):
            return math.isclose(f_cell, f_exp, rel_tol=1e-9, abs_tol=1e-12)
    except (TypeError, ValueError):
        pass
    return False


def _extract_finding_text_for_binding(
    spec: dict[str, Any],
    category: str,
    finding_index: int,
) -> str | None:
    """根据 (finding_category, finding_index) 读取 report_spec 中对应的自由正文与标题。"""
    if category == "inconclusive" and finding_index == 0:
        return str(spec.get("verdict_summary") or "").strip() or None
    field_map = {
        "confirmed": "confirmed_findings",
        "exploratory": "exploratory_clues",
        "negative": "negative_results",
    }
    field = field_map.get(category)
    if not field:
        return None
    items = spec.get(field) or []
    if not isinstance(items, list) or finding_index < 0 or finding_index >= len(items):
        return None
    item = items[finding_index]
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        title = str(item.get("title") or "").strip()
        body = str(item.get("text") or "").strip()
        return f"{title} {body}".strip()
    return None


def _validate_and_resolve_fact_bindings(
    spec: dict[str, Any],
    validated_runs: list[dict[str, Any]],
    *,
    reviewed_table_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    """formal 模式门禁 2：核验 fact_bindings 唯一命中底表、白名单 FDR、模型有效性、全覆盖 confirmed 与审后哈希覆盖。"""
    verdict = spec["verdict"].strip()
    confirmed_items = spec.get("confirmed_findings") or []
    required_confirmed_indices = {
        idx
        for idx, item in enumerate(confirmed_items)
        if (isinstance(item, str) and item.strip())
        or (isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip())
    }
    raw_bindings = spec.get("fact_bindings")
    allow_empty_bindings = (
        verdict in {"inconclusive", "negative_stop"}
        and spec.get("insufficient_evidence_no_testable_binding") is True
        and len(required_confirmed_indices) == 0
    )
    if isinstance(raw_bindings, list) and len(raw_bindings) == 0 and allow_empty_bindings:
        return []
    if not isinstance(raw_bindings, list) or len(raw_bindings) == 0:
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="FACT_BINDINGS_REQUIRED",
            reason="正式模式（`--mode formal`）必须在 `report_spec.json` 中提供非空 `fact_bindings` 底表绑定列表。",
            suggestion="请为每条核心发现配置 `fact_bindings`（或由 `--mode draft` 自动生成草稿）；如确属无任何可检验数据的证据不足/阴性报告，请显式设置 `insufficient_evidence_no_testable_binding: true`。",
        )

    # 索引所有已通过前置校验的底表：按 (run_id, 规范 POSIX 相对路径) 与 (run_id, 文件名)
    tables_by_run_ref: dict[tuple[str, str], tuple[str, Path]] = {}
    tables_by_run_name: dict[tuple[str, str], list[tuple[str, Path]]] = {}
    for run in validated_runs:
        rid = str(run["run_id"])
        for t in run["tables"]:
            ref_norm = _normalize_rel_posix_ref(str(t["ref"]))
            src_p: Path = t["source_path"]
            tables_by_run_ref[(rid, ref_norm)] = (ref_norm, src_p)
            tables_by_run_name.setdefault((rid, src_p.name), []).append((ref_norm, src_p))

    table_cache: dict[Path, pd.DataFrame] = {}
    table_inspect_cache: dict[Path, dict[str, Any]] = {}
    resolved_cards: list[dict[str, Any]] = []
    bound_table_keys: set[str] = set()
    category_to_spec_field = {
        "confirmed": "confirmed_findings",
        "exploratory": "exploratory_clues",
        "negative": "negative_results",
    }

    for b_idx, binding in enumerate(raw_bindings, 1):
        if not isinstance(binding, dict):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FACT_BINDING",
                reason=f"`fact_bindings` 第 {b_idx} 项格式非法，必须是对象（字典）。",
                suggestion="请按接口契约 §5.2 为每条绑定提供完整对象。",
            )
        binding_id = str(binding.get("binding_id") or f"binding_{b_idx:02d}").strip()
        finding_category = str(binding.get("finding_category") or "").strip()
        if finding_category not in ALLOWED_BINDING_CATEGORIES:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FACT_BINDING",
                reason=f"绑定 `{binding_id}` 的 `finding_category`（{finding_category!r}）非法。",
                suggestion="请将 `finding_category` 设为 confirmed、exploratory、inconclusive 或 negative。",
                details={"binding_id": binding_id},
            )
        finding_index = binding.get("finding_index")
        if isinstance(finding_index, bool) or not isinstance(finding_index, int) or finding_index < 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_INVALID_INDEX",
                reason=f"绑定 `{binding_id}` 的 `finding_index`（{finding_index!r}）必须为非负整数。",
                suggestion="请填写对应发现条目在数组中的有效 0 起始索引，禁止越界或非法索引绕过正文核查。",
                details={"binding_id": binding_id, "finding_category": finding_category},
            )
        if finding_category in category_to_spec_field:
            target_list = spec.get(category_to_spec_field[finding_category]) or []
            if not isinstance(target_list, list) or finding_index >= len(target_list):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FACT_BINDING_INVALID_INDEX",
                    reason=(
                        f"绑定 `{binding_id}` 的 `finding_index`（{finding_index}）超出 "
                        f"`{category_to_spec_field[finding_category]}` 列表长度（{len(target_list)}），"
                        "正式模式严禁越界索引跳过对应正文的一致性核验。"
                    ),
                    suggestion="请核对 `finding_category` 与 `finding_index` 使之准确指向报告中真实存在的发现条目。",
                    details={
                        "binding_id": binding_id,
                        "finding_category": finding_category,
                        "finding_index": finding_index,
                        "list_length": len(target_list),
                    },
                )
        elif spec["verdict"].strip() != "inconclusive" or finding_index != 0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_INVALID_INDEX",
                reason=(
                    f"绑定 `{binding_id}` 指定了 `finding_category='inconclusive'` 且索引为 {finding_index}，"
                    "但当前报告裁决并非 `inconclusive` 或索引不为 0。"
                ),
                suggestion="请将 `finding_category` 与 `finding_index` 对应到实际存在的发现列表项。",
                details={
                    "binding_id": binding_id,
                    "finding_category": finding_category,
                    "finding_index": finding_index,
                },
            )

        run_id = str(binding.get("run_id") or "").strip()
        table_ref = _normalize_rel_posix_ref(str(binding.get("table") or ""))
        row_filter = binding.get("row_filter")
        effect_col = str(binding.get("effect_col") or "").strip()
        fdr_col = str(binding.get("fdr_col") or "bh_fdr").strip()
        ci_lower_col = str(binding.get("ci_lower_col") or "").strip()
        ci_upper_col = str(binding.get("ci_upper_col") or "").strip()

        if not run_id or not table_ref or not effect_col or not isinstance(row_filter, dict) or not row_filter:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="INVALID_FACT_BINDING",
                reason=f"绑定 `{binding_id}` 缺少必填字段（run_id / table / 非空 row_filter / effect_col）。",
                suggestion="请补齐该条底表绑定的必填定位字段后重试。",
                details={"binding_id": binding_id},
            )

        if fdr_col.lower() not in ALLOWED_FDR_COLS:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_FDR_INVALID_COL",
                reason=(
                    f"绑定 `{binding_id}` 指定的 `fdr_col`（`{fdr_col}`）不在允许的多重检验校正列名白名单内，"
                    "正式模式严禁以未校正原始 P 值或其他非校正列冒充多重检验 FDR。"
                ),
                suggestion=(
                    "请将 `fdr_col` 设为允许的校正列名之一："
                    + "、".join(sorted(ALLOWED_FDR_COLS))
                    + "。"
                ),
                details={
                    "binding_id": binding_id,
                    "fdr_col": fdr_col,
                    "allowed_fdr_cols": sorted(ALLOWED_FDR_COLS),
                },
            )

        table_hit = tables_by_run_ref.get((run_id, table_ref))
        if table_hit is None:
            name_cands = tables_by_run_name.get((run_id, PurePosixPath(table_ref).name), [])
            if len(name_cands) == 1:
                table_hit = name_cands[0]
        if table_hit is None:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NOT_UNIQUE",
                reason=f"绑定 `{binding_id}` 指向的底表 `{run_id}:{table_ref}` 未在已校验的上游 `run_meta.json` 中找到。",
                suggestion="请检查 `run_id` 与 `table` 路径是否与 `run_meta.json` 中登记的底表完全一致。",
                details={"binding_id": binding_id, "run_id": run_id, "table": table_ref},
            )
        canonical_table_ref, table_path = table_hit
        bound_table_keys.add(f"{run_id}:{canonical_table_ref}")

        # 隐私拦截：严禁将 fact_bindings 指向含个体明细的隐私表（如 patient_scores.csv / 含 patient_id 等列）
        if table_path not in table_inspect_cache:
            table_inspect_cache[table_path] = _inspect_table_for_report(table_path, max_rows=1)
        if table_inspect_cache[table_path].get("is_individual"):
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_PRIVACY_FORBIDDEN",
                reason=(
                    f"隐私隔离拦截：绑定 `{binding_id}` 试图绑定个体级明细表 `{table_ref}`，"
                    "严禁将含患者个体信息或个体明细列的表格渲染进主报告事实卡。"
                ),
                suggestion="请将 `fact_bindings` 改指向脱敏汇总统计底表（如 `tables/03_validation_results.csv`）。",
                details={"binding_id": binding_id, "table": table_ref},
            )

        if table_path not in table_cache:
            sep = "\t" if table_path.suffix.lower() == ".tsv" else ","
            try:
                table_cache[table_path] = pd.read_csv(table_path, sep=sep, encoding="utf-8-sig")
            except Exception as exc:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FACT_BINDING_TABLE_UNREADABLE",
                    reason=f"无法读取绑定 `{binding_id}` 指向的统计底表 `{table_path.name}`：{exc}",
                    suggestion="请确认该底表为规范的 UTF-8 CSV/TSV 文件后重试。",
                    details={"binding_id": binding_id, "table": table_ref},
                ) from exc
        df = table_cache[table_path]

        # 按 row_filter 精准过滤，必须严格唯一命中 1 行
        mask = pd.Series(True, index=df.index)
        for col, exp_val in row_filter.items():
            if col not in df.columns:
                mask = pd.Series(False, index=df.index)
                break
            col_matches = df[col].map(lambda v, e=exp_val: _match_filter_cell(v, e))
            mask &= col_matches
        matched = df[mask]
        if len(matched) != 1:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NOT_UNIQUE",
                reason=(
                    f"绑定 `{binding_id}` 在底表 `{table_ref}` 中按 `row_filter={row_filter}` 命中了 "
                    f"{len(matched)} 行（正式模式要求严格唯一命中 1 行，禁止 0 行或多行模糊匹配）。"
                ),
                suggestion="请细化 `row_filter` 键（例如同时指定 endpoint、model、feature）使之唯一锁定底表中的 1 行。",
                details={"binding_id": binding_id, "matched_rows": int(len(matched)), "row_filter": row_filter},
            )
        row = matched.iloc[0]

        # 核查 fdr_col 存在，严禁缺失时静默回退到原始 p_value
        if fdr_col not in df.columns:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_FDR_MISSING",
                reason=(
                    f"绑定 `{binding_id}` 指向的底表 `{table_ref}` 缺少多重检验校正列 `{fdr_col}`，"
                    "正式模式严禁在缺失 BH-FDR 时自动回退使用未校正的原始 `p_value`。"
                ),
                suggestion="请在上游计算中输出完整的 `bh_fdr` 列后再签发正式报告。",
                details={"binding_id": binding_id, "table": table_ref, "fdr_col": fdr_col},
            )
        if effect_col not in df.columns:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NON_FINITE",
                reason=f"绑定 `{binding_id}` 指定的效应量列 `{effect_col}` 不存在于底表 `{table_ref}` 中。",
                suggestion="请核对 `effect_col` 与统计底表列名是否一致。",
                details={"binding_id": binding_id, "effect_col": effect_col},
            )
        if ci_lower_col and ci_lower_col not in df.columns:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NON_FINITE",
                reason=f"绑定 `{binding_id}` 指定的置信区间下界列 `{ci_lower_col}` 不存在于底表 `{table_ref}` 中。",
                suggestion="请核对 `ci_lower_col` 与统计底表列名是否一致。",
                details={"binding_id": binding_id, "ci_lower_col": ci_lower_col},
            )
        if ci_upper_col and ci_upper_col not in df.columns:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NON_FINITE",
                reason=f"绑定 `{binding_id}` 指定的置信区间上界列 `{ci_upper_col}` 不存在于底表 `{table_ref}` 中。",
                suggestion="请核对 `ci_upper_col` 与统计底表列名是否一致。",
                details={"binding_id": binding_id, "ci_upper_col": ci_upper_col},
            )

        def _parse_finite(
            col_name: str,
            label_cn: str,
            *,
            _row: Any = row,
            _binding_id: str = binding_id,
        ) -> float:
            raw_v = _row[col_name]
            try:
                num = float(raw_v)
            except (TypeError, ValueError) as exc:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FACT_BINDING_NON_FINITE",
                    reason=f"绑定 `{_binding_id}` 的{label_cn}列 `{col_name}` 取值 `{raw_v}` 不是有效数值。",
                    suggestion="请核查上游统计底表是否因样本不足或矩阵奇异产生了无效值，勿强行纳入正式结论。",
                    details={"binding_id": _binding_id, "column": col_name},
                ) from exc
            if not math.isfinite(num):
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="FACT_BINDING_NON_FINITE",
                    reason=f"绑定 `{_binding_id}` 的{label_cn}列 `{col_name}` 为非有限值（NaN/Inf），禁止签发正式报告。",
                    suggestion="请先排查上游统计模型为何输出 NaN/Inf（如秩亏或高杠杆失效），不得将无效推断写入正式结论。",
                    details={"binding_id": _binding_id, "column": col_name},
                )
            return num

        effect_val = _parse_finite(effect_col, "效应量")
        fdr_val = _parse_finite(fdr_col, "BH-FDR")
        if fdr_val < 0.0 or fdr_val > 1.0:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="FACT_BINDING_NON_FINITE",
                reason=f"绑定 `{binding_id}` 的 `{fdr_col}` 取值 {fdr_val} 超出合法概率区间 [0, 1]。",
                suggestion="请检查底表中的 FDR 列数值是否损坏或错列。",
                details={"binding_id": binding_id, "fdr_value": fdr_val},
            )

        ci_lower_val = _parse_finite(ci_lower_col, "95% CI 下界") if ci_lower_col else None
        ci_upper_val = _parse_finite(ci_upper_col, "95% CI 上界") if ci_upper_col else None

        is_ratio = _is_ratio_effect_col(effect_col)
        null_val = 1.0 if is_ratio else 0.0
        if effect_val > null_val:
            derived_direction = "positive"
        elif effect_val < null_val:
            derived_direction = "negative"
        else:
            derived_direction = "neutral"
        derived_significant = bool(fdr_val < 0.05)

        # 矛盾拦截 ①：claimed_significant 为真或归入 confirmed，但底表 BH-FDR >= 0.05
        claimed_sig = binding.get("claimed_significant")
        if (claimed_sig is True or finding_category == "confirmed") and not derived_significant:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="CLAIM_CONTRADICTS_TABLE",
                reason=(
                    f"结论与底表矛盾拦截：绑定 `{binding_id}` 宣称统计显著或归为已确认发现，"
                    f"但底表 `{table_ref}` 对应行的 `{fdr_col}` = {_format_locked_number(fdr_val)}（>= 0.05，未达显著）。"
                ),
                suggestion="请将不显著结果如实降级为探索性线索或阴性/证据不足结论，并将 `claimed_significant` 设为 false。",
                details={
                    "binding_id": binding_id,
                    "fdr_col": fdr_col,
                    "fdr_value": fdr_val,
                    "finding_category": finding_category,
                },
            )

        # 模型有效性硬拦截：归入 confirmed 的底表行不得含未收敛/HC3 失效/惩罚回退标记
        if finding_category == "confirmed":
            _check_confirmed_row_model_validity(
                row,
                df.columns,
                binding_id=binding_id,
                table_ref=table_ref,
            )

        # 矛盾拦截 ②：claimed_direction 与底表效应方向相反
        claimed_dir = str(binding.get("claimed_direction") or "").strip().lower()
        if claimed_dir:
            if claimed_dir not in ALLOWED_DIRECTIONS:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="INVALID_FACT_BINDING",
                    reason=f"绑定 `{binding_id}` 的 `claimed_direction`（{claimed_dir!r}）非法。",
                    suggestion="请将 `claimed_direction` 设为 positive、negative 或 neutral。",
                    details={"binding_id": binding_id},
                )
            if claimed_dir in {"positive", "negative"} and derived_direction != claimed_dir:
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="CLAIM_CONTRADICTS_TABLE",
                    reason=(
                        f"结论与底表矛盾拦截：绑定 `{binding_id}` 宣称方向为 `{claimed_dir}`，"
                        f"但底表 `{effect_col}` = {_format_locked_number(effect_val)}（无效值界线 {null_val}），"
                        f"真实方向为 `{derived_direction}`。"
                    ),
                    suggestion="请严格按底表效应量真实方向修正 `claimed_direction` 及报告正文描述。",
                    details={
                        "binding_id": binding_id,
                        "claimed_direction": claimed_dir,
                        "derived_direction": derived_direction,
                        "effect_value": effect_val,
                    },
                )

        # 矛盾拦截 ④：底表 BH-FDR >= 0.05 但对应 finding 自由文本含未被否定词修饰的强显著断言词
        if not derived_significant:
            finding_text = _extract_finding_text_for_binding(spec, finding_category, finding_index)
            if finding_text:
                hit_phrase = _has_unnegated_strong_significance_claim(finding_text)
                if hit_phrase is not None:
                    raise PlottingError(
                        exit_code=EXIT_DATA,
                        error_code="CLAIM_CONTRADICTS_TABLE",
                        reason=(
                            f"结论与底表矛盾拦截：绑定 `{binding_id}` 对应的底表 `{fdr_col}` = "
                            f"{_format_locked_number(fdr_val)}（>= 0.05，未达统计学显著），"
                            f"但报告自由正文中仍出现未经否定修饰的强显著断言词“{hit_phrase}”。"
                        ),
                        suggestion="请修改报告正文中夸大显著性的措辞，客观写明“未达统计学显著”并改用克制的探索性表述。",
                        details={
                            "binding_id": binding_id,
                            "fdr_value": fdr_val,
                            "matched_phrase": hit_phrase,
                        },
                    )

        n_patients_str: str | None = None
        for n_cand in ("n_patients", "n", "n_samples"):
            if n_cand in df.columns and pd.notna(row[n_cand]):
                try:
                    n_val = float(row[n_cand])
                    if math.isfinite(n_val):
                        n_patients_str = str(int(n_val)) if float(int(n_val)) == n_val else _format_locked_number(n_val)
                        break
                except (TypeError, ValueError):
                    pass

        n_events_str: str | None = None
        for ev_cand in ("n_events", "events"):
            if ev_cand in df.columns and pd.notna(row[ev_cand]):
                try:
                    ev_val = float(row[ev_cand])
                    if math.isfinite(ev_val):
                        n_events_str = str(int(ev_val)) if float(int(ev_val)) == ev_val else _format_locked_number(ev_val)
                        break
                except (TypeError, ValueError):
                    pass

        ci_display = (
            f"[{_format_locked_number(ci_lower_val)}, {_format_locked_number(ci_upper_val)}]"
            if (ci_lower_val is not None and ci_upper_val is not None)
            else None
        )
        filter_summary = ", ".join(f"{k}={v}" for k, v in row_filter.items())

        resolved_cards.append(
            {
                "binding_id": binding_id,
                "finding_index": finding_index,
                "finding_category": finding_category,
                "run_id": run_id,
                "table": table_ref,
                "filter_summary": filter_summary,
                "effect_col": effect_col,
                "effect_value": effect_val,
                "effect_display": _format_locked_number(effect_val),
                "fdr_col": fdr_col,
                "fdr_value": fdr_val,
                "fdr_display": _format_locked_number(fdr_val),
                "ci_display": ci_display,
                "n_patients": n_patients_str,
                "n_events": n_events_str,
                "null_value": null_val,
                "derived_direction": derived_direction,
                "derived_direction_label": DIRECTION_LABELS[derived_direction],
                "derived_significant": derived_significant,
                "derived_sig_label": (
                    "达统计学显著（BH-FDR < 0.05）"
                    if derived_significant
                    else "未达统计学显著（BH-FDR >= 0.05）"
                ),
            }
        )

    # 覆盖性硬门禁：每条 confirmed_findings 都必须有对应的 confirmed 绑定（禁止搭便车混入正式报告）
    if required_confirmed_indices:
        bound_confirmed_indices = {
            int(c["finding_index"])
            for c in resolved_cards
            if c["finding_category"] == "confirmed"
        }
        unbound_confirmed = sorted(required_confirmed_indices - bound_confirmed_indices)
        if unbound_confirmed:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="CONFIRMED_FINDING_UNBOUND",
                reason=(
                    "已确认发现未全覆盖绑定拦截：`confirmed_findings` 中存在未配置对应底表绑定的条目"
                    f"（缺失索引：{unbound_confirmed}），禁止未核验发现搭便车混入正式报告。"
                ),
                suggestion="请为每一条 `confirmed_findings` 配置独立的 `fact_bindings`（`finding_category='confirmed'`），或将无底表支持的条目移至 `exploratory_clues`。",
                details={"unbound_indices": unbound_confirmed},
            )

    # 审后哈希覆盖校验：所有被 fact_bindings 绑定的底表均须在红队 reviewed_table_hashes 中覆盖
    if reviewed_table_keys is not None:
        unreviewed_bound = sorted(bound_table_keys - reviewed_table_keys)
        if unreviewed_bound:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="REDTEAM_REVIEW_FAILED",
                reason=(
                    "红队审稿覆盖不完整拦截：以下被 `fact_bindings` 绑定的底表未列入 "
                    f"`reviewed_table_hashes`：{', '.join(unreviewed_bound)}。"
                ),
                suggestion="请使用 `--mode draft` 生成完整的 `table_hashes` 快照并纳入红队审计记录后再签发正式报告。",
                details={"unreviewed_tables": unreviewed_bound},
            )

    # 矛盾拦截 ③：verdict == "confirmed" 但没有任何 confirmed 绑定满足 BH-FDR < 0.05
    if verdict == "confirmed":
        has_valid_confirmed = any(
            c["finding_category"] == "confirmed" and c["derived_significant"]
            for c in resolved_cards
        )
        if not has_valid_confirmed:
            raise PlottingError(
                exit_code=EXIT_DATA,
                error_code="CLAIM_CONTRADICTS_TABLE",
                reason=(
                    "结论与底表矛盾拦截：报告综合裁决设为 `confirmed`（已确认发现），"
                    "但 `fact_bindings` 中没有任何一条归属 `confirmed` 的底表绑定满足 `BH-FDR < 0.05`。"
                ),
                suggestion="请确认已绑定至少 1 条 BH-FDR < 0.05 的主验证底表行，或将 `verdict` 下调为 `exploratory` / `inconclusive` / `negative_stop`。",
            )

    return resolved_cards


# ---------------------------------------------------------------------------
# 归档复核底包、渲染 report.md 与安全离线 report.html
# ---------------------------------------------------------------------------


def _safe_copy_text_redacted(src: Path, dst: Path) -> None:
    _assert_safe_write_target(dst, dst.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text_exts = {".csv", ".tsv", ".txt", ".json", ".md", ".svg", ".gmt"}
    if src.suffix.lower() in text_exts:
        raw = src.read_text(encoding="utf-8-sig", errors="replace")
        _write_text_utf8(dst, raw, label=dst.name)
    else:
        shutil.copyfile(src, dst)


def _inspect_table_for_report(path: Path, max_rows: int = 8) -> dict[str, Any]:
    """汇总表白名单 + 个体列名黑名单双保险：仅明确汇总统计表且无个体列时允许预览，其余一律禁行级预览。"""
    if path.suffix.lower() not in {".csv", ".tsv"}:
        return {
            "is_individual": False,
            "is_whitelisted_summary": False,
            "n_rows": None,
            "cols": [],
            "rows": [],
        }
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    name_lower = path.name.lower()
    is_ind_by_name = any(tok in name_lower for tok in INDIVIDUAL_TABLE_FILENAME_TOKENS)
    is_whitelisted_summary = any(kw in name_lower for kw in SUMMARY_TABLE_NAME_KEYWORDS)
    try:
        df_full = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    except Exception:
        return {
            "is_individual": is_ind_by_name,
            "is_whitelisted_summary": is_whitelisted_summary and not is_ind_by_name,
            "n_rows": None,
            "cols": [],
            "rows": [],
        }

    n_rows = int(len(df_full))
    cols_lower = {str(c).strip().lower() for c in df_full.columns}
    is_ind_by_col = bool(cols_lower & INDIVIDUAL_TABLE_COLUMN_NAMES)
    is_individual = is_ind_by_name or is_ind_by_col
    if is_individual or not is_whitelisted_summary:
        return {
            "is_individual": is_individual,
            "is_whitelisted_summary": False,
            "n_rows": n_rows,
            "cols": [],
            "rows": [],
        }

    head_df = df_full.head(max_rows)
    cols = [redact_text(str(c)) for c in head_df.columns]
    rows: list[list[str]] = []
    for _, row in head_df.iterrows():
        rows.append([redact_text("" if pd.isna(v) else str(v)) for v in row.tolist()])
    return {
        "is_individual": False,
        "is_whitelisted_summary": True,
        "n_rows": n_rows,
        "cols": cols,
        "rows": rows,
    }


def _normalize_finding_entries(
    raw_items: list[Any],
    *,
    category: str,
    category_label: str,
) -> list[dict[str, Any]]:
    """统一将纯字符串或结构化发现对象标准化为带可选图 ID 列表与原始下标的条目。"""
    normalized: list[dict[str, Any]] = []
    for orig_idx, item in enumerate(raw_items):
        if isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            normalized.append(
                {
                    "category": category,
                    "category_label": category_label,
                    "orig_index": orig_idx,
                    "title": "",
                    "text": text,
                    "figure_ids": [],
                    "fact_cards": [],
                }
            )
        elif isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            title = str(item.get("title") or "").strip()
            fids: list[str] = []
            if isinstance(item.get("figure_id"), str) and item["figure_id"].strip():
                fids.append(item["figure_id"].strip())
            if isinstance(item.get("figure_ids"), list):
                for x in item["figure_ids"]:
                    xs = str(x).strip()
                    if xs and xs not in fids:
                        fids.append(xs)
            normalized.append(
                {
                    "category": category,
                    "category_label": category_label,
                    "orig_index": orig_idx,
                    "title": title,
                    "text": text,
                    "figure_ids": fids,
                    "fact_cards": [],
                }
            )
    return normalized


def _validate_finding_figure_refs(
    spec: dict[str, Any],
    validated_runs: list[dict[str, Any]],
) -> None:
    """前置核验核心发现绑定的 figure_id 存在且无多队列重名歧义，防止文字指向空图或静默串图。"""
    qualified_ids: set[str] = set()
    bare_to_qualified: dict[str, list[str]] = {}
    for r in validated_runs:
        run_id = str(r["run_id"])
        for f in r["figures"]:
            raw_id = str(f["id"])
            q_id = f"{run_id}:{raw_id}"
            qualified_ids.add(q_id)
            q_list = bare_to_qualified.setdefault(raw_id, [])
            if q_id not in q_list:
                q_list.append(q_id)

    ambiguous_bare = {b: qs for b, qs in bare_to_qualified.items() if len(qs) > 1}
    available_display = sorted(
        {
            *(q for qs in ambiguous_bare.values() for q in qs),
            *(b for b, qs in bare_to_qualified.items() if len(qs) == 1),
        }
    )

    for field in ("confirmed_findings", "exploratory_clues", "negative_results"):
        for item in spec.get(field) or []:
            if not isinstance(item, dict):
                continue
            refs: list[str] = []
            if isinstance(item.get("figure_id"), str) and item["figure_id"].strip():
                refs.append(item["figure_id"].strip())
            if isinstance(item.get("figure_ids"), list):
                refs.extend(str(x).strip() for x in item["figure_ids"] if str(x).strip())
            for fid in refs:
                if fid in qualified_ids:
                    continue
                if fid in ambiguous_bare:
                    cands = ambiguous_bare[fid]
                    raise PlottingError(
                        exit_code=EXIT_DATA,
                        error_code="AMBIGUOUS_FIGURE_ID",
                        reason=(
                            f"证据链核验失败：多个上游分析均产出了同名图表编号 `{fid}`，"
                            f"在 `{field}` 中直接引用裸编号会导致跨队列串图覆盖。"
                        ),
                        suggestion=(
                            f"请改用带运行前缀的限定编号精确绑定对应队列图表（当前可用：{', '.join(cands)}）。"
                        ),
                        details={"field": field, "figure_id": fid, "candidates": cands},
                    )
                if fid in bare_to_qualified:
                    continue
                raise PlottingError(
                    exit_code=EXIT_DATA,
                    error_code="UNKNOWN_FINDING_FIGURE",
                    reason=(
                        f"证据链核验失败：`{field}` 中引用的图表编号 `{fid}` "
                        "不在上游已归档的图表列表中，无法实现图文对应。"
                    ),
                    suggestion=(
                        f"请将 `{field}` 中的 `figure_id`/`figure_ids` 修改为实际存在的图表编号"
                        f"（当前可用：{', '.join(available_display)}）。"
                    ),
                    details={"field": field, "figure_id": fid, "available": available_display},
                )


def _prepare_findings_and_figures(
    spec: dict[str, Any],
    archived_figures: list[dict[str, Any]],
    locked_fact_cards: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """将核心发现与图表、程序锁定事实卡一一绑定并分配连续中文图号（图 1、图 2…）。"""
    verdict = spec["verdict"].strip()
    is_stop = verdict == "negative_stop"
    figure_notes = spec.get("figure_notes") or {}
    figure_titles = spec.get("figure_titles") or {}

    fig_by_key: dict[str, dict[str, Any]] = {}
    bare_to_keys: dict[str, list[str]] = {}
    ordered_keys: list[str] = []
    for idx, fig in enumerate(archived_figures, 1):
        run_id = str(fig.get("run_id") or f"run_{idx:02d}")
        raw_id = str(fig["id"])
        q_key = f"{run_id}:{raw_id}"
        if q_key in fig_by_key:
            q_key = f"{run_id}#{idx:02d}:{raw_id}"
        fig_copy = dict(fig)
        fig_copy["qualified_id"] = q_key
        fig_copy["display_title"] = str(
            figure_titles.get(q_key) or figure_titles.get(raw_id) or raw_id
        ).strip()
        fig_copy["note"] = str(
            figure_notes.get(q_key)
            or figure_notes.get(raw_id)
            or "该图展示对应统计验证结果，可结合文末底表核对具体数值。"
        ).strip()
        fig_by_key[q_key] = fig_copy
        ordered_keys.append(q_key)
        bare_to_keys.setdefault(raw_id, []).append(q_key)

    unique_bare_to_key = {b: ks[0] for b, ks in bare_to_keys.items() if len(ks) == 1}

    findings: list[dict[str, Any]] = []
    confirmed = _normalize_finding_entries(
        spec["confirmed_findings"], category="confirmed", category_label="已确认发现"
    )
    clues = _normalize_finding_entries(
        spec["exploratory_clues"], category="exploratory", category_label="探索性线索"
    )
    negatives = _normalize_finding_entries(
        spec["negative_results"], category="negative", category_label="阴性结果"
    )

    if confirmed:
        findings.extend(confirmed)
    elif is_stop:
        findings.append(
            {
                "category": "negative",
                "category_label": "阴性止损结论",
                "orig_index": -1,
                "title": "",
                "text": "暂无可靠阳性发现，合格公开队列未支持或已排除预设有效效应，原研究假说不成立，建议叫停止损。",
                "figure_ids": [],
                "fact_cards": [],
            }
        )
    elif verdict == "inconclusive":
        findings.append(
            {
                "category": "inconclusive",
                "category_label": "证据不足 / 暂无法裁决",
                "orig_index": -1,
                "title": "",
                "text": "现有公开队列数据未提供足够证据支持原假说（统计学不显著不自动等同于证明假说错误），暂无法裁决。",
                "figure_ids": [],
                "fact_cards": [],
            }
        )
    else:
        findings.append(
            {
                "category": "exploratory",
                "category_label": "阶段说明",
                "orig_index": -1,
                "title": "",
                "text": "当前暂无满足全部主验证门槛的已确认发现，以下结果仅作为探索性线索参考。",
                "figure_ids": [],
                "fact_cards": [],
            }
        )
    findings.extend(clues)
    findings.extend(negatives)

    # 挂载程序生成的底表锁定事实卡到对应 finding；未匹配到具体条目的归入 unlinked_fact_cards
    finding_lookup: dict[tuple[str, int], dict[str, Any]] = {
        (f["category"], f["orig_index"]): f for f in findings if f.get("orig_index", -1) >= 0
    }
    unlinked_fact_cards: list[dict[str, Any]] = []
    for card in locked_fact_cards or []:
        target_f = finding_lookup.get((card["finding_category"], card["finding_index"]))
        if target_f is not None:
            target_f["fact_cards"].append(card)
        else:
            unlinked_fact_cards.append(card)

    # 按在核心发现中首次出现的顺序分配连续中文图号（图 1、图 2...）
    assigned_num: dict[str, int] = {}
    next_num = 1
    for entry in findings:
        attached: list[dict[str, Any]] = []
        for fid in entry["figure_ids"]:
            resolved_key = fid if fid in fig_by_key else unique_bare_to_key.get(fid)
            if not resolved_key:
                continue
            if resolved_key not in assigned_num:
                assigned_num[resolved_key] = next_num
                next_num += 1
            fig_obj = dict(fig_by_key[resolved_key])
            fig_obj["fig_num"] = assigned_num[resolved_key]
            attached.append(fig_obj)
        entry["figures"] = attached

    # 未显式绑定到具体某条发现的其余核心图，同样紧接在“1. 核心发现”中连续编号展示
    unlinked_figures: list[dict[str, Any]] = []
    for q_key in ordered_keys:
        if q_key not in assigned_num:
            assigned_num[q_key] = next_num
            next_num += 1
            fig_obj = dict(fig_by_key[q_key])
            fig_obj["fig_num"] = assigned_num[q_key]
            unlinked_figures.append(fig_obj)

    return findings, unlinked_figures, unlinked_fact_cards


def _build_remaining_sections(
    spec: dict[str, Any],
    *,
    delivery_mode: str = "compat",
) -> list[tuple[str, list[str]]]:
    """构造书面化中文报告第 2–5 节内容，支持 inconclusive 与 negative_stop 裁决并按交付模式如实声明核验状态。"""
    verdict = spec["verdict"].strip()
    is_stop = verdict == "negative_stop"
    is_inconclusive = verdict == "inconclusive"

    # 2. 证据可信度
    sec2: list[str] = [
        f"当前证据等级判定：**{VERDICT_LABELS[verdict]}**。",
    ]
    if verdict == "confirmed":
        if delivery_mode == "formal":
            sec2.append("已通过预设独立队列验证与完整底表/图表证据链核验，数值可与文末复核底表逐项对照。")
        elif delivery_mode == "draft":
            sec2.append("当前处于草稿模式（draft），尚未完成独立对抗审稿与正式证据链签发核验；待独立红队审稿清零后再执行 formal 正式签发。")
        else:
            sec2.append("当前处于兼容模式（compat），尚未完成正式底表证据链核验与独立对抗审稿；请勿将兼容版输出直接视为正式签发报告。")
    elif verdict == "exploratory":
        sec2.append("当前证据处于探索阶段（可能受样本量、亚群人数或单队列条件限制），尚不足以作为确证性结论。")
    elif is_inconclusive:
        sec2.append("现有数据因样本量、事件数、跨平台基因覆盖率或混杂条件限制，暂无法对原假说作出确证或证伪裁决（不显著不等同于已证明假说错误）。")
    else:
        sec2.append("合格独立队列主验证未支持或已排除预设有效效应，按科研诚实原则明确判定为阴性止损，不强行包装显著性。")

    # 3. 解释边界与局限
    sec3 = [str(x).strip() for x in spec["limitations_and_confounders"] if str(x).strip()]

    # 4. 湿实验投入评估
    wetlab = [str(x).strip() for x in spec["wetlab_priorities"] if str(x).strip()]
    if is_stop:
        sec4 = [
            "不建议直接投入湿实验验证原假说。当前合格公开队列证据未能支撑立项，建议直接叫停止损，避免消耗数月细胞或动物实验资源。"
        ]
        if wetlab:
            sec4.extend(wetlab)
    elif is_inconclusive:
        sec4 = [
            "暂不建议直接投入湿实验。现有公开数据不足以裁决原假说是否成立，盲目立项试错风险较高，应先补齐合格队列证据后再评估投入。"
        ]
        if wetlab:
            sec4.extend(wetlab)
    elif wetlab:
        sec4 = wetlab
    else:
        sec4 = ["当前阶段暂不建议直接展开大规模湿实验，建议先补充更大规模独立队列验证后再评估实验投入。"]

    # 5. 后续建议 / 止损与补齐数据建议 / 止损与转向建议
    if is_stop:
        sec5_title = "5. 止损与转向建议"
        sec5 = [
            "建议及时叫停原假说方向，不再围绕当前阴性目标追加资源投入。",
            "如需继续探索该疾病机制，可结合本次阴性排除的线索重新界定临床人群、取材组织或转向新的候选生物学方向。",
        ]
    elif is_inconclusive:
        sec5_title = "5. 止损与补齐数据建议"
        sec5 = [
            "在现有证据尚不足以裁决前，建议暂缓原假说的湿实验投入以控制试错成本。",
            "请明确补齐合格外部队列条件（如足够事件数、匹配靶组织与治疗背景、跨平台基因覆盖率达标且无批次完全重合）后再重新检验。",
        ]
    elif verdict == "exploratory":
        sec5_title = "5. 后续建议"
        sec5 = [
            "优先收集满足样本量与临床背景一致性的独立外部队列进行预锁定验证，验证通过后再推进湿实验设计。",
            "请勿使用同一验证队列反复挑选基因或调整分组切点，防止过拟合导致假阳性。",
        ]
    else:
        sec5_title = "5. 后续建议"
        sec5 = [
            "结合复核底包核对全部统计数值与样本损耗后，可按湿实验投入评估顺序推进验证实验。",
            "汇报或投稿时建议一并附上复核底包中的参数记录、数据来源与矢量图件，提升可重复性。",
        ]

    return [
        ("2. 证据可信度", sec2),
        ("3. 解释边界与局限", sec3),
        ("4. 湿实验投入评估", sec4),
        (sec5_title, sec5),
    ]


def _render_md_figure_block(fig: dict[str, Any]) -> list[str]:
    num = fig["fig_num"]
    title = fig["display_title"]
    note = fig["note"]
    return [
        f"![图 {num}：{title}]({fig['rel_png']})",
        "",
        f"> **图 {num}（{title}）读图说明**：{note}",
        f"> *文件归档：300 dpi 位图 `{fig['rel_png']}` ｜ 可编辑矢量图 `{fig['rel_vector']}`*",
        "",
    ]


def _render_md_fact_card(card: dict[str, Any]) -> list[str]:
    parts = [f"{card['effect_col']} = {card['effect_display']}"]
    if card.get("ci_display"):
        parts.append(f"95% CI = {card['ci_display']}")
    parts.append(f"{card['fdr_col']} = {card['fdr_display']}")
    if card.get("n_patients"):
        parts.append(f"N = {card['n_patients']}")
    if card.get("n_events"):
        parts.append(f"事件数 = {card['n_events']}")
    return [
        f"> **【底表锁定统计事实卡｜{card['binding_id']}（程序自动生成·不可覆写）】**",
        f"> 来源：`{card['run_id']}` / `{card['table']}`（筛选条件：`{card['filter_summary']}`）",
        f"> 核心指标：{' ｜ '.join(parts)}",
        f"> 程序判定：{card['derived_direction_label']} ｜ {card['derived_sig_label']}",
        "",
    ]


def _render_markdown(
    spec: dict[str, Any],
    findings: list[dict[str, Any]],
    unlinked_figures: list[dict[str, Any]],
    remaining_sections: list[tuple[str, list[str]]],
    archived_tables: list[dict[str, Any]],
    *,
    delivery_mode: str = "compat",
    unlinked_fact_cards: list[dict[str, Any]] | None = None,
) -> str:
    mode_banner = DELIVERY_MODE_BANNERS[delivery_mode]
    lines: list[str] = [
        f"# {spec['project_title']}",
        "",
        f"- **交付模式**：{mode_banner}（`{delivery_mode}`）",
        f"- **研究问题**：{spec['research_question']}",
        f"- **综合结论分级**：{VERDICT_LABELS[spec['verdict']]}",
        f"- **生成时间（UTC）**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 1. 核心发现",
        "",
        f"**综合结论**：{spec['verdict_summary']}",
        "",
    ]

    for entry in findings:
        figs = entry["figures"]
        cards = entry.get("fact_cards") or []
        fig_ref_suffix = (
            "（见" + "、".join(f"图 {f['fig_num']}" for f in figs) + "）" if figs else ""
        )
        title_part = f"｜{entry['title']}" if entry["title"] else ""
        if figs or cards:
            lines.append(f"### 【{entry['category_label']}】{title_part}{fig_ref_suffix}")
            lines.append("")
            lines.append(entry["text"])
            lines.append("")
            for card in cards:
                lines.extend(_render_md_fact_card(card))
            for fig in figs:
                lines.extend(_render_md_figure_block(fig))
        else:
            prefix = f"【{entry['category_label']}】"
            lead = f"{entry['title']}：" if entry["title"] else ""
            lines.append(f"- {prefix}{lead}{entry['text']}")
            lines.append("")

    if unlinked_fact_cards:
        lines.append("### 其他底表锁定统计事实卡")
        lines.append("")
        for card in unlinked_fact_cards:
            lines.extend(_render_md_fact_card(card))

    if unlinked_figures:
        lines.append("### 配套核心图表与读图说明")
        lines.append("")
        for fig in unlinked_figures:
            lines.extend(_render_md_figure_block(fig))

    for title, bullets in remaining_sections:
        lines.append(f"## {title}")
        lines.append("")
        for b in bullets:
            lines.append(f"- {b}")
        lines.append("")

    lines.append("## 6. 统计底表核对摘要")
    lines.append("")
    for tbl in archived_tables:
        lines.append(f"### 底表 `{tbl['bundle_name']}`")
        row_info = f" ｜ 记录行数：{tbl['n_rows']}" if tbl.get("n_rows") is not None else ""
        lines.append(
            f"- 归档路径：`{tbl['rel_path']}`{row_info}（SHA-256：`{tbl['sha256'][:16]}...`）"
        )
        if tbl.get("is_individual"):
            lines.append(f"- {INDIVIDUAL_TABLE_PRIVACY_NOTE}")
        elif not tbl.get("is_whitelisted_summary"):
            lines.append(f"- {NON_SUMMARY_TABLE_PRIVACY_NOTE}")
        else:
            cols, rows = tbl["preview"]
            if cols and rows:
                lines.append("")
                lines.append("| " + " | ".join(cols) + " |")
                lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                for r in rows:
                    safe_r = [c.replace("|", "\\|").replace("\n", " ") for c in r]
                    lines.append("| " + " | ".join(safe_r) + " |")
        lines.append("")

    lines.append("## 7. 复核底包与复现信息")
    lines.append("")
    lines.append("- 完整统计底表、300 dpi 位图与矢量图副本、运行参数及环境版本信息均已离线归档至 `audit_bundle/` 目录。")
    lines.append("- `audit_bundle/environment.json` 仅记录 Python 与科学计算包版本，不包含任何系统环境变量或密钥。")
    lines.append("")
    return redact_text("\n".join(lines))


def _esc(val: Any) -> str:
    return html.escape(redact_text(str(val)), quote=True)


def _encode_png_data_uri(png_path: Path) -> str:
    """将已通过安全门禁与落盘的 PNG 位图编码为单行 ASCII Base64 Data URI。"""
    raw_bytes = png_path.read_bytes()
    if not raw_bytes.startswith(PNG_MAGIC):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_PNG_FILE",
            reason=f"归档核心图 `{png_path.name}` 不是合法的 PNG 位图文件（缺少标准 PNG 文件头）。",
            suggestion="请确认归档 PNG 文件完整且未被损坏后重试。",
            details={"filename": png_path.name},
        )
    b64_payload = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:image/png;base64,{b64_payload}"


def _render_html_figure_card(fig: dict[str, Any], png_data_uri: str) -> str:
    if not PNG_DATA_URI_RE.fullmatch(png_data_uri):
        raise PlottingError(
            exit_code=EXIT_DATA,
            error_code="INVALID_INLINE_PNG_DATA_URI",
            reason=f"核心图 `{fig.get('id', '')}` 的内联 Base64 Data URI 格式非法。",
            suggestion="请确认归档目录中的 PNG 文件可读且未被损坏后重试。",
            details={"figure_id": str(fig.get("id", ""))},
        )
    num = fig["fig_num"]
    title = fig["display_title"]
    note = fig["note"]
    # 内嵌已通过安全校验与落盘的 PNG Base64 位图以实现单文件离线可看，绝不内联 <svg>；
    # 仅对含动态字段的文本段执行 redact_text，避免脱敏规则误伤长 Base64 字节流与静态标签。
    prefix = '        <figure class="fig-card">\n          <img src="'
    suffix = redact_text(
        f'" alt="{_esc(f"图 {num}：{title}")}" />\n'
        "          <figcaption>\n"
        f'            <div class="fig-note"><strong>图 {num}（{_esc(title)}）读图说明：</strong>{_esc(note)}</div>\n'
        f'            <div class="meta-line">300 dpi 位图：{_esc(fig["rel_png"])} ｜ 可编辑矢量图：{_esc(fig["rel_vector"])}</div>\n'
        "          </figcaption>\n"
        "        </figure>"
    )
    return f"{prefix}{png_data_uri}{suffix}"


def _render_html_fact_card(card: dict[str, Any]) -> str:
    parts = [f"{card['effect_col']} = {card['effect_display']}"]
    if card.get("ci_display"):
        parts.append(f"95% CI = {card['ci_display']}")
    parts.append(f"{card['fdr_col']} = {card['fdr_display']}")
    if card.get("n_patients"):
        parts.append(f"N = {card['n_patients']}")
    if card.get("n_events"):
        parts.append(f"事件数 = {card['n_events']}")
    sig_cls = "fact-sig-yes" if card["derived_significant"] else "fact-sig-no"
    return redact_text(
        '        <div class="fact-card">\n'
        f'          <div class="fact-card-title">底表锁定统计事实卡｜{_esc(card["binding_id"])}（程序自动生成·不可覆写）</div>\n'
        f'          <div class="fact-card-meta">来源：{_esc(card["run_id"])} / {_esc(card["table"])}（{_esc(card["filter_summary"])}）</div>\n'
        f'          <div class="fact-card-metrics">{_esc(" ｜ ".join(parts))}</div>\n'
        f'          <div class="fact-card-verdict">程序判定：{_esc(card["derived_direction_label"])} ｜ <span class="{sig_cls}">{_esc(card["derived_sig_label"])}</span></div>\n'
        "        </div>"
    )


def _render_html(
    spec: dict[str, Any],
    findings: list[dict[str, Any]],
    unlinked_figures: list[dict[str, Any]],
    remaining_sections: list[tuple[str, list[str]]],
    archived_tables: list[dict[str, Any]],
    png_data_uris: dict[str, str],
    *,
    delivery_mode: str = "compat",
    unlinked_fact_cards: list[dict[str, Any]] | None = None,
) -> str:
    """生成离线自包含、图文紧贴一一对应、全量 html.escape 转义防 XSS 的中文报告 HTML。"""
    verdict = spec["verdict"].strip()
    mode_banner = DELIVERY_MODE_BANNERS[delivery_mode]
    mode_badge_cls = {
        "formal": "mode-formal",
        "draft": "mode-draft",
        "compat": "mode-compat",
    }.get(delivery_mode, "mode-compat")
    badge_class = {
        "confirmed": "badge-confirmed",
        "exploratory": "badge-exploratory",
        "inconclusive": "badge-inconclusive",
        "negative_stop": "badge-stop",
    }[verdict]
    cat_badge_map = {
        "confirmed": "tag-confirmed",
        "exploratory": "tag-exploratory",
        "inconclusive": "tag-inconclusive",
        "negative": "tag-negative",
    }

    finding_blocks: list[str] = []
    for entry in findings:
        tag_cls = cat_badge_map.get(entry["category"], "tag-exploratory")
        figs = entry["figures"]
        cards = entry.get("fact_cards") or []
        fig_ref = (
            "（见" + "、".join(f"图 {f['fig_num']}" for f in figs) + "）" if figs else ""
        )
        title_html = f'<span class="finding-title">{_esc(entry["title"])}</span>' if entry["title"] else ""
        ref_html = f'<span class="fig-ref">{_esc(fig_ref)}</span>' if fig_ref else ""
        block_head = redact_text(
            '      <div class="finding-block">\n'
            '        <div class="finding-head">\n'
            f'          <span class="tag {tag_cls}">{_esc(entry["category_label"])}</span>'
            f"{title_html}{ref_html}\n"
            "        </div>\n"
            f'        <p class="finding-text">{_esc(entry["text"])}</p>\n'
        )
        cards_html = "\n".join(_render_html_fact_card(c) for c in cards)
        figs_html = "\n".join(
            _render_html_figure_card(f, png_data_uris.get(f["rel_png"], "")) for f in figs
        )
        inner_parts = [p for p in (cards_html, figs_html) if p]
        finding_blocks.append(
            block_head + ("\n".join(inner_parts) + "\n" if inner_parts else "") + "      </div>"
        )

    if unlinked_fact_cards:
        unlinked_cards_head = (
            '      <div class="finding-block">\n'
            '        <div class="finding-head"><span class="finding-title">其他底表锁定统计事实卡</span></div>\n'
        )
        unlinked_cards_html = "\n".join(_render_html_fact_card(c) for c in unlinked_fact_cards)
        finding_blocks.append(f"{unlinked_cards_head}{unlinked_cards_html}\n      </div>")

    if unlinked_figures:
        unlinked_head = (
            '      <div class="finding-block">\n'
            '        <div class="finding-head"><span class="finding-title">配套核心图表与读图说明</span></div>\n'
        )
        unlinked_html = "\n".join(
            _render_html_figure_card(f, png_data_uris.get(f["rel_png"], ""))
            for f in unlinked_figures
        )
        finding_blocks.append(f"{unlinked_head}{unlinked_html}\n      </div>")

    section_cards: list[str] = []
    for title, bullets in remaining_sections:
        li_html = "\n".join(f"        <li>{_esc(b.replace('**', ''))}</li>" for b in bullets)
        section_cards.append(
            f'    <section class="card">\n'
            f"      <h2>{_esc(title)}</h2>\n"
            f"      <ul>\n{li_html}\n      </ul>\n"
            f"    </section>"
        )

    table_blocks: list[str] = []
    for tbl in archived_tables:
        row_info = f" ｜ 记录行数：{tbl['n_rows']}" if tbl.get("n_rows") is not None else ""
        if tbl.get("is_individual"):
            tbl_html = f'        <p class="meta-line">{_esc(INDIVIDUAL_TABLE_PRIVACY_NOTE)}</p>'
        elif not tbl.get("is_whitelisted_summary"):
            tbl_html = f'        <p class="meta-line">{_esc(NON_SUMMARY_TABLE_PRIVACY_NOTE)}</p>'
        else:
            cols, rows = tbl["preview"]
            if cols and rows:
                th_html = "".join(f"<th>{_esc(c)}</th>" for c in cols)
                tr_html = "\n".join(
                    "            <tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in r) + "</tr>"
                    for r in rows
                )
                tbl_html = (
                    f'        <div class="table-wrap">\n'
                    f"          <table>\n"
                    f"            <thead><tr>{th_html}</tr></thead>\n"
                    f"            <tbody>\n{tr_html}\n            </tbody>\n"
                    f"          </table>\n"
                    f"        </div>"
                )
            else:
                tbl_html = '        <p class="meta-line">（该底表为非表格格式或预览略，请直接查阅归档文件。）</p>'

        table_blocks.append(
            f'      <div class="sub-block">\n'
            f"        <h3>{_esc(tbl['bundle_name'])}</h3>\n"
            f'        <p class="meta-line">归档路径：{_esc(tbl["rel_path"])}{_esc(row_info)} ｜ SHA-256：{_esc(tbl["sha256"][:16])}...</p>\n'
            f"{tbl_html}\n"
            f"      </div>"
        )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    doc_head = redact_text(
        f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{_esc(spec['project_title'])}</title>
  <style>
    :root {{
      --ink: #1b2631;
      --muted: #566573;
      --accent: #1f4e79;
      --bg: #f6f8fa;
      --card: #ffffff;
      --border: #d9e1e8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 18px 48px;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
      line-height: 1.65;
    }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    header {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid var(--accent);
      border-radius: 8px;
      padding: 22px 26px;
      margin-bottom: 18px;
    }}
    h1 {{ margin: 0 0 10px; font-size: 1.55rem; color: var(--accent); }}
    h2 {{ margin: 0 0 14px; font-size: 1.15rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    h3 {{ margin: 12px 0 6px; font-size: 1rem; color: var(--ink); }}
    .meta-line {{ color: var(--muted); font-size: 0.88rem; margin: 4px 0; }}
    .badge {{
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.88rem;
      font-weight: 600;
      margin-top: 8px;
    }}
    .badge-confirmed {{ background: #e8f6ef; color: #145a32; border: 1px solid #a9dfbf; }}
    .badge-exploratory {{ background: #fef9e7; color: #7d6608; border: 1px solid #f9e79f; }}
    .badge-inconclusive {{ background: #eef2f6; color: #34495e; border: 1px solid #bfc9d4; }}
    .badge-stop {{ background: #fdedec; color: #922b21; border: 1px solid #f5b7b1; }}
    .mode-banner {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 4px;
      font-size: 0.84rem;
      font-weight: 600;
      margin-bottom: 8px;
    }}
    .mode-compat {{ background: #fff4e5; color: #8a4b08; border: 1px solid #f3c68f; }}
    .mode-draft {{ background: #f3ecff; color: #4a235a; border: 1px solid #c9b2e8; }}
    .mode-formal {{ background: #e8f4fd; color: #154360; border: 1px solid #a9cce3; }}
    .fact-card {{
      background: #f4f8fb;
      border: 1px solid #c5d9e8;
      border-left: 4px solid #1f4e79;
      border-radius: 5px;
      padding: 10px 14px;
      margin: 8px 0 10px;
      font-size: 0.88rem;
    }}
    .fact-card-title {{ font-weight: 700; color: var(--accent); margin-bottom: 4px; }}
    .fact-card-meta {{ color: var(--muted); font-size: 0.82rem; margin-bottom: 4px; }}
    .fact-card-metrics {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; margin-bottom: 4px; }}
    .fact-card-verdict {{ font-size: 0.86rem; }}
    .fact-sig-yes {{ color: #145a32; font-weight: 700; }}
    .fact-sig-no {{ color: #7d6608; font-weight: 700; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px 24px;
      margin-bottom: 14px;
    }}
    .summary-lead {{
      background: #f0f5fa;
      border-left: 4px solid var(--accent);
      padding: 10px 14px;
      border-radius: 4px;
      margin: 0 0 16px;
      font-size: 0.98rem;
    }}
    .finding-block {{
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      margin-bottom: 14px;
      background: #fcfdfe;
    }}
    .finding-block:last-child {{ margin-bottom: 0; }}
    .finding-head {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }}
    .finding-title {{ font-weight: 600; color: var(--ink); font-size: 1rem; }}
    .fig-ref {{ color: var(--accent); font-weight: 600; font-size: 0.92rem; }}
    .finding-text {{ margin: 4px 0 8px; font-size: 0.96rem; }}
    .tag {{
      display: inline-block;
      padding: 2px 9px;
      border-radius: 4px;
      font-size: 0.8rem;
      font-weight: 600;
    }}
    .tag-confirmed {{ background: #e8f6ef; color: #145a32; border: 1px solid #a9dfbf; }}
    .tag-exploratory {{ background: #fef9e7; color: #7d6608; border: 1px solid #f9e79f; }}
    .tag-inconclusive {{ background: #eef2f6; color: #34495e; border: 1px solid #bfc9d4; }}
    .tag-negative {{ background: #fdedec; color: #922b21; border: 1px solid #f5b7b1; }}
    ul {{ margin: 0; padding-left: 20px; }}
    li {{ margin-bottom: 6px; }}
    .fig-card {{
      margin: 10px 0 2px;
      padding: 12px;
      border: 1px solid #e2e8ef;
      border-radius: 6px;
      background: #ffffff;
    }}
    .fig-card img {{
      display: block;
      max-width: 100%;
      height: auto;
      margin: 0 auto 10px;
      border: 1px solid #eef2f6;
    }}
    .fig-note {{
      background: #f7f9fb;
      border-left: 3px solid #7f9bb8;
      padding: 8px 12px;
      border-radius: 3px;
      font-size: 0.92rem;
      color: var(--ink);
      margin-bottom: 6px;
    }}
    .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; }}
    th, td {{ border: 1px solid var(--border); padding: 6px 10px; text-align: left; }}
    th {{ background: #edf3f8; color: var(--accent); font-weight: 600; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.84rem; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="mode-banner {mode_badge_cls}">{_esc(mode_banner)}（{_esc(delivery_mode)}）</div>
      <h1>{_esc(spec['project_title'])}</h1>
      <p class="meta-line"><strong>研究问题：</strong>{_esc(spec['research_question'])}</p>
      <p class="meta-line"><strong>生成时间：</strong>{_esc(generated_utc)}</p>
      <span class="badge {badge_class}">{_esc(VERDICT_LABELS[verdict])}</span>
    </header>

    <section class="card">
      <h2>1. 核心发现</h2>
      <p class="summary-lead"><strong>综合结论：</strong>{_esc(spec['verdict_summary'])}</p>"""
    )

    doc_tail = redact_text(
        f"""    </section>

{chr(10).join(section_cards)}

    <section class="card">
      <h2>6. 统计底表核对摘要</h2>
{chr(10).join(table_blocks)}
    </section>

    <footer>
      离线自包含研究报告（bio-discovery-suite）｜完整底表与可编辑矢量图已归档于本地 audit_bundle/ 目录
    </footer>
  </div>
</body>
</html>
"""
    )
    return f"{doc_head}\n{chr(10).join(finding_blocks)}\n{doc_tail}"


def _collect_safe_environment_info(validated_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """收集仅含软件版本与参数摘要的环境信息，严禁导出 os.environ 且不触发重型模块导入。"""
    pkg_versions: dict[str, str] = {}
    for pkg_name in ("numpy", "pandas", "scipy", "matplotlib", "openpyxl", "h5py"):
        try:
            pkg_versions[pkg_name] = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg_name] = "not_installed"
        except Exception:
            pkg_versions[pkg_name] = "unknown"

    runs_meta_summary = []
    for r in validated_runs:
        m = r["meta"]
        runs_meta_summary.append(
            {
                "run_id": r["run_id"],
                "tool": m.get("tool"),
                "seed": m.get("seed"),
                "parameters": redact_obj(m.get("parameters", {})),
            }
        )

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkg_versions,
        "runs": runs_meta_summary,
    }


def cmd_report(args: argparse.Namespace) -> int:
    run_paths: list[Path] = []
    if args.runs:
        for group in args.runs:
            for item in group:
                run_paths.append(Path(item))

    explicit_roots: list[Path] = []
    if args.allowed_asset_root:
        for group in args.allowed_asset_root:
            for item in group:
                explicit_roots.append(Path(item))

    spec_path = Path(args.summary_spec)
    out_dir = Path(args.output_dir)
    delivery_mode = str(getattr(args, "mode", "compat") or "compat").strip().lower()
    if delivery_mode not in ALLOWED_DELIVERY_MODES:
        raise PlottingError(
            exit_code=EXIT_ARG,
            error_code="INVALID_DELIVERY_MODE",
            reason=f"不支持的交付模式：`{delivery_mode}`，仅支持 compat、draft 或 formal。",
            suggestion="请将 `--mode` 设为 `compat`、`draft` 或 `formal`。",
        )

    # 阶段 1：严格前置全量校验（先拦输出目录 symlink，再校验规范、上游资产、图文绑定与 formal 证据链，未通过不建目录不留脏文件）
    _assert_safe_write_target(out_dir, out_dir.name)
    spec = _validate_summary_spec(spec_path)
    validated_runs = _load_and_validate_runs(run_paths, explicit_roots, out_dir)
    _validate_finding_figure_refs(spec, validated_runs)

    redteam_record: dict[str, Any] | None = None
    locked_fact_cards: list[dict[str, Any]] = []
    if delivery_mode == "formal":
        formal_allowed_roots = (
            list(explicit_roots)
            if explicit_roots
            else [r["meta_path"].parent for r in validated_runs] + [out_dir]
        )
        redteam_record, reviewed_table_keys = _validate_redteam_review(
            getattr(args, "redteam_review", None), validated_runs, spec
        )
        _validate_formal_runs_and_figure_audits(
            validated_runs,
            formal_allowed_roots,
            allow_direct_parent_data_files=not bool(explicit_roots),
        )
        locked_fact_cards = _validate_and_resolve_fact_bindings(
            spec,
            validated_runs,
            reviewed_table_keys=reviewed_table_keys,
        )

    bundle_dir = out_dir / "audit_bundle"
    bundle_tables_dir = bundle_dir / "tables"
    bundle_figures_dir = bundle_dir / "figures"
    bundle_runs_dir = bundle_dir / "runs"
    report_md = out_dir / "report.md"
    report_html = out_dir / "report.html"
    summary_path = out_dir / "report_agent_summary.json"
    env_path = bundle_dir / "environment.json"
    manifest_path = bundle_dir / "bundle_manifest.json"
    draft_manifest_path = out_dir / "draft_review_manifest.json"

    # 前置校验输出目录与所有固定目标文件均非 symlink，防止半途覆写外部文件或残留脏文件
    fixed_targets: list[Path] = [
        out_dir,
        bundle_dir,
        bundle_tables_dir,
        bundle_figures_dir,
        bundle_runs_dir,
        report_md,
        report_html,
        summary_path,
        env_path,
        manifest_path,
    ]
    if delivery_mode == "draft":
        fixed_targets.append(draft_manifest_path)
    for target_p in fixed_targets:
        _assert_safe_write_target(target_p, target_p.name)

    # 阶段 2：校验全部通过，开始落盘归档复核底包与报告三件套
    for d in (out_dir, bundle_dir, bundle_tables_dir, bundle_figures_dir, bundle_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    archived_tables: list[dict[str, Any]] = []
    archived_figures: list[dict[str, Any]] = []
    inline_png_data_uris: dict[str, str] = {}

    for r in validated_runs:
        run_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", r["run_id"]).strip("_") or "run"
        run_prefix = f"r{r['run_idx']:02d}_{run_tag}"
        run_copy = bundle_runs_dir / f"{run_prefix}_run_meta.json"
        _write_text_utf8(
            run_copy,
            json.dumps(redact_obj(r["meta"]), ensure_ascii=False, indent=2) + "\n",
            label=run_copy.name,
        )

        for t_idx, t in enumerate(r["tables"], 1):
            src = t["source_path"]
            dst_name = f"{run_prefix}_{t_idx:02d}_{src.name}"
            dst = bundle_tables_dir / dst_name
            _safe_copy_text_redacted(src, dst)
            # 对最终脱敏落盘文件重算 SHA-256，确保 manifest 哈希与实际归档文件严格一致
            archived_sha = _sha256_file(dst)
            table_info = _inspect_table_for_report(dst)
            if table_info["is_individual"] and os.name == "posix":
                try:
                    os.chmod(dst, 0o600)
                except OSError:
                    pass
            archived_tables.append(
                {
                    "run_id": r["run_id"],
                    "bundle_name": dst_name,
                    "rel_path": f"audit_bundle/tables/{dst_name}",
                    "size_bytes": dst.stat().st_size,
                    "sha256": archived_sha,
                    "n_rows": table_info["n_rows"],
                    "is_individual": table_info["is_individual"],
                    "is_whitelisted_summary": table_info["is_whitelisted_summary"],
                    "preview": (table_info["cols"], table_info["rows"]),
                }
            )

        for f_idx, f in enumerate(r["figures"], 1):
            png_src = f["png_path"]
            vec_src = f["vector_path"]
            png_name = f"{run_prefix}_{f_idx:02d}_{png_src.name}"
            vec_name = f"{run_prefix}_{f_idx:02d}_{vec_src.name}"
            png_dst = bundle_figures_dir / png_name
            vec_dst = bundle_figures_dir / vec_name
            _safe_copy_text_redacted(png_src, png_dst)
            _safe_copy_text_redacted(vec_src, vec_dst)
            rel_png = f"audit_bundle/figures/{png_name}"
            inline_png_data_uris[rel_png] = _encode_png_data_uri(png_dst)
            archived_figures.append(
                {
                    "run_id": r["run_id"],
                    "id": f["id"],
                    "rel_png": rel_png,
                    "rel_vector": f"audit_bundle/figures/{vec_name}",
                    "vector_kind": f["vector_kind"],
                    "png_sha256": _sha256_file(png_dst),
                    "vector_sha256": _sha256_file(vec_dst),
                }
            )

    env_info = _collect_safe_environment_info(validated_runs)
    _write_text_utf8(
        env_path,
        json.dumps(redact_obj(env_info), ensure_ascii=False, indent=2) + "\n",
        label=env_path.name,
    )

    bundle_manifest = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_runs": len(validated_runs),
        "tables": [
            {k: v for k, v in t.items() if k != "preview"} for t in archived_tables
        ],
        "figures": archived_figures,
    }
    _write_text_utf8(
        manifest_path,
        json.dumps(redact_obj(bundle_manifest), ensure_ascii=False, indent=2) + "\n",
        label=manifest_path.name,
    )

    findings, unlinked_figures, unlinked_fact_cards = _prepare_findings_and_figures(
        spec, archived_figures, locked_fact_cards
    )
    remaining_sections = _build_remaining_sections(spec, delivery_mode=delivery_mode)
    md_text = _render_markdown(
        spec,
        findings,
        unlinked_figures,
        remaining_sections,
        archived_tables,
        delivery_mode=delivery_mode,
        unlinked_fact_cards=unlinked_fact_cards,
    )
    html_text = _render_html(
        spec,
        findings,
        unlinked_figures,
        remaining_sections,
        archived_tables,
        inline_png_data_uris,
        delivery_mode=delivery_mode,
        unlinked_fact_cards=unlinked_fact_cards,
    )

    _write_text_utf8(report_md, md_text, label=report_md.name)
    _write_text_utf8(report_html, html_text, label=report_html.name, redact=False)

    draft_review_manifest: dict[str, Any] | None = None
    if delivery_mode == "draft":
        draft_review_manifest = _build_draft_review_manifest(validated_runs, spec)
        _write_text_utf8(
            draft_manifest_path,
            json.dumps(redact_obj(draft_review_manifest), ensure_ascii=False, indent=2) + "\n",
            label=draft_manifest_path.name,
        )

    summary: dict[str, Any] = {
        "ok": True,
        "schema_version": "1.0",
        "delivery_mode": delivery_mode,
        "delivery_mode_label": DELIVERY_MODE_BANNERS[delivery_mode],
        "project_title": redact_text(spec["project_title"]),
        "verdict": spec["verdict"].strip(),
        "verdict_label": VERDICT_LABELS[spec["verdict"].strip()],
        "n_runs": len(validated_runs),
        "n_tables": len(archived_tables),
        "n_figures": len(archived_figures),
        "n_confirmed_findings": len(spec["confirmed_findings"]),
        "n_exploratory_clues": len(spec["exploratory_clues"]),
        "n_negative_results": len(spec["negative_results"]),
        "n_wetlab_priorities": len(spec["wetlab_priorities"]),
        "outputs": {
            "report_md": str(report_md),
            "report_html": str(report_html),
            "audit_bundle": str(bundle_dir),
            "agent_summary": str(summary_path),
        },
    }
    if delivery_mode == "draft" and draft_review_manifest is not None:
        summary["outputs"]["draft_review_manifest"] = str(draft_manifest_path)
        summary["draft_summary_sha256"] = draft_review_manifest["draft_summary_sha256"]
        summary["n_recommended_fact_bindings"] = len(draft_review_manifest["fact_bindings"])
    if delivery_mode == "formal":
        summary["redteam_review_status"] = str((redteam_record or {}).get("status", ""))
        summary["n_fact_bindings"] = len(locked_fact_cards)
    _write_text_utf8(
        summary_path,
        json.dumps(redact_obj(summary), ensure_ascii=False, indent=2) + "\n",
        label=summary_path.name,
    )

    plain = (
        f"报告与复核底包已生成（裁决：{VERDICT_LABELS[spec['verdict'].strip()]}，"
        f"纳入 {len(archived_figures)} 张图与 {len(archived_tables)} 份底表），输出目录：{out_dir}。"
    )
    return _emit_success(summary, bool(args.json), plain)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def build_parser() -> FriendlyArgumentParser:
    parser = FriendlyArgumentParser(
        prog="plotting.py",
        description="bio-discovery-suite 一页纸中文研究报告、图包整合与离线复核底包归档工具。",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_rep = sub.add_parser("report", help="校验证据链并生成五栏中文报告、离线 HTML 与复核底包")
    p_rep.add_argument(
        "--runs",
        required=True,
        action="append",
        nargs="+",
        help="上游分析产出的 run_meta.json 路径（可传多个）",
    )
    p_rep.add_argument(
        "--summary-spec",
        required=True,
        help="研究结论摘要规范 JSON（report_spec.json）",
    )
    p_rep.add_argument("--output-dir", required=True, help="报告与复核底包输出目录")
    p_rep.add_argument(
        "--allowed-asset-root",
        action="append",
        nargs="+",
        help="允许引用资产的根目录白名单（默认各 run_meta.json 所在目录与输出目录）",
    )
    p_rep.add_argument(
        "--mode",
        default="compat",
        choices=ALLOWED_DELIVERY_MODES,
        help="报告交付模式：compat（默认，兼容旧资产并标注未完整核验）、draft（生成候选报告与自动待审清单）或 formal（强制全量证据链与红队审稿门禁）",
    )
    p_rep.add_argument(
        "--redteam-review",
        default=None,
        help="独立只读对抗审计记录 JSON 路径（formal 模式必填）",
    )
    p_rep.add_argument("--json", action="store_true", help="以结构化 JSON 格式输出到 stdout")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = "--json" in raw_argv
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
        wants_json = bool(getattr(args, "json", wants_json))
        if args.subcommand == "report":
            return cmd_report(args)
        raise PlottingError(
            exit_code=EXIT_ARG,
            error_code="UNKNOWN_SUBCOMMAND",
            reason=f"未知子命令：{args.subcommand}",
            suggestion="请使用 `report` 子命令生成研究报告与复核底包。",
        )
    except PlottingError as exc:
        return _emit_error(exc, wants_json)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_OK
    except Exception as exc:
        err = PlottingError(
            exit_code=EXIT_INTERNAL,
            error_code="INTERNAL_ERROR",
            reason=f"生成报告时发生未预期内部错误：{type(exc).__name__}: {exc}",
            suggestion="请检查输入 JSON 与磁盘写入权限后重试。",
            details={"exception_type": type(exc).__name__},
        )
        return _emit_error(err, wants_json)


if __name__ == "__main__":
    sys.exit(main())
