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
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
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
PERCENT_HEX_RE = re.compile(r"%[0-9A-F]{2}")

ALLOWED_VERDICTS: frozenset[str] = frozenset({"confirmed", "exploratory", "negative_stop"})

VERDICT_LABELS: dict[str, str] = {
    "confirmed": "已确认发现（满足主验证前提）",
    "exploratory": "探索性线索（需在更大独立队列中进一步验证）",
    "negative_stop": "诚实叫停（原假说在现有队列中不成立，不建议直接投入湿实验）",
}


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
    """对任意文本执行环境变量敏感值（含编码变体）与 URL query 凭据脱敏。"""
    if not text:
        return text
    cleaned = URL_QUERY_SECRET_RE.sub(r"\1[REDACTED]", text)
    for secret in _collect_secret_literals():
        if secret in cleaned:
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


def _write_text_utf8(path: Path, content: str, label: str | None = None) -> None:
    _assert_safe_write_target(path, label or path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = redact_text(content).replace("\r\n", "\n")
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

    ref_path = Path(raw_ref)
    run_dir_real = Path(os.path.realpath(run_dir))

    # 计算不展开目标 symlink 的规范化词法路径，既兼容 macOS /var -> /private/var，又保留资产段内的 symlink
    if ref_path.is_absolute():
        lexical_candidate = Path(os.path.normpath(str(ref_path)))
        # 如果绝对路径前缀落在某个允许根目录的原始形式下，也兼容其 realpath 形式
        matched_root: Path | None = None
        for root_orig in allowed_roots:
            root_real = Path(os.path.realpath(root_orig))
            root_lex = Path(os.path.normpath(os.path.abspath(str(root_orig))))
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
            reason=f"报告裁决字段 `verdict` 取值 `{verdict}` 非法，仅允许 confirmed、exploratory 或 negative_stop。",
            suggestion="请将 `verdict` 设为 `confirmed`（已确认）、`exploratory`（探索线索）或 `negative_stop`（诚实叫停）。",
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
                suggestion=f"请在 `report_spec.json` 中将 `{field}` 写成字符串列表（阴性叫停时可为 `[]`）。",
                details={"field": field},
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
    for run_idx, (rp, data) in enumerate(parsed_runs, 1):
        run_dir = rp.parent
        run_id = str(data.get("run_id") or f"run_{run_idx:02d}")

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


def _preview_csv_table(path: Path, max_rows: int = 8) -> tuple[list[str], list[list[str]]]:
    """读取统计底表前几行用于报告核对展示，不暴露异常。"""
    if path.suffix.lower() not in {".csv", ".tsv"}:
        return [], []
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        df = pd.read_csv(path, sep=sep, nrows=max_rows, encoding="utf-8-sig")
    except Exception:
        return [], []
    cols = [redact_text(str(c)) for c in df.columns]
    rows: list[list[str]] = []
    for _, row in df.iterrows():
        rows.append([redact_text("" if pd.isna(v) else str(v)) for v in row.tolist()])
    return cols, rows


def _build_five_sections(spec: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """按书面化中文五栏规范构造报告核心内容，支持 negative_stop 诚实叫停。"""
    verdict = spec["verdict"].strip()
    is_stop = verdict == "negative_stop"

    # 1. 核心发现
    sec1: list[str] = [f"综合结论：{spec['verdict_summary']}"]
    confirmed = [str(x).strip() for x in spec["confirmed_findings"] if str(x).strip()]
    clues = [str(x).strip() for x in spec["exploratory_clues"] if str(x).strip()]
    negatives = [str(x).strip() for x in spec["negative_results"] if str(x).strip()]

    if confirmed:
        for item in confirmed:
            sec1.append(f"【已确认发现】{item}")
    elif is_stop:
        sec1.append("【诚实叫停结论】暂无可靠阳性发现，原研究假说在现有公开队列中未能成立。")
    else:
        sec1.append("当前暂无满足全部主验证门槛的已确认发现，以下结果仅作为探索性线索参考。")

    for item in clues:
        sec1.append(f"【探索性线索】{item}")
    for item in negatives:
        sec1.append(f"【阴性结果】{item}")

    # 2. 证据可信度
    sec2: list[str] = [
        f"当前证据等级判定：**{VERDICT_LABELS[verdict]}**。",
    ]
    if verdict == "confirmed":
        sec2.append("已通过预设独立队列验证与完整底表/图表证据链核验，数值可与下方复核底表逐项对照。")
    elif verdict == "exploratory":
        sec2.append("当前证据处于探索阶段（可能受样本量、亚群人数或单队列条件限制），尚不足以作为确证性结论。")
    else:
        sec2.append("主验证结果不支持原假说或存在关键方法学限制，按科研诚实原则明确判定为阴性叫停，不强行包装显著性。")

    # 3. 解释边界与局限
    sec3 = [str(x).strip() for x in spec["limitations_and_confounders"] if str(x).strip()]

    # 4. 湿实验投入评估
    wetlab = [str(x).strip() for x in spec["wetlab_priorities"] if str(x).strip()]
    if is_stop:
        sec4 = [
            "不建议直接投入湿实验验证原假说。当前公开队列证据未能支撑立项，建议先止损，避免消耗数月细胞或动物实验资源。"
        ]
        if wetlab:
            sec4.extend(wetlab)
    elif wetlab:
        sec4 = wetlab
    else:
        sec4 = ["当前阶段暂不建议直接展开大规模湿实验，建议先补充更大规模独立队列验证后再评估实验投入。"]

    # 5. 后续建议 / 止损与转向建议
    sec5_title = "5. 止损与转向建议" if is_stop else "5. 后续建议"
    if is_stop:
        sec5 = [
            "建议及时叫停原假说方向，不再围绕当前阴性目标追加资源投入。",
            "如需继续探索该疾病机制，可结合本次阴性排除的线索重新界定临床人群、取材组织或转向新的候选生物学方向。",
        ]
    elif verdict == "exploratory":
        sec5 = [
            "优先收集满足样本量与临床背景一致性的独立外部队列进行预锁定验证，验证通过后再推进湿实验设计。",
            "请勿使用同一验证队列反复挑选基因或调整分组切点，防止过拟合导致假阳性。",
        ]
    else:
        sec5 = [
            "结合复核底包核对全部统计数值与样本损耗后，可按湿实验投入评估顺序推进验证实验。",
            "汇报或投稿时建议一并附上复核底包中的参数记录、数据来源与矢量图件，提升可重复性。",
        ]

    return [
        ("1. 核心发现", sec1),
        ("2. 证据可信度", sec2),
        ("3. 解释边界与局限", sec3),
        ("4. 湿实验投入评估", sec4),
        (sec5_title, sec5),
    ]


def _render_markdown(
    spec: dict[str, Any],
    sections: list[tuple[str, list[str]]],
    archived_figures: list[dict[str, Any]],
    archived_tables: list[dict[str, Any]],
) -> str:
    lines: list[str] = [
        f"# {spec['project_title']}",
        "",
        f"- **研究问题**：{spec['research_question']}",
        f"- **综合结论分级**：{VERDICT_LABELS[spec['verdict']]}",
        f"- **生成时间（UTC）**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    for title, bullets in sections:
        lines.append(f"## {title}")
        lines.append("")
        for b in bullets:
            lines.append(f"- {b}")
        lines.append("")

    lines.append("## 6. 核心图表与大白话读图说明")
    lines.append("")
    figure_notes = spec.get("figure_notes") or {}
    for fig in archived_figures:
        fid = fig["id"]
        note = str(figure_notes.get(fid) or "该图展示对应统计验证结果，可结合下方底表核对具体数值。")
        lines.append(f"### 图 `{fid}`")
        lines.append(f"- 读图说明：{note}")
        lines.append(f"- 300 dpi 位图：`{fig['rel_png']}`")
        lines.append(f"- 可编辑矢量图：`{fig['rel_vector']}`")
        lines.append("")

    lines.append("## 7. 统计底表核对摘要")
    lines.append("")
    for tbl in archived_tables:
        lines.append(f"### 底表 `{tbl['bundle_name']}`")
        lines.append(f"- 归档路径：`{tbl['rel_path']}`（SHA-256：`{tbl['sha256'][:16]}...`）")
        cols, rows = tbl["preview"]
        if cols and rows:
            lines.append("")
            lines.append("| " + " | ".join(cols) + " |")
            lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
            for r in rows:
                safe_r = [c.replace("|", "\\|").replace("\n", " ") for c in r]
                lines.append("| " + " | ".join(safe_r) + " |")
        lines.append("")

    lines.append("## 8. 复核底包与复现信息")
    lines.append("")
    lines.append("- 完整统计底表、300 dpi 位图与矢量图副本、运行参数及环境版本信息均已离线归档至 `audit_bundle/` 目录。")
    lines.append("- `audit_bundle/environment.json` 仅记录 Python 与科学计算包版本，不包含任何系统环境变量或密钥。")
    lines.append("")
    return redact_text("\n".join(lines))


def _esc(val: Any) -> str:
    return html.escape(redact_text(str(val)), quote=True)


def _render_html(
    spec: dict[str, Any],
    sections: list[tuple[str, list[str]]],
    archived_figures: list[dict[str, Any]],
    archived_tables: list[dict[str, Any]],
) -> str:
    """生成离线自包含、全量 html.escape 转义、严禁内联 <svg> 与外链 URL 的中文报告 HTML。"""
    verdict = spec["verdict"].strip()
    badge_class = {
        "confirmed": "badge-confirmed",
        "exploratory": "badge-exploratory",
        "negative_stop": "badge-stop",
    }[verdict]

    section_cards: list[str] = []
    for title, bullets in sections:
        li_html = "\n".join(f"        <li>{_esc(b.replace('**', ''))}</li>" for b in bullets)
        section_cards.append(
            f'    <section class="card">\n'
            f"      <h2>{_esc(title)}</h2>\n"
            f"      <ul>\n{li_html}\n      </ul>\n"
            f"    </section>"
        )

    figure_notes = spec.get("figure_notes") or {}
    figure_cards: list[str] = []
    for fig in archived_figures:
        fid = fig["id"]
        note = str(figure_notes.get(fid) or "该图展示对应统计验证结果，可结合下方统计底表核对具体数值。")
        # 严格相对路径 + URL 编码路径段以兼容中文和空格文件名，绝不内联 <svg>
        rel_png_parts = [urllib.parse.quote(p) for p in Path(fig["rel_png"]).parts]
        img_src = "/".join(rel_png_parts)
        figure_cards.append(
            f'      <figure class="fig-card">\n'
            f'        <img src="{html.escape(img_src, quote=True)}" alt="{_esc(fid)}" />\n'
            f"        <figcaption>\n"
            f"          <strong>图 {_esc(fid)}</strong>：{_esc(note)}<br />\n"
            f'          <span class="meta-line">位图：{_esc(fig["rel_png"])} ｜ 矢量图：{_esc(fig["rel_vector"])}</span>\n'
            f"        </figcaption>\n"
            f"      </figure>"
        )

    table_blocks: list[str] = []
    for tbl in archived_tables:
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
            f'        <p class="meta-line">归档路径：{_esc(tbl["rel_path"])} ｜ SHA-256：{_esc(tbl["sha256"][:16])}...</p>\n'
            f"{tbl_html}\n"
            f"      </div>"
        )

    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    doc = f"""<!DOCTYPE html>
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
    h2 {{ margin: 0 0 12px; font-size: 1.15rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    h3 {{ margin: 12px 0 6px; font-size: 1rem; color: var(--ink); }}
    .meta-line {{ color: var(--muted); font-size: 0.9rem; margin: 4px 0; }}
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
    .badge-stop {{ background: #fdedec; color: #922b21; border: 1px solid #f5b7b1; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 24px;
      margin-bottom: 14px;
    }}
    ul {{ margin: 0; padding-left: 20px; }}
    li {{ margin-bottom: 6px; }}
    .fig-card {{
      margin: 14px 0;
      padding: 14px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fafcfd;
    }}
    .fig-card img {{
      display: block;
      max-width: 100%;
      height: auto;
      margin: 0 auto 10px;
      border: 1px solid #e5eaef;
    }}
    .fig-card figcaption {{ font-size: 0.94rem; color: var(--ink); }}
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
      <h1>{_esc(spec['project_title'])}</h1>
      <p class="meta-line"><strong>研究问题：</strong>{_esc(spec['research_question'])}</p>
      <p class="meta-line"><strong>生成时间：</strong>{_esc(generated_utc)}</p>
      <span class="badge {badge_class}">{_esc(VERDICT_LABELS[verdict])}</span>
    </header>

{chr(10).join(section_cards)}

    <section class="card">
      <h2>6. 核心图表与大白话读图说明</h2>
{chr(10).join(figure_cards)}
    </section>

    <section class="card">
      <h2>7. 统计底表核对摘要</h2>
{chr(10).join(table_blocks)}
    </section>

    <footer>
      离线自包含研究报告（bio-discovery-suite）｜完整底表与可编辑矢量图已归档于本地 audit_bundle/ 目录
    </footer>
  </div>
</body>
</html>
"""
    return redact_text(doc)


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

    # 阶段 1：严格前置全量校验（先拦输出目录 symlink，再校验规范与上游资产，未通过不建目录不留脏文件）
    _assert_safe_write_target(out_dir, out_dir.name)
    spec = _validate_summary_spec(spec_path)
    validated_runs = _load_and_validate_runs(run_paths, explicit_roots, out_dir)

    bundle_dir = out_dir / "audit_bundle"
    bundle_tables_dir = bundle_dir / "tables"
    bundle_figures_dir = bundle_dir / "figures"
    bundle_runs_dir = bundle_dir / "runs"
    report_md = out_dir / "report.md"
    report_html = out_dir / "report.html"
    summary_path = out_dir / "report_agent_summary.json"
    env_path = bundle_dir / "environment.json"
    manifest_path = bundle_dir / "bundle_manifest.json"

    # 前置校验输出目录与所有固定目标文件均非 symlink，防止半途覆写外部文件或残留脏文件
    for target_p in (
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
    ):
        _assert_safe_write_target(target_p, target_p.name)

    # 阶段 2：校验全部通过，开始落盘归档复核底包与报告三件套
    for d in (out_dir, bundle_dir, bundle_tables_dir, bundle_figures_dir, bundle_runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    archived_tables: list[dict[str, Any]] = []
    archived_figures: list[dict[str, Any]] = []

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
            archived_tables.append(
                {
                    "run_id": r["run_id"],
                    "bundle_name": dst_name,
                    "rel_path": f"audit_bundle/tables/{dst_name}",
                    "size_bytes": dst.stat().st_size,
                    "sha256": archived_sha,
                    "preview": _preview_csv_table(dst),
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
            archived_figures.append(
                {
                    "run_id": r["run_id"],
                    "id": f["id"],
                    "rel_png": f"audit_bundle/figures/{png_name}",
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

    sections = _build_five_sections(spec)
    md_text = _render_markdown(spec, sections, archived_figures, archived_tables)
    html_text = _render_html(spec, sections, archived_figures, archived_tables)

    _write_text_utf8(report_md, md_text, label=report_md.name)
    _write_text_utf8(report_html, html_text, label=report_html.name)

    summary = {
        "ok": True,
        "schema_version": "1.0",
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
