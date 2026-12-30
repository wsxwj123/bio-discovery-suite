"""v0.3.0（专家大脑重写 + P0 封洞 + 三项精简代码 + 端到端贯通）黑盒验收测试。

严格依据 `.devflow/v0.3.0-expert-and-e2e-接口.md` 编写：
- 全部通过 `subprocess.run([sys.executable, ...])` 外部子进程调用，不导入内部模块、不 mock 内部层；
- 全部使用 `tmp_path` 离线合成轻量夹具，无外网依赖；
- 共 12 条精准黑盒测试，完整覆盖契约 §1–§7 全部行为清单与关键反例。
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import io as scipy_io
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

REQUIRED_REDTEAM_KEYS = (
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


# ---------------------------------------------------------------------------
# 通用黑盒调用与断言辅助函数
# ---------------------------------------------------------------------------


def _run_script(
    script_name: str,
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
    cwd: Path | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """以外部子进程方式调用 scripts/<script_name>，禁止导入任何项目内部模块。"""
    script_path = SCRIPTS_DIR / script_name
    assert script_path.is_file(), f"缺少目标计算脚本: {script_path.relative_to(REPO_ROOT)}"
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(cwd) if cwd else str(REPO_ROOT),
        env=env,
        timeout=timeout,
        check=False,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_json_stdout(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    raw = proc.stdout.strip()
    assert raw, f"启用 --json 时 stdout 为空；stderr={proc.stderr!r}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        pytest.fail(
            f"stdout 不是合法 JSON: {exc}\nstdout={raw[:500]!r}\nstderr={proc.stderr[:500]!r}"
        )
    assert isinstance(data, dict), f"JSON 输出顶层必须是对象，实际为 {type(data).__name__}"
    return data


def _has_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _assert_two_part_error(
    proc: subprocess.CompletedProcess[str],
    expected_exit_code: int,
    expected_error_code: str,
) -> dict[str, Any]:
    """验证退出码、错误码与双段式中文大白话报错契约。"""
    assert proc.returncode == expected_exit_code, (
        f"期望退出码 {expected_exit_code}，实际为 {proc.returncode}；"
        f"stdout={proc.stdout[:500]!r} stderr={proc.stderr[:500]!r}"
    )
    payload = _parse_json_stdout(proc)
    assert payload.get("ok") is False, f"报错 JSON 中 ok 必须为 false: {payload}"
    assert payload.get("exit_code") == proc.returncode, (
        f"报错 JSON exit_code ({payload.get('exit_code')}) 与进程退出码 ({proc.returncode}) 不一致"
    )
    error_code = payload.get("error_code")
    assert error_code == expected_error_code, (
        f"期望 error_code == {expected_error_code!r}，实际为 {error_code!r}；payload={payload}"
    )
    reason = payload.get("reason")
    suggestion = payload.get("suggestion")
    assert isinstance(reason, str) and len(reason.strip()) >= 8 and _has_chinese(reason), (
        f"报错 reason 须为非空中文白话原因: {reason!r}"
    )
    assert (
        isinstance(suggestion, str)
        and len(suggestion.strip()) >= 8
        and _has_chinese(suggestion)
    ), f"报错 suggestion 须为非空中文下一步建议: {suggestion!r}"
    assert isinstance(payload.get("details"), dict), (
        f"报错 JSON 缺少 details 字典字段: {payload}"
    )
    assert f"[{error_code}]" in proc.stderr, (
        f"stderr 须包含 [{error_code}] 标识，实际 stderr={proc.stderr!r}"
    )
    assert _has_chinese(proc.stderr), f"stderr 须输出中文大白话报错信息: {proc.stderr!r}"
    return payload


def _resolve_table(out_dir: Path, *candidates: str) -> Path:
    for name in candidates:
        p = out_dir / "tables" / name
        if p.is_file():
            return p
    actual = [f.name for f in (out_dir / "tables").glob("*")] if (out_dir / "tables").is_dir() else []
    pytest.fail(f"在 {out_dir / 'tables'} 下未找到预期表文件之一 {candidates}，实际文件为 {actual}")


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    pytest.fail(f"表缺少预期列之一 {candidates}，实际列为 {list(df.columns)}")


def _is_truthy(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return False
    return str(val).strip().lower() in {"true", "1", "yes"}


def _is_falsy(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return not bool(val)
    if pd.isna(val):
        return False
    return str(val).strip().lower() in {"false", "0", "no"}


def _write_gzip_deterministic(path: Path, raw_bytes: bytes) -> None:
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(raw_bytes)


def _write_10x_dir(
    target_dir: Path,
    counts_gene_by_cell: np.ndarray,
    features: list[tuple[str, str, str]],
    barcodes: list[str],
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    csc = sparse.csc_matrix(counts_gene_by_cell.astype(np.int32))
    mtx_buf = io.BytesIO()
    scipy_io.mmwrite(mtx_buf, csc)
    _write_gzip_deterministic(target_dir / "matrix.mtx.gz", mtx_buf.getvalue())

    features_lines = "\n".join(f"{fid}\t{name}\t{ftype}" for fid, name, ftype in features) + "\n"
    _write_gzip_deterministic(target_dir / "features.tsv.gz", features_lines.encode("utf-8"))
    barcodes_lines = "\n".join(barcodes) + "\n"
    _write_gzip_deterministic(target_dir / "barcodes.tsv.gz", barcodes_lines.encode("utf-8"))
    return target_dir


def _make_bulk_matrix(
    path: Path,
    sample_ids: list[str],
    gene_names: list[str],
    signal_by_sample: np.ndarray,
    signal_genes: set[str],
    *,
    seed: int = 3001,
    loc: float = 6.0,
    scale: float = 0.5,
    signal_weight: float = 1.6,
) -> Path:
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=loc, scale=scale, size=(len(gene_names), len(sample_ids)))
    for i, g in enumerate(gene_names):
        if g in signal_genes:
            data[i, :] += signal_by_sample * signal_weight
    df = pd.DataFrame(np.round(data, 5), index=gene_names, columns=sample_ids)
    df.insert(0, "gene", df.index)
    df.to_csv(path, index=False)
    return path


def _make_standard_checklist(all_true: bool = True) -> dict[str, bool]:
    return {k: all_true for k in REQUIRED_REDTEAM_KEYS}


def _make_formal_bundle_v030(
    run_dir: Path,
    *,
    run_id: str = "val_v030_01",
    figure_id: str = "fig_main",
    relative_input_path: bool = False,
) -> dict[str, Any]:
    """构造用于 formal 门禁反例验证的干净上游 run_meta.json 与多行底表。"""
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    inputs_dir = run_dir / "inputs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)

    inp = inputs_dir / "expr.csv"
    inp.write_text("gene,S1,S2\nSIG01,6.2,7.4\nSIG02,5.8,7.1\n", encoding="utf-8")
    inp_sha = _sha256_file(inp)

    res_csv = tables_dir / "validation_results.csv"
    pd.DataFrame(
        [
            {
                "endpoint": "OSDI",
                "model": "multivariate",
                "n_patients": 64,
                "beta": 1.48,
                "ci_lower": 0.85,
                "ci_upper": 2.11,
                "raw_p": 0.0008,
                "bh_fdr": 0.0032,
                "hc3_valid": True,
                "cox_converged": True,
                "converged": True,
                "used_l2_fallback": False,
                "penalizer_used": 0.0,
            },
            {
                "endpoint": "OSDI_HC3_FAIL",
                "model": "multivariate",
                "n_patients": 64,
                "beta": 1.52,
                "ci_lower": 0.88,
                "ci_upper": 2.16,
                "raw_p": 0.0005,
                "bh_fdr": 0.0020,
                "hc3_valid": False,
                "cox_converged": True,
                "converged": True,
                "used_l2_fallback": False,
                "penalizer_used": 0.0,
            },
            {
                "endpoint": "OS_COX_FAIL",
                "model": "multivariate",
                "n_patients": 64,
                "beta": 1.95,
                "ci_lower": 1.25,
                "ci_upper": 2.90,
                "raw_p": 0.0009,
                "bh_fdr": 0.0036,
                "hc3_valid": True,
                "cox_converged": False,
                "converged": True,
                "used_l2_fallback": False,
                "penalizer_used": 0.0,
            },
        ]
    ).to_csv(res_csv, index=False)

    plot_source = tables_dir / "plot_source.csv"
    pd.DataFrame({"group": ["High", "Low"], "score": [1.5, -0.4]}).to_csv(plot_source, index=False)

    png_path = figures_dir / "01_main.png"
    Image.new("RGB", (900, 600), color=(45, 110, 180)).save(png_path, format="PNG", dpi=(300, 300))
    svg_path = figures_dir / "01_main.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="600">'
        '<rect width="900" height="600" fill="rgb(45,110,180)"/></svg>\n',
        encoding="utf-8",
    )

    run_meta = {
        "schema_version": "1.0",
        "tool": "validation.py",
        "run_id": run_id,
        "seed": 42,
        "parameters": {"endpoint_type": "continuous"},
        "input_files": [
            {
                "role": "matrix",
                "path": "inputs/expr.csv" if relative_input_path else str(inp),
                "sha256": inp_sha,
                "size_bytes": inp.stat().st_size,
            }
        ],
        "tables": ["tables/validation_results.csv", "tables/plot_source.csv"],
        "figures": [
            {
                "id": figure_id,
                "png": "figures/01_main.png",
                "svg": "figures/01_main.svg",
                "png_sha256": _sha256_file(png_path),
                "svg_sha256": _sha256_file(svg_path),
                "audit": {
                    "source_data": "tables/plot_source.csv",
                    "source_is_private": False,
                    "clipped_significant_points": 0,
                    "plotted_color_categories": ["High", "Low"],
                    "legend_color_categories": ["High", "Low"],
                    "x_axis_units": ["beta"],
                    "omitted_opposing_members": 0,
                },
            }
        ],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "run_id": run_id,
        "figure_id": figure_id,
        "meta_path": meta_path,
        "res_csv": res_csv,
        "png_path": png_path,
        "table_hashes": {
            f"{run_id}:tables/validation_results.csv": _sha256_file(res_csv),
            f"{run_id}:tables/plot_source.csv": _sha256_file(plot_source),
        },
    }


def _read_pyproject_version() -> str | None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "缺少 pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]
        except ModuleNotFoundError:
            tomllib = None
    if tomllib is not None:
        return tomllib.loads(text).get("project", {}).get("version")
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project:
            m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', stripped)
            if m:
                return m.group(1)
    return None


# ===========================================================================
# Test 01：真实上下游端到端贯通闭环 + 审后篡改底表拦截（§3.1 / §3.3 / §7.1–2）
# ===========================================================================


def test_01_e2e_validation_draft_redteam_formal_and_post_review_tamper(
    tmp_path: Path,
) -> None:
    """真实跑通 validation.py -> plotting --mode draft -> 红队审计 -> plotting --mode formal，随后改底表 1 个数字触发 20 / REDTEAM_HASH_MISMATCH。"""
    n = 56
    rng = np.random.default_rng(3001)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = np.linspace(-1.8, 1.8, n) + rng.normal(0.0, 0.25, size=n)
    age = np.round(rng.uniform(30, 72, size=n), 1)
    osdi = np.round(25.0 + 7.5 * signal + 0.06 * age + rng.normal(0, 1.0, size=n), 3)

    mat_csv = _make_bulk_matrix(
        tmp_path / "e2e_mat.csv",
        samples,
        sig_genes + bg_genes,
        signal,
        set(sig_genes),
        seed=3001,
    )
    meta_csv = tmp_path / "e2e_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "osdi_score": osdi,
            "age": age,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "e2e_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # 1) 真实运行上游 validation.py
    val_out = tmp_path / "val_e2e_run"
    p_val = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(val_out),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "OSDI",
            "--value-col",
            "osdi_score",
            "--covariates",
            "age",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_val.returncode == 0, f"上游 validation.py 失败: stdout={p_val.stdout} stderr={p_val.stderr}"
    _parse_json_stdout(p_val)

    run_meta_path = val_out / "run_meta.json"
    assert run_meta_path.is_file()
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    run_id = run_meta["run_id"]
    first_fig = run_meta["figures"][0]
    fig_id = first_fig["id"]
    fig_png_path = (val_out / first_fig["png"]).resolve()
    expected_png_sha = _sha256_file(fig_png_path)
    res_csv_path = _resolve_table(val_out, "validation_results.csv", "03_validation_results.csv")
    expected_res_sha = _sha256_file(res_csv_path)

    # 2) 运行 plotting.py report --mode draft，自动产出草稿报告与 draft_review_manifest.json
    draft_spec = {
        "project_title": "端到端真实贯通测试报告",
        "research_question": "检验特征评分是否与 OSDI 严重度独立正相关",
        "verdict": "confirmed",
        "verdict_summary": "多因素连续回归校正年龄后评分与 OSDI 独立正相关。",
        "confirmed_findings": [
            {
                "title": "OSDI 多因素独立正相关",
                "text": "评分升高与 OSDI 严重度正相关，详见底表锁定事实卡。",
                "figure_id": fig_id,
            }
        ],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["单中心横断面队列需独立前瞻队列验证。"],
        "wetlab_priorities": ["补充独立眼科临床样本复核。"],
        "figure_notes": {fig_id: "多因素回归效应量与散点分布图。"},
    }
    draft_spec_path = tmp_path / "draft_spec.json"
    draft_spec_path.write_text(json.dumps(draft_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    draft_out = tmp_path / "report_draft_out"
    p_draft = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "draft",
            "--runs",
            str(run_meta_path),
            "--summary-spec",
            str(draft_spec_path),
            "--output-dir",
            str(draft_out),
            "--json",
        ],
    )
    assert p_draft.returncode == 0, f"draft 模式失败: stdout={p_draft.stdout} stderr={p_draft.stderr}"
    _parse_json_stdout(p_draft)

    draft_md = (draft_out / "report.md").read_text(encoding="utf-8")
    draft_html = (draft_out / "report.html").read_text(encoding="utf-8")
    assert "草稿" in draft_md[:800] and "红队" in draft_md[:800], (
        f"draft 模式 report.md 页头须显式标注草稿模式待独立红队审稿: {draft_md[:400]!r}"
    )
    assert "草稿" in draft_html and "红队" in draft_html

    manifest_path = draft_out / "draft_review_manifest.json"
    assert manifest_path.is_file(), "draft 模式必须产出 draft_review_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 核验 manifest 必需核心字段
    recommended_bindings = manifest.get("fact_bindings")
    assert isinstance(recommended_bindings, list) and len(recommended_bindings) >= 1, (
        f"draft_review_manifest.json 须自动生成非空推荐 fact_bindings 草稿: {manifest}"
    )
    table_hashes = manifest.get("table_hashes")
    assert isinstance(table_hashes, dict) and expected_res_sha in set(table_hashes.values()), (
        f"draft_review_manifest.json.table_hashes 须包含上游真实底表 SHA-256 ({expected_res_sha}): {table_hashes}"
    )
    figure_hashes = manifest.get("figure_hashes")
    assert isinstance(figure_hashes, dict) and expected_png_sha in set(figure_hashes.values()), (
        f"draft_review_manifest.json.figure_hashes 须包含上游真实 PNG SHA-256 ({expected_png_sha}): {figure_hashes}"
    )
    draft_summary_sha = manifest.get("draft_summary_sha256")
    assert isinstance(draft_summary_sha, str) and re.fullmatch(r"[0-9a-f]{64}", draft_summary_sha), (
        f"draft_review_manifest.json 缺少合法 64 位 draft_summary_sha256: {draft_summary_sha!r}"
    )

    checklist_template = (
        manifest.get("redteam_checklist_template")
        or manifest.get("checklist_template")
        or manifest.get("checklist")
    )
    assert isinstance(checklist_template, dict), (
        f"draft_review_manifest.json 须提供 10 项标准红队清单模板: {list(manifest.keys())}"
    )
    assert set(REQUIRED_REDTEAM_KEYS).issubset(set(checklist_template.keys())), (
        f"红队清单模板缺少规范键名: 缺失={set(REQUIRED_REDTEAM_KEYS) - set(checklist_template.keys())}"
    )

    # 3) 基于 manifest 自动草稿与真实底表哈希构造正式 spec + 10 项红队 JSON，执行 --mode formal
    chosen_binding = None
    for b in recommended_bindings:
        if isinstance(b, dict) and "multivariate" in json.dumps(b, ensure_ascii=False).lower():
            chosen_binding = dict(b)
            break
    if chosen_binding is None:
        chosen_binding = dict(recommended_bindings[0])
    chosen_binding.setdefault("binding_id", "fb_e2e_confirmed_0")
    chosen_binding["finding_index"] = 0
    chosen_binding["finding_category"] = "confirmed"
    chosen_binding["claimed_significant"] = True
    chosen_binding["claimed_direction"] = "positive"

    formal_spec = dict(draft_spec)
    formal_spec["fact_bindings"] = [chosen_binding]
    formal_spec_path = tmp_path / "formal_spec.json"
    formal_spec_path.write_text(
        json.dumps(formal_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    redteam_payload = {
        "schema_version": "1.0",
        "reviewer_isolated": True,
        "status": "PASS",
        "p0_open_count": 0,
        "reviewed_runs": [run_id],
        "reviewed_table_hashes": table_hashes,
        "checklist": _make_standard_checklist(True),
    }
    redteam_path = tmp_path / "e2e_redteam.json"
    redteam_path.write_text(
        json.dumps(redteam_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    formal_out = tmp_path / "report_formal_out"
    p_formal = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(redteam_path),
            "--runs",
            str(run_meta_path),
            "--summary-spec",
            str(formal_spec_path),
            "--output-dir",
            str(formal_out),
            "--json",
        ],
    )
    assert p_formal.returncode == 0, (
        f"端到端 formal 签发失败: stdout={p_formal.stdout} stderr={p_formal.stderr}"
    )
    _parse_json_stdout(p_formal)

    formal_summary = json.loads((formal_out / "report_agent_summary.json").read_text("utf-8"))
    assert formal_summary.get("delivery_mode") == "formal"

    formal_md = (formal_out / "report.md").read_text(encoding="utf-8")
    formal_html = (formal_out / "report.html").read_text(encoding="utf-8")
    res_df = pd.read_csv(res_csv_path)
    model_col = _find_col(res_df, ("model", "analysis_type"))
    mv_row = res_df[res_df[model_col].astype(str).str.contains("multivariate", case=False)].iloc[0]
    effect_col = chosen_binding["effect_col"]
    effect_str_2dp = f"{float(mv_row[effect_col]):.2f}"
    assert effect_str_2dp in formal_md and effect_str_2dp in formal_html, (
        f"formal 报告事实卡须渲染底表真实效应量 ({effect_str_2dp})"
    )

    html_imgs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', formal_html, re.I)
    assert html_imgs and all(s.startswith("data:image/png;base64,") for s in html_imgs)
    decoded_shas = {
        hashlib.sha256(base64.b64decode(s.split(",", 1)[1], validate=True)).hexdigest()
        for s in html_imgs
    }
    assert expected_png_sha in decoded_shas, "formal HTML 内嵌 Base64 图须与上游真实 PNG 字节一致"

    # 4) 审后篡改底表 CSV 中 1 个数字，再次跑 --mode formal -> 20 / REDTEAM_HASH_MISMATCH 且零脏文件
    orig_csv_text = res_csv_path.read_text(encoding="utf-8")
    lines = orig_csv_text.splitlines()
    assert len(lines) >= 2
    # 替换数据行中首个数字字符，确保合法 CSV 且哈希必然改变
    tampered_line = re.sub(
        r"\d",
        lambda m: "9" if m.group(0) != "9" else "8",
        lines[1],
        count=1,
    )
    assert tampered_line != lines[1]
    lines[1] = tampered_line
    res_csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tamper_out = tmp_path / "report_tamper_out"
    p_tamper = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(redteam_path),
            "--runs",
            str(run_meta_path),
            "--summary-spec",
            str(formal_spec_path),
            "--output-dir",
            str(tamper_out),
            "--json",
        ],
    )
    _assert_two_part_error(p_tamper, 20, "REDTEAM_HASH_MISMATCH")
    assert not (tamper_out / "report.md").exists(), "哈希不匹配拦截后不得产出脏 report.md"
    assert not (tamper_out / "report.html").exists(), "哈希不匹配拦截后不得产出脏 report.html"


# ===========================================================================
# Test 02：formal 门禁强化 4 项反例 + 相对输入路径解析（§3.3 / §7.3）
# ===========================================================================


def test_02_plotting_formal_blocks_fake_checklist_unbound_confirmed_raw_p_and_invalid_model(
    tmp_path: Path,
) -> None:
    """§3.3：10 个凑数键名、未绑定 confirmed、raw_p 冒充 FDR、hc3_valid=False/cox_converged=False 强称 confirmed 均返回 20；相对输入路径正常解析。"""
    bundle = _make_formal_bundle_v030(tmp_path / "run_gate_v030", relative_input_path=True)
    run_id = bundle["run_id"]
    fig_id = bundle["figure_id"]

    valid_redteam_path = tmp_path / "rt_valid.json"
    valid_redteam_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "reviewer_isolated": True,
                "status": "PASS",
                "p0_open_count": 0,
                "reviewed_runs": [run_id],
                "reviewed_table_hashes": bundle["table_hashes"],
                "checklist": _make_standard_checklist(True),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    def _base_spec() -> dict[str, Any]:
        return {
            "project_title": "Formal 门禁强化反例验证",
            "research_question": "检验 4 类 P0 漏洞是否全部硬拦截",
            "verdict": "confirmed",
            "verdict_summary": "主终点显著。",
            "confirmed_findings": [
                {"title": "发现一", "text": "OSDI 显著正相关。", "figure_id": fig_id}
            ],
            "exploratory_clues": [],
            "negative_results": [],
            "limitations_and_confounders": ["单中心局限。"],
            "wetlab_priorities": ["独立复核。"],
            "figure_notes": {fig_id: "森林图。"},
            "fact_bindings": [
                {
                    "binding_id": "fb_0",
                    "finding_index": 0,
                    "finding_category": "confirmed",
                    "run_id": run_id,
                    "table": "tables/validation_results.csv",
                    "row_filter": {"endpoint": "OSDI", "model": "multivariate"},
                    "effect_col": "beta",
                    "fdr_col": "bh_fdr",
                    "ci_lower_col": "ci_lower",
                    "ci_upper_col": "ci_upper",
                    "claimed_significant": True,
                    "claimed_direction": "positive",
                }
            ],
        }

    # 先确认基线（含相对 input_files[*].path）正常通过 formal
    base_spec_path = tmp_path / "spec_rel_ok.json"
    base_spec_path.write_text(json.dumps(_base_spec(), ensure_ascii=False, indent=2), encoding="utf-8")
    p_rel_ok = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(valid_redteam_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(base_spec_path),
            "--output-dir",
            str(tmp_path / "out_rel_ok"),
            "--json",
        ],
    )
    assert p_rel_ok.returncode == 0, f"相对输入路径合法 formal 应放行: {p_rel_ok.stdout} {p_rel_ok.stderr}"

    # ① 红队 10 个任意非规范键名凑数 -> 20 / REDTEAM_REVIEW_FAILED
    fake_rt_path = tmp_path / "rt_fake_keys.json"
    fake_rt_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "reviewer_isolated": True,
                "status": "PASS",
                "p0_open_count": 0,
                "reviewed_runs": [run_id],
                "reviewed_table_hashes": bundle["table_hashes"],
                "checklist": {f"arbitrary_fake_check_{i:02d}": True for i in range(1, 11)},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_fake_rt = tmp_path / "out_fake_rt"
    p_fake_rt = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(fake_rt_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(base_spec_path),
            "--output-dir",
            str(out_fake_rt),
            "--json",
        ],
    )
    _assert_two_part_error(p_fake_rt, 20, "REDTEAM_REVIEW_FAILED")
    assert not (out_fake_rt / "report.html").exists()

    # ② confirmed_findings 含 2 条发现，但 fact_bindings 仅绑定 1 条 -> 20 / CONFIRMED_FINDING_UNBOUND
    spec_unbound = _base_spec()
    spec_unbound["confirmed_findings"].append(
        {"title": "未绑定搭便车发现", "text": "第二条声称确证但无底表绑定的发现。", "figure_id": fig_id}
    )
    spec_unbound_path = tmp_path / "spec_unbound.json"
    spec_unbound_path.write_text(
        json.dumps(spec_unbound, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_unbound = tmp_path / "out_unbound"
    p_unbound = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(valid_redteam_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_unbound_path),
            "--output-dir",
            str(out_unbound),
            "--json",
        ],
    )
    _assert_two_part_error(p_unbound, 20, "CONFIRMED_FINDING_UNBOUND")
    assert not (out_unbound / "report.html").exists()

    # ③ fdr_col 填 raw_p 冒充校正 FDR -> 20 / FACT_BINDING_FDR_INVALID_COL
    spec_raw_p = _base_spec()
    spec_raw_p["fact_bindings"][0]["fdr_col"] = "raw_p"
    spec_raw_p_path = tmp_path / "spec_raw_p.json"
    spec_raw_p_path.write_text(
        json.dumps(spec_raw_p, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_raw_p = tmp_path / "out_raw_p"
    p_raw_p = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(valid_redteam_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_raw_p_path),
            "--output-dir",
            str(out_raw_p),
            "--json",
        ],
    )
    _assert_two_part_error(p_raw_p, 20, "FACT_BINDING_FDR_INVALID_COL")
    assert not (out_raw_p / "report.html").exists()

    # ④-a 绑定 hc3_valid=False 行强称 confirmed -> 20 / MODEL_VALIDITY_FAILED
    spec_bad_hc3 = _base_spec()
    spec_bad_hc3["fact_bindings"][0]["row_filter"] = {
        "endpoint": "OSDI_HC3_FAIL",
        "model": "multivariate",
    }
    spec_bad_hc3_path = tmp_path / "spec_bad_hc3.json"
    spec_bad_hc3_path.write_text(
        json.dumps(spec_bad_hc3, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_bad_hc3 = tmp_path / "out_bad_hc3"
    p_bad_hc3 = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(valid_redteam_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_bad_hc3_path),
            "--output-dir",
            str(out_bad_hc3),
            "--json",
        ],
    )
    _assert_two_part_error(p_bad_hc3, 20, "MODEL_VALIDITY_FAILED")
    assert not (out_bad_hc3 / "report.html").exists()

    # ④-b 绑定 cox_converged=False 行强称 confirmed -> 20 / MODEL_VALIDITY_FAILED
    spec_bad_cox = _base_spec()
    spec_bad_cox["fact_bindings"][0]["row_filter"] = {
        "endpoint": "OS_COX_FAIL",
        "model": "multivariate",
    }
    spec_bad_cox_path = tmp_path / "spec_bad_cox.json"
    spec_bad_cox_path.write_text(
        json.dumps(spec_bad_cox, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_bad_cox = tmp_path / "out_bad_cox"
    p_bad_cox = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(valid_redteam_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_bad_cox_path),
            "--output-dir",
            str(out_bad_cox),
            "--json",
        ],
    )
    _assert_two_part_error(p_bad_cox, 20, "MODEL_VALIDITY_FAILED")
    assert not (out_bad_cox / "report.html").exists()


# ===========================================================================
# Test 03：合法证据不足放行 formal & compat+confirmed 诚实文案（§3.2 / §3.3 / §7.4–5）
# ===========================================================================


def test_03_plotting_formal_allows_inconclusive_no_binding_and_compat_confirmed_honest_text(
    tmp_path: Path,
) -> None:
    """§3.2 & §3.3：inconclusive + insufficient_evidence_no_testable_binding=True 放行 formal；compat+confirmed 严禁宣称通过完整证据链核验。"""
    bundle = _make_formal_bundle_v030(tmp_path / "run_inconc_compat")
    run_id = bundle["run_id"]
    fig_id = bundle["figure_id"]

    rt_path = tmp_path / "rt_ok.json"
    rt_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "reviewer_isolated": True,
                "status": "PASS",
                "p0_open_count": 0,
                "reviewed_runs": [run_id],
                "reviewed_table_hashes": bundle["table_hashes"],
                "checklist": _make_standard_checklist(True),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # (a) 合法证据不足报告放行 formal
    inconc_spec = {
        "project_title": "现有公开队列不足以检验原假说（证据不足正式报告）",
        "research_question": "检验候选通路是否与干眼纵向进展相关",
        "verdict": "inconclusive",
        "verdict_summary": "现有公开数据缺乏符合纳排标准的独立验证队列，判定为证据不足，建议补充合格队列后再测。",
        "insufficient_evidence_no_testable_binding": True,
        "confirmed_findings": [],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["可评估独立患者数不足，无法执行统计检验。"],
        "wetlab_priorities": ["优先收集具备随访结局的独立临床队列。"],
        "figure_notes": {fig_id: "队列质控汇总示意。"},
        "fact_bindings": [],
    }
    inconc_spec_path = tmp_path / "inconc_spec.json"
    inconc_spec_path.write_text(
        json.dumps(inconc_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_inconc = tmp_path / "out_formal_inconc"
    p_inconc = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(rt_path),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(inconc_spec_path),
            "--output-dir",
            str(out_inconc),
            "--json",
        ],
    )
    assert p_inconc.returncode == 0, (
        f"合法证据不足报告应通过 formal 签发: stdout={p_inconc.stdout} stderr={p_inconc.stderr}"
    )
    _parse_json_stdout(p_inconc)
    inconc_summary = json.loads((out_inconc / "report_agent_summary.json").read_text("utf-8"))
    assert inconc_summary.get("delivery_mode") == "formal"
    assert (out_inconc / "report.md").is_file() and (out_inconc / "report.html").is_file()

    # (b) compat + verdict="confirmed" 诚实文案
    compat_spec = {
        "project_title": "兼容模式 Confirmed 诚实文案测试",
        "research_question": "检验兼容模式是否禁止冒充通过完整证据链核验",
        "verdict": "confirmed",
        "verdict_summary": "主终点显著。",
        "confirmed_findings": [{"title": "OSDI 正相关", "text": "显著正相关。", "figure_id": fig_id}],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["测试用局限。"],
        "wetlab_priorities": ["独立复核。"],
        "figure_notes": {fig_id: "示意图。"},
    }
    compat_spec_path = tmp_path / "compat_confirmed_spec.json"
    compat_spec_path.write_text(
        json.dumps(compat_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_compat = tmp_path / "out_compat_confirmed"
    p_compat = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "compat",
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(compat_spec_path),
            "--output-dir",
            str(out_compat),
            "--json",
        ],
    )
    assert p_compat.returncode == 0, f"compat+confirmed 失败: {p_compat.stdout} {p_compat.stderr}"
    compat_md = (out_compat / "report.md").read_text(encoding="utf-8")
    compat_html = (out_compat / "report.html").read_text(encoding="utf-8")
    forbidden_claim = "已通过完整底表/图表证据链核验"
    assert forbidden_claim not in compat_md, f"compat+confirmed 的 report.md 严禁出现 {forbidden_claim!r}"
    assert forbidden_claim not in compat_html, f"compat+confirmed 的 report.html 严禁出现 {forbidden_claim!r}"
    assert "兼容模式" in compat_md and ("尚未完成" in compat_md or "未完成" in compat_md or "未经过" in compat_md)


# ===========================================================================
# Test 04–06：singlecell.py 三项防污染（§4 / §7.6）
# ===========================================================================


def test_04_singlecell_single_patient_blocked_and_signature_scope_marked(
    tmp_path: Path,
) -> None:
    """§4.1：过滤后仅剩 1 位可评估患者时，严禁降到 1 例产出特征；全部 selected=False，signature_status=='insufficient_patients_lt2' 且 signature_scope=='cell_identity_marker'。"""
    rng = np.random.default_rng(3004)
    genes = ["COL1A1", "DCN", "LUM", "CD3D", "CD3E", "MT-CO1"] + [f"G{i:02d}" for i in range(1, 25)]
    gene_idx = {g: i for i, g in enumerate(genes)}
    features = [(f"ENSG{i:011d}", g, "Gene Expression") for i, g in enumerate(genes, 1)]

    # P1 有 20 个 Fibroblast（达标），P2 仅含 T_cell（0 个 Fibroblast），过滤后目标细胞类型可评估患者仅 1 位
    manifest_rows = []
    meta_rows = []
    for pid, sid, n_fib, n_t in (("P1", "S1", 20, 16), ("P2", "S2", 0, 26)):
        total = n_fib + n_t
        mat = rng.poisson(lam=2.0, size=(len(genes), total)).astype(np.int32)
        for g in genes[6:16]:
            mat[gene_idx[g], :] = rng.poisson(lam=12, size=total)
        if n_fib > 0:
            mat[gene_idx["COL1A1"], :n_fib] = rng.poisson(lam=60, size=n_fib)
            mat[gene_idx["DCN"], :n_fib] = rng.poisson(lam=55, size=n_fib)
            mat[gene_idx["LUM"], :n_fib] = rng.poisson(lam=50, size=n_fib)
            mat[gene_idx["CD3D"], :n_fib] = 0
            mat[gene_idx["CD3E"], :n_fib] = 0
        mat[gene_idx["CD3D"], n_fib:] = rng.poisson(lam=58, size=n_t)
        mat[gene_idx["CD3E"], n_fib:] = rng.poisson(lam=52, size=n_t)
        mat[gene_idx["COL1A1"], n_fib:] = 0
        barcodes = [f"{sid}_C{c:04d}-1" for c in range(total)]
        m_dir = _write_10x_dir(tmp_path / "sc_lt2" / sid, mat, features, barcodes)
        manifest_rows.append(
            {"matrix_id": f"M_{sid}", "matrix_path": str(m_dir), "patient_id": pid, "sample_ids": sid}
        )
        meta_rows.append({"patient_id": pid, "sample_id": sid})

    manifest_csv = tmp_path / "sc_lt2" / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    meta_csv = tmp_path / "sc_lt2" / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    markers_json = tmp_path / "sc_lt2" / "markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN", "LUM"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_sc_lt2"
    proc = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out_dir),
            "--markers-file",
            str(markers_json),
            "--target-celltype",
            "Fibroblast",
            "--patient-col",
            "patient_id",
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"单患者过滤场景不应崩溃: stdout={proc.stdout} stderr={proc.stderr}"
    _parse_json_stdout(proc)

    summary = json.loads((out_dir / "scrna_agent_summary.json").read_text(encoding="utf-8"))
    sig_meta = summary.get("signature") if isinstance(summary.get("signature"), dict) else {}
    sig_status = summary.get("signature_status") or sig_meta.get("signature_status")
    sig_scope = summary.get("signature_scope") or sig_meta.get("signature_scope")
    assert sig_status == "insufficient_patients_lt2", (
        f"仅 1 位可评估患者时 signature_status 必须为 'insufficient_patients_lt2'，实际: {summary}"
    )
    assert sig_scope == "cell_identity_marker", (
        f"摘要必须显式标注 signature_scope=='cell_identity_marker'，实际: {summary}"
    )

    sig_table = _resolve_table(
        out_dir,
        "signature_genes.csv",
        "target_signature.csv",
        "02_signature_genes.csv",
        "consistent_signature.csv",
    )
    sig_df = pd.read_csv(sig_table)
    sel_col = _find_col(sig_df, ("selected", "is_selected"))
    assert sig_df.empty or all(_is_falsy(v) for v in sig_df[sel_col]), (
        f"仅 1 位可评估患者时所有基因 selected 必须为 False，实际选中数={sig_df[sel_col].sum()}"
    )
    if not sig_df.empty:
        if "signature_status" in sig_df.columns:
            assert (sig_df["signature_status"].astype(str) == "insufficient_patients_lt2").all()
        if "signature_scope" in sig_df.columns:
            assert (sig_df["signature_scope"].astype(str) == "cell_identity_marker").all()


def test_05_singlecell_10x_filters_non_gene_expression_features(tmp_path: Path) -> None:
    """§4.3：10x features.tsv.gz 混入 Antibody Capture 与 CRISPR 行时自动仅保留 Gene Expression 并记录过滤计数。"""
    rng = np.random.default_rng(3005)
    rna_genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + [f"RNA{i:02d}" for i in range(1, 21)]
    adt_features = ["ADT_CD3", "ADT_CD19", "ADT_CD45", "ADT_EPCAM"]
    crispr_features = ["CRISPR_G1", "CRISPR_G2"]
    all_names = rna_genes + adt_features + crispr_features
    features = (
        [(f"ENSG{i:011d}", g, "Gene Expression") for i, g in enumerate(rna_genes, 1)]
        + [(f"AB_{i:04d}", g, "Antibody Capture") for i, g in enumerate(adt_features, 1)]
        + [(f"CR_{i:04d}", g, "CRISPR Guide Capture") for i, g in enumerate(crispr_features, 1)]
    )
    name_idx = {n: i for i, n in enumerate(all_names)}

    manifest_rows = []
    meta_rows = []
    for idx, (pid, grp, batch) in enumerate(
        [
            ("P1", "control", "B1"),
            ("P2", "control", "B2"),
            ("P3", "control", "B1"),
            ("P4", "case", "B2"),
            ("P5", "case", "B1"),
            ("P6", "case", "B2"),
        ],
        1,
    ):
        sid = f"S{idx}"
        n_fib, n_t = 18, 12
        total = n_fib + n_t
        mat = rng.poisson(lam=2.0, size=(len(all_names), total)).astype(np.int32)
        for g in rna_genes[5:15]:
            mat[name_idx[g], :] = rng.poisson(lam=14, size=total)
        mat[name_idx["COL1A1"], :n_fib] = rng.poisson(lam=55, size=n_fib)
        mat[name_idx["DCN"], :n_fib] = rng.poisson(lam=48, size=n_fib)
        mat[name_idx["CD3D"], :n_fib] = 0
        mat[name_idx["CD3E"], :n_fib] = 0
        mat[name_idx["CD3D"], n_fib:] = rng.poisson(lam=55, size=n_t)
        mat[name_idx["CD3E"], n_fib:] = rng.poisson(lam=50, size=n_t)
        mat[name_idx["COL1A1"], n_fib:] = 0
        # 给非 RNA 特征注入高计数强差异，若未过滤必定污染下游底表
        for g in adt_features + crispr_features:
            lam = 180 if grp == "case" else 5
            mat[name_idx[g], :] = rng.poisson(lam=lam, size=total)
        barcodes = [f"{sid}_C{c:04d}-1" for c in range(total)]
        m_dir = _write_10x_dir(tmp_path / "sc_adt" / sid, mat, features, barcodes)
        manifest_rows.append(
            {
                "matrix_id": f"M_{sid}",
                "matrix_path": str(m_dir),
                "patient_id": pid,
                "sample_ids": sid,
                "group": grp,
                "batch": batch,
            }
        )
        meta_rows.append({"patient_id": pid, "sample_id": sid, "group": grp, "batch": batch})

    manifest_csv = tmp_path / "sc_adt" / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    meta_csv = tmp_path / "sc_adt" / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    markers_json = tmp_path / "sc_adt" / "markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_sc_adt"
    proc = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out_dir),
            "--markers-file",
            str(markers_json),
            "--target-celltype",
            "Fibroblast",
            "--group-col",
            "group",
            "--control-group",
            "control",
            "--case-group",
            "case",
            "--patient-col",
            "patient_id",
            "--batch-col",
            "batch",
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"10x 非基因表达特征过滤失败: stdout={proc.stdout} stderr={proc.stderr}"
    _parse_json_stdout(proc)

    summary = json.loads((out_dir / "scrna_agent_summary.json").read_text(encoding="utf-8"))
    dedup_meta = (
        summary.get("dedup_and_attrition")
        if isinstance(summary.get("dedup_and_attrition"), dict)
        else {}
    )
    filtered_count = (
        summary.get("non_gene_expression_features_filtered")
        if "non_gene_expression_features_filtered" in summary
        else dedup_meta.get("non_gene_expression_features_filtered")
    )
    assert isinstance(filtered_count, int) and filtered_count >= 6, (
        f"摘要必须记录 non_gene_expression_features_filtered >= 6，实际: {summary}"
    )

    de_df = pd.read_csv(out_dir / "tables" / "pseudobulk_de.csv")
    de_genes = set(de_df[_find_col(de_df, ("gene", "symbol", "gene_name", "feature"))].astype(str))
    leaked = de_genes.intersection(set(adt_features + crispr_features))
    assert not leaked, f"非 Gene Expression 特征泄露进了差异分析结果: {leaked}"


def test_06_singlecell_conflicting_matrix_patient_id_and_unmatched_barcodes(
    tmp_path: Path,
) -> None:
    """§4.2：重复矩阵冲突 patient_id 返回 20 (CONFLICTING_MATRIX_PATIENT_ID)；未匹配条形码禁止合并为 P_UNKNOWN。"""
    rng = np.random.default_rng(3006)
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + [f"G{i:02d}" for i in range(1, 21)]
    features = [(f"ENSG{i:011d}", g, "Gene Expression") for i, g in enumerate(genes, 1)]
    mat = rng.poisson(lam=8, size=(len(genes), 24)).astype(np.int32)
    mat[0, :14] = 55
    mat[1, :14] = 48
    mat[2, 14:] = 55
    mat[3, 14:] = 50
    barcodes = [f"DUP_C{c:04d}-1" for c in range(24)]

    # (a) 两个内容完全相同（同 SHA-256）的矩阵目录在 manifest 中对应不同 patient_id -> 20 / CONFLICTING_MATRIX_PATIENT_ID
    dir_a = _write_10x_dir(tmp_path / "dup_a", mat, features, barcodes)
    dir_b = _write_10x_dir(tmp_path / "dup_b", mat, features, barcodes)
    manifest_dup = tmp_path / "manifest_dup.csv"
    pd.DataFrame(
        [
            {"matrix_id": "M1", "matrix_path": str(dir_a), "patient_id": "P_ALPHA", "sample_ids": "S1"},
            {"matrix_id": "M2", "matrix_path": str(dir_b), "patient_id": "P_BETA", "sample_ids": "S2"},
        ]
    ).to_csv(manifest_dup, index=False)
    meta_dup = tmp_path / "meta_dup.csv"
    pd.DataFrame(
        [
            {"patient_id": "P_ALPHA", "sample_id": "S1"},
            {"patient_id": "P_BETA", "sample_id": "S2"},
        ]
    ).to_csv(meta_dup, index=False)
    markers_json = tmp_path / "markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    p_conflict = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_dup),
            "--metadata",
            str(meta_dup),
            "--output-dir",
            str(tmp_path / "out_conflict"),
            "--markers-file",
            str(markers_json),
            "--target-celltype",
            "Fibroblast",
            "--patient-col",
            "patient_id",
            "--min-cells-per-patient",
            "5",
            "--json",
        ],
    )
    _assert_two_part_error(p_conflict, 20, "CONFLICTING_MATRIX_PATIENT_ID")

    # (b) .h5ad 中混入 12 个无法匹配到 metadata 患者身份的条形码 -> 排除并记录 unmatched_barcode_cells_dropped，禁现 P_UNKNOWN
    n_known_pts = 6
    cells_per_pt = 24
    n_unmatched = 12
    total_cells = n_known_pts * cells_per_pt + n_unmatched
    counts = rng.poisson(lam=4, size=(total_cells, len(genes))).astype(np.int32)
    sample_col_vals: list[str] = []
    for p_i in range(n_known_pts):
        sid = f"S{p_i + 1}"
        start = p_i * cells_per_pt
        counts[start : start + 14, 0] = 55
        counts[start : start + 14, 1] = 48
        counts[start : start + 14, 2:4] = 0
        counts[start + 14 : start + cells_per_pt, 2] = 55
        counts[start + 14 : start + cells_per_pt, 3] = 50
        counts[start + 14 : start + cells_per_pt, 0:2] = 0
        sample_col_vals.extend([sid] * cells_per_pt)
    # 末尾 12 个细胞无匹配 sample_id
    u_start = n_known_pts * cells_per_pt
    counts[u_start:, 0] = 55
    counts[u_start:, 1] = 48
    sample_col_vals.extend(["S_UNMATCHED_ORPHAN"] * n_unmatched)

    obs = pd.DataFrame(
        {"sample_id": sample_col_vals},
        index=[f"BC_{i:04d}" for i in range(total_cells)],
    )
    adata = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=genes))
    h5ad_path = tmp_path / "unmatched_barcodes.h5ad"
    adata.write_h5ad(h5ad_path)

    meta_known = tmp_path / "meta_known.csv"
    pd.DataFrame(
        [
            {"sample_id": f"S{i}", "patient_id": f"P{i}", "group": "control" if i <= 3 else "case"}
            for i in range(1, 7)
        ]
    ).to_csv(meta_known, index=False)

    out_unm = tmp_path / "out_unmatched"
    p_unm = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_path),
            "--metadata",
            str(meta_known),
            "--output-dir",
            str(out_unm),
            "--markers-file",
            str(markers_json),
            "--target-celltype",
            "Fibroblast",
            "--group-col",
            "group",
            "--control-group",
            "control",
            "--case-group",
            "case",
            "--patient-col",
            "patient_id",
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_unm.returncode == 0, f"未匹配条形码剔除场景失败: {p_unm.stdout} {p_unm.stderr}"
    summary_unm = json.loads((out_unm / "scrna_agent_summary.json").read_text(encoding="utf-8"))
    dedup_unm = (
        summary_unm.get("dedup_and_attrition")
        if isinstance(summary_unm.get("dedup_and_attrition"), dict)
        else {}
    )
    dropped_unm = (
        summary_unm.get("unmatched_barcode_cells_dropped")
        if "unmatched_barcode_cells_dropped" in summary_unm
        else dedup_unm.get("unmatched_barcode_cells_dropped")
    )
    assert dropped_unm == n_unmatched, (
        f"摘要须准确记录 unmatched_barcode_cells_dropped == {n_unmatched}，实际: {summary_unm}"
    )
    assert "P_UNKNOWN" not in json.dumps(summary_unm, ensure_ascii=False), (
        f"未匹配条形码严禁并入虚拟患者 P_UNKNOWN: {summary_unm}"
    )


# ===========================================================================
# Test 07–09：validation.py 三项精简代码（Phase B ①②③，§5.1–3 / §7.7）
# ===========================================================================


def test_07_validation_candidate_family_size_and_family_pvalues_bh_fdr(
    tmp_path: Path,
) -> None:
    """§5.1：单检验标 single_test_unadjusted_across_family=True；--candidate-family-size 20 与 --family-pvalues-file 校验 family_n_tests 与 family_bh_fdr（失败项保留在分母）。"""
    n = 48
    rng = np.random.default_rng(3007)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = rng.normal(0.0, 1.0, size=n)
    # 构造中等显著度（raw p 约 0.002–0.02），便于清晰区分 1 项 vs 20 项 BH-FDR
    severity = np.round(15.0 + 1.15 * signal + rng.normal(0.0, 1.8, size=n), 3)

    mat_csv = _make_bulk_matrix(
        tmp_path / "fam_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes), seed=3007
    )
    meta_csv = tmp_path / "fam_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": severity,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "fam_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    common_args = [
        "run",
        "--matrix",
        str(mat_csv),
        "--metadata",
        str(meta_csv),
        "--signature",
        str(sig_json),
        "--endpoint-type",
        "continuous",
        "--endpoint-name",
        "severity",
        "--value-col",
        "severity",
        "--sample-col",
        "sample_id",
        "--patient-col",
        "patient_id",
        "--expression-scale",
        "log2",
        "--seed",
        "42",
        "--json",
    ]

    # (a) 默认单检验（family_n_tests == 1）
    out_single = tmp_path / "out_fam_1"
    p1 = _run_script("validation.py", [*common_args, "--output-dir", str(out_single)])
    assert p1.returncode == 0, f"单检验运行失败: {p1.stdout} {p1.stderr}"
    sum1 = json.loads((out_single / "validation_agent_summary.json").read_text("utf-8"))
    assert sum1.get("single_test_unadjusted_across_family") is True, (
        f"单检验默认须标 single_test_unadjusted_across_family=True，实际: {sum1}"
    )
    df1 = pd.read_csv(_resolve_table(out_single, "validation_results.csv", "03_validation_results.csv"))
    assert "family_n_tests" in df1.columns and "family_bh_fdr" in df1.columns
    row1 = df1.iloc[0]
    p_col = _find_col(df1, ("p_value", "hc3_p_value", "pvalue"))
    raw_p = float(row1[p_col])
    assert 0.0 < raw_p < 0.04, f"测试夹具原始 P={raw_p} 不在预期中等显著区间 (0, 0.04)"
    assert int(row1["family_n_tests"]) == 1
    assert abs(float(row1["family_bh_fdr"]) - raw_p) < 1e-6

    # (b) --candidate-family-size 20
    out_fam20 = tmp_path / "out_fam_20"
    p20 = _run_script(
        "validation.py",
        [*common_args, "--candidate-family-size", "20", "--output-dir", str(out_fam20)],
    )
    assert p20.returncode == 0, f"--candidate-family-size 20 失败: {p20.stdout} {p20.stderr}"
    sum20 = json.loads((out_fam20 / "validation_agent_summary.json").read_text("utf-8"))
    assert not sum20.get("single_test_unadjusted_across_family"), (
        f"family_n_tests=20 时不应标 single_test_unadjusted_across_family=True: {sum20}"
    )
    df20 = pd.read_csv(_resolve_table(out_fam20, "validation_results.csv", "03_validation_results.csv"))
    row20 = df20.iloc[0]
    assert int(row20["family_n_tests"]) == 20
    assert float(row20["family_bh_fdr"]) > raw_p * 5.0, (
        f"按 20 项分母 BH 校正后 family_bh_fdr ({row20['family_bh_fdr']}) 应显著大于原始 P ({raw_p})"
    )

    # (c) --family-pvalues-file（含 1 个失败项空值保留在分母中 vs 不含失败项差分验证）
    fam_with_fail = tmp_path / "family_with_fail.csv"
    fam_with_fail.write_text(
        "test_id,p_value\n"
        "T1,0.18\n"
        "T2,0.29\n"
        "T3,0.44\n"
        "T4,0.61\n"
        "T5,0.78\n"
        "T6,\n",
        encoding="utf-8",
    )
    fam_no_fail = tmp_path / "family_no_fail.csv"
    fam_no_fail.write_text(
        "test_id,p_value\n"
        "T1,0.18\n"
        "T2,0.29\n"
        "T3,0.44\n"
        "T4,0.61\n"
        "T5,0.78\n",
        encoding="utf-8",
    )
    out_with_fail = tmp_path / "out_fam_with_fail"
    out_no_fail = tmp_path / "out_fam_no_fail"
    pf1 = _run_script(
        "validation.py",
        [*common_args, "--family-pvalues-file", str(fam_with_fail), "--output-dir", str(out_with_fail)],
    )
    pf2 = _run_script(
        "validation.py",
        [*common_args, "--family-pvalues-file", str(fam_no_fail), "--output-dir", str(out_no_fail)],
    )
    assert pf1.returncode == 0, f"含失败项 family-pvalues-file 失败: {pf1.stdout} {pf1.stderr}"
    assert pf2.returncode == 0, f"无失败项 family-pvalues-file 失败: {pf2.stdout} {pf2.stderr}"
    r_wf = pd.read_csv(
        _resolve_table(out_with_fail, "validation_results.csv", "03_validation_results.csv")
    ).iloc[0]
    r_nf = pd.read_csv(
        _resolve_table(out_no_fail, "validation_results.csv", "03_validation_results.csv")
    ).iloc[0]
    assert int(r_wf["family_n_tests"]) == int(r_nf["family_n_tests"]) + 1, (
        f"失败项必须保留在 family_n_tests 分母中: 含失败项={r_wf['family_n_tests']} vs 无失败项={r_nf['family_n_tests']}"
    )
    assert float(r_wf["family_bh_fdr"]) > float(r_nf["family_bh_fdr"]), (
        f"保留失败项使分母加 1 后 family_bh_fdr 应严格增大: {r_wf['family_bh_fdr']} vs {r_nf['family_bh_fdr']}"
    )


def test_08_validation_multivariate_cond_number_and_vif_warning_no_auto_drop(
    tmp_path: Path,
) -> None:
    """§5.2：多因素连续与二分类回归均输出 design_cond_number 与主特征 vif；高 VIF (>5) 仅告警严禁自动删变量。"""
    # n=90 使二分类少数类 >= 35（当前种子下 44 例），3 个预测变量满足 EPV >= 10 门禁
    n = 90
    rng = np.random.default_rng(3008)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = rng.normal(0.0, 1.0, size=n)
    # 构造与主特征高度相关（r ~ 0.96 -> VIF > 10）但满秩的协变量 collin_cov
    collin_cov = signal + rng.normal(0.0, 0.25, size=n)
    age = np.round(rng.uniform(35, 75, size=n), 1)
    severity = np.round(20.0 + 3.0 * signal + 0.5 * collin_cov + 0.05 * age + rng.normal(0, 0.9, n), 3)
    prob = 1.0 / (1.0 + np.exp(-(1.2 * signal + 0.3 * collin_cov)))
    outcome = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)

    # 令所有特征基因无噪声贴近 signal，确保 signature_score 与 collin_cov 的 VIF 明确 > 5
    mat = np.zeros((len(sig_genes) + len(bg_genes), n), dtype=float)
    for i in range(len(sig_genes)):
        mat[i, :] = 6.0 + signal + rng.normal(0.0, 0.05, size=n)
    mat[len(sig_genes) :, :] = rng.normal(loc=6.0, scale=0.6, size=(len(bg_genes), n))
    mat_df = pd.DataFrame(np.round(mat, 5), index=sig_genes + bg_genes, columns=samples)
    mat_df.insert(0, "gene", mat_df.index)
    mat_csv = tmp_path / "vif_mat.csv"
    mat_df.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "vif_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": severity,
            "outcome": outcome,
            "collin_cov": np.round(collin_cov, 5),
            "age": age,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "vif_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (a) 连续多因素回归
    out_cont = tmp_path / "out_vif_cont"
    p_cont = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_cont),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity",
            "--value-col",
            "severity",
            "--covariates",
            "collin_cov,age",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_cont.returncode == 0, f"连续高 VIF 回归失败: {p_cont.stdout} {p_cont.stderr}"
    df_cont = pd.read_csv(_resolve_table(out_cont, "validation_results.csv", "03_validation_results.csv"))
    assert "design_cond_number" in df_cont.columns and "vif" in df_cont.columns
    model_col = _find_col(df_cont, ("model", "analysis_type"))
    uni_c = df_cont[df_cont[model_col].astype(str).str.contains("univariate", case=False)].iloc[0]
    mv_c = df_cont[df_cont[model_col].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert abs(float(uni_c["vif"]) - 1.0) < 1e-6, f"单特征模型 vif 应为 1.0，实际: {uni_c['vif']}"
    assert float(mv_c["vif"]) > 5.0, f"高共线协变量下主特征 vif 必须 > 5.0，实际: {mv_c['vif']}"
    assert float(mv_c["design_cond_number"]) > 1.0 and np.isfinite(float(mv_c["design_cond_number"]))
    # 不得自动删除协变量：截距 + score + collin_cov + age -> design_rank == 4
    if "design_rank" in df_cont.columns:
        assert int(mv_c["design_rank"]) == 4, (
            f"高 VIF 仅告警不得自动删变量，design_rank 应保持为 4，实际为 {mv_c['design_rank']}"
        )
    sum_cont = json.loads((out_cont / "validation_agent_summary.json").read_text("utf-8"))
    warnings_text = " ".join(str(w) for w in sum_cont.get("warnings", []))
    assert "vif" in warnings_text.lower() or "共线" in warnings_text, (
        f"高 VIF (>5) 必须在 warnings 中写入明确告警: {sum_cont.get('warnings')}"
    )

    # (b) 二分类多因素回归同样输出 design_cond_number 与 vif
    out_bin = tmp_path / "out_vif_bin"
    p_bin = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_bin),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "outcome",
            "--event-col",
            "outcome",
            "--covariates",
            "collin_cov,age",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_bin.returncode == 0, f"二分类高 VIF 回归失败: {p_bin.stdout} {p_bin.stderr}"
    df_bin = pd.read_csv(_resolve_table(out_bin, "validation_results.csv", "03_validation_results.csv"))
    assert "design_cond_number" in df_bin.columns and "vif" in df_bin.columns
    mv_b = df_bin[df_bin[_find_col(df_bin, ("model", "analysis_type"))].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert float(mv_b["vif"]) > 5.0
    assert float(mv_b["design_cond_number"]) > 1.0 and np.isfinite(float(mv_b["design_cond_number"]))


def test_09_validation_member_gene_directions_and_real_opposing_audit(
    tmp_path: Path,
) -> None:
    """§5.3：自动产出 tables/member_gene_directions.csv 覆盖全部匹配成员基因、准确标记 opposes_pathway_direction 并如实审计。"""
    n = 54
    rng = np.random.default_rng(3009)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    pos_genes = [f"POS{i:02d}" for i in range(1, 7)]
    opp_genes = ["OPP01", "OPP02"]
    sig_genes = pos_genes + opp_genes
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]

    signal = np.linspace(-1.8, 1.8, n) + rng.normal(0.0, 0.2, size=n)
    severity = np.round(30.0 + 6.0 * signal + rng.normal(0.0, 0.8, size=n), 3)

    mat = rng.normal(loc=6.0, scale=0.4, size=(len(sig_genes) + len(bg_genes), n))
    for i in range(len(pos_genes)):
        mat[i, :] += 1.6 * signal
    for j in range(len(pos_genes), len(sig_genes)):
        # 2 个显著反向成员基因
        mat[j, :] -= 1.6 * signal
    mat_df = pd.DataFrame(np.round(mat, 5), index=sig_genes + bg_genes, columns=samples)
    mat_df.insert(0, "gene", mat_df.index)
    mat_csv = tmp_path / "member_mat.csv"
    mat_df.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "member_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": severity,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "member_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_members"
    proc = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_dir),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity",
            "--value-col",
            "severity",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"全成员方向分析运行失败: {proc.stdout} {proc.stderr}"
    _parse_json_stdout(proc)

    mem_csv = out_dir / "tables" / "member_gene_directions.csv"
    assert mem_csv.is_file(), "validation.py 必须自动产出 tables/member_gene_directions.csv"
    mem_df = pd.read_csv(mem_csv)
    for req_col in ("gene", "effect", "direction", "p_value", "opposes_pathway_direction", "missing_rate"):
        assert req_col in mem_df.columns, f"member_gene_directions.csv 缺少列 {req_col}"
    assert set(mem_df["gene"].astype(str)) == set(sig_genes), (
        f"member_gene_directions.csv 必须覆盖全部 8 个匹配成员基因，实际: {list(mem_df['gene'])}"
    )

    opposing_set = {
        str(row["gene"])
        for _, row in mem_df.iterrows()
        if _is_truthy(row["opposes_pathway_direction"])
    }
    assert opposing_set == {"OPP01", "OPP02"}, (
        f"应精确识别 OPP01 与 OPP02 为反方向成员，实际: {opposing_set}\n{mem_df}"
    )
    for opp_g in ("OPP01", "OPP02"):
        r = mem_df[mem_df["gene"].astype(str) == opp_g].iloc[0]
        assert float(r["effect"]) < 0 and float(r["p_value"]) < 0.01

    run_meta = json.loads((out_dir / "run_meta.json").read_text("utf-8"))
    assert any("member_gene_directions.csv" in str(t) for t in run_meta.get("tables", [])), (
        f"run_meta.json.tables 须登记 tables/member_gene_directions.csv: {run_meta.get('tables')}"
    )
    figs = run_meta.get("figures", [])
    assert figs
    for fig in figs:
        audit = fig.get("audit", {})
        assert "omitted_opposing_members" in audit and isinstance(audit["omitted_opposing_members"], int)
        assert audit["omitted_opposing_members"] >= 0


# ===========================================================================
# Test 10：validation.py P0-3 / P0-5 / P1 保护项（§5.4–5 / §7.8①）
# ===========================================================================


def test_10_validation_patient_unverified_univariate_vs_multivariate_scale_auto_and_cox_global_ph(
    tmp_path: Path,
) -> None:
    """§5.4–5：无患者列标 patient_identity_unverified；区分 uni/multi 与 apparent_roc_auc；auto>100 标 scale_inferred_log2；Cox ph_global_p<0.05 时 ph_status!='ok'。"""
    n = 60
    rng = np.random.default_rng(3010)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = np.linspace(-1.7, 1.7, n) + rng.normal(0.0, 0.25, size=n)
    age = np.round(rng.uniform(30, 75, size=n), 1)
    y_bin = (signal + rng.normal(0.0, 0.7, size=n) > 0).astype(int)

    # 线性高幅值表达矩阵（最大表达值 > 100），用于验证 --expression-scale auto
    raw_lin = np.exp(5.2 + rng.normal(0.0, 0.35, size=(len(sig_genes) + len(bg_genes), n)))
    for i in range(len(sig_genes)):
        raw_lin[i, :] = np.exp(5.2 + 0.8 * signal + rng.normal(0.0, 0.15, size=n))
    assert float(raw_lin.max()) > 200.0
    mat_lin_df = pd.DataFrame(np.round(raw_lin, 3), index=sig_genes + bg_genes, columns=samples)
    mat_lin_df.insert(0, "gene", mat_lin_df.index)
    mat_lin_csv = tmp_path / "p10_lin_mat.csv"
    mat_lin_df.to_csv(mat_lin_csv, index=False)

    # ① 无患者列元数据 + ② 二分类 + ③ --expression-scale auto
    meta_no_pid = tmp_path / "meta_no_pid.csv"
    pd.DataFrame({"sample_id": samples, "outcome": y_bin, "age": age}).to_csv(meta_no_pid, index=False)
    sig_json = tmp_path / "p10_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_unverified = tmp_path / "out_unverified_bin"
    p_unv = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_lin_csv),
            "--metadata",
            str(meta_no_pid),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_unverified),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "outcome",
            "--covariates",
            "age",
            "--sample-col",
            "sample_id",
            "--expression-scale",
            "auto",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_unv.returncode == 0, f"无患者列+auto 尺度二分类失败: {p_unv.stdout} {p_unv.stderr}"
    sum_unv = json.loads((out_unverified / "validation_agent_summary.json").read_text("utf-8"))
    assert sum_unv.get("patient_identity_unverified") is True, (
        f"无患者列且未传 --assume-one-sample-per-patient 须标 patient_identity_unverified=True: {sum_unv}"
    )
    assert sum_unv.get("scale_inferred_log2") is True, (
        f"--expression-scale auto 触发 >100 推断 log2 须标 scale_inferred_log2=True: {sum_unv}"
    )
    warnings_blob = " ".join(str(w) for w in sum_unv.get("warnings", []))
    assert _has_chinese(warnings_blob) and ("患者" in warnings_blob) and (
        "log2" in warnings_blob.lower() or "尺度" in warnings_blob
    ), f"warnings 须同时含患者唯一性未核实与自动 log2 尺度中文告警: {sum_unv.get('warnings')}"

    # ② 显式区分 univariate_result / multivariate_result 与 primary_result.is_multivariate_adjusted
    assert isinstance(sum_unv.get("univariate_result"), dict) and sum_unv["univariate_result"], (
        f"摘要缺少 univariate_result: {sum_unv}"
    )
    assert isinstance(sum_unv.get("multivariate_result"), dict) and sum_unv["multivariate_result"], (
        f"传协变量时摘要缺少 multivariate_result: {sum_unv}"
    )
    primary = sum_unv.get("primary_result", {})
    assert primary.get("is_multivariate_adjusted") is True, (
        f"含协变量时 primary_result.is_multivariate_adjusted 应为 True: {primary}"
    )

    # 二分类表观 AUC 明确口径（apparent_roc_auc 或 auc_evaluation_scope == 'apparent_in_sample'）
    df_bin = pd.read_csv(
        _resolve_table(out_unverified, "validation_results.csv", "03_validation_results.csv")
    )
    bin_blob = json.dumps(sum_unv, ensure_ascii=False) + " " + " ".join(df_bin.columns)
    assert "apparent_roc_auc" in bin_blob or "apparent_in_sample" in bin_blob, (
        f"二分类结果必须标注 apparent_roc_auc 或 auc_evaluation_scope='apparent_in_sample': cols={list(df_bin.columns)}"
    )

    # 对比：显式传入 --assume-one-sample-per-patient 且不传协变量 -> patient_identity_unverified=False & is_multivariate_adjusted=False
    out_assumed = tmp_path / "out_assumed_uni"
    p_ass = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_lin_csv),
            "--metadata",
            str(meta_no_pid),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_assumed),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "outcome",
            "--sample-col",
            "sample_id",
            "--assume-one-sample-per-patient",
            "--expression-scale",
            "linear",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_ass.returncode == 0, f"显式 assume 单因素二分类失败: {p_ass.stdout} {p_ass.stderr}"
    sum_ass = json.loads((out_assumed / "validation_agent_summary.json").read_text("utf-8"))
    assert sum_ass.get("patient_identity_unverified") is False
    assert sum_ass.get("primary_result", {}).get("is_multivariate_adjusted") is False

    # ④ Cox 全局 PH 违背（ph_global_p < 0.05 时 ph_status != 'ok'）
    n_cox = 160
    rng_c = np.random.default_rng(30102)
    cox_samples = [f"C{i:03d}" for i in range(1, n_cox + 1)]
    cox_sig = rng_c.normal(0.0, 1.0, size=n_cox)
    # 主特征在 t0=12 前后风险方向完全反转，确保 ph_global_p << 0.05
    t0 = 12.0
    h01, h02 = 0.015, 0.14
    exp_u = rng_c.exponential(1.0, size=n_cox)
    lam1 = h01 * np.exp(1.4 * cox_sig)
    lam2 = h02 * np.exp(-1.4 * cox_sig)
    cum_h1 = lam1 * t0
    raw_t = np.where(exp_u <= cum_h1, exp_u / lam1, t0 + (exp_u - cum_h1) / lam2)
    os_event = (raw_t <= 60.0).astype(int)
    os_months = np.round(np.minimum(raw_t, 60.0), 3)

    cox_mat_csv = _make_bulk_matrix(
        tmp_path / "cox_global_ph_mat.csv",
        cox_samples,
        sig_genes + bg_genes,
        cox_sig,
        set(sig_genes),
        seed=30103,
    )
    cox_meta_csv = tmp_path / "cox_global_ph_meta.csv"
    pd.DataFrame(
        {
            "sample_id": cox_samples,
            "patient_id": [f"CP{i:03d}" for i in range(1, n_cox + 1)],
            "os_months": os_months,
            "os_event": os_event,
        }
    ).to_csv(cox_meta_csv, index=False)

    out_cox = tmp_path / "out_cox_global_ph"
    p_cox = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(cox_mat_csv),
            "--metadata",
            str(cox_meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_cox),
            "--endpoint-type",
            "time_to_event",
            "--endpoint-name",
            "OS",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_cox.returncode == 0, f"Cox 全局 PH 违背场景失败: {p_cox.stdout} {p_cox.stderr}"
    df_cox = pd.read_csv(_resolve_table(out_cox, "validation_results.csv", "03_validation_results.csv"))
    row_cox = df_cox.iloc[0]
    assert pd.notna(row_cox["ph_global_p"]) and float(row_cox["ph_global_p"]) < 0.05, (
        f"夹具未触发 ph_global_p < 0.05，实际为 {row_cox['ph_global_p']}"
    )
    assert str(row_cox["ph_status"]).strip().lower() != "ok", (
        f"ph_global_p < 0.05 时 ph_status 严禁标为 'ok'，实际: {row_cox['ph_status']!r}"
    )


# ===========================================================================
# Test 11：cohort.py execution_ok 与 scientific_clearance 显式区分（§6）
# ===========================================================================


def test_11_cohort_qc_distinguishes_execution_ok_and_scientific_clearance(
    tmp_path: Path,
) -> None:
    """§6.2：cohort.py qc 显式输出 execution_ok 与 scientific_clearance（不兼容腔室为 blocked_incompatible_compartment）。"""
    sc_meta = tmp_path / "qc_sc_meta.csv"
    pd.DataFrame(
        [
            {"sample_id": "S1", "patient_id": "P1", "group": "control"},
            {"sample_id": "S2", "patient_id": "P2", "group": "case"},
        ]
    ).to_csv(sc_meta, index=False)

    # (a) cd45_enriched + malignant_epithelial -> execution_ok=True & scientific_clearance=='blocked_incompatible_compartment'
    out_blocked = tmp_path / "out_qc_blocked"
    p_blk = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "scrna",
            "--metadata",
            str(sc_meta),
            "--patient-col",
            "patient_id",
            "--group-col",
            "group",
            "--cell-sorting",
            "cd45_enriched",
            "--sorting-evidence",
            "Methods: FACS CD45+ enrichment",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_blocked),
            "--json",
        ],
    )
    assert p_blk.returncode == 0, f"cohort qc 不兼容腔室运行失败: {p_blk.stdout} {p_blk.stderr}"
    sum_blk = json.loads((out_blocked / "qc_agent_summary.json").read_text("utf-8"))
    assert sum_blk.get("execution_ok") is True, f"缺少 execution_ok=True: {sum_blk}"
    assert sum_blk.get("scientific_clearance") == "blocked_incompatible_compartment", (
        f"不兼容腔室时 scientific_clearance 须为 'blocked_incompatible_compartment'，实际: {sum_blk}"
    )

    # (b) unknown 分选 -> execution_ok=True & scientific_clearance=='exploratory_only'
    out_exp = tmp_path / "out_qc_exp"
    p_exp = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "scrna",
            "--metadata",
            str(sc_meta),
            "--patient-col",
            "patient_id",
            "--cell-sorting",
            "unknown",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_exp),
            "--json",
        ],
    )
    assert p_exp.returncode == 0, f"cohort qc unknown 失败: {p_exp.stdout} {p_exp.stderr}"
    sum_exp = json.loads((out_exp / "qc_agent_summary.json").read_text("utf-8"))
    assert sum_exp.get("execution_ok") is True
    assert sum_exp.get("scientific_clearance") == "exploratory_only", (
        f"unknown 分选时 scientific_clearance 须为 'exploratory_only'，实际: {sum_exp}"
    )

    # (c) unsorted + 明确证据 + 兼容腔室 -> execution_ok=True & scientific_clearance=='cleared'
    out_clr = tmp_path / "out_qc_cleared"
    p_clr = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "scrna",
            "--metadata",
            str(sc_meta),
            "--patient-col",
            "patient_id",
            "--cell-sorting",
            "unsorted",
            "--sorting-evidence",
            "Methods: unsorted whole-tissue scRNA-seq",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_clr),
            "--json",
        ],
    )
    assert p_clr.returncode == 0, f"cohort qc cleared 失败: {p_clr.stdout} {p_clr.stderr}"
    sum_clr = json.loads((out_clr / "qc_agent_summary.json").read_text("utf-8"))
    assert sum_clr.get("execution_ok") is True
    assert sum_clr.get("scientific_clearance") == "cleared", (
        f"兼容腔室且有明确证据时 scientific_clearance 须为 'cleared'，实际: {sum_clr}"
    )


# ===========================================================================
# Test 12：专家大脑文档与 README.md 契约验收 + 版本号 0.3.0（§1 / §2 / §7.8②）
# ===========================================================================


def test_12_expert_brain_docs_readme_formal_and_version_030() -> None:
    """§1 & §2：核查 SKILL.md、references/*.md、README.md 的专家大脑升级条款与 pyproject.toml 版本 0.3.0。"""
    # 1) 版本号升级为 0.3.0
    assert _read_pyproject_version() == "0.3.0", "pyproject.toml 的 [project].version 必须升级为 '0.3.0'"

    skill_path = REPO_ROOT / "SKILL.md"
    cohort_sel_path = REPO_ROOT / "references" / "cohort-selection.md"
    db_map_path = REPO_ROOT / "references" / "database-map.md"
    analysis_path = REPO_ROOT / "references" / "analysis-guide.md"
    interp_path = REPO_ROOT / "references" / "interpretation.md"
    readme_path = REPO_ROOT / "README.md"

    for p in (skill_path, cohort_sel_path, db_map_path, analysis_path, interp_path, readme_path):
        assert p.is_file(), f"缺少必需契约文档: {p.relative_to(REPO_ROOT)}"

    skill_text = skill_path.read_text(encoding="utf-8")
    cohort_sel_text = cohort_sel_path.read_text(encoding="utf-8")
    db_map_text = db_map_path.read_text(encoding="utf-8")
    analysis_text = analysis_path.read_text(encoding="utf-8")
    interp_text = interp_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    # 2) 拆题与估计目标（SKILL.md + references/cohort-selection.md）
    design_docs = skill_text + "\n" + cohort_sel_text
    for kw in ("描述", "机制", "预测", "治疗获益"):
        assert kw in design_docs, f"SKILL.md / cohort-selection.md 缺少研究估计目标维度关键词: {kw!r}"
    assert "混杂" in design_docs and "中介" in design_docs, (
        "SKILL.md / cohort-selection.md 须明确区分混杂因素与中介变量"
    )
    assert re.search(r"最小临床.{0,6}(效应|差异|门槛|意义)", design_docs), (
        "SKILL.md / cohort-selection.md 须要求预设最小临床有意义效应门槛"
    )

    # 3) GSE21257 样本级转移时间勘误（不含武断旧句，引用 GSM531291，坚持禁拿总生存冒充转移时间）
    gse_docs = "\n".join([skill_text, cohort_sel_text, db_map_text, analysis_text, interp_text])
    assert "没有具体转移月份" not in gse_docs, (
        "专家文档中不得再残留 '没有具体转移月份' 的武断旧句"
    )
    assert "GSM531291" in gse_docs, "GSE21257 勘误须引用具体样本记录 GSM531291"
    assert "GSE21257" in gse_docs and "转移" in gse_docs and ("死亡" in gse_docs or "总生存" in gse_docs), (
        "GSE21257 勘误须明确分列转移月份与死亡/总生存时间并严禁混用"
    )

    # 4) 生物学假象反证与非肿瘤五大科室设计 + 共享基因 + 多治疗臂规范
    guide_docs = analysis_text + "\n" + interp_text
    for artifact_pat, label in (
        (r"肿瘤纯度", "肿瘤纯度"),
        (r"(脂肪|基质).{0,6}混入|脂肪.*基质", "脂肪/基质混入"),
        (r"环境\s*RNA|ambient\s*RNA", "环境 RNA"),
        (r"双细胞|doublet", "双细胞"),
        (r"解离应激", "解离应激"),
        (r"细胞周期", "细胞周期"),
        (r"细胞身份", "细胞身份误判"),
    ):
        assert re.search(artifact_pat, guide_docs, re.I), (
            f"analysis-guide.md / interpretation.md 缺少生物学假象反证条款: {label}"
        )

    for dept_pat, label in (
        (r"双眼", "眼科（双眼相关性）"),
        (r"神经退行|神经元丢失", "神经退行（神经元丢失/死后时间差）"),
        (r"呼吸|肺功能", "呼吸慢病（横断面 vs 纵向下降）"),
        (r"自身免疫", "自身免疫（疾病活动与用药指征纠缠）"),
        (r"代谢", "代谢疾病（肥胖/饮食/用药/脂肪）"),
    ):
        assert re.search(dept_pat, guide_docs), (
            f"analysis-guide.md / interpretation.md 缺少非肿瘤五大科室设计条款: {label}"
        )

    assert re.search(r"共享基因", guide_docs) and re.search(r"敏感性", guide_docs), (
        "analysis-guide.md / interpretation.md 须纳入共享基因披露与敏感性复核规范"
    )
    assert re.search(r"治疗臂|多臂|交互", guide_docs) and re.search(r"冻结|尺度|同期对照", guide_docs), (
        "analysis-guide.md / interpretation.md 须纳入多治疗臂交互、冻结复合评分尺度与同期对照边界"
    )

    # 5) interpretation.md：单患者主导归入 inconclusive（证据不足·不稳健），不得再归入 negative_stop
    assert re.search(r"单患者.{0,40}(inconclusive|证据不足|不稳健)", interp_text, re.S), (
        "references/interpretation.md 须明确将单患者主导归入证据不足/不稳健（inconclusive）"
    )
    # 核查不存在“单患者主导 -> negative_stop / 假说被证伪”的旧表述行
    for line in interp_text.splitlines():
        if "单患者" in line and ("negative_stop" in line or "假说被证伪" in line or "假说错误" in line):
            assert re.search(r"(不|并非|而非|不再).{0,15}(negative_stop|证伪|错误)", line), (
                f"interpretation.md 仍残留将单患者主导判为 negative_stop 的旧句: {line!r}"
            )

    # 6) README.md 正式签发主路径示例（含 --mode draft / --mode formal / --redteam-review）
    assert "--mode formal" in readme_text, "README.md 必须包含 --mode formal 正式签发示例"
    assert "--mode draft" in readme_text or "draft" in readme_text, "README.md 须展示 draft -> 红队 -> formal 工作流"
    assert "--redteam-review" in readme_text, "README.md 正式签发示例必须包含 --redteam-review"
