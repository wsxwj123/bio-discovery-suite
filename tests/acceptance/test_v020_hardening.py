"""v0.2.0-hardening（Phase A）黑盒验收测试（覆盖接口契约 §1–§6）。

严格依据 `.devflow/v0.2.0-hardening-接口.md` 编写：
- 全部通过 `subprocess.run([sys.executable, ...])` 外部进程调用，零内部模块导入，零 mock；
- 全部使用 `tmp_path` 离线合成轻量夹具，无外网依赖，秒级运行；
- 共 16 条精准黑盒测试，覆盖 §1–§6 全部行为清单与关键反例。
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import math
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
    """以外部子进程方式调用 scripts/<script_name>，不导入任何项目内部模块。"""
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
    expected_error_code: str | None = None,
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
    assert isinstance(error_code, str) and error_code.strip(), (
        f"报错 JSON 缺少非空 error_code: {payload}"
    )
    if expected_error_code is not None:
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
    pytest.fail(
        f"在 {out_dir / 'tables'} 下未找到预期表文件之一 {candidates}，"
        f"实际文件为 {[f.name for f in (out_dir / 'tables').glob('*')] if (out_dir / 'tables').is_dir() else []}"
    )


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    pytest.fail(f"表缺少预期列之一 {candidates}，实际列为 {list(df.columns)}")


def _assert_figures_have_png300_and_svg(figures_dir: Path) -> list[Path]:
    assert figures_dir.is_dir(), f"缺少图表目录: {figures_dir}"
    pngs = sorted(figures_dir.glob("*.png"))
    assert pngs, f"{figures_dir} 中未产出任何 PNG 图片"
    for png in pngs:
        assert png.stat().st_size > 1000, f"PNG 过小疑似空图: {png}"
        with Image.open(png) as img:
            assert img.format == "PNG"
            dpi = img.info.get("dpi")
            assert dpi is not None and dpi[0] >= 299 and dpi[1] >= 299, (
                f"PNG 分辨率必须 >= 300 dpi，实际为 {dpi} ({png.name})"
            )
        svg = png.with_suffix(".svg")
        assert svg.is_file() and svg.stat().st_size > 100, f"缺少对应 SVG 矢量图: {svg.name}"
        assert "<svg" in svg.read_text(encoding="utf-8", errors="ignore").lower()
    return pngs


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
    gene_names: list[str],
    barcodes: list[str],
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    csc = sparse.csc_matrix(counts_gene_by_cell.astype(np.int32))
    mtx_buf = io.BytesIO()
    scipy_io.mmwrite(mtx_buf, csc)
    _write_gzip_deterministic(target_dir / "matrix.mtx.gz", mtx_buf.getvalue())

    features_lines = (
        "\n".join(
            f"ENSG{idx:011d}\t{g}\tGene Expression"
            for idx, g in enumerate(gene_names, 1)
        )
        + "\n"
    )
    _write_gzip_deterministic(
        target_dir / "features.tsv.gz", features_lines.encode("utf-8")
    )
    barcodes_lines = "\n".join(barcodes) + "\n"
    _write_gzip_deterministic(
        target_dir / "barcodes.tsv.gz", barcodes_lines.encode("utf-8")
    )
    return target_dir


def _make_bulk_matrix(
    path: Path,
    sample_ids: list[str],
    gene_names: list[str],
    signal_by_sample: np.ndarray,
    signal_genes: set[str],
    *,
    seed: int = 2026,
    loc: float = 6.0,
    scale: float = 0.6,
    signal_weight: float = 1.5,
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


def _make_redteam_review(
    path: Path,
    reviewed_runs: list[str],
    *,
    schema_version: str = "1.0",
    reviewer_isolated: bool = True,
    status: str = "PASS",
    p0_open_count: int = 0,
    checklist_override: dict[str, bool] | None = None,
    reviewed_table_hashes: dict[str, str] | None = None,
) -> Path:
    checklist = (
        checklist_override
        if checklist_override is not None
        else {
            "gene_alias_no_conflict": True,
            "group_labels_explicit": True,
            "collinearity_and_hc3_checked": True,
            "treatment_interaction_and_scale": True,
            "cox_ph_and_fdr_checked": True,
            "logistic_convergence_and_separation": True,
            "composition_and_shared_genes_checked": True,
            "figure_fidelity_verified": True,
            "independent_redraw_and_full_sha256": True,
            "summary_table_and_sorting_verified": True,
        }
    )
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "reviewer_isolated": reviewer_isolated,
        "status": status,
        "p0_open_count": p0_open_count,
        "reviewed_runs": reviewed_runs,
        "checklist": checklist,
    }
    if reviewed_table_hashes is not None:
        payload["reviewed_table_hashes"] = reviewed_table_hashes
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _bundle_table_hashes(bundle: dict[str, Path], run_id: str = "val_formal_01") -> dict[str, str]:
    run_dir = bundle["meta_path"].parent
    return {
        f"{run_id}:tables/03_validation_results.csv": _sha256_file(
            run_dir / "tables" / "03_validation_results.csv"
        ),
        f"{run_id}:tables/no_fdr_results.csv": _sha256_file(
            run_dir / "tables" / "no_fdr_results.csv"
        ),
        f"{run_id}:tables/plot_source.csv": _sha256_file(
            run_dir / "tables" / "plot_source.csv"
        ),
    }


def _make_formal_run_bundle(
    run_dir: Path,
    *,
    run_id: str = "val_formal_01",
    figure_id: str = "fig_os_forest",
    figure_stem: str = "01_os_forest",
    rgb: tuple[int, int, int] = (40, 100, 175),
    big_input_size_bytes: int = 2_300_000,
    include_audit: bool = True,
    audit_overrides: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """构造满足 formal 模式全量校验的 run_meta.json（含 >2.2 MB 真实输入文件与完整审计字段）。"""
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    inputs_dir = run_dir / "inputs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # 构造 >2.2 MB 真实输入 CSV 文件（用于验证完整文件 SHA-256 而非前 2 MB 截断）
    big_input = inputs_dir / "large_expr_matrix.csv"
    header = "gene,S01,S02,S03,S04\n"
    row_line = "G_PAD_00001,6.1234,6.2345,6.3456,6.4567\n"
    n_repeats = (big_input_size_bytes // len(row_line)) + 20
    big_input.write_bytes((header + row_line * n_repeats).encode("utf-8"))
    assert big_input.stat().st_size > 2_200_000
    input_sha256 = _sha256_file(big_input)

    # 构造两行验证底表：一行 bh_fdr=0.004 显著正相关，一行 bh_fdr=0.133 不显著
    res_csv = tables_dir / "03_validation_results.csv"
    pd.DataFrame(
        [
            {
                "endpoint": "OSDI",
                "model": "multivariate",
                "n_patients": 64,
                "beta": 1.45,
                "ci_lower": 0.82,
                "ci_upper": 2.08,
                "p_value": 0.001,
                "bh_fdr": 0.004,
            },
            {
                "endpoint": "TBUT",
                "model": "multivariate",
                "n_patients": 64,
                "beta": 0.32,
                "ci_lower": -0.11,
                "ci_upper": 0.75,
                "p_value": 0.089,
                "bh_fdr": 0.133,
            },
        ]
    ).to_csv(res_csv, index=False)

    # 额外构造一张缺 bh_fdr 但有原始 p_value 的底表，用于验证禁止自动回退到 p_value
    no_fdr_csv = tables_dir / "no_fdr_results.csv"
    pd.DataFrame(
        [
            {
                "endpoint": "OSDI_RAW",
                "model": "univariate",
                "n_patients": 64,
                "beta": 1.12,
                "ci_lower": 0.45,
                "ci_upper": 1.79,
                "p_value": 0.002,
            }
        ]
    ).to_csv(no_fdr_csv, index=False)

    plot_source_csv = tables_dir / "plot_source.csv"
    pd.DataFrame({"group": ["High", "Low"], "mean_score": [1.45, -0.35]}).to_csv(
        plot_source_csv, index=False
    )

    png_path = figures_dir / f"{figure_stem}.png"
    img = Image.new("RGB", (900, 600), color=rgb)
    img.save(png_path, format="PNG", dpi=(300, 300))
    png_sha256 = _sha256_file(png_path)

    svg_path = figures_dir / f"{figure_stem}.svg"
    svg_path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="600">'
        f'<rect width="900" height="600" fill="rgb({rgb[0]},{rgb[1]},{rgb[2]})"/>'
        f"</svg>\n",
        encoding="utf-8",
    )
    svg_sha256 = _sha256_file(svg_path)

    fig_obj: dict[str, Any] = {
        "id": figure_id,
        "png": f"figures/{figure_stem}.png",
        "svg": f"figures/{figure_stem}.svg",
        "png_sha256": png_sha256,
        "svg_sha256": svg_sha256,
    }
    if include_audit:
        audit: dict[str, Any] = {
            "source_data": "tables/plot_source.csv",
            "source_is_private": False,
            "clipped_significant_points": 0,
            "plotted_color_categories": ["High", "Low"],
            "legend_color_categories": ["High", "Low"],
            "x_axis_units": ["beta"],
            "omitted_opposing_members": 0,
        }
        if audit_overrides:
            audit.update(audit_overrides)
        fig_obj["audit"] = audit

    run_meta = {
        "schema_version": "1.0",
        "tool": "validation.py",
        "run_id": run_id,
        "seed": 42,
        "parameters": {"endpoint_type": "continuous"},
        "input_files": [
            {
                "role": "matrix",
                "path": str(big_input),
                "sha256": input_sha256,
                "size_bytes": big_input.stat().st_size,
            }
        ],
        "tables": [
            "tables/03_validation_results.csv",
            "tables/no_fdr_results.csv",
            "tables/plot_source.csv",
        ],
        "figures": [fig_obj],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "meta_path": meta_path,
        "big_input": big_input,
        "png_path": png_path,
        "svg_path": svg_path,
        "res_csv": res_csv,
    }


def _make_valid_formal_spec(
    path: Path,
    *,
    run_id: str = "val_formal_01",
    figure_id: str = "fig_os_forest",
    overrides: dict[str, Any] | None = None,
) -> Path:
    spec: dict[str, Any] = {
        "project_title": "干眼上皮程序多因素验证正式报告",
        "research_question": "检验候选上皮程序评分是否与干眼 OSDI 严重度独立正相关",
        "verdict": "confirmed",
        "verdict_summary": "主终点 OSDI 经多因素校正后仍达 BH-FDR 显著正相关，次要终点 TBUT 未达显著。",
        "confirmed_findings": [
            {
                "title": "OSDI 主终点正相关",
                "text": "评分升高与 OSDI 严重度显著正相关（见底表事实卡）。",
                "figure_id": figure_id,
            }
        ],
        "exploratory_clues": [
            {
                "title": "TBUT 次要终点观察",
                "text": "评分与 TBUT 的方向提示但未达统计学显著，仅供探索参考。",
                "figure_id": figure_id,
            }
        ],
        "negative_results": [],
        "limitations_and_confounders": ["单中心横断面队列无法推断因果机制。"],
        "wetlab_priorities": ["优先开展独立前瞻性干眼泪液与结膜印迹细胞学复核。"],
        "figure_notes": {figure_id: "多因素连续回归效应量与 95% 置信区间展示。"},
        "fact_bindings": [
            {
                "binding_id": "fb_osdi_confirmed",
                "finding_index": 0,
                "finding_category": "confirmed",
                "run_id": run_id,
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "OSDI", "model": "multivariate"},
                "effect_col": "beta",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": True,
                "claimed_direction": "positive",
            },
            {
                "binding_id": "fb_tbut_exploratory",
                "finding_index": 0,
                "finding_category": "exploratory",
                "run_id": run_id,
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "TBUT", "model": "multivariate"},
                "effect_col": "beta",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": False,
                "claimed_direction": "positive",
            },
        ],
    }
    if overrides:
        spec.update(overrides)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ===========================================================================
# §2 singlecell.py 验收测试（Test 01–02）
# ===========================================================================


def test_01_singlecell_rejects_non_integer_and_negative_h5ad_counts(
    tmp_path: Path,
) -> None:
    """§2.1：输入归一化小数或含负值的 .h5ad 必须返回退出码 20（NON_INTEGER_RAW_COUNTS），禁止伪造整数。"""
    rng = np.random.default_rng(2001)
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + [f"G{i:02d}" for i in range(1, 26)]
    n_cells = 60
    sample_ids = [f"S{(i % 6) + 1}" for i in range(n_cells)]
    patient_ids = [f"P{(i % 6) + 1}" for i in range(n_cells)]
    groups = ["control" if (i % 6) < 3 else "case" for i in range(n_cells)]
    batches = ["B1" if (i % 2) == 0 else "B2" for i in range(n_cells)]

    obs = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "patient_id": patient_ids,
            "group": groups,
            "batch": batches,
        },
        index=[f"C{i:04d}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=genes)

    meta_csv = tmp_path / "sc_meta.csv"
    obs[["sample_id", "patient_id", "group", "batch"]].drop_duplicates().to_csv(
        meta_csv, index=False
    )
    markers_json = tmp_path / "markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    # (a) .X 为经 log1p(TP10K) 归一化后的连续小数矩阵，且无 layers["counts"]
    raw_counts = rng.poisson(lam=10, size=(n_cells, len(genes))).astype(np.float64)
    lib_size = raw_counts.sum(axis=1, keepdims=True)
    log_norm_x = np.log1p(raw_counts / lib_size * 1e4)
    adata_float = ad.AnnData(X=log_norm_x, obs=obs.copy(), var=var.copy())
    h5ad_float = tmp_path / "normalized_float.h5ad"
    adata_float.write_h5ad(h5ad_float)

    out_float = tmp_path / "out_float"
    p_float = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_float),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out_float),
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
            "--json",
        ],
    )
    _assert_two_part_error(p_float, 20, "NON_INTEGER_RAW_COUNTS")
    assert not (out_float / "tables" / "pseudobulk_de.csv").exists()

    # (b) layers["counts"] 含负值，必须拦截
    neg_counts = raw_counts.copy()
    neg_counts[0, 0] = -3.0
    adata_neg = ad.AnnData(X=raw_counts.copy(), obs=obs.copy(), var=var.copy())
    adata_neg.layers["counts"] = neg_counts
    h5ad_neg = tmp_path / "negative_counts.h5ad"
    adata_neg.write_h5ad(h5ad_neg)

    out_neg = tmp_path / "out_neg"
    p_neg = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_neg),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out_neg),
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
            "--json",
        ],
    )
    _assert_two_part_error(p_neg, 20, "NON_INTEGER_RAW_COUNTS")
    assert not (out_neg / "tables" / "pseudobulk_de.csv").exists()


def test_02_singlecell_explicit_groups_required_overlap_and_excludes_unknown(
    tmp_path: Path,
) -> None:
    """§2.2 & §2.3：传 --group-col 缺显式两组拦截(20)；重叠组拦截(20)；显式传入时排除首位 Unknown 并输出图审计元数据。"""
    rng = np.random.default_rng(2002)
    up_genes = [f"UPGENE{i:02d}" for i in range(1, 11)]
    dn_genes = [f"DNGENE{i:02d}" for i in range(1, 9)]
    hk_genes = [f"HKGENE{i:02d}" for i in range(1, 26)]
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + up_genes + dn_genes + hk_genes
    gene_idx = {g: i for i, g in enumerate(genes)}

    # 故意把 Unknown 组放在最前面，验证不会被隐式挑作对照组，也不会混入显式两组比较
    sample_specs = [
        {"sample_id": "S_UNK1", "patient_id": "P_UNK1", "group": "Unknown", "batch": "B1"},
        {"sample_id": "S_UNK2", "patient_id": "P_UNK2", "group": "Unknown", "batch": "B2"},
        {"sample_id": "S_C1", "patient_id": "P_C1", "group": "control", "batch": "B1"},
        {"sample_id": "S_C2", "patient_id": "P_C2", "group": "control", "batch": "B2"},
        {"sample_id": "S_C3", "patient_id": "P_C3", "group": "control", "batch": "B1"},
        {"sample_id": "S_T1", "patient_id": "P_T1", "group": "case", "batch": "B2"},
        {"sample_id": "S_T2", "patient_id": "P_T2", "group": "case", "batch": "B1"},
        {"sample_id": "S_T3", "patient_id": "P_T3", "group": "case", "batch": "B2"},
    ]

    manifest_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    for spec in sample_specs:
        sid = spec["sample_id"]
        group = spec["group"]
        n_fib, n_t = 24, 16
        total_cells = n_fib + n_t

        mat = rng.poisson(lam=1.2, size=(len(genes), total_cells)).astype(np.int32)
        for g in hk_genes:
            mat[gene_idx[g], :] = rng.poisson(lam=14, size=total_cells)
        mat[gene_idx["MT-CO1"], :] = rng.poisson(lam=3, size=total_cells)

        c_fib = slice(0, n_fib)
        mat[gene_idx["COL1A1"], c_fib] = rng.poisson(lam=55, size=n_fib)
        mat[gene_idx["DCN"], c_fib] = rng.poisson(lam=48, size=n_fib)
        mat[gene_idx["CD3D"], c_fib] = 0
        mat[gene_idx["CD3E"], c_fib] = 0
        for g in up_genes:
            # 故意让 Unknown 组的表达与 case 相反且极高，若误混入 control 会翻转差异方向
            lam = 48 if group == "case" else (90 if group == "Unknown" else 5)
            mat[gene_idx[g], c_fib] = rng.poisson(lam=lam, size=n_fib)
        for g in dn_genes:
            lam = 5 if group == "case" else 42
            mat[gene_idx[g], c_fib] = rng.poisson(lam=lam, size=n_fib)

        c_t = slice(n_fib, total_cells)
        mat[gene_idx["CD3D"], c_t] = rng.poisson(lam=58, size=n_t)
        mat[gene_idx["CD3E"], c_t] = rng.poisson(lam=52, size=n_t)
        mat[gene_idx["COL1A1"], c_t] = 0
        mat[gene_idx["DCN"], c_t] = 0

        barcodes = [f"{sid}_C{c:04d}-1" for c in range(total_cells)]
        m_dir = _write_10x_dir(tmp_path / "sc_groups" / "matrices" / sid, mat, genes, barcodes)
        manifest_rows.append(
            {
                "matrix_id": f"M_{sid}",
                "matrix_path": str(m_dir),
                "patient_id": spec["patient_id"],
                "sample_ids": sid,
                "group": group,
                "batch": spec["batch"],
            }
        )
        meta_rows.append(
            {
                "patient_id": spec["patient_id"],
                "sample_id": sid,
                "group": group,
                "batch": spec["batch"],
            }
        )

    manifest_csv = tmp_path / "sc_groups" / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    meta_csv = tmp_path / "sc_groups" / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    markers_json = tmp_path / "sc_groups" / "markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    base_args = [
        "run",
        "--input",
        str(manifest_csv),
        "--metadata",
        str(meta_csv),
        "--markers-file",
        str(markers_json),
        "--target-celltype",
        "Fibroblast",
        "--group-col",
        "group",
        "--patient-col",
        "patient_id",
        "--batch-col",
        "batch",
        "--min-cells-per-patient",
        "5",
        "--seed",
        "42",
        "--json",
    ]

    # (a) 省略 --control-group 与 --case-group -> 20 / EXPLICIT_GROUPS_REQUIRED
    p_missing = _run_script(
        "singlecell.py",
        [*base_args, "--output-dir", str(tmp_path / "sc_out_missing_groups")],
    )
    _assert_two_part_error(p_missing, 20, "EXPLICIT_GROUPS_REQUIRED")

    # (b) --control-group 与 --case-group 相同 -> 20 / OVERLAPPING_GROUPS
    p_overlap = _run_script(
        "singlecell.py",
        [
            *base_args,
            "--control-group",
            "case",
            "--case-group",
            "case",
            "--output-dir",
            str(tmp_path / "sc_out_overlap_groups"),
        ],
    )
    _assert_two_part_error(p_overlap, 20, "OVERLAPPING_GROUPS")

    # (c) 显式传入 control 与 case -> 排除首位 Unknown，仅用 6 例比较，且产出图带 audit
    out_ok = tmp_path / "sc_out_explicit_ok"
    p_ok = _run_script(
        "singlecell.py",
        [
            *base_args,
            "--control-group",
            "control",
            "--case-group",
            "case",
            "--output-dir",
            str(out_ok),
        ],
    )
    assert p_ok.returncode == 0, f"显式分组运行失败: stdout={p_ok.stdout} stderr={p_ok.stderr}"
    _parse_json_stdout(p_ok)

    summary = json.loads((out_ok / "scrna_agent_summary.json").read_text(encoding="utf-8"))
    summary_blob = json.dumps(summary, ensure_ascii=False)
    assert "Unknown" in summary_blob, (
        f"scrna_agent_summary.json 须记录组列唯一值分布（包含被排除的 Unknown）: {summary}"
    )
    # 核查存在非零排除计数记录（样本数/患者数/细胞数）
    excluded_nums = [
        v
        for k, v in _flatten_dict(summary).items()
        if ("exclud" in k.lower() or "unselected" in k.lower() or "dropped" in k.lower())
        and isinstance(v, (int, float))
        and v > 0
    ]
    assert excluded_nums, (
        f"scrna_agent_summary.json 须记录被排除的 Unknown 样本/细胞数量（>0）: {summary}"
    )

    de_df = pd.read_csv(out_ok / "tables" / "pseudobulk_de.csv")
    gene_col = _find_col(de_df, ("gene", "symbol", "gene_name", "feature"))
    lfc_col = _find_col(de_df, ("log2FoldChange", "log2fc", "log2_fold_change"))
    up_rows = de_df[de_df[gene_col].astype(str).str.startswith("UPGENE")]
    assert not up_rows.empty and (up_rows[lfc_col].astype(float) > 0).mean() >= 0.7, (
        "排除高表达 Unknown 组后，case vs control 差异中 UPGENE* 必须保持正向 log2FC"
    )

    # §2.3：run_meta.json 每张产出图 figures[*] 自动附带 audit 字典
    run_meta = json.loads((out_ok / "run_meta.json").read_text(encoding="utf-8"))
    figs = run_meta.get("figures", [])
    assert figs, "singlecell.py run_meta.json 的 figures 列表不能为空"
    for fig in figs:
        assert isinstance(fig.get("audit"), dict) and fig["audit"], (
            f"run_meta.json 中 figures[*] 必须自动附带非空 audit 对象: {fig}"
        )


def _flatten_dict(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            out[full] = v
            if isinstance(v, (dict, list)):
                out.update(_flatten_dict(v, full))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                out.update(_flatten_dict(v, f"{prefix}[{i}]"))
    return out


# ===========================================================================
# §3 cohort.py 验收测试（Test 03）
# ===========================================================================


def test_03_cohort_cell_sorting_and_sequencing_material_audit(tmp_path: Path) -> None:
    """§3.1：screen/qc 双维度核查分选与测序材料、不兼容拦截状态、unknown 降级及 qc --group-col 保留放行与频数统计。"""
    m1 = tmp_path / "sc_m1.csv"
    m1.write_text("gene,c1,c2\nCOL1A1,10,12\nCD3D,8,9\n", encoding="utf-8")
    screen_csv = tmp_path / "screen_cohorts.csv"
    pd.DataFrame(
        [
            {
                "cohort_id": "GSE_CD45_SN",
                "sample_id": "SC_01",
                "patient_id": "P01",
                "data_type": "scrna_counts",
                "matrix_path": str(m1),
                "treatment_status": "naive",
            }
        ]
    ).to_csv(screen_csv, index=False)

    # (a) screen: cd45_enriched + malignant_epithelial + nuclei -> incompatible_compartment 且正交共存
    out_scr_incompat = tmp_path / "out_scr_incompat"
    p_scr = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(screen_csv),
            "--output-dir",
            str(out_scr_incompat),
            "--offline",
            "--cell-sorting",
            "cd45_enriched",
            "--sequencing-material",
            "nuclei",
            "--sorting-evidence",
            "PMID:39999999 Methods: FACS CD45+ snRNA-seq",
            "--target-compartment",
            "malignant_epithelial",
            "--json",
        ],
    )
    assert p_scr.returncode == 0, f"cohort screen 失败: stdout={p_scr.stdout} stderr={p_scr.stderr}"
    scr_payload = _parse_json_stdout(p_scr)
    audit_scr = scr_payload.get("cell_sorting_audit")
    if audit_scr is None:
        for cand in ("screen_agent_summary.json", "cohort_agent_summary.json"):
            cand_path = out_scr_incompat / cand
            if cand_path.is_file():
                audit_scr = json.loads(cand_path.read_text("utf-8")).get("cell_sorting_audit")
                if audit_scr is not None:
                    break
    assert isinstance(audit_scr, dict), (
        f"cohort screen 必须在摘要或 stdout JSON 输出 cell_sorting_audit: {scr_payload}"
    )
    assert audit_scr.get("cell_sorting") == "cd45_enriched"
    assert audit_scr.get("sequencing_material") == "nuclei"
    assert audit_scr.get("target_compartment") == "malignant_epithelial"
    assert "CD45+" in str(audit_scr.get("sorting_evidence", ""))
    assert audit_scr.get("compartment_compatible") is False
    assert audit_scr.get("recommendation_status") == "incompatible_compartment"
    assert _has_chinese(json.dumps(scr_payload, ensure_ascii=False)), (
        "不兼容分选腔室须写入明确中文告警"
    )

    # (b) screen: unknown 且缺 sorting_evidence -> 最高 exploratory_only
    out_scr_unk = tmp_path / "out_scr_unk"
    p_unk = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(screen_csv),
            "--output-dir",
            str(out_scr_unk),
            "--offline",
            "--cell-sorting",
            "unknown",
            "--target-compartment",
            "malignant_epithelial",
            "--json",
        ],
    )
    assert p_unk.returncode == 0, f"cohort screen unknown 失败: {p_unk.stdout} {p_unk.stderr}"
    unk_payload = _parse_json_stdout(p_unk)
    audit_unk = unk_payload.get("cell_sorting_audit")
    if audit_unk is None:
        for cand in ("screen_agent_summary.json", "cohort_agent_summary.json"):
            cand_path = out_scr_unk / cand
            if cand_path.is_file():
                audit_unk = json.loads(cand_path.read_text("utf-8")).get("cell_sorting_audit")
                if audit_unk is not None:
                    break
    assert isinstance(audit_unk, dict)
    assert audit_unk.get("recommendation_status") == "exploratory_only", (
        f"unknown 分选或缺少证据时最高只能标为 exploratory_only，实际: {audit_unk}"
    )

    # (c) qc --purpose scrna: cd45_enriched + nuclei + malignant_epithelial -> qc_agent_summary.json
    sc_meta = tmp_path / "qc_sc_meta.csv"
    pd.DataFrame(
        [
            {"sample_id": "S1", "patient_id": "P1", "group": "case"},
            {"sample_id": "S2", "patient_id": "P2", "group": "control"},
        ]
    ).to_csv(sc_meta, index=False)
    out_qc_sc = tmp_path / "out_qc_sc"
    p_qc_sc = _run_script(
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
            "--sequencing-material",
            "nuclei",
            "--sorting-evidence",
            "FACS CD45+ nuclei",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_qc_sc),
            "--json",
        ],
    )
    assert p_qc_sc.returncode == 0, f"cohort qc scrna 失败: {p_qc_sc.stdout} {p_qc_sc.stderr}"
    qc_sc_summary = json.loads((out_qc_sc / "qc_agent_summary.json").read_text("utf-8"))
    qc_audit = qc_sc_summary.get("cell_sorting_audit")
    assert isinstance(qc_audit, dict), f"qc_agent_summary.json 缺少 cell_sorting_audit: {qc_sc_summary}"
    assert qc_audit.get("cell_sorting") == "cd45_enriched"
    assert qc_audit.get("sequencing_material") == "nuclei"
    assert qc_audit.get("compartment_compatible") is False
    assert qc_audit.get("recommendation_status") == "incompatible_compartment"

    # (d) qc --group-col 仅做质控盘点保持放行不误杀，并完整输出 group_value_counts（含 Unknown/Other/NA）
    clin_csv = tmp_path / "clin_groups.csv"
    clin_csv.write_text(
        "sample_id,patient_id,disease_group,osdi\n"
        "S1,P1,Unknown,12.0\n"
        "S2,P2,Other,18.0\n"
        "S3,P3,control,10.0\n"
        "S4,P4,control,14.0\n"
        "S5,P5,case,35.0\n"
        "S6,P6,,22.0\n",
        encoding="utf-8",
    )
    out_qc_grp = tmp_path / "out_qc_grp"
    p_qc_grp = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(clin_csv),
            "--patient-col",
            "patient_id",
            "--group-col",
            "disease_group",
            "--endpoint-type",
            "continuous",
            "--value-col",
            "osdi",
            "--output-dir",
            str(out_qc_grp),
            "--json",
        ],
    )
    assert p_qc_grp.returncode == 0, (
        f"cohort qc 传 --group-col 不应误杀拦截: {p_qc_grp.stdout} {p_qc_grp.stderr}"
    )
    qc_grp_summary = json.loads((out_qc_grp / "qc_agent_summary.json").read_text("utf-8"))
    gvc = qc_grp_summary.get("group_value_counts")
    assert isinstance(gvc, dict), f"qc_agent_summary.json 缺少 group_value_counts 字典: {qc_grp_summary}"
    assert gvc.get("Unknown") == 1
    assert gvc.get("Other") == 1
    assert gvc.get("control") == 2
    assert gvc.get("case") == 1
    assert sum(int(v) for v in gvc.values()) == 6, (
        f"group_value_counts 必须包含缺失值在内全部 6 条记录频数，实际: {gvc}"
    )


# ===========================================================================
# §4 validation.py 验收测试（Test 04–11）
# ===========================================================================


def test_04_validation_optional_dependency_isolation(tmp_path: Path) -> None:
    """§4.1 & §1：屏蔽 statsmodels/sklearn/lifelines 后 binary 与 continuous 正常通过并出图；缺 lifelines 跑 time_to_event 返回 2（OPTIONAL_DEPENDENCY_MISSING）。"""
    blocker_dir = tmp_path / "blocked_libs"
    blocker_dir.mkdir()
    for mod in ("statsmodels", "sklearn", "lifelines"):
        (blocker_dir / f"{mod}.py").write_text(
            f'raise ModuleNotFoundError("Simulated missing optional dependency: {mod}")\n',
            encoding="utf-8",
        )
    existing_pp = os.environ.get("PYTHONPATH", "")
    blocked_pp = str(blocker_dir) + (os.pathsep + existing_pp if existing_pp else "")
    env_blocked = {"PYTHONPATH": blocked_pp}

    # 先验证外部注入的阻断桩确实使 3 个可选库不可导入
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "for m in ('statsmodels', 'sklearn', 'lifelines'):\n"
                "    try:\n"
                "        __import__(m)\n"
                "        sys.exit(99)\n"
                "    except ModuleNotFoundError:\n"
                "        pass\n"
            ),
        ],
        env={**os.environ, **env_blocked},
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"依赖阻断桩未生效: {probe.stderr}"

    n = 44
    rng = np.random.default_rng(2004)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = np.linspace(-1.6, 1.6, n) + rng.normal(0, 0.25, n)
    y_bin = (signal + rng.normal(0, 0.7, n) > 0).astype(int)
    y_cont = np.round(15.0 + 4.0 * signal + rng.normal(0, 0.8, n), 3)
    age = np.round(rng.uniform(30, 75, n), 1)
    os_months = np.round(np.exp(3.0 - 0.5 * signal + rng.normal(0, 0.2, n)), 2)

    mat_csv = _make_bulk_matrix(
        tmp_path / "dep_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_csv = tmp_path / "dep_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "outcome": y_bin,
            "severity": y_cont,
            "age": age,
            "os_months": os_months,
            "os_event": [1] * n,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (a) 无三库跑 binary -> 退出码 0 + 表格 + 300 dpi PNG & SVG
    out_bin = tmp_path / "out_bin_isolated"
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
            "relapse",
            "--event-col",
            "outcome",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
        env_extra=env_blocked,
    )
    assert p_bin.returncode == 0, f"屏蔽三库跑 binary 失败: stdout={p_bin.stdout} stderr={p_bin.stderr}"
    _parse_json_stdout(p_bin)
    _assert_figures_have_png300_and_svg(out_bin / "figures")
    res_bin = pd.read_csv(_resolve_table(out_bin, "03_validation_results.csv", "validation_results.csv"))
    assert not res_bin.empty

    # (b) 无三库跑 continuous -> 退出码 0 + 表格 + 300 dpi PNG & SVG
    out_cont = tmp_path / "out_cont_isolated"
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
            "age",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
        env_extra=env_blocked,
    )
    assert p_cont.returncode == 0, (
        f"屏蔽三库跑 continuous 失败: stdout={p_cont.stdout} stderr={p_cont.stderr}"
    )
    _parse_json_stdout(p_cont)
    _assert_figures_have_png300_and_svg(out_cont / "figures")
    res_cont = pd.read_csv(
        _resolve_table(out_cont, "03_validation_results.csv", "validation_results.csv")
    )
    assert not res_cont.empty

    # (c) 缺 lifelines 跑 time_to_event -> 退出码 2（严禁 40）+ OPTIONAL_DEPENDENCY_MISSING
    p_tte = _run_script(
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
            str(tmp_path / "out_tte_isolated"),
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
            "--json",
        ],
        env_extra=env_blocked,
    )
    err = _assert_two_part_error(p_tte, 2, "OPTIONAL_DEPENDENCY_MISSING")
    assert "lifelines" in (err["reason"] + err["suggestion"] + p_tte.stderr).lower()


def test_05_validation_gene_map_ambiguous_alias_probe_agg_and_one_to_many(
    tmp_path: Path,
) -> None:
    """§4.2：PRG3->AIFM2 双义别名即使目标缺失仍阻断；合法双探针聚合通过；一对多冲突返回 20（AMBIGUOUS_GENE_MAP）。"""
    n = 36
    rng = np.random.default_rng(2005)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    signal = rng.normal(0.0, 1.0, size=n)

    # 原始矩阵包含 PRG3（但缺失 AIFM2）、合法双探针 ILMN_1001/ILMN_1002、已存在的 TP53_REF/GENE_X 与其普通别名 ALIAS_X
    sig_core = [f"SIG{i:02d}" for i in range(1, 9)]
    matrix_genes = (
        ["PRG3", "ILMN_1001", "ILMN_1002", "GENE_X", "ALIAS_X"]
        + sig_core
        + [f"BG{i:02d}" for i in range(1, 21)]
    )
    mat_csv = _make_bulk_matrix(
        tmp_path / "gmap_mat.csv",
        samples,
        matrix_genes,
        signal,
        set(sig_core) | {"ILMN_1001", "ILMN_1002", "GENE_X"},
    )
    meta_csv = tmp_path / "gmap_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": np.round(10.0 + 3.0 * signal + rng.normal(0, 0.4, n), 3),
        }
    ).to_csv(meta_csv, index=False)

    # 特征基因包含 AIFM2（矩阵缺失）、TP53（由双探针映射聚合）、GENE_X 与 8 个核心基因
    sig_genes = ["AIFM2", "TP53", "GENE_X"] + sig_core
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (a) 合法双探针 + 高危双义别名 PRG3->AIFM2 + 目标已存在的普通别名 ALIAS_X->GENE_X
    gmap_safe = tmp_path / "gene_map_safe.csv"
    pd.DataFrame(
        [
            {"source_id": "PRG3", "gene_symbol": "AIFM2"},
            {"source_id": "ILMN_1001", "gene_symbol": "TP53"},
            {"source_id": "ILMN_1002", "gene_symbol": "TP53"},
            {"source_id": "ALIAS_X", "gene_symbol": "GENE_X"},
        ]
    ).to_csv(gmap_safe, index=False)

    out_ok = tmp_path / "out_gmap_ok"
    p_ok = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--gene-map",
            str(gmap_safe),
            "--output-dir",
            str(out_ok),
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
            "--json",
        ],
    )
    assert p_ok.returncode == 0, f"合法双探针与双义拦截流程应成功: {p_ok.stdout} {p_ok.stderr}"
    _parse_json_stdout(p_ok)

    audit_path = out_ok / "tables" / "gene_mapping_audit.csv"
    assert audit_path.is_file(), "缺少新增审计表 tables/gene_mapping_audit.csv"
    audit_df = pd.read_csv(audit_path)
    audit_text = audit_df.to_csv(index=False)
    assert "ambiguous_blocked" in audit_text, (
        f"PRG3->AIFM2 必须在 gene_mapping_audit.csv 标为 ambiguous_blocked:\n{audit_df}"
    )
    assert "target_already_present_skipped" in audit_text, (
        f"ALIAS_X->GENE_X 必须在 gene_mapping_audit.csv 标为 target_already_present_skipped:\n{audit_df}"
    )
    # 确认 PRG3 行状态为 ambiguous_blocked
    src_col = _find_col(audit_df, ("source_id", "raw_symbol", "raw_id", "source"))
    status_col = _find_col(audit_df, ("status", "conflict_status", "action"))
    prg3_rows = audit_df[audit_df[src_col].astype(str) == "PRG3"]
    assert not prg3_rows.empty and (prg3_rows[status_col].astype(str) == "ambiguous_blocked").all()

    match_df = pd.read_csv(
        _resolve_table(out_ok, "02_gene_matching_summary.csv", "gene_matching_summary.csv")
    )
    for req_col in (
        "matched_raw_symbol",
        "used_fallback",
        "raw_probe_count",
        "std",
        "usable",
        "conflict_status",
    ):
        assert req_col in match_df.columns, (
            f"基因匹配汇总表缺少新增列 {req_col}，实际列为 {list(match_df.columns)}"
        )
    gene_col = _find_col(match_df, ("signature_gene", "gene", "gene_symbol"))
    aifm2_row = match_df[match_df[gene_col].astype(str) == "AIFM2"].iloc[0]
    assert _is_falsy(aifm2_row["usable"]), (
        f"AIFM2 缺失时不得被 PRG3 冒充匹配为 usable=True: {aifm2_row.to_dict()}"
    )
    tp53_row = match_df[match_df[gene_col].astype(str) == "TP53"].iloc[0]
    assert _is_truthy(tp53_row["usable"]) and int(tp53_row["raw_probe_count"]) == 2, (
        f"双探针 ILMN_1001/ILMN_1002 聚合到 TP53 应为 usable=True 且 raw_probe_count==2: {tp53_row.to_dict()}"
    )

    summary = json.loads((out_ok / "validation_agent_summary.json").read_text("utf-8"))
    assert summary.get("warnings"), "双义别名阻断须写入 warnings"

    # (b) 一对多冲突（ILMN_1001 同时映射到 TP53 与 EGFR）-> 20 / AMBIGUOUS_GENE_MAP
    gmap_conflict = tmp_path / "gene_map_conflict.csv"
    pd.DataFrame(
        [
            {"source_id": "ILMN_1001", "gene_symbol": "TP53"},
            {"source_id": "ILMN_1001", "gene_symbol": "EGFR"},
        ]
    ).to_csv(gmap_conflict, index=False)
    p_conflict = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--gene-map",
            str(gmap_conflict),
            "--output-dir",
            str(tmp_path / "out_gmap_conflict"),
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
            "--json",
        ],
    )
    _assert_two_part_error(p_conflict, 20, "AMBIGUOUS_GENE_MAP")


def test_06_validation_unit_col_blocking_expression_scale_and_non_tumor_osdi(
    tmp_path: Path,
) -> None:
    """§4.3：--unit-col 同患多部位返回 20；--expression-scale unknown 禁止隐式 log2；无分组非肿瘤眼科 OSDI 正常通过。"""
    n = 36
    rng = np.random.default_rng(2006)
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    all_genes = sig_genes + bg_genes

    # (a) --unit-col 拦截同患左右眼双侧采样（P01 有 left_eye 与 right_eye）
    samples_a = [f"EYE_{i:02d}" for i in range(1, n + 1)]
    signal_a = rng.normal(0, 1, size=n)
    mat_a = _make_bulk_matrix(
        tmp_path / "eye_mat_multi.csv", samples_a, all_genes, signal_a, set(sig_genes)
    )
    pids_a = ["P01", "P01"] + [f"P{i:02d}" for i in range(2, n)]
    sides_a = ["left_eye", "right_eye"] + ["right_eye"] * (n - 2)
    meta_a = tmp_path / "eye_meta_multi.csv"
    pd.DataFrame(
        {
            "sample_id": samples_a,
            "patient_id": pids_a,
            "eye_side": sides_a,
            "osdi_score": np.round(25.0 + 8.0 * signal_a + rng.normal(0, 1.5, n), 2),
        }
    ).to_csv(meta_a, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    p_unit = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_a),
            "--metadata",
            str(meta_a),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_unit_block"),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "OSDI",
            "--value-col",
            "osdi_score",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--unit-col",
            "eye_side",
            "--json",
        ],
    )
    _assert_two_part_error(p_unit, 20, "MULTI_UNIT_PATIENT_COLLAPSE_BLOCKED")

    # (b) 无分组非肿瘤连续结局（眼科 OSDI）+ 线性高幅值表达矩阵，验证 unknown 不自动 log2 且记录 scale_unknown
    # 构造强偏态高幅值矩阵（200~15000），若执行 log2(x+1) 与不执行 log2 的 zscore 评分会有显著差异
    samples_b = [f"OSDI_S{i:02d}" for i in range(1, n + 1)]
    signal_b = np.linspace(-1.5, 1.5, n)
    raw_lin = np.exp(5.5 + rng.normal(0, 0.4, size=(len(all_genes), n)))
    for i in range(len(sig_genes)):
        # 指数放大信号，使得线性尺度 zscore 与 log2(x+1) 后 zscore 明显不同
        raw_lin[i, :] = np.exp(5.0 + 1.8 * signal_b + rng.normal(0, 0.2, n))
    mat_lin_df = pd.DataFrame(np.round(raw_lin, 3), index=all_genes, columns=samples_b)
    mat_lin_df.insert(0, "gene", mat_lin_df.index)
    mat_lin = tmp_path / "osdi_linear_mat.csv"
    mat_lin_df.to_csv(mat_lin, index=False)

    # 刻意不设任何分组列，仅含 sample_id, patient_id, eye_side（每患单眼）与 osdi_score
    meta_b = tmp_path / "osdi_meta_single_eye.csv"
    pd.DataFrame(
        {
            "sample_id": samples_b,
            "patient_id": [f"PT_{i:02d}" for i in range(1, n + 1)],
            "eye_side": ["right_eye"] * n,
            "osdi_score": np.round(30.0 + 12.0 * signal_b + rng.normal(0, 1.2, n), 2),
        }
    ).to_csv(meta_b, index=False)

    def _run_scale(scale_mode: str, out_name: str) -> tuple[Path, dict[str, Any]]:
        out_dir = tmp_path / out_name
        proc = _run_script(
            "validation.py",
            [
                "run",
                "--matrix",
                str(mat_lin),
                "--metadata",
                str(meta_b),
                "--signature",
                str(sig_json),
                "--output-dir",
                str(out_dir),
                "--endpoint-type",
                "continuous",
                "--endpoint-name",
                "OSDI",
                "--value-col",
                "osdi_score",
                "--sample-col",
                "sample_id",
                "--patient-col",
                "patient_id",
                "--unit-col",
                "eye_side",
                "--expression-scale",
                scale_mode,
                "--json",
            ],
        )
        assert proc.returncode == 0, (
            f"expression-scale={scale_mode} 运行失败: stdout={proc.stdout} stderr={proc.stderr}"
        )
        _parse_json_stdout(proc)
        summary = json.loads((out_dir / "validation_agent_summary.json").read_text("utf-8"))
        return out_dir, summary

    out_unk, sum_unk = _run_scale("unknown", "out_scale_unknown")
    out_log2, _ = _run_scale("log2", "out_scale_log2")
    out_lin, _ = _run_scale("linear", "out_scale_linear")

    sum_unk_str = json.dumps(sum_unk, ensure_ascii=False)
    assert "scale_unknown" in sum_unk_str, (
        f"--expression-scale unknown 须在摘要中明确记录 scale_unknown: {sum_unk}"
    )
    assert sum_unk.get("warnings"), "--expression-scale unknown 须写入 warnings"

    scores_unk = pd.read_csv(out_unk / "tables" / "patient_scores.csv")
    scores_log2 = pd.read_csv(out_log2 / "tables" / "patient_scores.csv")
    scores_lin = pd.read_csv(out_lin / "tables" / "patient_scores.csv")
    sc_col = _find_col(scores_unk, ("signature_score", "score"))

    # unknown 与 log2 均禁止自动 log2(x+1) 转换，两者评分须严格一致，且与 linear 明显不同
    np.testing.assert_allclose(
        scores_unk[sc_col].to_numpy(dtype=float),
        scores_log2[sc_col].to_numpy(dtype=float),
        rtol=1e-6,
        atol=1e-6,
    )
    max_diff_vs_linear = float(
        np.max(
            np.abs(
                scores_unk[sc_col].to_numpy(dtype=float)
                - scores_lin[sc_col].to_numpy(dtype=float)
            )
        )
    )
    assert max_diff_vs_linear > 0.05, (
        f"--expression-scale unknown 疑似仍执行了隐式 log2 转换（与 linear 最大差异仅 {max_diff_vs_linear}）"
    )


def test_07_validation_continuous_collinearity_and_singleton_leverage_hc3_guard(
    tmp_path: Path,
) -> None:
    """§4.4（异常分支）：4 列完全共线但两两 |r|<0.7 及单例哑变量(h_i=1) 均须置 hc3_valid=False 且失效统计量置 NaN。"""
    n = 60
    rng = np.random.default_rng(2007)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = rng.normal(0.0, 1.0, size=n)

    # 构造 3 个近正交变量 c1, c2, c3 与精确线性组合 c4 = c1 + c2 + c3，校验两两 |r| < 0.7
    q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n, 3)))
    c1, c2, c3 = q[:, 0] * 10.0, q[:, 1] * 10.0, q[:, 2] * 10.0
    c4 = c1 + c2 + c3
    corr = np.corrcoef(np.vstack([c1, c2, c3, c4]))
    off_diag_max = float(np.max(np.abs(corr - np.eye(4))))
    assert off_diag_max < 0.7, f"夹具构造错误：两两最大相关 {off_diag_max} >= 0.7"

    y = np.round(20.0 + 3.0 * signal + 0.4 * c1 - 0.3 * c2 + rng.normal(0, 0.8, n), 3)
    mat_csv = _make_bulk_matrix(
        tmp_path / "hc3_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (a) 4 列完全共线（两两 |r| < 0.7）
    meta_col = tmp_path / "meta_collinear.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": y,
            "c1": np.round(c1, 8),
            "c2": np.round(c2, 8),
            "c3": np.round(c3, 8),
            "c4": np.round(c4, 8),
        }
    ).to_csv(meta_col, index=False)

    out_col = tmp_path / "out_collinear"
    p_col = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_col),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_col),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity",
            "--value-col",
            "severity",
            "--covariates",
            "c1,c2,c3,c4",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    assert p_col.returncode == 0, f"共线连续回归运行失败: {p_col.stdout} {p_col.stderr}"
    res_col = pd.read_csv(
        _resolve_table(out_col, "03_validation_results.csv", "validation_results.csv")
    )
    model_col = _find_col(res_col, ("model", "analysis_type"))
    for req_col in ("design_full_rank", "hc3_valid", "hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
        assert req_col in res_col.columns, (
            f"连续回归底表缺少新增列 {req_col}，实际列为 {list(res_col.columns)}"
        )
    mv_col = res_col[res_col[model_col].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert _is_falsy(mv_col["design_full_rank"]), (
        f"4 列完全共线时 design_full_rank 必须为 False: {mv_col.to_dict()}"
    )
    assert _is_falsy(mv_col["hc3_valid"]), (
        f"秩亏时 hc3_valid 必须为 False: {mv_col.to_dict()}"
    )
    for nan_col in ("hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
        assert pd.isna(mv_col[nan_col]), f"秩亏时 {nan_col} 必须置 NaN，实际为 {mv_col[nan_col]}"
    sum_col = json.loads((out_col / "validation_agent_summary.json").read_text("utf-8"))
    assert sum_col.get("warnings") and any(_has_chinese(str(w)) for w in sum_col["warnings"])

    # (b) 单例哑变量产生 h_i = 1（59 例 SiteA/SiteB，仅 1 例 SiteUnique）
    sites = ["SiteA"] * 30 + ["SiteB"] * 29 + ["SiteUnique"]
    meta_lev = tmp_path / "meta_singleton.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": y,
            "site": sites,
        }
    ).to_csv(meta_lev, index=False)

    out_lev = tmp_path / "out_singleton"
    p_lev = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_lev),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_lev),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity",
            "--value-col",
            "severity",
            "--covariates",
            "site",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    assert p_lev.returncode == 0, f"单例哑变量连续回归失败: {p_lev.stdout} {p_lev.stderr}"
    res_lev = pd.read_csv(
        _resolve_table(out_lev, "03_validation_results.csv", "validation_results.csv")
    )
    model_col_l = _find_col(res_lev, ("model", "analysis_type"))
    for req_col in ("max_leverage", "hc3_valid", "hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
        assert req_col in res_lev.columns, (
            f"连续回归底表缺少新增列 {req_col}，实际列为 {list(res_lev.columns)}"
        )
    mv_lev = res_lev[res_lev[model_col_l].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert float(mv_lev["max_leverage"]) >= 1.0 - 1e-8, (
        f"单例哑变量必须产生 max_leverage >= 1-1e-8，实际为 {mv_lev['max_leverage']}"
    )
    assert _is_falsy(mv_lev["hc3_valid"]), (
        f"高杠杆 h_i=1 时 hc3_valid 必须为 False: {mv_lev.to_dict()}"
    )
    for nan_col in ("hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
        assert pd.isna(mv_lev[nan_col]), (
            f"h_i=1 时 {nan_col} 必须置 NaN（严禁夹断输出虚假 P 值），实际为 {mv_lev[nan_col]}"
        )
    sum_lev = json.loads((out_lev / "validation_agent_summary.json").read_text("utf-8"))
    assert sum_lev.get("warnings") and any(_has_chinese(str(w)) for w in sum_lev["warnings"])


def test_08_validation_continuous_normal_multivariate_hc3_and_partial_spearman(
    tmp_path: Path,
) -> None:
    """§4.4（正常分支）：多因素连续回归输出有效 HC3 稳健推断与近似偏 Spearman（df = n - rank(Z) - 1）。"""
    n = 54
    rng = np.random.default_rng(2008)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    signal = rng.normal(0.0, 1.0, size=n)
    age = np.round(rng.uniform(25, 75, size=n), 1)
    centers = ["CenterA"] * 18 + ["CenterB"] * 18 + ["CenterC"] * 18
    center_eff = np.array([0.0] * 18 + [2.0] * 18 + [-1.5] * 18)
    severity = np.round(
        15.0 + 4.5 * signal + 0.08 * age + center_eff + rng.normal(0, 0.9, n), 3
    )

    mat_csv = _make_bulk_matrix(
        tmp_path / "mv_cont_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_csv = tmp_path / "mv_cont_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": severity,
            "age": age,
            "center": centers,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_mv_normal"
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
            "--covariates",
            "age,center",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"正常多因素连续回归失败: {proc.stdout} {proc.stderr}"
    res_df = pd.read_csv(
        _resolve_table(out_dir, "03_validation_results.csv", "validation_results.csv")
    )
    required_cols = (
        "se",
        "hc3_se",
        "hc3_ci_lower",
        "hc3_ci_upper",
        "hc3_p_value",
        "hc3_bh_fdr",
        "design_rank",
        "design_full_rank",
        "max_leverage",
        "hc3_valid",
        "partial_spearman_rho",
        "partial_spearman_df",
        "partial_spearman_ci_lower",
        "partial_spearman_ci_upper",
        "partial_spearman_p",
        "partial_spearman_valid",
    )
    for c in required_cols:
        assert c in res_df.columns, f"连续回归底表缺少新增列 {c}，实际列: {list(res_df.columns)}"

    model_col = _find_col(res_df, ("model", "analysis_type"))
    beta_col = _find_col(res_df, ("beta", "coef", "linear_beta"))
    mv = res_df[res_df[model_col].astype(str).str.contains("multivariate", case=False)].iloc[0]

    # X = [intercept, score, age, center_B, center_C] -> rank(X) = 5; Z = [intercept, age, center_B, center_C] -> rank(Z) = 4
    assert int(mv["design_rank"]) == 5
    assert _is_truthy(mv["design_full_rank"])
    assert 0.0 < float(mv["max_leverage"]) < 0.8
    assert _is_truthy(mv["hc3_valid"])
    beta = float(mv[beta_col])
    assert float(mv["hc3_se"]) > 0
    assert float(mv["hc3_ci_lower"]) < beta < float(mv["hc3_ci_upper"])
    assert 0.0 <= float(mv["hc3_p_value"]) < 0.01
    assert 0.0 <= float(mv["hc3_bh_fdr"]) < 0.05

    # df = n - rank(Z) - 1 = 54 - 4 - 1 = 49
    assert _is_truthy(mv["partial_spearman_valid"])
    assert int(mv["partial_spearman_df"]) == n - 4 - 1, (
        f"partial_spearman_df 应等于 n - rank(Z) - 1 = {n - 5}，实际为 {mv['partial_spearman_df']}"
    )
    ps_rho = float(mv["partial_spearman_rho"])
    assert ps_rho > 0.6
    assert float(mv["partial_spearman_ci_lower"]) < ps_rho < float(mv["partial_spearman_ci_upper"])
    assert 0.0 <= float(mv["partial_spearman_p"]) < 0.01


def test_09_validation_binary_scale_invariance_and_separation_l2_fallback(
    tmp_path: Path,
) -> None:
    """§4.5：特征缩放 1000 倍预测概率/roc_auc/p_value 一致；准完全分离触发 separation_detected 与 L2 回退。"""
    n = 60
    rng = np.random.default_rng(2009)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    all_genes = sig_genes + bg_genes

    # 标准化信号 s（零均值、单位方差）
    raw_s = np.linspace(-2.0, 2.0, n)
    s = (raw_s - raw_s.mean()) / np.std(raw_s)
    y = np.array([0] * 25 + [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] + [1] * 25, dtype=int)
    age = np.round(45.0 + 10.0 * rng.normal(0.0, 1.0, size=n), 3)

    # 通过成对正交波构造两套表达矩阵，使 zscore 评分精确相差 1000 倍（k2 / k1 == 1000）
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ortho_waves: list[np.ndarray] = []
    for pair_idx in range(5):
        w = np.sin((pair_idx + 1) * t + 0.4 * pair_idx)
        w = w - w.mean()
        w = w - (np.dot(w, s) / np.dot(s, s)) * s
        ortho_waves.append(w / np.std(w))
    bg_block = rng.normal(loc=6.0, scale=0.8, size=(len(bg_genes), n))

    def _write_scaled_matrix(path: Path, target_k: float) -> Path:
        # 对每对基因 (6 + w + c*s, 6 - w + c*s)，因 w ⊥ s 且 Var(w)=Var(s)=1，
        # 每个基因的 zscore 均值为 (c / sqrt(1 + c^2)) * s = target_k * s
        c = target_k / math.sqrt(1.0 - target_k**2)
        mat = np.zeros((len(all_genes), n), dtype=float)
        for pair_idx in range(5):
            w = ortho_waves[pair_idx]
            mat[pair_idx, :] = 6.0 + w + c * s
            mat[pair_idx + 5, :] = 6.0 - w + c * s
        mat[len(sig_genes) :, :] = bg_block
        df = pd.DataFrame(mat, index=all_genes, columns=samples)
        df.insert(0, "gene", df.index)
        df.to_csv(path, index=False)
        return path

    mat_small = _write_scaled_matrix(tmp_path / "bin_scale_1x.csv", 0.0005)
    mat_large = _write_scaled_matrix(tmp_path / "bin_scale_1000x.csv", 0.5)

    meta_1x = tmp_path / "meta_1x.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "outcome": y,
            "age": age,
        }
    ).to_csv(meta_1x, index=False)
    meta_1000x = tmp_path / "meta_1000x.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "outcome": y,
            "age": age * 1000.0,
        }
    ).to_csv(meta_1000x, index=False)

    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_1x = tmp_path / "out_bin_1x"
    out_1000x = tmp_path / "out_bin_1000x"
    for mat_p, meta_p, out_p in (
        (mat_small, meta_1x, out_1x),
        (mat_large, meta_1000x, out_1000x),
    ):
        proc = _run_script(
            "validation.py",
            [
                "run",
                "--matrix",
                str(mat_p),
                "--metadata",
                str(meta_p),
                "--signature",
                str(sig_json),
                "--output-dir",
                str(out_p),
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
                "--patient-col",
                "patient_id",
                "--seed",
                "42",
                "--json",
            ],
        )
        assert proc.returncode == 0, f"二分类尺度测试失败: {proc.stdout} {proc.stderr}"

    sc_1x = pd.read_csv(out_1x / "tables" / "patient_scores.csv")
    sc_1000x = pd.read_csv(out_1000x / "tables" / "patient_scores.csv")
    sc_col = _find_col(sc_1x, ("signature_score", "score"))
    ratio = float(sc_1000x[sc_col].std() / sc_1x[sc_col].std())
    assert abs(ratio - 1000.0) < 1.0, f"夹具未精确缩放 1000 倍，实际倍率={ratio}"

    # 若底表或患者表含预测概率列，同步核验预测概率逐患者一致
    for prob_cand in ("pred_prob", "predicted_prob", "prob", "y_pred_prob"):
        if prob_cand in sc_1x.columns and prob_cand in sc_1000x.columns:
            np.testing.assert_allclose(
                sc_1x[prob_cand].to_numpy(dtype=float),
                sc_1000x[prob_cand].to_numpy(dtype=float),
                rtol=1e-4,
                atol=1e-4,
            )

    res_1x = pd.read_csv(
        _resolve_table(out_1x, "03_validation_results.csv", "validation_results.csv")
    )
    res_1000x = pd.read_csv(
        _resolve_table(out_1000x, "03_validation_results.csv", "validation_results.csv")
    )
    for col in (
        "converged",
        "grad_inf_norm",
        "hessian_cond",
        "separation_detected",
        "used_l2_fallback",
        "penalizer_used",
        "inference_note",
    ):
        assert col in res_1x.columns, f"二分类底表缺少新增列 {col}"

    auc_col = _find_col(res_1x, ("roc_auc", "auc"))
    p_col = _find_col(res_1x, ("p_value", "pvalue", "pval"))
    model_col = _find_col(res_1x, ("model", "analysis_type"))
    for tag in ("univariate", "multivariate"):
        r1 = res_1x[res_1x[model_col].astype(str).str.contains(tag, case=False)].iloc[0]
        r2 = res_1000x[res_1000x[model_col].astype(str).str.contains(tag, case=False)].iloc[0]
        assert abs(float(r1[auc_col]) - float(r2[auc_col])) < 1e-4, (
            f"{tag} 缩放 1000 倍后 roc_auc 不一致: {r1[auc_col]} vs {r2[auc_col]}"
        )
        assert abs(float(r1[p_col]) - float(r2[p_col])) < 1e-4, (
            f"{tag} 缩放 1000 倍后 p_value 不一致: {r1[p_col]} vs {r2[p_col]}"
        )

    # (b) 准完全分离数据：前半 strictly < 0 为 0，后半 strictly > 0 为 1，仅留 2 例边界重叠 0
    n_sep = 40
    samples_sep = [f"SEP_{i:02d}" for i in range(1, n_sep + 1)]
    sep_signal = np.concatenate(
        [np.linspace(-2.5, -0.4, 19), np.array([0.0, 0.0]), np.linspace(0.4, 2.5, 19)]
    )
    y_sep = np.array([0] * 20 + [1] * 20, dtype=int)
    # 令所有特征基因严格等于 sep_signal（无噪声叠加），确保 signature_score 严格满足准完全分离
    sep_mat = np.zeros((len(all_genes), n_sep), dtype=float)
    for i in range(len(sig_genes)):
        sep_mat[i, :] = 6.0 + sep_signal
    sep_mat[len(sig_genes) :, :] = rng.normal(loc=6.0, scale=0.6, size=(len(bg_genes), n_sep))
    sep_df = pd.DataFrame(sep_mat, index=all_genes, columns=samples_sep)
    sep_df.insert(0, "gene", sep_df.index)
    sep_mat_csv = tmp_path / "bin_sep_mat.csv"
    sep_df.to_csv(sep_mat_csv, index=False)

    sep_meta_csv = tmp_path / "bin_sep_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples_sep,
            "patient_id": [f"PS_{i:02d}" for i in range(1, n_sep + 1)],
            "outcome": y_sep,
        }
    ).to_csv(sep_meta_csv, index=False)

    out_sep = tmp_path / "out_bin_sep"
    p_sep = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(sep_mat_csv),
            "--metadata",
            str(sep_meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_sep),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "outcome",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_sep.returncode == 0, f"准完全分离逻辑回归运行失败: {p_sep.stdout} {p_sep.stderr}"
    res_sep = pd.read_csv(
        _resolve_table(out_sep, "03_validation_results.csv", "validation_results.csv")
    )
    row_sep = res_sep.iloc[0]
    assert _is_truthy(row_sep["separation_detected"]), (
        f"准完全分离数据必须检测到 separation_detected=True: {row_sep.to_dict()}"
    )
    assert _is_truthy(row_sep["used_l2_fallback"]), (
        f"检测到分离时必须回退 L2（used_l2_fallback=True）: {row_sep.to_dict()}"
    )
    assert float(row_sep["penalizer_used"]) > 0.0, (
        f"L2 回退时 penalizer_used 必须 > 0: {row_sep.to_dict()}"
    )
    assert isinstance(row_sep["inference_note"], str) and row_sep["inference_note"].strip()


def test_10_validation_survival_covariate_ph_violation_and_penalizer_audit(
    tmp_path: Path,
) -> None:
    """§4.6：仅协变量违反 PH 时 ph_status=='violated_cov' 且输出真全局 ph_global_p；触发惩罚回退时 penalizer_used>0 且写告警。"""
    n = 160
    rng = np.random.default_rng(2010)
    samples = [f"S{i:03d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]

    # 精确无噪声构造主特征信号
    signal = rng.normal(0.0, 1.0, size=n)
    cov_nonph = np.array([0] * 80 + [1] * 80, dtype=int)

    # 采用精确分段常数风险模型逆变换采样（配 60 个月非信息性行政右删失）：
    # t <= t0: h1(x, c) = h01 * exp(beta_x * x + gamma1 * c)
    # t >  t0: h2(x, c) = h02 * exp(beta_x * x + gamma2 * c)
    # 两段 beta_x 严格一致（主特征满足 PH），gamma1 > 0 与 gamma2 < 0 符号反转（cov_nonph 强烈违背 PH）
    t0 = 15.0
    h01, h02 = 0.012, 0.14
    beta_x = 0.40
    gamma1, gamma2 = 1.2, -1.2
    exp_u = np.random.default_rng(20101).exponential(1.0, size=n)
    lam1 = h01 * np.exp(beta_x * signal + gamma1 * cov_nonph)
    lam2 = h02 * np.exp(beta_x * signal + gamma2 * cov_nonph)
    cum_h1 = lam1 * t0
    raw_t = np.where(exp_u <= cum_h1, exp_u / lam1, t0 + (exp_u - cum_h1) / lam2)
    os_event = (raw_t <= 60.0).astype(int)
    os_months = np.round(np.minimum(raw_t, 60.0), 3)

    mat_csv = _make_bulk_matrix(
        tmp_path / "cox_ph_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_ph = tmp_path / "cox_ph_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:03d}" for i in range(1, n + 1)],
            "os_months": os_months,
            "os_event": os_event,
            "cov_nonph": cov_nonph,
        }
    ).to_csv(meta_ph, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (a) 仅协变量违反 PH
    out_ph = tmp_path / "out_cox_ph"
    p_ph = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_ph),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_ph),
            "--endpoint-type",
            "time_to_event",
            "--endpoint-name",
            "OS",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--covariates",
            "cov_nonph",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_ph.returncode == 0, f"Cox PH 验证失败: {p_ph.stdout} {p_ph.stderr}"
    res_ph = pd.read_csv(
        _resolve_table(out_ph, "03_validation_results.csv", "validation_results.csv")
    )
    for col in (
        "ph_pvalue",
        "ph_violated",
        "ph_min_term_p",
        "ph_global_p",
        "ph_status",
        "penalizer_used",
        "cox_converged",
    ):
        assert col in res_ph.columns, f"生存回归底表缺少新增列 {col}"

    model_col = _find_col(res_ph, ("model", "analysis_type"))
    mv = res_ph[res_ph[model_col].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert str(mv["ph_status"]) == "violated_cov", (
        f"仅协变量违反 PH 时 ph_status 必须为 'violated_cov'，实际为 {mv['ph_status']!r}; row={mv.to_dict()}"
    )
    assert float(mv["ph_min_term_p"]) < 0.05
    assert _is_truthy(mv["ph_violated"])
    assert pd.notna(mv["ph_global_p"]) and 0.0 <= float(mv["ph_global_p"]) <= 1.0
    # 联合得分全局 P 不得直接拿 min_term_p 冒充（允许极小数值逼近 0，若 > 1e-12 应严格不等）
    if float(mv["ph_min_term_p"]) > 1e-12:
        assert not math.isclose(
            float(mv["ph_global_p"]), float(mv["ph_min_term_p"]), rel_tol=1e-9, abs_tol=1e-12
        ), "ph_global_p 必须为联合得分全局检验 P，不得直接拿 ph_min_term_p 冒充"

    # (b) 构造完全共线协变量迫使多因素 Cox 触发 penalizer 回退，核查 penalizer_used > 0 且写告警
    col_a = rng.normal(0.0, 1.0, size=n)
    meta_pen = tmp_path / "cox_pen_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:03d}" for i in range(1, n + 1)],
            "os_months": np.round(np.exp(3.0 - 0.5 * signal + rng.normal(0, 0.3, n)), 3),
            "os_event": [1] * n,
            "col_a": np.round(col_a, 6),
            "col_b": np.round(2.0 * col_a, 6),
        }
    ).to_csv(meta_pen, index=False)

    out_pen = tmp_path / "out_cox_pen"
    p_pen = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_pen),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_pen),
            "--endpoint-type",
            "time_to_event",
            "--endpoint-name",
            "OS",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--covariates",
            "col_a,col_b",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_pen.returncode == 0, f"共线 Cox 惩罚回退运行失败: {p_pen.stdout} {p_pen.stderr}"
    res_pen = pd.read_csv(
        _resolve_table(out_pen, "03_validation_results.csv", "validation_results.csv")
    )
    model_col_p = _find_col(res_pen, ("model", "analysis_type"))
    mv_pen = res_pen[res_pen[model_col_p].astype(str).str.contains("multivariate", case=False)].iloc[0]
    assert float(mv_pen["penalizer_used"]) > 0.0, (
        f"完全共线 Cox 触发回退时 penalizer_used 必须 > 0: {mv_pen.to_dict()}"
    )
    sum_pen = json.loads((out_pen / "validation_agent_summary.json").read_text("utf-8"))
    warnings_pen = sum_pen.get("warnings", [])
    assert warnings_pen and any(
        ("惩罚" in str(w) or "penalizer" in str(w).lower() or "回退" in str(w))
        for w in warnings_pen
    ), f"触发 penalizer 回退时必须在 warnings 中留痕: {warnings_pen}"


def test_11_validation_full_file_sha256_and_figure_audit_metadata(
    tmp_path: Path,
) -> None:
    """§4.7：>2.2 MB 输入文件记录完整全字节 SHA-256（不截断前 2 MB），且 figures[*] 自动带 audit 元数据。"""
    n = 40
    rng = np.random.default_rng(2011)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    # 7000 行 × 40 列 CSV 超过 2.3 MB，读写仅需 ~0.3 秒
    bg_genes = [f"BG_{i:05d}" for i in range(1, 7001)]
    all_genes = sig_genes + bg_genes
    signal = rng.normal(0.0, 1.0, size=n)

    mat_big = tmp_path / "big_expr_gt2mb.csv"
    _make_bulk_matrix(mat_big, samples, all_genes, signal, set(sig_genes))
    assert mat_big.stat().st_size > 2_200_000, f"夹具矩阵体积不足 2.2 MB: {mat_big.stat().st_size}"

    full_sha = _sha256_file(mat_big)
    trunc_2mb_sha = hashlib.sha256(mat_big.read_bytes()[: 2 * 1024 * 1024]).hexdigest()
    assert full_sha != trunc_2mb_sha

    meta_csv = tmp_path / "big_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": np.round(12.0 + 3.5 * signal + rng.normal(0, 0.6, n), 3),
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_big_sha"
    proc = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_big),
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
            "--json",
        ],
    )
    assert proc.returncode == 0, f"大矩阵验证失败: {proc.stdout} {proc.stderr}"
    run_meta = json.loads((out_dir / "run_meta.json").read_text("utf-8"))

    input_files = run_meta.get("input_files", [])
    assert isinstance(input_files, list) and input_files, "run_meta.json 缺少 input_files 列表"
    recorded_shas = {str(item.get("sha256", "")).lower() for item in input_files if isinstance(item, dict)}
    assert full_sha in recorded_shas, (
        f"run_meta.json input_files[*].sha256 须为全文件 SHA-256 ({full_sha})，实际记录: {recorded_shas}"
    )
    assert trunc_2mb_sha not in recorded_shas, "禁止只对输入文件前 2 MB 计算截断哈希"

    figs = run_meta.get("figures", [])
    assert figs, "run_meta.json 缺少 figures 列表"
    for fig in figs:
        audit = fig.get("audit")
        assert isinstance(audit, dict) and audit, f"validation 产出图缺少 audit 字典: {fig}"
        assert "clipped_significant_points" in audit


# ===========================================================================
# §5 plotting.py 双档与防篡改验收测试（Test 12–15）
# ===========================================================================


def test_12_plotting_compat_mode_marks_unverified_and_keeps_backward_compat(
    tmp_path: Path,
) -> None:
    """§5.1：compat 模式（含默认模式）兼容旧版 run_meta/spec，并在报告页头与摘要标注 compat 未完整核验。"""
    run_dir = tmp_path / "legacy_run"
    (run_dir / "tables").mkdir(parents=True)
    (run_dir / "figures").mkdir(parents=True)
    (run_dir / "tables" / "validation_results.csv").write_text(
        "endpoint,n_patients,beta,bh_fdr\nOSDI,40,1.25,0.012\n", encoding="utf-8"
    )
    png_path = run_dir / "figures" / "legacy.png"
    Image.new("RGB", (600, 400), color=(90, 140, 200)).save(png_path, format="PNG", dpi=(300, 300))
    (run_dir / "figures" / "legacy.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"></svg>\n',
        encoding="utf-8",
    )
    legacy_meta = run_dir / "run_meta.json"
    legacy_meta.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": "validation.py",
                "run_id": "legacy_01",
                "seed": 42,
                "parameters": {},
                "tables": ["tables/validation_results.csv"],
                "figures": [
                    {"id": "fig_legacy", "png": "figures/legacy.png", "svg": "figures/legacy.svg"}
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    legacy_spec = tmp_path / "legacy_spec.json"
    legacy_spec.write_text(
        json.dumps(
            {
                "project_title": "兼容模式历史报告测试",
                "research_question": "检验旧版 run_meta 与 report_spec 向后兼容",
                "verdict": "exploratory",
                "verdict_summary": "探索线索",
                "confirmed_findings": [],
                "exploratory_clues": [{"text": "探索观察", "figure_id": "fig_legacy"}],
                "negative_results": [],
                "limitations_and_confounders": ["样本量有限"],
                "wetlab_priorities": [],
                "figure_notes": {"fig_legacy": "旧版图注"},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for mode_args, out_name in (([], "out_default"), (["--mode", "compat"], "out_compat")):
        out_dir = tmp_path / out_name
        proc = _run_script(
            "plotting.py",
            [
                "report",
                "--runs",
                str(legacy_meta),
                "--summary-spec",
                str(legacy_spec),
                "--output-dir",
                str(out_dir),
                *mode_args,
                "--json",
            ],
        )
        assert proc.returncode == 0, f"compat 模式失败: {proc.stdout} {proc.stderr}"
        summary = json.loads((out_dir / "report_agent_summary.json").read_text("utf-8"))
        assert summary.get("delivery_mode") == "compat", (
            f"report_agent_summary.json 必须标明 delivery_mode=='compat': {summary}"
        )
        md_head = (out_dir / "report.md").read_text("utf-8")[:600]
        html_text = (out_dir / "report.html").read_text("utf-8")
        assert "兼容模式" in md_head or "未" in md_head, (
            f"report.md 页头须显式标注兼容模式未完整核验: {md_head!r}"
        )
        assert "兼容模式" in html_text, "report.html 页头须显式标注兼容模式未完整核验"


def test_13_plotting_formal_blocks_redteam_and_claim_table_contradictions(
    tmp_path: Path,
) -> None:
    """§5.2(1–2)：formal 模式缺 redteam/未 PASS、底表 bh_fdr=0.133 与断言/自由文本矛盾、绑定不唯一或缺 FDR 均返回 20 且零脏文件。"""
    bundle = _make_formal_run_bundle(tmp_path / "run_formal_gate")
    ok_redteam = _make_redteam_review(
        tmp_path / "redteam_pass.json",
        ["val_formal_01"],
        reviewed_table_hashes=_bundle_table_hashes(bundle),
    )
    ok_spec = _make_valid_formal_spec(tmp_path / "spec_ok.json")

    def _assert_no_dirty_report(out_dir: Path) -> None:
        assert not (out_dir / "report.md").exists(), "拦截失败时不得产出脏 report.md"
        assert not (out_dir / "report.html").exists(), "拦截失败时不得产出脏 report.html"

    # (a) 缺 --redteam-review -> 20 / REDTEAM_REVIEW_REQUIRED
    out_no_rt = tmp_path / "out_no_rt"
    p_no_rt = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(ok_spec),
            "--output-dir",
            str(out_no_rt),
            "--json",
        ],
    )
    _assert_two_part_error(p_no_rt, 20, "REDTEAM_REVIEW_REQUIRED")
    _assert_no_dirty_report(out_no_rt)

    # (b) redteam status != PASS（或 checklist 缺失一项）-> 20 / REDTEAM_REVIEW_FAILED
    bad_rt = _make_redteam_review(
        tmp_path / "redteam_fail.json",
        ["val_formal_01"],
        status="FAIL",
        p0_open_count=1,
    )
    out_bad_rt = tmp_path / "out_bad_rt"
    p_bad_rt = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(bad_rt),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(ok_spec),
            "--output-dir",
            str(out_bad_rt),
            "--json",
        ],
    )
    _assert_two_part_error(p_bad_rt, 20, "REDTEAM_REVIEW_FAILED")
    _assert_no_dirty_report(out_bad_rt)

    # (c) 底表 bh_fdr = 0.133 但 fact_bindings 宣称显著 -> 20 / CLAIM_CONTRADICTS_TABLE
    spec_contradict_flag = _make_valid_formal_spec(
        tmp_path / "spec_contradict_flag.json",
        overrides={
            "fact_bindings": [
                {
                    "binding_id": "fb_bad_sig",
                    "finding_index": 0,
                    "finding_category": "confirmed",
                    "run_id": "val_formal_01",
                    "table": "tables/03_validation_results.csv",
                    "row_filter": {"endpoint": "TBUT", "model": "multivariate"},
                    "effect_col": "beta",
                    "fdr_col": "bh_fdr",
                    "ci_lower_col": "ci_lower",
                    "ci_upper_col": "ci_upper",
                    "claimed_significant": True,
                    "claimed_direction": "positive",
                }
            ]
        },
    )
    out_c_flag = tmp_path / "out_contradict_flag"
    p_c_flag = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(ok_redteam),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_contradict_flag),
            "--output-dir",
            str(out_c_flag),
            "--json",
        ],
    )
    _assert_two_part_error(p_c_flag, 20, "CLAIM_CONTRADICTS_TABLE")
    _assert_no_dirty_report(out_c_flag)

    # (d) 底表 bh_fdr = 0.133，绑定标为不显著但自由文本强宣称“显著正相关” -> 20 / CLAIM_CONTRADICTS_TABLE
    spec_contradict_text = _make_valid_formal_spec(
        tmp_path / "spec_contradict_text.json",
        overrides={
            "exploratory_clues": [
                {
                    "title": "TBUT 夸大表述",
                    "text": "该评分与 TBUT 呈显著正相关，提示确证效应。",
                    "figure_id": "fig_os_forest",
                }
            ]
        },
    )
    out_c_text = tmp_path / "out_contradict_text"
    p_c_text = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(ok_redteam),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_contradict_text),
            "--output-dir",
            str(out_c_text),
            "--json",
        ],
    )
    _assert_two_part_error(p_c_text, 20, "CLAIM_CONTRADICTS_TABLE")
    _assert_no_dirty_report(out_c_text)

    # (e) row_filter 命中多行 -> 20 / FACT_BINDING_NOT_UNIQUE；缺失 bh_fdr 禁止回退 p_value -> 20 / FACT_BINDING_FDR_MISSING
    spec_non_unique = _make_valid_formal_spec(
        tmp_path / "spec_non_unique.json",
        overrides={
            "fact_bindings": [
                {
                    "binding_id": "fb_multi_rows",
                    "finding_index": 0,
                    "finding_category": "confirmed",
                    "run_id": "val_formal_01",
                    "table": "tables/03_validation_results.csv",
                    "row_filter": {"model": "multivariate"},
                    "effect_col": "beta",
                    "fdr_col": "bh_fdr",
                    "ci_lower_col": "ci_lower",
                    "ci_upper_col": "ci_upper",
                    "claimed_significant": True,
                    "claimed_direction": "positive",
                }
            ]
        },
    )
    p_non_uniq = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(ok_redteam),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_non_unique),
            "--output-dir",
            str(tmp_path / "out_non_uniq"),
            "--json",
        ],
    )
    _assert_two_part_error(p_non_uniq, 20, "FACT_BINDING_NOT_UNIQUE")

    spec_no_fdr = _make_valid_formal_spec(
        tmp_path / "spec_no_fdr.json",
        overrides={
            "fact_bindings": [
                {
                    "binding_id": "fb_missing_fdr",
                    "finding_index": 0,
                    "finding_category": "confirmed",
                    "run_id": "val_formal_01",
                    "table": "tables/no_fdr_results.csv",
                    "row_filter": {"endpoint": "OSDI_RAW"},
                    "effect_col": "beta",
                    "fdr_col": "bh_fdr",
                    "ci_lower_col": "ci_lower",
                    "ci_upper_col": "ci_upper",
                    "claimed_significant": True,
                    "claimed_direction": "positive",
                }
            ]
        },
    )
    p_no_fdr = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(ok_redteam),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(spec_no_fdr),
            "--output-dir",
            str(tmp_path / "out_no_fdr"),
            "--json",
        ],
    )
    _assert_two_part_error(p_no_fdr, 20, "FACT_BINDING_FDR_MISSING")


def test_14_plotting_formal_blocks_figure_audit_and_tampered_hashes(
    tmp_path: Path,
) -> None:
    """§5.2(3)：缺 figure_audit、clipped_significant_points>0、篡改 >2.2 MB 输入尾部 1 字节、替换 PNG 均返回 20 且零脏文件。"""
    ref_bundle = _make_formal_run_bundle(tmp_path / "run_ref_for_hashes")
    ok_redteam = _make_redteam_review(
        tmp_path / "redteam_pass.json",
        ["val_formal_01"],
        reviewed_table_hashes=_bundle_table_hashes(ref_bundle),
    )
    ok_spec = _make_valid_formal_spec(tmp_path / "spec_ok.json")

    def _run_formal(meta_path: Path, out_dir: Path) -> subprocess.CompletedProcess[str]:
        return _run_script(
            "plotting.py",
            [
                "report",
                "--mode",
                "formal",
                "--redteam-review",
                str(ok_redteam),
                "--runs",
                str(meta_path),
                "--summary-spec",
                str(ok_spec),
                "--output-dir",
                str(out_dir),
                "--json",
            ],
        )

    # (a) 缺少 figures[*].audit -> 20 / FIGURE_AUDIT_MISSING
    b_no_audit = _make_formal_run_bundle(tmp_path / "run_no_audit", include_audit=False)
    out_no_audit = tmp_path / "out_no_audit"
    _assert_two_part_error(_run_formal(b_no_audit["meta_path"], out_no_audit), 20, "FIGURE_AUDIT_MISSING")
    assert not (out_no_audit / "report.html").exists()

    # (b) clipped_significant_points > 0 -> 20 / FIGURE_FIDELITY_VIOLATION
    b_clipped = _make_formal_run_bundle(
        tmp_path / "run_clipped", audit_overrides={"clipped_significant_points": 3}
    )
    out_clipped = tmp_path / "out_clipped"
    _assert_two_part_error(
        _run_formal(b_clipped["meta_path"], out_clipped), 20, "FIGURE_FIDELITY_VIOLATION"
    )
    assert not (out_clipped / "report.html").exists()

    # (c) 修改 >2.2 MB 输入文件尾部最后 1 字节 -> 20 / INPUT_HASH_MISMATCH
    b_tamper_in = _make_formal_run_bundle(tmp_path / "run_tamper_in")
    raw_bytes = bytearray(b_tamper_in["big_input"].read_bytes())
    assert len(raw_bytes) > 2_200_000
    raw_bytes[-1] = ord("9") if raw_bytes[-1] != ord("9") else ord("8")
    b_tamper_in["big_input"].write_bytes(bytes(raw_bytes))

    out_tamper_in = tmp_path / "out_tamper_in"
    _assert_two_part_error(
        _run_formal(b_tamper_in["meta_path"], out_tamper_in), 20, "INPUT_HASH_MISMATCH"
    )
    assert not (out_tamper_in / "report.html").exists()

    # (d) 事后替换 PNG 文件内容 -> 20 / FIGURE_HASH_MISMATCH
    b_tamper_png = _make_formal_run_bundle(tmp_path / "run_tamper_png")
    Image.new("RGB", (900, 600), color=(210, 30, 30)).save(
        b_tamper_png["png_path"], format="PNG", dpi=(300, 300)
    )
    out_tamper_png = tmp_path / "out_tamper_png"
    _assert_two_part_error(
        _run_formal(b_tamper_png["meta_path"], out_tamper_png), 20, "FIGURE_HASH_MISMATCH"
    )
    assert not (out_tamper_png / "report.html").exists()


def test_15_plotting_formal_end_to_end_pass_renders_locked_fact_cards(
    tmp_path: Path,
) -> None:
    """§5.2（全通过路径）：全部门禁合规时 formal 模式返回 0，生成带底表锁定事实卡的 MD 与内嵌图 HTML。"""
    bundle = _make_formal_run_bundle(tmp_path / "run_formal_ok")
    ok_redteam = _make_redteam_review(
        tmp_path / "redteam_pass.json",
        ["val_formal_01"],
        reviewed_table_hashes=_bundle_table_hashes(bundle),
    )
    ok_spec = _make_valid_formal_spec(tmp_path / "spec_ok.json")
    expected_png_sha = _sha256_file(bundle["png_path"])

    out_dir = tmp_path / "out_formal_pass"
    proc = _run_script(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(ok_redteam),
            "--runs",
            str(bundle["meta_path"]),
            "--summary-spec",
            str(ok_spec),
            "--output-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert proc.returncode == 0, f"全部合规的 formal 报告生成失败: {proc.stdout} {proc.stderr}"
    _parse_json_stdout(proc)

    summary = json.loads((out_dir / "report_agent_summary.json").read_text("utf-8"))
    assert summary.get("delivery_mode") == "formal", (
        f"formal 模式摘要必须标明 delivery_mode=='formal': {summary}"
    )

    md_text = (out_dir / "report.md").read_text("utf-8")
    html_text = (out_dir / "report.html").read_text("utf-8")
    # 底表锁定统计事实卡关键数值必须直接由程序渲染进报告
    for num_token in ("1.45", "0.82", "2.08", "0.004", "0.133"):
        assert num_token in md_text, f"report.md 事实卡缺少底表锁定数值 {num_token}"
        assert num_token in html_text, f"report.html 事实卡缺少底表锁定数值 {num_token}"

    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert img_srcs and all(s.startswith("data:image/png;base64,") for s in img_srcs)
    decoded_shas = {
        hashlib.sha256(base64.b64decode(s.split(",", 1)[1], validate=True)).hexdigest()
        for s in img_srcs
    }
    assert expected_png_sha in decoded_shas, "formal HTML 内嵌图片字节必须与源 PNG 一致"


# ===========================================================================
# §1 版本号契约验收测试（Test 16）
# ===========================================================================


def test_16_pyproject_version_upgraded_to_020() -> None:
    """§1：核查 pyproject.toml 中 [project].version 已升级为 '0.3.0'。"""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "缺少 pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    version: str | None = None
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found,no-redef]
        except ModuleNotFoundError:
            tomllib = None
    if tomllib is not None:
        version = tomllib.loads(text).get("project", {}).get("version")
    else:
        in_project = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_project = stripped == "[project]"
                continue
            if in_project:
                m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', stripped)
                if m:
                    version = m.group(1)
                    break
    assert version == "0.3.0", f"pyproject.toml 中 project.version 应为 '0.3.0'，实际为 {version!r}"
