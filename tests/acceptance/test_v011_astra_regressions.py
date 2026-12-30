"""v0.1.1 黑盒反例回归验收测试（覆盖 R01–R10 契约）。

严格依据 `.devflow/v0.1.1-astra-audit-spec.md` 对外行为契约编写：
- 全部通过 `subprocess.run([sys.executable, ...])` 外部进程调用，零内部模块导入，零 mock；
- 全部使用 `tmp_path` 离线合成轻量夹具，无外网依赖，秒级执行；
- 逐一覆盖 R01–R10 全部反例回归项。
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
import urllib.parse
from pathlib import Path
from typing import Any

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
    """以外部子进程方式调用 scripts/<script_name>，禁止任何内部导入。"""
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
    expected_exit_codes: int | set[int],
) -> dict[str, Any]:
    """验证退出码与双段式大白话报错契约。"""
    allowed = (
        {expected_exit_codes}
        if isinstance(expected_exit_codes, int)
        else set(expected_exit_codes)
    )
    assert proc.returncode in allowed, (
        f"期望退出码 {sorted(allowed)}，实际为 {proc.returncode}；"
        f"stdout={proc.stdout[:400]!r} stderr={proc.stderr[:400]!r}"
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


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    pytest.fail(f"表缺少预期列之一 {candidates}，实际列为 {list(df.columns)}")


def _make_bulk_matrix(
    path: Path,
    sample_ids: list[str],
    gene_names: list[str],
    signal_by_sample: np.ndarray,
    signal_genes: set[str],
    *,
    seed: int = 101,
) -> Path:
    """构造基因×样本 log2 标准化表达矩阵 CSV，对指定特征基因注入可控患者信号。"""
    rng = np.random.default_rng(seed)
    data = rng.normal(loc=6.0, scale=0.6, size=(len(gene_names), len(sample_ids)))
    for i, g in enumerate(gene_names):
        if g in signal_genes:
            data[i, :] += signal_by_sample * 1.5
    df = pd.DataFrame(np.round(data, 4), index=gene_names, columns=sample_ids)
    df.insert(0, "gene", df.index)
    df.to_csv(path, index=False)
    return path


def _make_dummy_run_bundle(
    run_dir: Path,
    *,
    run_id: str = "val_os_001",
    figure_id: str = "km_OS",
    figure_stem: str = "km_os",
    rgb: tuple[int, int, int] = (245, 248, 252),
    extra_tables: list[tuple[str, pd.DataFrame]] | None = None,
) -> Path:
    """构造合法、非空、300 dpi PNG + SVG + CSV 底表的上游 run_meta.json。"""
    tables_dir = run_dir / "tables"
    figures_dir = run_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    table_csv = tables_dir / "validation_results.csv"
    pd.DataFrame(
        [
            {
                "endpoint": "OS",
                "model": "cox_univariate",
                "n_patients": 40,
                "n_events": 40,
                "hr": 2.15,
                "ci_low": 1.32,
                "ci_high": 3.49,
                "fdr": 0.008,
                "ph_p": 0.42,
            }
        ]
    ).to_csv(table_csv, index=False)

    table_rel_paths = ["tables/validation_results.csv"]
    for rel_name, extra_df in extra_tables or []:
        extra_path = tables_dir / rel_name
        extra_df.to_csv(extra_path, index=False)
        table_rel_paths.append(f"tables/{rel_name}")

    png_path = figures_dir / f"{figure_stem}.png"
    img = Image.new("RGB", (900, 600), color=rgb)
    img.save(png_path, format="PNG", dpi=(300, 300))

    svg_path = figures_dir / f"{figure_stem}.svg"
    svg_path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200">'
        f'<rect width="300" height="200" fill="rgb({rgb[0]},{rgb[1]},{rgb[2]})"/>'
        f'<text x="10" y="20">{run_id}:{figure_id}</text>'
        f"</svg>\n",
        encoding="utf-8",
    )

    run_meta = {
        "schema_version": "1.0",
        "tool": "validation.py",
        "run_id": run_id,
        "seed": 42,
        "parameters": {"endpoint_type": "time_to_event", "split_rule": "median"},
        "tables": table_rel_paths,
        "figures": [
            {
                "id": figure_id,
                "png": f"figures/{figure_stem}.png",
                "svg": f"figures/{figure_stem}.svg",
            }
        ],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta_path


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
    """写出标准 10x Genomics v3 稀疏目录。"""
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


# ===========================================================================
# R01–R10 黑盒反例回归测试（共 10 条）
# ===========================================================================


def test_r01_logistic_small_scale_score_ci_monotonic(tmp_path: Path) -> None:
    """R01：小尺度评分二分类逻辑回归必须满足 ci_lower <= or <= ci_upper 且正向强关联不穿 1。"""
    n = 60
    rng = np.random.default_rng(1001)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    signal = np.linspace(-2.0, 2.0, n)
    # 构造强正向关联且保留少量边界交错（避免完全分离，保证标准 MLE 收敛）
    y = np.array([0] * 27 + [0, 1, 0, 1, 0, 1] + [1] * 27, dtype=int)

    # 通过成对正交抵消构造总评分严格为小尺度 (~0.005 * signal)，同时单基因方差接近 1
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 26)]
    all_genes = sig_genes + bg_genes
    mat = np.zeros((len(all_genes), n), dtype=float)

    for pair_idx in range(5):
        raw_wave = np.sin((pair_idx + 1) * t + 0.3 * pair_idx)
        # Gram-Schmidt 正交化于常数项与 signal
        raw_wave = raw_wave - raw_wave.mean()
        raw_wave = raw_wave - (np.dot(raw_wave, signal) / np.dot(signal, signal)) * signal
        z_cancel = raw_wave / np.std(raw_wave)
        mat[pair_idx, :] = 6.0 + z_cancel + 0.005 * signal
        mat[pair_idx + 5, :] = 6.0 - z_cancel + 0.005 * signal

    for idx in range(len(sig_genes), len(all_genes)):
        mat[idx, :] = rng.normal(loc=6.0, scale=0.8, size=n)

    mat_df = pd.DataFrame(np.round(mat, 6), index=all_genes, columns=samples)
    mat_df.insert(0, "gene", mat_df.index)
    mat_csv = tmp_path / "small_scale_mat.csv"
    mat_df.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "small_scale_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "outcome": y,
        }
    ).to_csv(meta_csv, index=False)

    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_r01"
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
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "outcome",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--score-method",
            "zscore",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"R01 运行失败: stdout={proc.stdout} stderr={proc.stderr}"
    _parse_json_stdout(proc)

    scores_df = pd.read_csv(out_dir / "tables/patient_scores.csv")
    score_col = _find_col(scores_df, ("signature_score", "score"))
    score_std = float(scores_df[score_col].std())
    assert 0.0 < score_std < 0.05, (
        f"测试夹具未构造出小尺度评分（std={score_std}），无法有效覆盖 R01"
    )

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert not res_df.empty
    or_col = _find_col(res_df, ("or", "odds_ratio"))
    lo_col = _find_col(res_df, ("ci_low", "ci_lower", "or_ci_low", "lower_95"))
    hi_col = _find_col(res_df, ("ci_high", "ci_upper", "or_ci_high", "upper_95"))

    row0 = res_df.iloc[0]
    or_val = float(row0[or_col])
    ci_low = float(row0[lo_col])
    ci_high = float(row0[hi_col])
    assert ci_low <= or_val <= ci_high, (
        f"逻辑回归 OR 与 95% CI 必须单调递增，实际 ci_low={ci_low}, or={or_val}, ci_high={ci_high}"
    )
    assert ci_low > 1.0, (
        f"正向强关联小尺度评分的 95% CI 下限不得算穿 1，实际 ci_low={ci_low}, or={or_val}, ci_high={ci_high}"
    )


def test_r02_plotting_duplicate_figure_id_blocked_and_qualified_id_supported(
    tmp_path: Path,
) -> None:
    """R02：多 run 同名 figure_id 用裸 ID 绑定须退出码 20 拦截；改用 run_id:figure_id 精准配对且不串图。"""
    run1_dir = tmp_path / "run_alpha"
    run2_dir = tmp_path / "run_beta"
    meta1 = _make_dummy_run_bundle(
        run1_dir,
        run_id="val_os_1",
        figure_id="km_OS",
        figure_stem="km_os_alpha",
        rgb=(220, 60, 60),
    )
    meta2 = _make_dummy_run_bundle(
        run2_dir,
        run_id="val_os_2",
        figure_id="km_OS",
        figure_stem="km_os_beta",
        rgb=(50, 90, 210),
    )
    hash_alpha = _sha256_file(run1_dir / "figures/km_os_alpha.png")
    hash_beta = _sha256_file(run2_dir / "figures/km_os_beta.png")
    assert hash_alpha != hash_beta

    # A) 裸 figure_id 绑定歧义 -> 退出码 20，不产出脏报告
    ambig_spec = {
        "project_title": "多队列重名图 ID 拦截测试",
        "research_question": "检验多队列重复 figure_id 是否被前置拦截",
        "verdict": "confirmed",
        "verdict_summary": "双队列验证",
        "confirmed_findings": [
            {"text": "FINDING_AMBIGUOUS", "figure_id": "km_OS"},
        ],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["仅限测试"],
        "wetlab_priorities": ["复核"],
        "figure_notes": {"km_OS": "歧义图说明"},
    }
    ambig_spec_path = tmp_path / "ambig_spec.json"
    ambig_spec_path.write_text(
        json.dumps(ambig_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_block = tmp_path / "out_ambig"
    p_block = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(meta1),
            str(meta2),
            "--summary-spec",
            str(ambig_spec_path),
            "--output-dir",
            str(out_block),
            "--json",
        ],
    )
    err_payload = _assert_two_part_error(p_block, 20)
    assert err_payload.get("error_code") == "AMBIGUOUS_FIGURE_ID", (
        f"重名裸 figure_id 须返回 AMBIGUOUS_FIGURE_ID，实际: {err_payload}"
    )
    combined_err = p_block.stdout + "\n" + p_block.stderr
    assert "val_os_1:km_OS" in combined_err and "val_os_2:km_OS" in combined_err, (
        f"报错提示须列明可用限定编号 val_os_1:km_OS 与 val_os_2:km_OS: {combined_err}"
    )
    assert not (out_block / "report.md").exists(), "拦截失败时不得生成脏 report.md"
    assert not (out_block / "report.html").exists(), "拦截失败时不得生成脏 report.html"

    # B) 改用限定 ID "{run_id}:{figure_id}" 分别绑定两条发现 -> 返回 0 且绝不串图
    qual_spec = {
        "project_title": "多队列限定图 ID 配对测试",
        "research_question": "检验多队列使用 run_id:figure_id 精准配对",
        "verdict": "confirmed",
        "verdict_summary": "双队列均完成独立验证",
        "confirmed_findings": [
            {"text": "FINDING_COHORT_ALPHA", "figure_id": "val_os_1:km_OS"},
            {"text": "FINDING_COHORT_BETA", "figure_id": "val_os_2:km_OS"},
        ],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["队列来源不同"],
        "wetlab_priorities": ["先验队列复核"],
        "figure_notes": {
            "val_os_1:km_OS": "NOTE_FOR_COHORT_ALPHA",
            "val_os_2:km_OS": "NOTE_FOR_COHORT_BETA",
        },
    }
    qual_spec_path = tmp_path / "qual_spec.json"
    qual_spec_path.write_text(
        json.dumps(qual_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_ok = tmp_path / "out_qualified"
    p_ok = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(meta1),
            str(meta2),
            "--summary-spec",
            str(qual_spec_path),
            "--output-dir",
            str(out_ok),
            "--json",
        ],
    )
    assert p_ok.returncode == 0, (
        f"使用限定 ID 绑定两条发现应成功: stdout={p_ok.stdout} stderr={p_ok.stderr}"
    )
    _parse_json_stdout(p_ok)

    md_text = (out_ok / "report.md").read_text(encoding="utf-8")
    idx_alpha = md_text.find("FINDING_COHORT_ALPHA")
    idx_beta = md_text.find("FINDING_COHORT_BETA")
    assert idx_alpha != -1 and idx_beta != -1 and idx_alpha < idx_beta, (
        f"report.md 缺少两条发现正文: {md_text}"
    )

    section_alpha = md_text[idx_alpha:idx_beta]
    section_beta = md_text[idx_beta:]
    img_alpha_matches = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", section_alpha)
    img_beta_matches = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", section_beta)
    assert img_alpha_matches, f"第一条发现未配对到图片: {section_alpha}"
    assert img_beta_matches, f"第二条发现未配对到图片: {section_beta}"

    rel_alpha = img_alpha_matches[0]
    rel_beta = img_beta_matches[0]
    assert rel_alpha != rel_beta, f"两条不同队列发现发生了串图覆盖: {rel_alpha} == {rel_beta}"
    assert _sha256_file((out_ok / rel_alpha).resolve()) == hash_alpha, (
        f"第一条发现配对的图片内容与 val_os_1 不一致: {rel_alpha}"
    )
    assert _sha256_file((out_ok / rel_beta).resolve()) == hash_beta, (
        f"第二条发现配对的图片内容与 val_os_2 不一致: {rel_beta}"
    )
    assert "NOTE_FOR_COHORT_ALPHA" in section_alpha and "NOTE_FOR_COHORT_BETA" not in section_alpha
    assert "NOTE_FOR_COHORT_BETA" in section_beta

    html_text = (out_ok / "report.html").read_text(encoding="utf-8")
    html_imgs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert len(html_imgs) >= 2, f"report.html 应至少包含两张配对图: {html_imgs}"
    resolved_hashes = set()
    for src in html_imgs:
        assert src.startswith("data:image/png;base64,"), (
            f"report.html 图片必须内联为 data:image/png;base64, 格式: {src[:80]!r}"
        )
        raw_bytes = base64.b64decode(src.split(",", 1)[1], validate=True)
        resolved_hashes.add(hashlib.sha256(raw_bytes).hexdigest())
    assert hash_alpha in resolved_hashes and hash_beta in resolved_hashes, (
        "report.html 必须同时展示两个队列各自对应的图片，不得覆盖"
    )


def test_r03_validation_all_nan_and_constant_genes_excluded_from_coverage(
    tmp_path: Path,
) -> None:
    """R03：5 个特征基因中 4 个全 NaN 或 4 个全常数时，必须排除并触发覆盖率/数量不足拦截（退出码 20）。"""
    n = 30
    rng = np.random.default_rng(1003)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    signal = rng.normal(0.0, 1.0, size=n)

    sig_genes = [f"SIG{i:02d}" for i in range(1, 6)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 26)]
    all_genes = sig_genes + bg_genes

    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "severity": np.round(10.0 + 2.5 * signal + rng.normal(0, 0.3, n), 3),
        }
    ).to_csv(meta_csv, index=False)

    sig_json = tmp_path / "sig5.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # A) 5 个特征基因里 4 个整行全 NaN（仅 SIG01 有效）
    base_data = rng.normal(loc=6.0, scale=0.7, size=(len(all_genes), n))
    base_data[0, :] += 1.5 * signal
    nan_data = base_data.copy()
    nan_data[1:5, :] = np.nan
    nan_df = pd.DataFrame(nan_data, index=all_genes, columns=samples)
    nan_df.insert(0, "gene", nan_df.index)
    nan_mat_csv = tmp_path / "mat_all_nan.csv"
    nan_df.to_csv(nan_mat_csv, index=False)

    p_nan = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(nan_mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_nan"),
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
    nan_payload = _assert_two_part_error(p_nan, 20)
    nan_details = nan_payload.get("details", {})
    if "coverage" in nan_details and nan_details["coverage"] is not None:
        assert float(nan_details["coverage"]) < 0.3, (
            f"4/5 全 NaN 时 coverage 不得虚报为 1.0，实际 details={nan_details}"
        )
    if "n_matched" in nan_details and nan_details["n_matched"] is not None:
        assert int(nan_details["n_matched"]) == 1, (
            f"4/5 全 NaN 时有效匹配基因数应为 1，实际 details={nan_details}"
        )

    # B) 5 个特征基因里 4 个整行全常数（方差为 0，仅 SIG01 有效）
    const_data = base_data.copy()
    const_data[1:5, :] = 5.0
    const_df = pd.DataFrame(const_data, index=all_genes, columns=samples)
    const_df.insert(0, "gene", const_df.index)
    const_mat_csv = tmp_path / "mat_all_const.csv"
    const_df.to_csv(const_mat_csv, index=False)

    p_const = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(const_mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_const"),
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
    const_payload = _assert_two_part_error(p_const, 20)
    const_details = const_payload.get("details", {})
    if "coverage" in const_details and const_details["coverage"] is not None:
        assert float(const_details["coverage"]) < 0.3, (
            f"4/5 全常数时 coverage 不得虚报为 1.0，实际 details={const_details}"
        )
    if "n_matched" in const_details and const_details["n_matched"] is not None:
        assert int(const_details["n_matched"]) == 1, (
            f"4/5 全常数时有效匹配基因数应为 1，实际 details={const_details}"
        )


def test_r04_patient_id_leading_zero_preserved_and_missing_pid_not_merged(
    tmp_path: Path,
) -> None:
    """R04：纯数字患者编号 '01' 与 '1' 保持独立不被吞前导零合并；空 patient_id 被剔除留痕而非并成 'nan'。"""
    rng = np.random.default_rng(1004)
    # 27 位有效纯数字 ID 患者（明确包含 "01" 与 "1"）+ 3 条空 patient_id 记录
    valid_pids = ["01", "1"] + [f"{i:02d}" for i in range(2, 27)]
    assert len(valid_pids) == 27
    missing_count = 3
    total_rows = len(valid_pids) + missing_count

    samples = [f"S_{i:02d}" for i in range(1, total_rows + 1)]
    signal = rng.normal(0.0, 1.0, size=total_rows)
    severity = np.round(10.0 + 2.5 * signal + rng.normal(0, 0.3, total_rows), 3)

    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "pid_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )

    # 手工写出 CSV，确保 "01"、"1" 与空值严格以原始文本落盘
    meta_lines = ["sample_id,patient_id,severity"]
    for sid, pid, sev in zip(samples[:27], valid_pids, severity[:27]):
        meta_lines.append(f"{sid},{pid},{sev}")
    for idx in range(27, total_rows):
        meta_lines.append(f"{samples[idx]},,{severity[idx]}")
    meta_csv = tmp_path / "pid_meta.csv"
    meta_csv.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # A) validation.py run：验证 "01" 与 "1" 独立保留，3 条空值被剔除并在 attrition 留痕
    out_val = tmp_path / "out_val_pid"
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
            str(out_val),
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
    assert p_val.returncode == 0, f"R04 validation 失败: stdout={p_val.stdout} stderr={p_val.stderr}"
    _parse_json_stdout(p_val)

    scores_df = pd.read_csv(out_val / "tables/patient_scores.csv", dtype=str)
    pid_col = _find_col(scores_df, ("patient_id",))
    pids = scores_df[pid_col].tolist()
    assert len(pids) == 27, (
        f"应保留 27 位独立患者（含 '01' 与 '1'，剔除 3 行空值），实际为 {len(pids)}: {pids[:10]}"
    )
    assert "01" in pids and "1" in pids, (
        f"'01' 与 '1' 必须同时作为独立字符串患者保留，实际包含: {[p for p in pids if p in {'01', '1', '1.0'}]}"
    )
    lowered = {str(p).strip().lower() for p in pids}
    assert "nan" not in lowered and "" not in lowered and "none" not in lowered, (
        f"缺失 patient_id 不得被合并为 'nan' 虚拟患者: {pids}"
    )

    summary = json.loads((out_val / "validation_agent_summary.json").read_text("utf-8"))
    attrition = summary.get("attrition", {})
    assert attrition.get("missing_patient_id_dropped") == missing_count, (
        f"attrition 必须记录 missing_patient_id_dropped == {missing_count}，实际 summary={summary}"
    )
    assert summary.get("warnings"), "剔除缺失 patient_id 时须写入 warnings 留痕"

    # B) cohort.py qc：验证临床体检同样把 "01" 与 "1" 视为 2 位独立患者
    clin_csv = tmp_path / "clin_leading_zero.csv"
    clin_csv.write_text(
        "sample_id,patient_id,os_months,os_event\n"
        "S1,01,12.0,1\n"
        "S2,1,24.0,0\n"
        "S3,02,18.0,1\n"
        "S4,03,30.0,0\n",
        encoding="utf-8",
    )
    out_qc = tmp_path / "out_qc_pid"
    p_qc = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(clin_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(out_qc),
            "--json",
        ],
    )
    assert p_qc.returncode == 0, f"R04 cohort qc 失败: stdout={p_qc.stdout} stderr={p_qc.stderr}"
    qc_report = json.loads((out_qc / "qc_report.json").read_text("utf-8"))
    assert qc_report.get("unique_patients") == 4, (
        f"cohort qc 须将 '01' 与 '1' 识别为不同患者（总计 4 例），实际: {qc_report}"
    )


def test_r05_singlecell_partial_overlap_patients_not_treated_as_independent(
    tmp_path: Path,
) -> None:
    """R05：对照组 A/B/C 与病例组 A/B/D（2 例跨组重复、未满 3 对配对）须降级 exploratory_only 且禁出正式 P 值。"""
    rng = np.random.default_rng(1005)
    up_genes = [f"UPGENE{i:02d}" for i in range(1, 11)]
    dn_genes = [f"DNGENE{i:02d}" for i in range(1, 9)]
    hk_genes = [f"HKGENE{i:02d}" for i in range(1, 26)]
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + up_genes + dn_genes + hk_genes
    gene_idx = {g: i for i, g in enumerate(genes)}

    # 6 份样本覆盖 4 例患者：A、B 同时出现在 control 与 case（配对数 = 2 < 3），C 仅 control，D 仅 case
    sample_specs = [
        {"sample_id": "S_A_ctrl", "patient_id": "A", "group": "control", "batch": "B1"},
        {"sample_id": "S_B_ctrl", "patient_id": "B", "group": "control", "batch": "B2"},
        {"sample_id": "S_C_ctrl", "patient_id": "C", "group": "control", "batch": "B1"},
        {"sample_id": "S_A_case", "patient_id": "A", "group": "case", "batch": "B2"},
        {"sample_id": "S_B_case", "patient_id": "B", "group": "case", "batch": "B1"},
        {"sample_id": "S_D_case", "patient_id": "D", "group": "case", "batch": "B2"},
    ]

    manifest_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    for spec in sample_specs:
        sid = spec["sample_id"]
        pid = spec["patient_id"]
        group = spec["group"]
        batch = spec["batch"]
        n_fib, n_t, n_lq = 24, 16, 2
        total_cells = n_fib + n_t + n_lq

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
            mat[gene_idx[g], c_fib] = rng.poisson(lam=45 if group == "case" else 5, size=n_fib)
        for g in dn_genes:
            mat[gene_idx[g], c_fib] = rng.poisson(lam=5 if group == "case" else 42, size=n_fib)

        c_t = slice(n_fib, n_fib + n_t)
        mat[gene_idx["CD3D"], c_t] = rng.poisson(lam=58, size=n_t)
        mat[gene_idx["CD3E"], c_t] = rng.poisson(lam=52, size=n_t)
        mat[gene_idx["COL1A1"], c_t] = 0
        mat[gene_idx["DCN"], c_t] = 0

        c_lq = slice(n_fib + n_t, total_cells)
        mat[:, c_lq] = 0
        mat[gene_idx["MT-CO1"], c_lq] = 400
        mat[gene_idx[hk_genes[0]], c_lq] = 2

        barcodes = [f"{sid}_C{c:04d}-1" for c in range(total_cells)]
        m_dir = _write_10x_dir(tmp_path / "sc_overlap/matrices" / sid, mat, genes, barcodes)
        manifest_rows.append(
            {
                "matrix_id": f"M_{sid}",
                "matrix_path": str(m_dir),
                "patient_id": pid,
                "sample_ids": sid,
                "group": group,
                "batch": batch,
            }
        )
        meta_rows.append(
            {
                "patient_id": pid,
                "sample_id": sid,
                "group": group,
                "batch": batch,
            }
        )

    manifest_csv = tmp_path / "sc_overlap/manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    meta_csv = tmp_path / "sc_overlap/metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    markers_json = tmp_path / "sc_overlap/markers.json"
    markers_json.write_text(
        json.dumps({"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "sc_overlap_out"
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
    assert proc.returncode == 0, f"R05 运行失败: stdout={proc.stdout} stderr={proc.stderr}"
    _parse_json_stdout(proc)

    summary_text = (out_dir / "scrna_agent_summary.json").read_text(encoding="utf-8")
    assert "exploratory_only" in summary_text, (
        f"跨组部分重复患者且配对不足 3 对时必须降级为 exploratory_only: {summary_text}"
    )
    assert not (out_dir / "tables/pseudobulk_de.csv").exists(), (
        "跨组部分重复患者严禁按 6 例独立样本跑 PyDESeq2 产出 pseudobulk_de.csv"
    )
    exp_csv = out_dir / "tables/pseudobulk_exploratory.csv"
    assert exp_csv.is_file() and exp_csv.stat().st_size > 10, (
        "降级后必须产出 tables/pseudobulk_exploratory.csv"
    )
    exp_df = pd.read_csv(exp_csv)
    for col in exp_df.columns:
        if col.lower() in ("pvalue", "p_value", "pval", "padj", "fdr", "bh_fdr", "qvalue"):
            assert exp_df[col].isna().all(), (
                f"exploratory_only 模式不得输出正式 P 值，列 {col} 必须全为空"
            )


def test_r06_cohort_qc_epv_uses_unique_patients_and_geo_rnaseq_and_nan_counts(
    tmp_path: Path,
) -> None:
    """R06：去重患者数计算 EPV、GEO RNA-seq 识别为 rnaseq_normalized、含 NaN/inf 计数矩阵被 bulk_de 拦截。"""
    # (a) 2 位患者（A 有 20 条重复行且事件均为 1，B 为 0）-> unique_patients=2, n_events=1, max_covariates_epv10=0
    dup_rows = [
        {"sample_id": f"SA_{i:02d}", "patient_id": "P_A", "os_months": 12.0, "os_event": 1}
        for i in range(1, 21)
    ] + [{"sample_id": "SB_01", "patient_id": "P_B", "os_months": 24.0, "os_event": 0}]
    dup_csv = tmp_path / "dup_clinical.csv"
    pd.DataFrame(dup_rows).to_csv(dup_csv, index=False)

    out_epv = tmp_path / "out_epv"
    p_epv = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(dup_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(out_epv),
            "--json",
        ],
    )
    assert p_epv.returncode == 0, f"R06(a) 失败: stdout={p_epv.stdout} stderr={p_epv.stderr}"
    qc_report = json.loads((out_epv / "qc_report.json").read_text(encoding="utf-8"))
    assert qc_report.get("unique_patients") == 2, f"去重独立患者数应为 2: {qc_report}"
    assert qc_report.get("n_events") == 1, (
        f"n_events 必须按去重患者计算为 1（绝不是 20）: {qc_report}"
    )
    assert qc_report.get("max_covariates_epv10") == 0, (
        f"max_covariates_epv10 必须为 0（绝不是 2）: {qc_report}"
    )

    # (b) GEO Series Matrix 含 high throughput sequencing -> rnaseq_normalized
    geo_path = tmp_path / "GSE99888_series_matrix.txt"
    geo_path.write_text(
        '!Series_title\t"Synthetic Bulk RNA-seq Cohort"\n'
        '!Series_geo_accession\t"GSE99888"\n'
        '!Series_type\t"Expression profiling by high throughput sequencing"\n'
        '!Sample_geo_accession\t"GSM1001"\t"GSM1002"\n'
        '!Sample_title\t"Patient_1"\t"Patient_2"\n'
        "!series_matrix_table_begin\n"
        '"ID_REF"\t"GSM1001"\t"GSM1002"\n'
        '"COL1A1"\t11.2\t13.4\n'
        "!series_matrix_table_end\n",
        encoding="utf-8",
    )
    out_geo = tmp_path / "out_geo_rnaseq"
    p_geo = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(geo_path),
            "--output-dir",
            str(out_geo),
            "--offline",
            "--json",
        ],
    )
    assert p_geo.returncode == 0, f"R06(b) 失败: stdout={p_geo.stdout} stderr={p_geo.stderr}"
    screening = json.loads((out_geo / "screening_result.json").read_text(encoding="utf-8"))
    cohorts = screening.get("cohorts", [])
    assert len(cohorts) == 1
    data_types = cohorts[0].get("data_types", [])
    assert "rnaseq_normalized" in data_types and "microarray_normalized" not in data_types, (
        f"高通量测序 GEO Series Matrix 应识别为 rnaseq_normalized，实际: {data_types}"
    )

    # (c) 含 NaN 或 inf 的计数矩阵送 cohort.py qc --purpose bulk_de -> 退出码 20
    samples = [f"S{i}" for i in range(1, 7)]
    meta_bulk = tmp_path / "meta_bulk.csv"
    pd.DataFrame(
        [
            {"sample_id": s, "patient_id": f"P{i}", "group": "case" if i > 3 else "control"}
            for i, s in enumerate(samples, 1)
        ]
    ).to_csv(meta_bulk, index=False)

    rng = np.random.default_rng(1006)
    base_counts = rng.integers(10, 300, size=(15, len(samples))).astype(float)
    genes = [f"G{i:02d}" for i in range(1, 16)]

    for tag, bad_val in (("nan", np.nan), ("inf", np.inf)):
        bad_mat = base_counts.copy()
        bad_mat[0, 0] = bad_val
        df_bad = pd.DataFrame(bad_mat, index=genes, columns=samples)
        df_bad.insert(0, "gene", df_bad.index)
        mat_path = tmp_path / f"counts_with_{tag}.csv"
        df_bad.to_csv(mat_path, index=False)

        p_bad = _run_script(
            "cohort.py",
            [
                "qc",
                "--purpose",
                "bulk_de",
                "--matrix",
                str(mat_path),
                "--metadata",
                str(meta_bulk),
                "--sample-col",
                "sample_id",
                "--patient-col",
                "patient_id",
                "--group-col",
                "group",
                "--output-dir",
                str(tmp_path / f"out_bad_{tag}"),
                "--json",
            ],
        )
        _assert_two_part_error(p_bad, 20)


def test_r07_validation_all_false_signature_blocked_and_multivariate_metrics_distinct(
    tmp_path: Path,
) -> None:
    """R07：全 False 特征 CSV 拦截（20）；二分类多因素 ROC-AUC 与连续多因素 Spearman rho 须反映真实多因素口径。"""
    rng = np.random.default_rng(1007)
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]

    # (a) 含 selected 列且全为 False 的特征 CSV -> 退出码 20 (NO_SELECTED_SIGNATURE_GENES)
    n_a = 30
    samples_a = [f"SA{i:02d}" for i in range(1, n_a + 1)]
    sig_a = rng.normal(0.0, 1.0, size=n_a)
    mat_a = _make_bulk_matrix(
        tmp_path / "mat_a.csv", samples_a, sig_genes + bg_genes, sig_a, set(sig_genes)
    )
    meta_a = tmp_path / "meta_a.csv"
    pd.DataFrame(
        {
            "sample_id": samples_a,
            "patient_id": [f"PA{i:02d}" for i in range(1, n_a + 1)],
            "sev": np.round(5.0 + sig_a, 3),
        }
    ).to_csv(meta_a, index=False)
    sig_all_false = tmp_path / "sig_all_false.csv"
    pd.DataFrame({"gene": sig_genes, "selected": [False] * len(sig_genes)}).to_csv(
        sig_all_false, index=False
    )
    p_false = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_a),
            "--metadata",
            str(meta_a),
            "--signature",
            str(sig_all_false),
            "--output-dir",
            str(tmp_path / "out_false"),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "sev",
            "--value-col",
            "sev",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    false_payload = _assert_two_part_error(p_false, 20)
    assert false_payload.get("error_code") == "NO_SELECTED_SIGNATURE_GENES", (
        f"全 selected=False 须返回 NO_SELECTED_SIGNATURE_GENES，实际: {false_payload}"
    )

    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # (b) 二分类多因素逻辑回归：age 强预测结局，signature_score 弱相关 -> 多因素 ROC-AUC 显著高于单因素
    n_b = 80
    samples_b = [f"SB{i:02d}" for i in range(1, n_b + 1)]
    y_b = np.array([0] * 40 + [1] * 40, dtype=int)
    weak_sig = 0.2 * (2 * y_b - 1) + rng.normal(0.0, 1.2, size=n_b)
    strong_age = np.where(y_b == 1, 72.0, 32.0) + rng.normal(0.0, 4.0, size=n_b)

    mat_b = _make_bulk_matrix(
        tmp_path / "mat_b.csv",
        samples_b,
        sig_genes + bg_genes,
        weak_sig,
        set(sig_genes),
        seed=207,
    )
    meta_b = tmp_path / "meta_b.csv"
    pd.DataFrame(
        {
            "sample_id": samples_b,
            "patient_id": [f"PB{i:02d}" for i in range(1, n_b + 1)],
            "outcome": y_b,
            "age": np.round(strong_age, 2),
        }
    ).to_csv(meta_b, index=False)

    out_b = tmp_path / "out_mv_binary"
    p_b = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_b),
            "--metadata",
            str(meta_b),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_b),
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
            "--covariates",
            "age",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_b.returncode == 0, f"R07(b) 失败: stdout={p_b.stdout} stderr={p_b.stderr}"
    res_b = pd.read_csv(out_b / "tables/validation_results.csv")
    model_col_b = _find_col(res_b, ("model", "analysis_type"))
    auc_col = _find_col(res_b, ("roc_auc", "auc"))
    uv_rows_b = res_b[res_b[model_col_b].astype(str).str.contains("univariate", case=False)]
    mv_rows_b = res_b[res_b[model_col_b].astype(str).str.contains("multivariate", case=False)]
    assert not uv_rows_b.empty and not mv_rows_b.empty, (
        f"二分类结果须同时包含单因素与多因素行: {res_b}"
    )
    uv_auc = float(uv_rows_b.iloc[0][auc_col])
    mv_auc = float(mv_rows_b.iloc[0][auc_col])
    assert mv_auc > uv_auc + 0.15 and mv_auc > 0.90, (
        f"多因素逻辑回归 roc_auc 应显著高于单因素（uv_auc={uv_auc:.4f}, mv_auc={mv_auc:.4f}），不得照抄单因素 AUC"
    )

    # (c) 连续结局多因素回归：后 20 例协变量 age 缺失且呈反向关联，多因素 spearman_rho 须按实际子集重算
    n_c = 60
    samples_c = [f"SC{i:02d}" for i in range(1, n_c + 1)]
    sig_c = rng.normal(0.0, 1.0, size=n_c)
    age_c: list[float | None] = [round(float(40 + rng.normal(0, 8)), 2) for _ in range(40)] + [
        None
    ] * 20
    y_c = np.zeros(n_c, dtype=float)
    y_c[:40] = 10.0 + 3.0 * sig_c[:40] + 0.05 * np.array(age_c[:40], dtype=float) + rng.normal(0, 0.3, 40)
    y_c[40:] = 10.0 - 5.0 * sig_c[40:] + rng.normal(0, 0.3, 20)

    mat_c = _make_bulk_matrix(
        tmp_path / "mat_c.csv",
        samples_c,
        sig_genes + bg_genes,
        sig_c,
        set(sig_genes),
        seed=307,
    )
    meta_c = tmp_path / "meta_c.csv"
    pd.DataFrame(
        {
            "sample_id": samples_c,
            "patient_id": [f"PC{i:02d}" for i in range(1, n_c + 1)],
            "severity": np.round(y_c, 3),
            "age": age_c,
        }
    ).to_csv(meta_c, index=False)

    out_c = tmp_path / "out_mv_cont"
    p_c = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_c),
            "--metadata",
            str(meta_c),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_c),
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
            "--covariates",
            "age",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_c.returncode == 0, f"R07(c) 失败: stdout={p_c.stdout} stderr={p_c.stderr}"
    res_c = pd.read_csv(out_c / "tables/validation_results.csv")
    model_col_c = _find_col(res_c, ("model", "analysis_type"))
    n_col_c = _find_col(res_c, ("n_patients", "n"))
    rho_col_c = _find_col(res_c, ("spearman_rho", "spearman_r", "rho"))
    uv_rows_c = res_c[res_c[model_col_c].astype(str).str.contains("univariate", case=False)]
    mv_rows_c = res_c[res_c[model_col_c].astype(str).str.contains("multivariate", case=False)]
    assert not uv_rows_c.empty and not mv_rows_c.empty, (
        f"连续结局结果须同时包含单因素与多因素行: {res_c}"
    )
    uv_n = int(uv_rows_c.iloc[0][n_col_c])
    mv_n = int(mv_rows_c.iloc[0][n_col_c])
    uv_rho = float(uv_rows_c.iloc[0][rho_col_c])
    mv_rho = float(mv_rows_c.iloc[0][rho_col_c])
    assert uv_n == 60 and mv_n == 40, f"单因素应为 60 例、多因素子集应为 40 例，实际 {uv_n} vs {mv_n}"
    assert abs(mv_rho - uv_rho) > 0.25 and mv_rho > 0.70, (
        f"多因素行 spearman_rho 须按实际 40 例完整子集计算（uv_rho={uv_rho:.4f}, mv_rho={mv_rho:.4f}）"
    )


def test_r08_plotting_confirmed_empty_blocked_privacy_header_and_no_raw_echo(
    tmp_path: Path,
) -> None:
    """R08：confirmed 空发现拦截(20)；中文隐私列名底表不露个体行；非法二分类文本零回显。"""
    # (a) verdict="confirmed" 且 confirmed_findings=[] -> 退出码 20
    run_a = _make_dummy_run_bundle(tmp_path / "run_a", run_id="val_r08_a")
    bad_spec = {
        "project_title": "空发现自相矛盾测试",
        "research_question": "检验 confirmed 空发现拦截",
        "verdict": "confirmed",
        "verdict_summary": "自称已确认但未列任何发现",
        "confirmed_findings": [],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["测试"],
        "wetlab_priorities": ["测试"],
        "figure_notes": {},
    }
    bad_spec_path = tmp_path / "bad_confirmed_spec.json"
    bad_spec_path.write_text(json.dumps(bad_spec, ensure_ascii=False), encoding="utf-8")
    out_a = tmp_path / "out_confirmed_empty"
    p_a = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(run_a),
            "--summary-spec",
            str(bad_spec_path),
            "--output-dir",
            str(out_a),
            "--json",
        ],
    )
    payload_a = _assert_two_part_error(p_a, 20)
    assert payload_a.get("error_code") == "CONFIRMED_WITHOUT_FINDINGS", (
        f"confirmed 空发现须返回 CONFIRMED_WITHOUT_FINDINGS，实际: {payload_a}"
    )
    assert not (out_a / "report.md").exists() and not (out_a / "report.html").exists()

    # (b) 含中文列名 `患者编号` 的个体底表不得在 report.md / report.html 露出个体明细
    cn_patient_df = pd.DataFrame(
        [
            {"患者编号": "PT_CN_SECRET_8801", "评分": 1.85},
            {"患者编号": "PT_CN_SECRET_8802", "评分": -0.92},
        ]
    )
    run_b = _make_dummy_run_bundle(
        tmp_path / "run_b",
        run_id="val_r08_b",
        extra_tables=[("cn_patient_scores.csv", cn_patient_df)],
    )
    ok_spec = {
        "project_title": "中文患者编号隐私屏蔽测试",
        "research_question": "检验中文患者编号底表不露出个体明细",
        "verdict": "confirmed",
        "verdict_summary": "汇总验证通过",
        "confirmed_findings": ["高评分与生存期缩短相关"],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["测试局限"],
        "wetlab_priorities": ["复核"],
        "figure_notes": {},
    }
    ok_spec_path = tmp_path / "ok_privacy_spec.json"
    ok_spec_path.write_text(json.dumps(ok_spec, ensure_ascii=False), encoding="utf-8")
    out_b = tmp_path / "out_privacy_cn"
    p_b = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(run_b),
            "--summary-spec",
            str(ok_spec_path),
            "--output-dir",
            str(out_b),
            "--json",
        ],
    )
    assert p_b.returncode == 0, f"R08(b) 失败: stdout={p_b.stdout} stderr={p_b.stderr}"
    md_text = (out_b / "report.md").read_text(encoding="utf-8")
    html_text = (out_b / "report.html").read_text(encoding="utf-8")
    for secret_pid in ("PT_CN_SECRET_8801", "PT_CN_SECRET_8802"):
        assert secret_pid not in md_text, f"report.md 泄露了中文患者编号表个体行: {secret_pid}"
        assert secret_pid not in html_text, f"report.html 泄露了中文患者编号表个体行: {secret_pid}"

    # (c) 非法二分类文本在 cohort.py qc 与 validation.py run 中均返回 20 且零回显
    secret_note = "PRIVATE_NOTE_SECRET_999"
    n_c = 20
    samples_c = [f"S{i:02d}" for i in range(1, n_c + 1)]
    events_c: list[Any] = [0] * 10 + [1] * 9 + [secret_note]
    meta_bad_bin = tmp_path / "meta_bad_bin.csv"
    pd.DataFrame(
        {
            "sample_id": samples_c,
            "patient_id": [f"P{i:02d}" for i in range(1, n_c + 1)],
            "met_5yr": events_c,
        }
    ).to_csv(meta_bad_bin, index=False)

    p_qc_bad = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(meta_bad_bin),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "binary",
            "--event-col",
            "met_5yr",
            "--output-dir",
            str(tmp_path / "out_qc_bad_bin"),
            "--json",
        ],
    )
    _assert_two_part_error(p_qc_bad, 20)
    assert secret_note not in p_qc_bad.stdout, "cohort.py qc stdout 不得回显非法原始临床文本"
    assert secret_note not in p_qc_bad.stderr, "cohort.py qc stderr 不得回显非法原始临床文本"

    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    mat_bad_bin = _make_bulk_matrix(
        tmp_path / "mat_bad_bin.csv",
        samples_c,
        sig_genes + bg_genes,
        np.linspace(-1.0, 1.0, n_c),
        set(sig_genes),
    )
    sig_json = tmp_path / "sig_r08.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    p_val_bad = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_bad_bin),
            "--metadata",
            str(meta_bad_bin),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_val_bad_bin"),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "met_5yr",
            "--event-col",
            "met_5yr",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    _assert_two_part_error(p_val_bad, 20)
    assert secret_note not in p_val_bad.stdout, "validation.py stdout 不得回显非法原始临床文本"
    assert secret_note not in p_val_bad.stderr, "validation.py stderr 不得回显非法原始临床文本"


def test_r09_interpretation_manual_distinguishes_inconclusive_vs_negative_and_readme_target() -> (
    None
):
    """R09+R08：专家手册证据分级表显式拆分阴性证伪 vs 证据不足；README 示例修正 --target-celltype。"""
    interp_path = REPO_ROOT / "references/interpretation.md"
    assert interp_path.is_file(), "缺少 references/interpretation.md"
    interp_text = interp_path.read_text(encoding="utf-8")

    # 提取 Markdown 表格数据行（排除分隔线），按前两列（档位名/代号）识别独立定性档位
    table_rows = [
        line.strip()
        for line in interp_text.splitlines()
        if line.strip().startswith("|")
        and not re.fullmatch(r"[\|\s:\-]+", line.strip())
    ]

    def _tier_head(row: str) -> str:
        cells = [c.strip() for c in row.strip("|").split("|")]
        return " | ".join(cells[:2])

    negative_rows = [
        row
        for row in table_rows
        if re.search(r"(阴性结果|证伪|negative_stop|阴性)", _tier_head(row))
        and not re.search(r"(证据不足|无法验证|inconclusive)", _tier_head(row))
    ]
    inconclusive_rows = [
        row
        for row in table_rows
        if re.search(r"(证据不足|无法验证|inconclusive)", _tier_head(row))
    ]
    assert negative_rows, (
        "references/interpretation.md 证据分级表缺少独立的“阴性结果（假说被证伪）”档位行"
    )
    assert inconclusive_rows, (
        "references/interpretation.md 证据分级表必须拆分出独立的“证据不足 / 无法验证”档位行"
    )
    assert set(negative_rows).isdisjoint(set(inconclusive_rows)), (
        "“阴性结果（假说被证伪）”与“证据不足 / 无法验证”必须为两条独立定性档位，不得混为同一行"
    )
    assert re.search(r"(补|补充).{0,15}队列", interp_text) and re.search(
        r"(止损|证伪)", interp_text
    ), "references/interpretation.md 须明确区分直接止损与补合格队列再测的后续动作"

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file(), "缺少 README.md"
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "--target-celltype Macrophage" not in readme_text, (
        "README.md 示例不得再对默认内置标志基因表传不存在的 --target-celltype Macrophage"
    )
    assert "--target-celltype Myeloid" in readme_text, (
        "README.md 示例应使用默认内置表真实存在的 --target-celltype Myeloid"
    )
    assert "--markers-file" in readme_text, (
        "README.md 应说明自定义细分亚群时通过 --markers-file 传入"
    )


def test_r10_pyproject_version_011() -> None:
    """R10：核查 pyproject.toml 版本号已更新为 0.3.0。"""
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
        data = tomllib.loads(text)
        version = data.get("project", {}).get("version")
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
