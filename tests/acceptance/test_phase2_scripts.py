"""第二阶段黑盒验收测试：4 个精干计算脚本（cohort / singlecell / validation / plotting）。

严格依据 `.devflow/BRIEF.md` 与 `.devflow/INTERFACE.md` 第 6 章对外契约编写：
- 全部通过 `subprocess.run([sys.executable, ...])` 外部进程调用，零内部模块导入，零 mock；
- 全部使用 `tmp_path` 现造离线轻量合成夹具，无需外网即可秒级运行；
- 覆盖正常主路径、边界条件、错误路径（精确退出码 0/2/20/40 与双段式大白话报错）、
  反向安全用例（密钥与 URL 编码变体零泄露、输入只读、stdout 禁吐患者明细、HTML XSS 转义、
  资产越界与 symlink 拦截）及中文/空格路径端到端兼容。
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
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
    """验证 INTERFACE §6.1 退出码与双段式大白话报错契约。"""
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


def _assert_png_300dpi(path: Path) -> None:
    assert path.is_file() and path.stat().st_size > 1024, f"PNG 图缺失或过小: {path}"
    with Image.open(path) as img:
        width, height = img.size
        assert width >= 500 and height >= 350, (
            f"PNG 分辨率过低 ({width}x{height}): {path}"
        )
        dpi = img.info.get("dpi")
        assert dpi is not None, f"PNG 缺少 DPI 元数据: {path}"
        assert dpi[0] >= 295 and dpi[1] >= 295, f"PNG DPI 须 >= 300，实际为 {dpi}: {path}"


def _assert_valid_svg(path: Path) -> None:
    assert path.is_file() and path.stat().st_size > 100, f"SVG 图缺失或过小: {path}"
    text = path.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.tag.lower().endswith("svg"), f"SVG 根标签非法 ({root.tag}): {path}"


def _assert_figures_have_png300_and_svg(figures_dir: Path) -> tuple[list[Path], list[Path]]:
    assert figures_dir.is_dir(), f"缺少 figures 目录: {figures_dir}"
    pngs = sorted(figures_dir.glob("*.png"))
    svgs = sorted(figures_dir.glob("*.svg"))
    assert pngs, f"figures/ 下未生成任何 .png 图表: {figures_dir}"
    assert svgs, f"figures/ 下未生成任何 .svg 矢量图: {figures_dir}"
    for p in pngs:
        _assert_png_300dpi(p)
    for s in svgs:
        _assert_valid_svg(s)
    return pngs, svgs


def _secret_variants(raw_secrets: list[str]) -> list[str]:
    variants: set[str] = set()
    for raw in raw_secrets:
        variants.add(raw)
        variants.add(urllib.parse.quote(raw, safe=""))
        variants.add(urllib.parse.quote(raw))
        variants.add(urllib.parse.quote_plus(raw))
    return sorted(variants)


def _assert_no_secret_leak(
    raw_secrets: list[str],
    *,
    texts: list[str] | None = None,
    dirs: list[Path] | None = None,
) -> None:
    variants = _secret_variants(raw_secrets)
    for idx, txt in enumerate(texts or []):
        for v in variants:
            assert v not in txt, f"终端文本 #{idx} 泄露敏感值或其 URL 编码变体: {v!r}"
    for root_dir in dirs or []:
        if not root_dir.exists():
            continue
        for file_path in root_dir.rglob("*"):
            if not file_path.is_file() or file_path.is_symlink():
                continue
            content = file_path.read_bytes().decode("utf-8", errors="ignore")
            for v in variants:
                assert v not in content, (
                    f"产物文件 {file_path} 泄露敏感值或其 URL 编码变体: {v!r}"
                )


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    pytest.fail(f"表缺少预期列之一 {candidates}，实际列为 {list(df.columns)}")


def _extract_signature_genes(sig_json_path: Path) -> list[str]:
    payload = json.loads(sig_json_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [str(x) for x in payload]
    if isinstance(payload, dict):
        for key in ("genes", "signature_genes", "selected_genes", "markers"):
            val = payload.get(key)
            if isinstance(val, list):
                if val and isinstance(val[0], dict):
                    return [str(item.get("gene") or item.get("symbol")) for item in val]
                return [str(x) for x in val]
    pytest.fail(f"无法从 signature_genes.json 提取基因列表: {payload}")


# ---------------------------------------------------------------------------
# 离线轻量合成数据生成器
# ---------------------------------------------------------------------------


def _write_gzip_deterministic(path: Path, raw_bytes: bytes) -> None:
    """以 mtime=0 写入 gzip，保证相同内容产生完全一致的 SHA-256。"""
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(raw_bytes)


def _write_10x_dir(
    target_dir: Path,
    counts_gene_by_cell: np.ndarray,
    gene_names: list[str],
    barcodes: list[str],
) -> Path:
    """写出标准 10x Genomics v3 稀疏目录（不依赖 anndata，确定性字节流）。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    csc = sparse.csc_matrix(counts_gene_by_cell.astype(np.int32))
    mtx_buf = io.BytesIO()
    scipy_io.mmwrite(mtx_buf, csc)
    _write_gzip_deterministic(target_dir / "matrix.mtx.gz", mtx_buf.getvalue())

    features_lines = "\n".join(
        f"ENSG{idx:011d}\t{g}\tGene Expression" for idx, g in enumerate(gene_names, 1)
    ) + "\n"
    _write_gzip_deterministic(
        target_dir / "features.tsv.gz", features_lines.encode("utf-8")
    )

    barcodes_lines = "\n".join(barcodes) + "\n"
    _write_gzip_deterministic(
        target_dir / "barcodes.tsv.gz", barcodes_lines.encode("utf-8")
    )
    return target_dir


def _build_scrna_dataset(
    base_dir: Path,
    *,
    patient_specs: list[dict[str, Any]],
    single_patient_spike_id: str | None = None,
    include_duplicates_for_first: bool = False,
) -> tuple[Path, Path, Path, Path]:
    """构造可快速跑通全流程的 10x 稀疏单细胞合成数据集与清单/标志基因/GMT。"""
    rng = np.random.default_rng(2026)

    up_genes = [f"UPGENE{i:02d}" for i in range(1, 13)]
    dn_genes = [f"DNGENE{i:02d}" for i in range(1, 9)]
    hk_genes = [f"HKGENE{i:02d}" for i in range(1, 31)]
    unk_genes = [f"UNKM{i:02d}" for i in range(1, 7)]
    consistent_genes = [f"CONSIST{i:02d}" for i in range(1, 7)]
    genes = (
        ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1", "SPIKE_ONE_PATIENT"]
        + consistent_genes
        + up_genes
        + dn_genes
        + unk_genes
        + hk_genes
    )
    gene_idx = {g: i for i, g in enumerate(genes)}

    manifest_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    first_dir: Path | None = None

    for p_idx, spec in enumerate(patient_specs):
        pid = spec["patient_id"]
        group = spec["group"]
        batch = spec["batch"]
        n_fib = int(spec.get("n_fib", 24))
        n_t = int(spec.get("n_t", 16))
        n_unk = int(spec.get("n_unk", 12))
        n_lowq = 2
        total_cells = n_fib + n_t + n_unk + n_lowq

        mat = rng.poisson(lam=1.2, size=(len(genes), total_cells)).astype(np.int32)
        # 管家基因保证正常表达深度与表达基因数
        for g in hk_genes:
            mat[gene_idx[g], :] = rng.poisson(lam=14, size=total_cells)
        mat[gene_idx["MT-CO1"], :] = rng.poisson(lam=3, size=total_cells)

        # 簇 1: Fibroblast (目标亚群)
        c_fib = slice(0, n_fib)
        mat[gene_idx["COL1A1"], c_fib] = rng.poisson(lam=55, size=n_fib)
        mat[gene_idx["DCN"], c_fib] = rng.poisson(lam=48, size=n_fib)
        mat[gene_idx["CD3D"], c_fib] = 0
        mat[gene_idx["CD3E"], c_fib] = 0
        for g in consistent_genes:
            mat[gene_idx[g], c_fib] = rng.poisson(lam=38, size=n_fib)
        for g in up_genes:
            lam = 46 if group == "case" else 5
            mat[gene_idx[g], c_fib] = rng.poisson(lam=lam, size=n_fib)
        for g in dn_genes:
            lam = 5 if group == "case" else 42
            mat[gene_idx[g], c_fib] = rng.poisson(lam=lam, size=n_fib)

        # 单患者极端主导基因测试开关
        if single_patient_spike_id is not None:
            if pid == single_patient_spike_id:
                mat[gene_idx["SPIKE_ONE_PATIENT"], c_fib] = rng.poisson(
                    lam=500, size=n_fib
                )
            else:
                mat[gene_idx["SPIKE_ONE_PATIENT"], :] = 0
        else:
            mat[gene_idx["SPIKE_ONE_PATIENT"], :] = rng.poisson(lam=1, size=total_cells)

        # 簇 2: T_cell
        c_t = slice(n_fib, n_fib + n_t)
        mat[gene_idx["CD3D"], c_t] = rng.poisson(lam=58, size=n_t)
        mat[gene_idx["CD3E"], c_t] = rng.poisson(lam=52, size=n_t)
        mat[gene_idx["COL1A1"], c_t] = 0
        mat[gene_idx["DCN"], c_t] = 0
        for g in consistent_genes:
            mat[gene_idx[g], c_t] = rng.poisson(lam=1, size=n_t)

        # 簇 3: Unknown (无对应 markers，应标定为 Unknown)
        c_unk = slice(n_fib + n_t, n_fib + n_t + n_unk)
        for g in unk_genes:
            mat[gene_idx[g], c_unk] = rng.poisson(lam=50, size=n_unk)
        for g in ("COL1A1", "DCN", "CD3D", "CD3E", *consistent_genes):
            mat[gene_idx[g], c_unk] = 0

        # 2 个低质量细胞（高线粒体，供 QC 过滤）
        c_lq = slice(n_fib + n_t + n_unk, total_cells)
        mat[:, c_lq] = 0
        mat[gene_idx["MT-CO1"], c_lq] = 400
        mat[gene_idx[hk_genes[0]], c_lq] = 2

        barcodes = [f"{pid}_CELL{c:04d}-1" for c in range(total_cells)]
        m_dir = _write_10x_dir(base_dir / "matrices" / pid, mat, genes, barcodes)
        if p_idx == 0:
            first_dir = m_dir

        manifest_rows.append(
            {
                "matrix_id": f"M_{pid}",
                "matrix_path": str(m_dir),
                "patient_id": pid,
                "sample_ids": f"S_{pid}",
                "group": group,
                "batch": batch,
            }
        )
        meta_rows.append(
            {
                "patient_id": pid,
                "sample_id": f"S_{pid}",
                "group": group,
                "batch": batch,
            }
        )

    if include_duplicates_for_first and first_dir is not None:
        # 重复 1：规范化后相同路径（含 /./）
        manifest_rows.append(
            {
                "matrix_id": "M_DUP_SAME_PATH",
                "matrix_path": str(first_dir.parent / "." / first_dir.name),
                "patient_id": patient_specs[0]["patient_id"],
                "sample_ids": f"S_{patient_specs[0]['patient_id']}_alias",
                "group": patient_specs[0]["group"],
                "batch": patient_specs[0]["batch"],
            }
        )
        # 重复 2：不同路径但内容完全相同的矩阵拷贝（SHA-256 去重）
        dup_dir = base_dir / "matrices_mirror" / f"{first_dir.name}_copy"
        shutil.copytree(first_dir, dup_dir)
        manifest_rows.append(
            {
                "matrix_id": "M_DUP_SAME_HASH",
                "matrix_path": str(dup_dir),
                "patient_id": patient_specs[0]["patient_id"],
                "sample_ids": f"S_{patient_specs[0]['patient_id']}_mirror",
                "group": patient_specs[0]["group"],
                "batch": patient_specs[0]["batch"],
            }
        )

    manifest_csv = base_dir / "manifest_samples.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)

    metadata_csv = base_dir / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(metadata_csv, index=False)

    markers_json = base_dir / "markers.json"
    markers_json.write_text(
        json.dumps(
            {
                "Fibroblast": ["COL1A1", "DCN"],
                "T_cell": ["CD3D", "CD3E"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    gmt_path = base_dir / "local_pathways.gmt"
    gmt_lines = [
        "\t".join(["HALLMARK_ECM_REMODELING", "Synthetic ECM pathway", *up_genes]),
        "\t".join(["HALLMARK_IMMUNE_SUPPRESSION", "Synthetic down pathway", *dn_genes]),
        "\t".join(["HALLMARK_HOUSEKEEPING", "Synthetic control pathway", *hk_genes[:12]]),
    ]
    gmt_path.write_text("\n".join(gmt_lines) + "\n", encoding="utf-8")

    return manifest_csv, metadata_csv, markers_json, gmt_path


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


def _make_dummy_run_bundle(run_dir: Path) -> Path:
    """为 plotting.py 构造合法、非空、300 dpi PNG + SVG + CSV 底表的上游 run_meta.json。"""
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

    png_path = figures_dir / "km_os.png"
    img = Image.new("RGB", (900, 600), color=(245, 248, 252))
    img.save(png_path, format="PNG", dpi=(300, 300))

    svg_path = figures_dir / "km_os.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200">'
        '<rect width="300" height="200" fill="#f5f8fc"/>'
        '<line x1="20" y1="180" x2="280" y2="30" stroke="#1f4e79" stroke-width="2"/>'
        "</svg>\n",
        encoding="utf-8",
    )

    run_meta = {
        "schema_version": "1.0",
        "tool": "validation.py",
        "run_id": "val_os_001",
        "seed": 42,
        "parameters": {"endpoint_type": "time_to_event", "split_rule": "median"},
        "tables": ["tables/validation_results.csv"],
        "figures": [
            {
                "id": "km_os",
                "png": "figures/km_os.png",
                "svg": "figures/km_os.svg",
            }
        ],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta_path


# ===========================================================================
# 一、scripts/cohort.py 黑盒验收测试（6 条）
# ===========================================================================


def test_01_cohort_screen_tcga_target_dedup_and_capabilities(tmp_path: Path) -> None:
    """TCGA 12 位折叠、TARGET 16 位不被 12 位误合并、矩阵路径+SHA256 双重去重与按用途分级。"""
    m1 = tmp_path / "sc_m1.csv"
    m1.write_text("gene,c1,c2\nCOL1A1,10,12\nDCN,8,9\n", encoding="utf-8")
    m1_dup = tmp_path / "sc_m1_mirror.csv"
    shutil.copyfile(m1, m1_dup)
    m2 = tmp_path / "sc_m2.csv"
    m2.write_text("gene,c1,c2\nCOL1A1,3,4\nDCN,1,2\n", encoding="utf-8")

    # 注意：TARGET-40-PAAAB1 与 TARGET-40-PAAAB2 前 12 位同为 "TARGET-40-PA"，
    # 严禁错误按 TCGA 12 位截断合并为 1 例。
    rows = [
        {
            "cohort_id": "TCGA_COHORT",
            "sample_id": "TCGA-AB-1234-01A-11R-A115-07",
            "patient_id": "",
            "submitter_id": "TCGA-AB-1234-01A",
            "data_type": "bulk_raw_counts",
            "matrix_path": "",
            "treatment_status": "naive",
            "os_months": "24.0",
            "os_event": "1",
            "patient_name": "隐私患者甲_DO_NOT_LEAK",
        },
        {
            "cohort_id": "TCGA_COHORT",
            "sample_id": "TCGA-AB-1234-01B-02R-A115-07",
            "patient_id": "",
            "submitter_id": "TCGA-AB-1234-01B",
            "data_type": "bulk_raw_counts",
            "matrix_path": "",
            "treatment_status": "naive",
            "os_months": "24.0",
            "os_event": "1",
            "patient_name": "隐私患者甲_DO_NOT_LEAK",
        },
        {
            "cohort_id": "TARGET_OS",
            "sample_id": "TARGET-40-PAAAB1-01A-01R",
            "patient_id": "",
            "submitter_id": "TARGET-40-PAAAB1",
            "data_type": "bulk_tpm",
            "matrix_path": "",
            "treatment_status": "naive",
            "os_months": "18.5",
            "os_event": "1",
            "patient_name": "隐私患者乙_DO_NOT_LEAK",
        },
        {
            "cohort_id": "TARGET_OS",
            "sample_id": "TARGET-40-PAAAB2-01A-01R",
            "patient_id": "",
            "submitter_id": "TARGET-40-PAAAB2",
            "data_type": "bulk_tpm",
            "matrix_path": "",
            "treatment_status": "naive",
            "os_months": "36.0",
            "os_event": "0",
            "patient_name": "隐私患者丙_DO_NOT_LEAK",
        },
        {
            "cohort_id": "SCRNA_COHORT",
            "sample_id": "SC_REC_1",
            "patient_id": "P01",
            "submitter_id": "P01",
            "data_type": "scrna_counts",
            "matrix_path": str(m1),
            "treatment_status": "naive",
            "os_months": "",
            "os_event": "",
            "patient_name": "隐私患者丁_DO_NOT_LEAK",
        },
        {
            "cohort_id": "SCRNA_COHORT",
            "sample_id": "SC_REC_2_SAME_PATH",
            "patient_id": "P01",
            "submitter_id": "P01",
            "data_type": "scrna_counts",
            "matrix_path": str(m1.parent / "." / m1.name),
            "treatment_status": "naive",
            "os_months": "",
            "os_event": "",
            "patient_name": "隐私患者丁_DO_NOT_LEAK",
        },
        {
            "cohort_id": "SCRNA_COHORT",
            "sample_id": "SC_REC_3_SAME_HASH",
            "patient_id": "P01",
            "submitter_id": "P01",
            "data_type": "scrna_counts",
            "matrix_path": str(m1_dup),
            "treatment_status": "naive",
            "os_months": "",
            "os_event": "",
            "patient_name": "隐私患者丁_DO_NOT_LEAK",
        },
        {
            "cohort_id": "SCRNA_COHORT",
            "sample_id": "SC_REC_4_UNIQUE",
            "patient_id": "P02",
            "submitter_id": "P02",
            "data_type": "scrna_counts",
            "matrix_path": str(m2),
            "treatment_status": "naive",
            "os_months": "",
            "os_event": "",
            "patient_name": "隐私患者戊_DO_NOT_LEAK",
        },
    ]
    input_csv = tmp_path / "offline_cohorts.csv"
    pd.DataFrame(rows).to_csv(input_csv, index=False)
    orig_hash = _sha256_file(input_csv)

    out_dir = tmp_path / "screen_out"
    proc = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(input_csv),
            "--output-dir",
            str(out_dir),
            "--offline",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"screen 失败: stdout={proc.stdout} stderr={proc.stderr}"
    _parse_json_stdout(proc)
    assert _sha256_file(input_csv) == orig_hash, "screen 不得修改原输入文件"

    screening_path = out_dir / "screening_result.json"
    summary_path = out_dir / "cohort_agent_summary.json"
    report_md = out_dir / "cohort_screening_report.md"
    for p in (screening_path, summary_path, report_md):
        assert p.is_file() and p.stat().st_size > 20, f"缺少预期产物: {p.name}"

    screening_text = screening_path.read_text(encoding="utf-8")
    summary_text = summary_path.read_text(encoding="utf-8")
    screening = json.loads(screening_text)
    summary = json.loads(summary_text)

    # 验证脱敏汇总不泄露隐私患者姓名
    assert "DO_NOT_LEAK" not in summary_text, "cohort_agent_summary.json 不得包含患者姓名明细"
    assert "DO_NOT_LEAK" not in proc.stdout, "stdout 不得输出患者姓名明细"

    # 验证 TARGET 16 位未被 12 位截断错误合并，且 TCGA 12 位正常折叠
    assert "TARGET-40-PAAAB1" in screening_text and "TARGET-40-PAAAB2" in screening_text, (
        "TARGET 16 位病例号必须独立保留，禁止按 12 位截断"
    )
    assert "TCGA-AB-1234" in screening_text, "TCGA 12 位病例号未正确折叠识别"

    # 验证按用途分级 capabilities 覆盖全部 4 种用途
    combined_json = json.dumps(screening, ensure_ascii=False) + json.dumps(
        summary, ensure_ascii=False
    )
    for cap in ("scrna", "bulk_de", "bulk_score", "clinical_outcome"):
        assert cap in combined_json, f"输出缺少按用途分级项 `{cap}`"

    # 验证多记录单细胞矩阵经路径+SHA256 双重去重后为 2 份唯一矩阵单元
    cohorts_blob = screening.get("cohorts") or summary.get("cohorts")
    if isinstance(cohorts_blob, list):
        by_id = {c.get("cohort_id"): c for c in cohorts_blob if isinstance(c, dict)}
        if "TCGA_COHORT" in by_id:
            tcga_n = by_id["TCGA_COHORT"].get("unique_patients") or by_id["TCGA_COHORT"].get(
                "initial_patients"
            )
            assert tcga_n == 1, f"TCGA 两样本应折叠为 1 位患者，实际为 {tcga_n}"
        if "TARGET_OS" in by_id:
            tgt_n = by_id["TARGET_OS"].get("unique_patients") or by_id["TARGET_OS"].get(
                "initial_patients"
            )
            assert tgt_n == 2, f"TARGET 两例 16 位患者不得误合并，应为 2，实际为 {tgt_n}"
        if "SCRNA_COHORT" in by_id:
            sc_units = by_id["SCRNA_COHORT"].get("unique_matrix_units") or by_id[
                "SCRNA_COHORT"
            ].get("initial_matrix_units")
            assert sc_units == 2, f"4 条重复单细胞记录去重后应为 2 份矩阵，实际为 {sc_units}"
    else:
        # 若顶层汇总结构以键存储，验证全局唯一患者数正好为 1(TCGA)+2(TARGET)+2(SCRNA)=5
        total_patients = summary.get("unique_patients") or screening.get("unique_patients")
        assert total_patients == 5, (
            f"总独立患者数应为 5（TCGA=1, TARGET=2, SCRNA=2），实际为 {total_patients}"
        )


def test_02_cohort_download_blocks_non_whitelist_and_non_https_with_secret_redaction(
    tmp_path: Path,
) -> None:
    """download 拦截非白名单域名与非 HTTPS（退出码 40），且零泄露密钥及其 URL 编码变体。"""
    secret_key = "SECRET+KEY/99=TEST&VAL"
    secret_email = "doctor+lab@hospital.example.org"
    encoded_key = urllib.parse.quote(secret_key, safe="")
    encoded_email = urllib.parse.quote_plus(secret_email)
    env_extra = {"NCBI_API_KEY": secret_key, "NCBI_EMAIL": secret_email}

    bad_urls = [
        f"https://untrusted.example.com/data.tsv?api_key={encoded_key}&email={encoded_email}",
        f"http://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?api_key={secret_key}",
    ]
    for idx, url in enumerate(bad_urls):
        out_dir = tmp_path / f"dl_blocked_{idx}"
        proc = _run_script(
            "cohort.py",
            ["download", "--url", url, "--output-dir", str(out_dir), "--json"],
            env_extra=env_extra,
        )
        _assert_two_part_error(proc, 40)
        _assert_no_secret_leak(
            [secret_key, secret_email],
            texts=[proc.stdout, proc.stderr],
            dirs=[out_dir],
        )


def test_03_cohort_template_only_if_ambiguous_and_privacy_safe_stdout(
    tmp_path: Path,
) -> None:
    """template --only-if-ambiguous：干净队列跳过生成；有歧义队列生成中文补表、缺失留空不猜填且 stdout 无患者明细。"""
    # 子场景 A：干净队列
    clean_csv = tmp_path / "clean_cohort.csv"
    pd.DataFrame(
        [
            {
                "cohort_id": "CLEAN_1",
                "sample_id": "S1",
                "patient_id": "P1",
                "data_type": "bulk_tpm",
                "treatment_status": "naive",
                "metastasis_at_diagnosis": "No",
                "os_months": "24",
                "os_event": "1",
                "source_note": "Table S1",
            },
            {
                "cohort_id": "CLEAN_1",
                "sample_id": "S2",
                "patient_id": "P2",
                "data_type": "bulk_tpm",
                "treatment_status": "naive",
                "metastasis_at_diagnosis": "No",
                "os_months": "36",
                "os_event": "0",
                "source_note": "Table S1",
            },
        ]
    ).to_csv(clean_csv, index=False)

    clean_screen_dir = tmp_path / "clean_screen"
    p_sc_clean = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(clean_csv),
            "--output-dir",
            str(clean_screen_dir),
            "--offline",
            "--json",
        ],
    )
    assert p_sc_clean.returncode == 0, p_sc_clean.stderr

    clean_xlsx = tmp_path / "clean_template.xlsx"
    p_tpl_clean = _run_script(
        "cohort.py",
        [
            "template",
            "--screening",
            str(clean_screen_dir / "screening_result.json"),
            "--output",
            str(clean_xlsx),
            "--only-if-ambiguous",
            "--json",
        ],
    )
    assert p_tpl_clean.returncode == 0, p_tpl_clean.stderr
    clean_payload = _parse_json_stdout(p_tpl_clean)
    assert clean_payload.get("generated") is False, (
        f"干净队列传 --only-if-ambiguous 必须返回 generated=false: {clean_payload}"
    )
    assert not clean_xlsx.exists(), "干净队列跳过生成时不得创建 .xlsx 文件"

    # 子场景 B：存在临床缺失与冲突歧义的队列
    ambig_csv = tmp_path / "ambig_cohort.csv"
    pd.DataFrame(
        [
            {
                "cohort_id": "GSE21257_SIM",
                "sample_id": "GSM1001",
                "patient_id": "OS_P01",
                "patient_name": "张敏_隐私测试_991",
                "data_type": "microarray_normalized",
                "treatment_status": "",  # 缺失，严禁 AI 猜填
                "metastasis_at_diagnosis": "Yes",
                "os_months": "18",
                "os_event": "1",
                "source_note": "GSE21257_SeriesMatrix_Row12",
            },
            {
                "cohort_id": "GSE21257_SIM",
                "sample_id": "GSM1002",
                "patient_id": "OS_P01",  # 同患者冲突：一处 Yes 一处 No
                "patient_name": "张敏_隐私测试_991",
                "data_type": "microarray_normalized",
                "treatment_status": "",
                "metastasis_at_diagnosis": "No",
                "os_months": "18",
                "os_event": "1",
                "source_note": "GSE21257_TableS2_Row04",
            },
        ]
    ).to_csv(ambig_csv, index=False)

    ambig_screen_dir = tmp_path / "ambig_screen"
    p_sc_ambig = _run_script(
        "cohort.py",
        [
            "screen",
            "--input",
            str(ambig_csv),
            "--output-dir",
            str(ambig_screen_dir),
            "--offline",
            "--json",
        ],
    )
    assert p_sc_ambig.returncode == 0, p_sc_ambig.stderr

    ambig_xlsx = tmp_path / "clinical_template.xlsx"
    p_tpl_ambig = _run_script(
        "cohort.py",
        [
            "template",
            "--screening",
            str(ambig_screen_dir / "screening_result.json"),
            "--output",
            str(ambig_xlsx),
            "--only-if-ambiguous",
            "--json",
        ],
    )
    assert p_tpl_ambig.returncode == 0, p_tpl_ambig.stderr
    ambig_payload = _parse_json_stdout(p_tpl_ambig)
    assert ambig_payload.get("generated") is True, (
        f"含缺失/冲突队列必须生成补表 (generated=true): {ambig_payload}"
    )
    assert ambig_xlsx.is_file() and ambig_xlsx.stat().st_size > 1024

    # 终端与 --json stdout 仅含汇总计数，不含患者姓名或个体样本明细
    assert "张敏_隐私测试_991" not in p_tpl_ambig.stdout
    assert "张敏_隐私测试_991" not in p_tpl_ambig.stderr
    assert "GSM1001" not in p_tpl_ambig.stdout

    # 校验中文 Excel 补表保留原文出处，且缺失待补列必须留空不得猜填
    wb = openpyxl.load_workbook(ambig_xlsx, data_only=True)
    all_texts: list[str] = []
    found_blank_cell = False
    for ws in wb.worksheets:
        rows_vals = list(ws.iter_rows(values_only=True))
        for row_idx, row in enumerate(rows_vals):
            for cell in row:
                if cell is not None and str(cell).strip():
                    all_texts.append(str(cell))
                elif row_idx >= 1:
                    found_blank_cell = True
    joined = "\n".join(all_texts)
    assert _has_chinese(joined), "生成的临床补表 Excel 须包含中文表头或说明"
    assert (
        "GSE21257_SeriesMatrix_Row12" in joined
        or "GSE21257_TableS2_Row04" in joined
        or "GSE21257_SIM" in joined
    ), "补表须保留原始字段值与出处"
    assert found_blank_cell, "补表中无法确认的缺失/冲突待填单元格必须留空，严禁 AI 猜填"


def test_04_cohort_qc_blocks_tpm_for_bulk_de_and_allows_bulk_score(
    tmp_path: Path,
) -> None:
    """qc 对芯片/TPM 浮点矩阵跑 bulk_de 硬拦截（20），改跑 bulk_score 放行（0）。"""
    samples = [f"S{i}" for i in range(1, 7)]
    genes = [f"G{i:02d}" for i in range(1, 21)]
    tpm_csv = _make_bulk_matrix(
        tmp_path / "tpm_matrix.csv",
        samples,
        genes,
        np.linspace(-1.0, 1.0, len(samples)),
        set(genes[:5]),
    )
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(
        [
            {"sample_id": s, "patient_id": f"P{i}", "group": "case" if i > 3 else "control"}
            for i, s in enumerate(samples, 1)
        ]
    ).to_csv(meta_csv, index=False)
    orig_matrix_hash = _sha256_file(tpm_csv)

    # 1) bulk_de 必须返回 20 硬拦截
    out_de = tmp_path / "qc_bulk_de"
    proc_de = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "bulk_de",
            "--matrix",
            str(tpm_csv),
            "--metadata",
            str(meta_csv),
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--group-col",
            "group",
            "--output-dir",
            str(out_de),
            "--json",
        ],
    )
    _assert_two_part_error(proc_de, 20)
    assert _sha256_file(tpm_csv) == orig_matrix_hash, "失败时不得修改原输入矩阵"

    # 2) bulk_score 放行返回 0
    out_score = tmp_path / "qc_bulk_score"
    proc_score = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "bulk_score",
            "--matrix",
            str(tpm_csv),
            "--metadata",
            str(meta_csv),
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--output-dir",
            str(out_score),
            "--json",
        ],
    )
    assert proc_score.returncode == 0, proc_score.stderr
    _parse_json_stdout(proc_score)
    for fname in ("qc_report.json", "qc_agent_summary.json", "qc_summary.md"):
        p = out_score / fname
        assert p.is_file() and p.stat().st_size > 20, f"缺少产物 {fname}"


def test_05_cohort_qc_gdc_star_counts_dir_merges_for_bulk_de(tmp_path: Path) -> None:
    """qc 支持 GDC 多样本 STAR-Counts TSV 目录按 --count-col 自动拼表并通过 bulk_de。"""
    gdc_dir = tmp_path / "gdc_star_counts"
    gdc_dir.mkdir()
    rng = np.random.default_rng(7)
    genes = [(f"ENSG{i:011d}.1", f"GENE{i:02d}") for i in range(1, 26)]

    meta_rows = []
    for idx in range(1, 7):
        sid = f"TARGET-40-PA000{idx}-01A"
        pid = f"TARGET-40-PA000{idx}"
        tsv_path = gdc_dir / f"{sid}.rna_seq.augmented_star_gene_counts.tsv"
        lines = [
            "# gene-model: GENCODE v36",
            "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded",
            "N_unmapped\t\t\t1000\t1000\t1000\t",
            "N_multimapping\t\t\t500\t500\t500\t",
            "N_noFeature\t\t\t300\t300\t300\t",
            "N_ambiguous\t\t\t120\t120\t120\t",
        ]
        for gid, gname in genes:
            cnt = int(rng.integers(20, 400))
            tpm = round(cnt * 0.37, 4)
            lines.append(
                f"{gid}\t{gname}\tprotein_coding\t{cnt}\t{cnt // 2}\t{cnt // 2}\t{tpm}"
            )
        tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        meta_rows.append(
            {
                "sample_id": sid,
                "patient_id": pid,
                "group": "case" if idx > 3 else "control",
                "file_name": tsv_path.name,
            }
        )

    meta_csv = tmp_path / "gdc_meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    out_dir = tmp_path / "qc_gdc_out"
    proc = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "bulk_de",
            "--matrix",
            str(gdc_dir),
            "--metadata",
            str(meta_csv),
            "--count-col",
            "unstranded",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--group-col",
            "group",
            "--output-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert proc.returncode == 0, f"GDC STAR-Counts 拼表 QC 失败: {proc.stdout} {proc.stderr}"
    payload = _parse_json_stdout(proc)
    assert payload.get("ok") is True
    qc_report = json.loads((out_dir / "qc_report.json").read_text(encoding="utf-8"))
    report_str = json.dumps(qc_report, ensure_ascii=False)
    assert "6" in report_str, "GDC 拼表报告应记录 6 例样本/患者"
    assert (out_dir / "qc_agent_summary.json").is_file()
    assert (out_dir / "qc_summary.md").is_file()


def test_06_cohort_qc_clinical_outcome_all_events_binary_and_invalid_coding(
    tmp_path: Path,
) -> None:
    """qc 临床结局体检：全事件无删失放行(0)、binary 放行(0)、负时间与 {1,2} 编码拦截(20)。"""
    # A) 全事件无删失（0 删失）-> 0
    all_event_csv = tmp_path / "all_events.csv"
    pd.DataFrame(
        [
            {"sample_id": f"S{i}", "patient_id": f"P{i}", "os_months": float(i * 3), "os_event": 1}
            for i in range(1, 13)
        ]
    ).to_csv(all_event_csv, index=False)
    p_all = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(all_event_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "out_all_events"),
            "--json",
        ],
    )
    assert p_all.returncode == 0, f"全事件无删失应放行: {p_all.stdout} {p_all.stderr}"

    # B) binary 二分类结局 -> 0
    binary_csv = tmp_path / "binary.csv"
    pd.DataFrame(
        [
            {"sample_id": f"S{i}", "patient_id": f"P{i}", "met_5yr": i % 2}
            for i in range(1, 13)
        ]
    ).to_csv(binary_csv, index=False)
    p_bin = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(binary_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "binary",
            "--event-col",
            "met_5yr",
            "--output-dir",
            str(tmp_path / "out_binary"),
            "--json",
        ],
    )
    assert p_bin.returncode == 0, f"合法 binary 结局应放行: {p_bin.stdout} {p_bin.stderr}"

    # C) 负随访时间 -> 20
    neg_time_csv = tmp_path / "neg_time.csv"
    pd.DataFrame(
        [
            {"sample_id": "S1", "patient_id": "P1", "os_months": -5.0, "os_event": 1},
            {"sample_id": "S2", "patient_id": "P2", "os_months": 12.0, "os_event": 0},
        ]
    ).to_csv(neg_time_csv, index=False)
    p_neg = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(neg_time_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "out_neg_time"),
            "--json",
        ],
    )
    _assert_two_part_error(p_neg, 20)

    # D) {1, 2} 异常结局编码 -> 20
    bad_code_csv = tmp_path / "bad_code.csv"
    pd.DataFrame(
        [
            {"sample_id": f"S{i}", "patient_id": f"P{i}", "os_months": float(i * 4), "os_event": 1 if i % 2 else 2}
            for i in range(1, 9)
        ]
    ).to_csv(bad_code_csv, index=False)
    p_bad = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(bad_code_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "out_bad_code"),
            "--json",
        ],
    )
    _assert_two_part_error(p_bad, 20)


# ===========================================================================
# 二、scripts/singlecell.py 黑盒验收测试（5 条）
# ===========================================================================


def test_07_singlecell_manifest_dedup_full_pipeline_overrides_and_enrichment(
    tmp_path: Path,
) -> None:
    """多矩阵清单 SHA-256 去重 + 稀疏质控 + Louvain + Unknown 标定 + 人工修正 + PyDESeq2 + 离线 GMT 富集。"""
    patient_specs = [
        {"patient_id": "P1", "group": "control", "batch": "B1"},
        {"patient_id": "P2", "group": "control", "batch": "B2"},
        {"patient_id": "P3", "group": "control", "batch": "B1"},
        {"patient_id": "P4", "group": "case", "batch": "B2"},
        {"patient_id": "P5", "group": "case", "batch": "B1"},
        {"patient_id": "P6", "group": "case", "batch": "B2"},
    ]
    manifest_csv, metadata_csv, markers_json, gmt_path = _build_scrna_dataset(
        tmp_path / "sc_data",
        patient_specs=patient_specs,
        include_duplicates_for_first=True,
    )

    # 第一步：不带人工覆盖跑自动标定，确认 Unknown 标定与去重生效
    out_auto = tmp_path / "sc_out_auto"
    p_auto = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(metadata_csv),
            "--output-dir",
            str(out_auto),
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
            "--gmt",
            str(gmt_path),
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_auto.returncode == 0, f"singlecell 主流程失败: {p_auto.stdout} {p_auto.stderr}"
    _parse_json_stdout(p_auto)

    # 验证核心产物齐全
    for rel in (
        "run_meta.json",
        "scrna_agent_summary.json",
        "signature_genes.json",
        "tables/scrna_attrition.csv",
        "tables/cluster_markers.csv",
        "tables/signature_genes.csv",
        "tables/pseudobulk_de.csv",
        "tables/pathway_enrichment.csv",
    ):
        p = out_auto / rel
        assert p.is_file() and p.stat().st_size > 10, f"缺少关键产物: {rel}"

    _assert_figures_have_png300_and_svg(out_auto / "figures")

    # 验证 8 条清单记录经路径+SHA256 双重去重后按 6 份患者矩阵处理
    summary = json.loads((out_auto / "scrna_agent_summary.json").read_text("utf-8"))
    meta = json.loads((out_auto / "run_meta.json").read_text("utf-8"))
    attrition_text = (out_auto / "tables/scrna_attrition.csv").read_text("utf-8")
    combined_meta = json.dumps(summary, ensure_ascii=False) + json.dumps(meta, ensure_ascii=False) + attrition_text
    assert "6" in combined_meta, "去重后独立矩阵单元/患者数应为 6"

    # 验证标志基因定量底表与 Unknown 标定
    cm_df = pd.read_csv(out_auto / "tables/cluster_markers.csv")
    assert not cm_df.empty
    cm_text = cm_df.to_csv(index=False)
    assert "Unknown" in cm_text or "Unknown" in combined_meta, (
        "无匹配经典标志基因的细胞簇须标定为 Unknown"
    )

    # 验证 PyDESeq2 患者级差异表含非空 pvalue/padj 且真实上调基因呈正方向
    de_df = pd.read_csv(out_auto / "tables/pseudobulk_de.csv")
    assert not de_df.empty
    gene_col = _find_col(de_df, ("gene", "symbol", "gene_name", "feature"))
    lfc_col = _find_col(de_df, ("log2FoldChange", "log2fc", "log2_fold_change"))
    padj_col = _find_col(de_df, ("padj", "fdr", "bh_fdr", "qvalue"))
    assert de_df[padj_col].notna().any(), ">=3 例/组时 pseudobulk_de.csv 须输出有效 padj"
    up_rows = de_df[de_df[gene_col].astype(str).str.startswith("UPGENE")]
    assert not up_rows.empty and (up_rows[lfc_col].astype(float) > 0).mean() >= 0.7, (
        "case vs control 比较方向应使 UPGENE* 呈正向 log2FC"
    )

    # 验证离线 .gmt 通路富集非空且未联网
    pw_df = pd.read_csv(out_auto / "tables/pathway_enrichment.csv")
    assert not pw_df.empty, "离线 .gmt 通路富集结果不能为空"

    # 验证 signature_genes.json 非空
    sig_genes = _extract_signature_genes(out_auto / "signature_genes.json")
    assert len(sig_genes) >= 3, f"特征基因数量过少: {sig_genes}"

    # 第二步：使用 --annotation-overrides 人工修正簇标签并指定新目标细胞类型重跑
    cluster_col = _find_col(cm_df, ("cluster", "cluster_id", "louvain"))
    fib_cluster = None
    for _, row in cm_df.iterrows():
        if str(row.get(gene_col, "")) in ("COL1A1", "DCN") or "Fibroblast" in str(row.values):
            fib_cluster = str(row[cluster_col])
            break
    assert fib_cluster is not None, "未能从 cluster_markers.csv 定位成纤维细胞簇"

    overrides_csv = tmp_path / "annotation_overrides.csv"
    pd.DataFrame(
        [{"cluster": fib_cluster, "cell_type": "Target_Osteo_CAF"}]
    ).to_csv(overrides_csv, index=False)

    out_ovr = tmp_path / "sc_out_override"
    p_ovr = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(metadata_csv),
            "--output-dir",
            str(out_ovr),
            "--markers-file",
            str(markers_json),
            "--annotation-overrides",
            str(overrides_csv),
            "--target-celltype",
            "Target_Osteo_CAF",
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
            "--gmt",
            str(gmt_path),
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert p_ovr.returncode == 0, f"annotation-overrides 覆盖重跑失败: {p_ovr.stdout} {p_ovr.stderr}"
    ovr_summary_text = (out_ovr / "scrna_agent_summary.json").read_text("utf-8")
    assert "Target_Osteo_CAF" in ovr_summary_text, "人工修正后的细胞类型名称未生效"


def test_08_singlecell_small_sample_degrades_to_exploratory_without_pvalues(
    tmp_path: Path,
) -> None:
    """罕见病小样本降级：目标亚群 case 仅 2 例独立患者 -> 退出码 0、产出 exploratory 且严禁 P 值。"""
    patient_specs = [
        {"patient_id": "P1", "group": "control", "batch": "B1"},
        {"patient_id": "P2", "group": "control", "batch": "B2"},
        {"patient_id": "P3", "group": "control", "batch": "B1"},
        {"patient_id": "P4", "group": "case", "batch": "B2"},
        {"patient_id": "P5", "group": "case", "batch": "B1"},
    ]
    manifest_csv, metadata_csv, markers_json, _ = _build_scrna_dataset(
        tmp_path / "sc_small", patient_specs=patient_specs
    )
    out_dir = tmp_path / "sc_small_out"
    proc = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(metadata_csv),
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
    assert proc.returncode == 0, f"小样本探索降级须返回 0: {proc.stdout} {proc.stderr}"
    _parse_json_stdout(proc)

    exp_csv = out_dir / "tables/pseudobulk_exploratory.csv"
    assert exp_csv.is_file() and exp_csv.stat().st_size > 10, (
        "小样本降级必须产出 tables/pseudobulk_exploratory.csv"
    )
    assert not (out_dir / "tables/pseudobulk_de.csv").exists(), (
        "小样本探索降级严禁产出正式差异表 tables/pseudobulk_de.csv"
    )

    exp_df = pd.read_csv(exp_csv)
    assert not exp_df.empty
    for col in exp_df.columns:
        if col.lower() in ("pvalue", "p_value", "pval", "padj", "fdr", "bh_fdr", "qvalue"):
            assert exp_df[col].isna().all(), (
                f"探索模式严禁产出组间显著性，列 {col} 必须全为空/NaN"
            )

    summary_text = (out_dir / "scrna_agent_summary.json").read_text("utf-8")
    assert "exploratory_only" in summary_text, "摘要须明确标记 exploratory_only"


def test_09_singlecell_complete_batch_confounding_degrades_without_pvalues(
    tmp_path: Path,
) -> None:
    """分组与测序批次完全重合（control 全 B1、case 全 B2）-> 退出码 0、探索模式且禁出 P 值。"""
    patient_specs = [
        {"patient_id": "P1", "group": "control", "batch": "B1"},
        {"patient_id": "P2", "group": "control", "batch": "B1"},
        {"patient_id": "P3", "group": "control", "batch": "B1"},
        {"patient_id": "P4", "group": "case", "batch": "B2"},
        {"patient_id": "P5", "group": "case", "batch": "B2"},
        {"patient_id": "P6", "group": "case", "batch": "B2"},
    ]
    manifest_csv, metadata_csv, markers_json, _ = _build_scrna_dataset(
        tmp_path / "sc_batch_confound", patient_specs=patient_specs
    )
    out_dir = tmp_path / "sc_batch_out"
    proc = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(metadata_csv),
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
    assert proc.returncode == 0, f"批次完全重合应自动降级返回 0: {proc.stdout} {proc.stderr}"
    exp_csv = out_dir / "tables/pseudobulk_exploratory.csv"
    assert exp_csv.is_file(), "批次完全重合须产出 tables/pseudobulk_exploratory.csv"
    assert not (out_dir / "tables/pseudobulk_de.csv").exists(), (
        "批次完全重合严禁输出正式组间差异表 tables/pseudobulk_de.csv"
    )
    exp_df = pd.read_csv(exp_csv)
    for col in exp_df.columns:
        if col.lower() in ("pvalue", "p_value", "pval", "padj", "fdr", "bh_fdr", "qvalue"):
            assert exp_df[col].isna().all(), f"批次完全重合模式列 {col} 必须全为空/NaN"

    summary_text = (out_dir / "scrna_agent_summary.json").read_text("utf-8")
    assert "exploratory_only" in summary_text, "摘要须明确标记 exploratory_only"


def test_10_singlecell_cross_patient_consistency_filters_single_patient_driver(
    tmp_path: Path,
) -> None:
    """跨患者一致性防单患者主导：仅在 1 位高细胞数患者高表达的基因不得入选 signature_genes.json。"""
    patient_specs = [
        {"patient_id": "P1", "group": "control", "batch": "B1", "n_fib": 90},
        {"patient_id": "P2", "group": "control", "batch": "B2", "n_fib": 15},
        {"patient_id": "P3", "group": "control", "batch": "B1", "n_fib": 15},
        {"patient_id": "P4", "group": "case", "batch": "B2", "n_fib": 15},
        {"patient_id": "P5", "group": "case", "batch": "B1", "n_fib": 15},
        {"patient_id": "P6", "group": "case", "batch": "B2", "n_fib": 15},
    ]
    manifest_csv, metadata_csv, markers_json, _ = _build_scrna_dataset(
        tmp_path / "sc_spike",
        patient_specs=patient_specs,
        single_patient_spike_id="P1",
    )
    out_dir = tmp_path / "sc_spike_out"
    proc = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(manifest_csv),
            "--metadata",
            str(metadata_csv),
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
            "--min-patient-fraction",
            "0.6",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"跨患者一致性测试运行失败: {proc.stdout} {proc.stderr}"
    sig_genes = _extract_signature_genes(out_dir / "signature_genes.json")
    assert "SPIKE_ONE_PATIENT" not in sig_genes, (
        f"仅在单患者 P1 高表达的基因 SPIKE_ONE_PATIENT 必须被过滤，不得入选: {sig_genes}"
    )
    assert any(g.startswith("CONSIST") or g in ("COL1A1", "DCN") for g in sig_genes), (
        f"多患者一致高表达的特征基因应正常入选，实际为: {sig_genes}"
    )


def test_11_singlecell_missing_required_args_and_nonexistent_file_errors(
    tmp_path: Path,
) -> None:
    """singlecell.py 缺少必填参数返回 2、不存在输入文件返回 2/20 且均遵守双段大白话报错。"""
    p_missing = _run_script("singlecell.py", ["run", "--json"])
    _assert_two_part_error(p_missing, 2)

    p_nofile = _run_script(
        "singlecell.py",
        [
            "run",
            "--input",
            str(tmp_path / "nonexistent.h5ad"),
            "--metadata",
            str(tmp_path / "nonexistent_meta.csv"),
            "--output-dir",
            str(tmp_path / "out_err"),
            "--json",
        ],
    )
    _assert_two_part_error(p_nofile, {2, 20})


# ===========================================================================
# 三、scripts/validation.py 黑盒验收测试（6 条）
# ===========================================================================


def test_12_validation_coverage_thresholds_warn_and_block(tmp_path: Path) -> None:
    """跨平台基因覆盖率双门槛：30%–50% 预警放行(0)；<30% 或 <5 匹配基因直接阻断(20)。"""
    n_patients = 30
    samples = [f"S{i:02d}" for i in range(1, n_patients + 1)]
    rng = np.random.default_rng(12)
    signal = rng.normal(0, 1, size=n_patients)

    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n_patients + 1)],
            "severity": np.round(10.0 + 3.5 * signal + rng.normal(0, 0.5, n_patients), 3),
        }
    ).to_csv(meta_csv, index=False)

    # 20 个特征基因
    sig20 = [f"SIG{i:02d}" for i in range(1, 21)]
    sig20_json = tmp_path / "sig20.json"
    sig20_json.write_text(json.dumps({"genes": sig20}), encoding="utf-8")

    bg_genes = [f"BG{i:02d}" for i in range(1, 41)]

    # A) 8/20 = 40%（在 30%–50% 区间且 >=5 个）-> 放行(0) + 预警
    mat_40 = _make_bulk_matrix(
        tmp_path / "mat_40pct.csv", samples, sig20[:8] + bg_genes, signal, set(sig20[:8])
    )
    out_40 = tmp_path / "out_40pct"
    p_40 = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_40),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig20_json),
            "--output-dir",
            str(out_40),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity_score",
            "--value-col",
            "severity",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    assert p_40.returncode == 0, f"40% 覆盖率应预警放行: {p_40.stdout} {p_40.stderr}"
    summary_40 = json.loads((out_40 / "validation_agent_summary.json").read_text("utf-8"))
    summary_40_str = json.dumps(summary_40, ensure_ascii=False)
    assert re.search(r"(warning|warn|预警|偏低|覆盖率)", summary_40_str, re.I), (
        f"30%–50% 覆盖率须在摘要中给出醒目预警: {summary_40}"
    )

    # B) 5/20 = 25% (<30%) -> 退出码 20 阻断
    mat_25 = _make_bulk_matrix(
        tmp_path / "mat_25pct.csv", samples, sig20[:5] + bg_genes, signal, set(sig20[:5])
    )
    p_25 = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_25),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig20_json),
            "--output-dir",
            str(tmp_path / "out_25pct"),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity_score",
            "--value-col",
            "severity",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    _assert_two_part_error(p_25, 20)

    # C) 4/10 = 40%（覆盖率 >=30% 但匹配基因仅 4 < 5）-> 退出码 20 阻断
    sig10_json = tmp_path / "sig10.json"
    sig10_json.write_text(json.dumps({"genes": sig20[:10]}), encoding="utf-8")
    mat_4genes = _make_bulk_matrix(
        tmp_path / "mat_4genes.csv", samples, sig20[:4] + bg_genes, signal, set(sig20[:4])
    )
    p_4g = _run_script(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_4genes),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig10_json),
            "--output-dir",
            str(tmp_path / "out_4genes"),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "severity_score",
            "--value-col",
            "severity",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    _assert_two_part_error(p_4g, 20)


def test_13_validation_multi_stage_same_patient_blocked_until_filtered(
    tmp_path: Path,
) -> None:
    """同患者多病程（原发 + 复发）未指定基线筛选直接拦截(20)，传 --stage-col 与 --baseline-stage 后通过(0)。"""
    n_base = 24
    meta_rows = []
    samples = []
    rng = np.random.default_rng(13)
    signals = []

    for i in range(1, n_base + 1):
        sig_val = float(rng.normal(0, 1))
        sid = f"S{i:02d}_PRI"
        samples.append(sid)
        signals.append(sig_val)
        meta_rows.append(
            {
                "sample_id": sid,
                "patient_id": f"P{i:02d}",
                "stage": "primary",
                "severity": round(5.0 + 2.0 * sig_val + float(rng.normal(0, 0.4)), 3),
            }
        )
        if i <= 4:
            sid_rec = f"S{i:02d}_REC"
            samples.append(sid_rec)
            signals.append(sig_val + 1.0)
            meta_rows.append(
                {
                    "sample_id": sid_rec,
                    "patient_id": f"P{i:02d}",
                    "stage": "recurrence",
                    "severity": round(8.0 + 2.0 * sig_val, 3),
                }
            )

    sig_genes = [f"SIG{i:02d}" for i in range(1, 13)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 30)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "multi_stage_mat.csv",
        samples,
        sig_genes + bg_genes,
        np.array(signals),
        set(sig_genes),
    )
    meta_csv = tmp_path / "multi_stage_meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")
    orig_meta_hash = _sha256_file(meta_csv)

    # 1) 直接传入不筛选 -> 退出码 20 拦截
    p_block = _run_script(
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
            str(tmp_path / "out_block"),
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
    _assert_two_part_error(p_block, 20)
    assert _sha256_file(meta_csv) == orig_meta_hash

    # 2) 传入 --stage-col stage --baseline-stage primary -> 退出码 0 放行且仅 24 例
    out_ok = tmp_path / "out_filtered"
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
            "--stage-col",
            "stage",
            "--baseline-stage",
            "primary",
            "--json",
        ],
    )
    assert p_ok.returncode == 0, f"过滤基线病程后应通过: {p_ok.stdout} {p_ok.stderr}"
    scores_df = pd.read_csv(out_ok / "tables/patient_scores.csv")
    assert len(scores_df) == n_base, f"过滤后应为 {n_base} 位患者，实际为 {len(scores_df)}"


def test_14_validation_time_to_event_all_events_cox_km_and_caveat(
    tmp_path: Path,
) -> None:
    """时间-事件结局：支持全事件无删失，产出单因素 Cox(HR/CI/FDR/PH) + KM(300 dpi PNG + SVG) + 因果边界声明。"""
    n = 40
    rng = np.random.default_rng(14)
    risk = np.linspace(-1.8, 1.8, n)
    # 高评分者生存时间显著更短，且全部 40 例均发生事件（0 例删失）
    os_months = np.round(np.exp(3.2 - 0.85 * risk + rng.normal(0, 0.25, n)), 2)

    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 13)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 35)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "os_mat.csv", samples, sig_genes + bg_genes, risk, set(sig_genes)
    )
    meta_csv = tmp_path / "os_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "os_months": os_months,
            "os_event": [1] * n,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_os"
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
            "--split-rule",
            "median",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"全事件 Cox/KM 验证失败: {proc.stdout} {proc.stderr}"
    _parse_json_stdout(proc)

    for rel in (
        "run_meta.json",
        "validation_agent_summary.json",
        "tables/patient_scores.csv",
        "tables/gene_matching_summary.csv",
        "tables/validation_results.csv",
    ):
        assert (out_dir / rel).is_file(), f"缺少产物: {rel}"

    _assert_figures_have_png300_and_svg(out_dir / "figures")

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert not res_df.empty
    hr_col = _find_col(res_df, ("hr", "hazard_ratio"))
    lo_col = _find_col(res_df, ("ci_low", "ci_lower", "hr_ci_low", "lower_95"))
    hi_col = _find_col(res_df, ("ci_high", "ci_upper", "hr_ci_high", "upper_95"))
    fdr_col = _find_col(res_df, ("fdr", "bh_fdr", "padj", "qvalue"))
    ph_col = _find_col(res_df, ("ph_p", "ph_pvalue", "schoenfeld_p", "ph_test_p"))

    row0 = res_df.iloc[0]
    hr = float(row0[hr_col])
    lo = float(row0[lo_col])
    hi = float(row0[hi_col])
    fdr = float(row0[fdr_col])
    assert hr > 1.2, f"高风险组生存更短，HR 应 > 1.2，实际为 {hr}"
    assert lo < hr < hi, f"95% CI 关系非法: {lo}, {hr}, {hi}"
    assert 0.0 <= fdr <= 1.0
    assert pd.notna(row0[ph_col]), "必须输出 Schoenfeld 比例风险 PH 检验结果"

    summary = json.loads((out_dir / "validation_agent_summary.json").read_text("utf-8"))
    caveat = summary.get("interpretation_caveat")
    assert isinstance(caveat, str) and len(caveat.strip()) >= 15 and _has_chinese(caveat), (
        f"validation_agent_summary.json 须包含中文因果边界声明 interpretation_caveat: {caveat!r}"
    )


def test_15_validation_epv_below_10_auto_downgrades_multivariate_cox(
    tmp_path: Path,
) -> None:
    """EPV < 10 时不强跑失真多因素 Cox，退出码 0 自动降级单因素并附大白话说明。"""
    n = 30
    rng = np.random.default_rng(15)
    risk = rng.normal(0, 1, size=n)
    # 仅 14 例事件，传入 3 个协变量（连同评分共 4 变量，EPV = 3.5 < 10）
    events = [1] * 14 + [0] * 16
    times = np.round(np.exp(2.8 - 0.5 * risk + rng.normal(0, 0.3, n)), 2)

    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 13)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 30)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "epv_mat.csv", samples, sig_genes + bg_genes, risk, set(sig_genes)
    )
    meta_csv = tmp_path / "epv_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "mfs_months": times,
            "mfs_event": events,
            "age": rng.integers(12, 68, size=n),
            "sex": [i % 2 for i in range(n)],
            "grade": [1 + (i % 3) for i in range(n)],
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_epv"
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
            "time_to_event",
            "--endpoint-name",
            "MFS",
            "--time-col",
            "mfs_months",
            "--event-col",
            "mfs_event",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--covariates",
            "age,sex,grade",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"EPV < 10 应自动降级返回 0: {proc.stdout} {proc.stderr}"
    summary_text = (out_dir / "validation_agent_summary.json").read_text("utf-8")
    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    res_text = res_df.to_csv(index=False)

    # 确认未强跑多因素 Cox，并附中文大白话降级说明
    assert "multivariate" not in res_text.lower() or "skipped" in res_text.lower() or "downgraded" in res_text.lower(), (
        f"EPV < 10 不得强跑失真多因素 Cox: {res_text}"
    )
    assert re.search(r"(EPV|事件数|降级|单因素)", summary_text) and _has_chinese(
        summary_text
    ), f"摘要须附大白话说明为何降级为单因素: {summary_text}"


def test_16_validation_binary_outcome_excludes_baseline_event_and_never_runs_cox(
    tmp_path: Path,
) -> None:
    """二分类结局 + --exclude-baseline-event-col 剔除初诊已转移：输出 OR/CI/FDR/ROC-AUC，严禁借 OS 跑 Cox。"""
    n_clean = 40
    n_baseline_met = 8
    total = n_clean + n_baseline_met
    rng = np.random.default_rng(16)

    met_5yr = np.array([0] * 20 + [1] * 20 + [1] * n_baseline_met)
    baseline_met = np.array([0] * n_clean + [1] * n_baseline_met)
    signal = np.where(met_5yr == 1, 1.3, -1.3) + rng.normal(0, 0.45, size=total)

    samples = [f"S{i:02d}" for i in range(1, total + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 13)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 30)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "bin_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_csv = tmp_path / "bin_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, total + 1)],
            "met_5yr": met_5yr,
            "metastasis_at_diagnosis": baseline_met,
            # 故意放入无关的 os_months 列，验证 binary 模式绝不借用它跑 Cox
            "os_months": np.round(rng.uniform(6, 60, size=total), 1),
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_binary"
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
            "metastasis_5yr",
            "--event-col",
            "met_5yr",
            "--exclude-baseline-event-col",
            "metastasis_at_diagnosis",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"binary 验证失败: {proc.stdout} {proc.stderr}"
    _assert_figures_have_png300_and_svg(out_dir / "figures")

    # 8 例初诊已转移必须被剔除，剩余 40 例进入分析
    scores_df = pd.read_csv(out_dir / "tables/patient_scores.csv")
    assert len(scores_df) == n_clean, (
        f"剔除 8 例初诊已转移后应剩余 {n_clean} 例，实际为 {len(scores_df)}"
    )

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert not res_df.empty
    or_col = _find_col(res_df, ("or", "odds_ratio"))
    lo_col = _find_col(res_df, ("ci_low", "ci_lower", "or_ci_low", "lower_95"))
    hi_col = _find_col(res_df, ("ci_high", "ci_upper", "or_ci_high", "upper_95"))
    fdr_col = _find_col(res_df, ("fdr", "bh_fdr", "padj", "qvalue"))
    auc_col = _find_col(res_df, ("roc_auc", "auc"))

    row0 = res_df.iloc[0]
    or_val = float(row0[or_col])
    auc_val = float(row0[auc_col])
    assert or_val > 1.2, f"高评分对应转移风险升高，OR 应 > 1.2，实际为 {or_val}"
    assert float(row0[lo_col]) < or_val < float(row0[hi_col])
    assert 0.0 <= float(row0[fdr_col]) <= 1.0
    assert 0.65 < auc_val <= 1.0, f"ROC-AUC 应明显高于 0.65，实际为 {auc_val}"

    # 严禁输出 HR 或 Cox 模型
    lower_cols = {c.lower() for c in res_df.columns}
    for forbidden in ("hr", "hazard_ratio"):
        if forbidden in lower_cols:
            real_c = [c for c in res_df.columns if c.lower() == forbidden][0]
            assert res_df[real_c].isna().all(), "binary 模式严禁输出 Cox HR 值"
    assert "cox" not in res_df.to_csv(index=False).lower(), "binary 模式严禁运行 Cox 模型"


def test_17_validation_continuous_non_tumor_severity_spearman_and_linear(
    tmp_path: Path,
) -> None:
    """非肿瘤连续临床严重度指标：输出 Spearman 秩相关 + 线性回归（Beta/95% CI/BH-FDR）与散点回归图。"""
    n = 36
    rng = np.random.default_rng(17)
    signal = rng.normal(0, 1, size=n)
    age = rng.integers(25, 75, size=n)
    severity = np.round(12.0 + 4.2 * signal + 0.05 * age + rng.normal(0, 0.8, n), 3)

    samples = [f"EYE_{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 13)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 30)]
    mat_csv = _make_bulk_matrix(
        tmp_path / "cont_mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_csv = tmp_path / "cont_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"PT_{i:02d}" for i in range(1, n + 1)],
            "corneal_cfs_score": severity,
            "age": age,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_continuous"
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
            "corneal_staining_severity",
            "--value-col",
            "corneal_cfs_score",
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
    assert proc.returncode == 0, f"continuous 验证失败: {proc.stdout} {proc.stderr}"
    _assert_figures_have_png300_and_svg(out_dir / "figures")

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert not res_df.empty
    rho_col = _find_col(res_df, ("spearman_rho", "spearman_r", "rho"))
    beta_col = _find_col(res_df, ("beta", "coef", "linear_beta"))
    lo_col = _find_col(res_df, ("ci_low", "ci_lower", "beta_ci_low", "lower_95"))
    hi_col = _find_col(res_df, ("ci_high", "ci_upper", "beta_ci_high", "upper_95"))
    fdr_col = _find_col(res_df, ("fdr", "bh_fdr", "padj", "qvalue"))

    row0 = res_df.iloc[0]
    rho = float(row0[rho_col])
    beta = float(row0[beta_col])
    assert rho > 0.5, f"正相关连续结局 Spearman rho 应 > 0.5，实际为 {rho}"
    assert beta > 0.5, f"正相关连续结局线性回归 Beta 应 > 0.5，实际为 {beta}"
    assert float(row0[lo_col]) < beta < float(row0[hi_col])
    assert 0.0 <= float(row0[fdr_col]) <= 1.0

    summary = json.loads((out_dir / "validation_agent_summary.json").read_text("utf-8"))
    assert isinstance(summary.get("interpretation_caveat"), str) and summary["interpretation_caveat"].strip()


# ===========================================================================
# 四、scripts/plotting.py 与全产物安全/跨平台回归（5 条）
# ===========================================================================


def test_18_plotting_report_full_chain_five_sections_and_xss_safety(
    tmp_path: Path,
) -> None:
    """plotting.py report 产出 5 栏中文 report.md、XSS 转义且无内联 <svg> 的 report.html、audit_bundle 与脱敏摘要。"""
    run_meta_path = _make_dummy_run_bundle(tmp_path / "run_val")
    xss_payload = '<script>alert("xss")</script><img src=x onerror=alert(1)>'

    spec = {
        "project_title": f"骨肉瘤微环境验证 {xss_payload}",
        "research_question": "探索高表达细胞外基质程序是否与患者总生存缩短相关",
        "verdict": "confirmed",
        "verdict_summary": f"独立队列提示高评分患者风险升高 {xss_payload}",
        "confirmed_findings": ["高特征评分与总生存期缩短相关（HR=2.15，95% CI 1.32–3.49）"],
        "exploratory_clues": ["局部成纤维亚群高表达胶原重塑程序"],
        "negative_results": ["年龄分层亚组差异不显著"],
        "limitations_and_confounders": ["组织水平评分升高不能直接证明细胞数量增加或因果机制"],
        "wetlab_priorities": ["建议先做临床组织队列免疫荧光共定位验证"],
        "figure_notes": {"km_os": f"高评分组生存曲线低于低评分组 {xss_payload}"},
    }
    spec_path = tmp_path / "report_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    out_dir = tmp_path / "report_out"
    proc = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(run_meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert proc.returncode == 0, f"plotting report 失败: {proc.stdout} {proc.stderr}"
    _parse_json_stdout(proc)

    report_md = out_dir / "report.md"
    report_html = out_dir / "report.html"
    audit_bundle = out_dir / "audit_bundle"
    summary_json = out_dir / "report_agent_summary.json"

    assert report_md.is_file() and report_md.stat().st_size > 100
    assert report_html.is_file() and report_html.stat().st_size > 200
    assert audit_bundle.is_dir() and any(audit_bundle.rglob("*")), "audit_bundle/ 不能为空"
    assert summary_json.is_file() and summary_json.stat().st_size > 20

    # 校验 report.md 覆盖书面化 5 栏核心结论（核心发现/证据可信度/解释边界与局限/湿实验投入评估/后续建议）
    md_text = report_md.read_text(encoding="utf-8")
    assert "核心发现" in md_text, "report.md 缺少书面化栏目：核心发现"
    assert "可信度" in md_text, "report.md 缺少书面化栏目：证据可信度"
    assert "局限" in md_text or "解释边界" in md_text, "report.md 缺少书面化栏目：解释边界与局限"
    assert "湿实验" in md_text, "report.md 缺少书面化栏目：湿实验投入评估"
    assert "后续建议" in md_text or "建议" in md_text, "report.md 缺少书面化栏目：后续建议"

    # 校验 report.html 安全红线：XSS 全量转义、图片仅相对路径 <img src>、严禁内联 <svg
    html_text = report_html.read_text(encoding="utf-8")
    assert '<script>alert("xss")</script>' not in html_text, "report.html 存在未转义 <script> XSS 漏洞"
    assert "onerror=alert(1)>" not in html_text, "report.html 存在未转义事件属性 XSS 漏洞"
    assert "&lt;script&gt;" in html_text, "XSS payload 应经 html.escape 转义后安全呈现"
    assert not re.search(r"<svg\b", html_text, re.I), (
        "report.html 禁止直接拼接内联原始 <svg> 标签，必须使用内联 Base64 PNG <img src>"
    )

    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert img_srcs, "report.html 须包含至少一张通过 <img src> 内嵌的图表"
    bundle_png_hashes = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (out_dir / "audit_bundle" / "figures").glob("*.png")
    }
    assert bundle_png_hashes, "audit_bundle/figures 下应保留归档 PNG 副本"
    for src in img_srcs:
        assert src.startswith("data:image/png;base64,"), (
            f"report.html 图片必须使用 data:image/png;base64, 内联嵌入以保证单文件可独立查看，实际为: {src[:80]!r}"
        )
        raw_bytes = base64.b64decode(src.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw_bytes)) as decoded_img:
            assert decoded_img.format == "PNG"
        assert hashlib.sha256(raw_bytes).hexdigest() in bundle_png_hashes, (
            "report.html 内嵌 Base64 PNG 字节与 audit_bundle/figures 归档图不一致"
        )


def test_19_plotting_report_honest_negative_stop_allows_empty_findings_and_wetlab(
    tmp_path: Path,
) -> None:
    """诚实叫停模式（verdict=negative_stop）允许 confirmed_findings 与 wetlab_priorities 为空列表。"""
    run_meta_path = _make_dummy_run_bundle(tmp_path / "run_neg")
    spec = {
        "project_title": "某候选通路假说复核（阴性叫停示例）",
        "research_question": "检验原猜想基因集是否在独立队列预测预后",
        "verdict": "negative_stop",
        "verdict_summary": "主验证队列未观察到统计学关联，原假说在现有公开队列中不成立，不建议直接投入湿实验。",
        "confirmed_findings": [],
        "exploratory_clues": [],
        "negative_results": ["独立验证队列单因素 Cox 未达显著且效应量接近 1"],
        "limitations_and_confounders": ["不同研究治疗史不一致且基线样本量有限"],
        "wetlab_priorities": [],
        "figure_notes": {"km_os": "高低评分组生存曲线几乎重叠，未见分离趋势"},
    }
    spec_path = tmp_path / "neg_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    out_dir = tmp_path / "neg_report_out"
    proc = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(run_meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert proc.returncode == 0, f"negative_stop 诚实叫停模式须返回 0: {proc.stdout} {proc.stderr}"
    md_text = (out_dir / "report.md").read_text("utf-8")
    summary = json.loads((out_dir / "report_agent_summary.json").read_text("utf-8"))
    assert summary.get("verdict") == "negative_stop" or "negative_stop" in json.dumps(summary)
    assert re.search(r"(叫停|不建议|不成立|暂无可靠发现)", md_text), (
        "阴性叫停报告须明确传达不建议直接投入湿实验的结论"
    )


def test_20_plotting_report_blocks_missing_asset_path_traversal_and_symlink(
    tmp_path: Path,
) -> None:
    """证据链拦截：缺失底表/图表、资产路径越界或 symlink 均返回 20 且不产出脏报告。"""
    base_spec = {
        "project_title": "证据链安全测试",
        "research_question": "安全边界验证",
        "verdict": "exploratory",
        "verdict_summary": "探索线索",
        "confirmed_findings": [],
        "exploratory_clues": ["线索 A"],
        "negative_results": [],
        "limitations_and_confounders": ["样本量有限"],
        "wetlab_priorities": [],
        "figure_notes": {"km_os": "示例图说明"},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(base_spec, ensure_ascii=False), encoding="utf-8")

    # A) 缺失配套 SVG 矢量图
    run_missing = tmp_path / "run_missing"
    meta_missing = _make_dummy_run_bundle(run_missing)
    (run_missing / "figures/km_os.svg").unlink()
    out_a = tmp_path / "out_missing"
    p_a = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(meta_missing),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_a),
            "--json",
        ],
    )
    _assert_two_part_error(p_a, 20)
    assert not (out_a / "report.html").exists(), "拦截失败时不得留下脏 report.html"
    assert not (out_a / "report.md").exists(), "拦截失败时不得留下脏 report.md"

    # B) 路径越界（引用 --allowed-asset-root 之外的底表）
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_csv = outside_dir / "escape.csv"
    outside_csv.write_text("col\n1\n", encoding="utf-8")

    run_trav = tmp_path / "run_trav"
    meta_trav = _make_dummy_run_bundle(run_trav)
    trav_data = json.loads(meta_trav.read_text("utf-8"))
    trav_data["tables"] = ["../outside_secret/escape.csv"]
    meta_trav.write_text(json.dumps(trav_data, ensure_ascii=False), encoding="utf-8")

    out_b = tmp_path / "out_trav"
    p_b = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(meta_trav),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_b),
            "--allowed-asset-root",
            str(run_trav),
            "--json",
        ],
    )
    _assert_two_part_error(p_b, 20)
    assert not (out_b / "report.html").exists(), "越界拦截时不得产出脏 report.html"

    # C) 引用资产为 symlink
    run_sym = tmp_path / "run_sym"
    meta_sym = _make_dummy_run_bundle(run_sym)
    real_csv = run_sym / "tables/validation_results.csv"
    backup_csv = outside_dir / "real_target.csv"
    shutil.move(str(real_csv), str(backup_csv))
    try:
        os.symlink(backup_csv, real_csv)
    except OSError:
        pytest.skip("当前系统不允许创建符号链接")

    out_c = tmp_path / "out_sym"
    p_c = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(meta_sym),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_c),
            "--json",
        ],
    )
    _assert_two_part_error(p_c, 20)
    assert not (out_c / "report.html").exists(), "symlink 拦截时不得产出脏 report.html"


def test_21_global_secret_redaction_across_pipeline_outputs_and_encoded_variants(
    tmp_path: Path,
) -> None:
    """全产物脱敏回归：哨兵 NCBI_API_KEY/NCBI_EMAIL 原值与 URL 编码变体在全流程输出零泄露。"""
    secret_key = "BDS_SENTINEL+KEY/2026=XYZ&9"
    secret_email = "pi+cohort@medlab.example.org"
    env_extra = {"NCBI_API_KEY": secret_key, "NCBI_EMAIL": secret_email}

    n = 28
    rng = np.random.default_rng(21)
    signal = rng.normal(0, 1, size=n)
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 25)]

    mat_csv = _make_bulk_matrix(
        tmp_path / "mat.csv", samples, sig_genes + bg_genes, signal, set(sig_genes)
    )
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "score_y": np.round(5.0 + 2.5 * signal + rng.normal(0, 0.5, n), 3),
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    qc_out = tmp_path / "qc_out"
    p_qc = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "bulk_score",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--output-dir",
            str(qc_out),
            "--json",
        ],
        env_extra=env_extra,
    )
    assert p_qc.returncode == 0, p_qc.stderr

    val_out = tmp_path / "val_out"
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
            "severity_idx",
            "--value-col",
            "score_y",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
        env_extra=env_extra,
    )
    assert p_val.returncode == 0, p_val.stderr

    spec = {
        "project_title": "全产物脱敏回归测试",
        "research_question": "确认密钥与环境变量不进入任何本地产物",
        "verdict": "exploratory",
        "verdict_summary": "探索线索",
        "confirmed_findings": [],
        "exploratory_clues": ["连续严重度与特征评分正相关"],
        "negative_results": [],
        "limitations_and_confounders": ["单中心小样本验证"],
        "wetlab_priorities": [],
        "figure_notes": {},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    rep_out = tmp_path / "rep_out"
    p_rep = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(val_out / "run_meta.json"),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(rep_out),
            "--json",
        ],
        env_extra=env_extra,
    )
    assert p_rep.returncode == 0, p_rep.stderr

    _assert_no_secret_leak(
        [secret_key, secret_email],
        texts=[
            p_qc.stdout,
            p_qc.stderr,
            p_val.stdout,
            p_val.stderr,
            p_rep.stdout,
            p_rep.stderr,
        ],
        dirs=[qc_out, val_out, rep_out],
    )


def test_22_chinese_and_spaces_paths_end_to_end(tmp_path: Path) -> None:
    """跨平台中文与空格目录路径端到端兼容（cohort qc -> validation run -> plotting report）。"""
    work_dir = tmp_path / "骨肉瘤 临床验证"
    work_dir.mkdir(parents=True)

    n = 32
    rng = np.random.default_rng(22)
    risk = np.linspace(-1.5, 1.5, n)
    os_months = np.round(np.exp(3.0 - 0.75 * risk + rng.normal(0, 0.25, n)), 2)

    samples = [f"OS_{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 25)]

    mat_csv = _make_bulk_matrix(
        work_dir / "表达 矩阵.csv", samples, sig_genes + bg_genes, risk, set(sig_genes)
    )
    meta_csv = work_dir / "临床 信息表.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"PT_{i:02d}" for i in range(1, n + 1)],
            "os_months": os_months,
            "os_event": [1 if i % 5 != 0 else 0 for i in range(1, n + 1)],
        }
    ).to_csv(meta_csv, index=False)
    sig_json = work_dir / "特征 基因.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    qc_out = work_dir / "步骤1 体检输出"
    p_qc = _run_script(
        "cohort.py",
        [
            "qc",
            "--purpose",
            "bulk_score",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--output-dir",
            str(qc_out),
            "--json",
        ],
    )
    assert p_qc.returncode == 0, f"中文空格路径 cohort qc 失败: {p_qc.stdout} {p_qc.stderr}"

    val_out = work_dir / "步骤2 临床验证 输出"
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
            "--split-rule",
            "median",
            "--json",
        ],
    )
    assert p_val.returncode == 0, f"中文空格路径 validation 失败: {p_val.stdout} {p_val.stderr}"
    _assert_figures_have_png300_and_svg(val_out / "figures")

    spec = {
        "project_title": "骨肉瘤中文路径端到端验证",
        "research_question": "验证中文与空格路径下完整三件套交付能力",
        "verdict": "confirmed",
        "verdict_summary": "中文与空格目录下验证与报告生成正常完成",
        "confirmed_findings": ["高特征评分与总生存期缩短相关"],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["仅限合成队列路径兼容性测试"],
        "wetlab_priorities": ["进入真实临床队列复核"],
        "figure_notes": {},
    }
    spec_path = work_dir / "报告 规范.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    rep_out = work_dir / "步骤3 交付 报告"
    p_rep = _run_script(
        "plotting.py",
        [
            "report",
            "--runs",
            str(val_out / "run_meta.json"),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(rep_out),
            "--json",
        ],
    )
    assert p_rep.returncode == 0, f"中文空格路径 plotting 失败: {p_rep.stdout} {p_rep.stderr}"

    assert (rep_out / "report.md").is_file()
    assert (rep_out / "report.html").is_file()
    assert (rep_out / "report_agent_summary.json").is_file()
    assert (rep_out / "audit_bundle").is_dir() and any((rep_out / "audit_bundle").rglob("*"))

    html_text = (rep_out / "report.html").read_text(encoding="utf-8")
    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert img_srcs, "中文空格路径下 report.html 须包含可解码的内联 Base64 PNG 图片"
    bundle_png_hashes = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (rep_out / "audit_bundle" / "figures").glob("*.png")
    }
    for src in img_srcs:
        assert src.startswith("data:image/png;base64,"), (
            f"中文空格路径下图片必须使用 Base64 内联 PNG: {src[:80]!r}"
        )
        raw_bytes = base64.b64decode(src.split(",", 1)[1], validate=True)
        assert hashlib.sha256(raw_bytes).hexdigest() in bundle_png_hashes, (
            "中文空格路径下内嵌图片内容与归档 PNG 不一致"
        )
