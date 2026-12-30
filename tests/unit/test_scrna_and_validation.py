"""白盒单元测试：覆盖 scripts/singlecell.py 与 scripts/validation.py 核心算法与边界路径。

测试重点覆盖黑盒验收之外的细粒度行为：
- singlecell.py：单 .h5ad 输入、路径+SHA-256 去重、稀疏 PCA+Louvain 种子复现、
  leiden 未装时返回退出码 20、.xlsx 人工覆盖表、配对设计 PyDESeq2、离线 GMT 兜底与脱敏；
- validation.py：GDC STAR-Counts TSV 目录自动拼表与 Ensembl 版本号剥离、--gene-map 探针映射与聚合、
  ssGSEA 评分与 tertile 三分位、EPV >= 10 多因素 Cox/逻辑回归、完全分离稳健拟合、
  同病程技术重复折叠与中文编码初诊事件剔除。
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

import anndata as ad
import numpy as np
import openpyxl
import pandas as pd
import pytest
from scipy import io as scipy_io
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _stats_core as stats_core  # noqa: E402
import singlecell as sc_mod  # noqa: E402
import validation as val_mod  # noqa: E402

# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def _run_cli(
    script: str,
    args: list[str],
    *,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(REPO_ROOT),
        env=env,
        timeout=120,
        check=False,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_10x(target_dir: Path, counts_g_by_c: np.ndarray, genes: list[str], barcodes: list[str]) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    csc = sparse.csc_matrix(counts_g_by_c.astype(np.int32))
    buf = io.BytesIO()
    scipy_io.mmwrite(buf, csc)
    with (target_dir / "matrix.mtx.gz").open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(buf.getvalue())
    feat = "\n".join(f"ENSG{i:011d}\t{g}\tGene Expression" for i, g in enumerate(genes, 1)) + "\n"
    with (target_dir / "features.tsv.gz").open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(feat.encode("utf-8"))
    bcs = "\n".join(barcodes) + "\n"
    with (target_dir / "barcodes.tsv.gz").open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(bcs.encode("utf-8"))
    return target_dir


def _build_small_h5ad(path: Path, *, seed: int = 7) -> tuple[Path, Path]:
    """构造含 6 例配对患者（3 对 control/case）与 3 个亚群的稀疏 .h5ad 与元数据。"""
    rng = np.random.default_rng(seed)
    up_genes = [f"UPG{i:02d}" for i in range(1, 11)]
    dn_genes = [f"DNG{i:02d}" for i in range(1, 7)]
    hk_genes = [f"HK{i:02d}" for i in range(1, 21)]
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MYSTERY1", "MYSTERY2", "MT-CO1"] + up_genes + dn_genes + hk_genes
    g_idx = {g: i for i, g in enumerate(genes)}

    blocks = []
    obs_rows = []
    meta_rows = []
    specs = [
        ("P1", "control", "B1", "PAIR1"),
        ("P2", "case", "B1", "PAIR1"),
        ("P3", "control", "B2", "PAIR2"),
        ("P4", "case", "B2", "PAIR2"),
        ("P5", "control", "B1", "PAIR3"),
        ("P6", "case", "B2", "PAIR3"),
    ]
    for pid, grp, bat, pair in specs:
        n_fib, n_t, n_u = 18, 12, 10
        tot = n_fib + n_t + n_u
        m = rng.poisson(1.0, size=(tot, len(genes))).astype(np.float32)
        for g in hk_genes:
            m[:, g_idx[g]] = rng.poisson(12, size=tot)
        m[:, g_idx["MT-CO1"]] = rng.poisson(2, size=tot)

        # Fibroblast
        m[:n_fib, g_idx["COL1A1"]] = rng.poisson(55, size=n_fib)
        m[:n_fib, g_idx["DCN"]] = rng.poisson(48, size=n_fib)
        for g in up_genes:
            m[:n_fib, g_idx[g]] = rng.poisson(45 if grp == "case" else 5, size=n_fib)
        for g in dn_genes:
            m[:n_fib, g_idx[g]] = rng.poisson(5 if grp == "case" else 40, size=n_fib)

        # T cell
        m[n_fib : n_fib + n_t, g_idx["CD3D"]] = rng.poisson(55, size=n_t)
        m[n_fib : n_fib + n_t, g_idx["CD3E"]] = rng.poisson(50, size=n_t)

        # Unknown
        m[n_fib + n_t :, g_idx["MYSTERY1"]] = rng.poisson(50, size=n_u)
        m[n_fib + n_t :, g_idx["MYSTERY2"]] = rng.poisson(45, size=n_u)

        blocks.append(sparse.csr_matrix(m))
        for c in range(tot):
            obs_rows.append({"cell_id": f"{pid}_C{c:03d}", "patient_id": pid, "group": grp, "batch": bat, "pair_id": pair})
        meta_rows.append({"patient_id": pid, "group": grp, "batch": bat, "pair_id": pair})

    x_all = sparse.vstack(blocks, format="csr")
    obs_df = pd.DataFrame(obs_rows).set_index("cell_id")
    var_df = pd.DataFrame(index=genes)
    adata = ad.AnnData(X=x_all, obs=obs_df, var=var_df)
    adata.write_h5ad(path)

    meta_csv = path.parent / "meta_paired.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    return path, meta_csv


# ---------------------------------------------------------------------------
# 一、singlecell.py 白盒单元测试
# ---------------------------------------------------------------------------


def test_singlecell_h5ad_paired_deseq2_and_xlsx_overrides(tmp_path: Path) -> None:
    """单 .h5ad 输入 + 配对设计 PyDESeq2 + .xlsx 人工注释覆盖表 + 脱敏验证。"""
    h5ad_path, meta_csv = _build_small_h5ad(tmp_path / "paired.h5ad")
    orig_hash = _sha256(h5ad_path)

    markers_csv = tmp_path / "markers.csv"
    pd.DataFrame(
        [
            {"cell_type": "Fibroblast", "gene": "COL1A1;DCN"},
            {"cell_type": "T_cell", "gene": "CD3D,CD3E"},
        ]
    ).to_csv(markers_csv, index=False)

    # 先跑一轮获取自动聚类簇号
    out1 = tmp_path / "out1"
    p1 = _run_cli(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_path),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out1),
            "--markers-file",
            str(markers_csv),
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
            "--pair-col",
            "pair_id",
            "--batch-col",
            "batch",
            "--min-cells-per-patient",
            "5",
            "--seed",
            "42",
            "--json",
        ],
        env_extra={"OPENAI_API_KEY": "sk-UNIT_SECRET+ABC/999"},
    )
    assert p1.returncode == 0, f"{p1.stdout}\n{p1.stderr}"
    assert _sha256(h5ad_path) == orig_hash, "绝不能修改输入 .h5ad 原文件"

    summary1 = json.loads((out1 / "scrna_agent_summary.json").read_text("utf-8"))
    assert summary1["pseudobulk"]["pseudobulk_mode"] == "pydeseq2"
    assert summary1["pseudobulk"]["paired_design_used"] is True
    assert summary1["unknown_clusters_present"] is True

    # 校验脱敏（含 URL 编码变体）
    secret = "sk-UNIT_SECRET+ABC/999"
    for v in (secret, urllib.parse.quote(secret, safe=""), urllib.parse.quote_plus(secret)):
        assert v not in p1.stdout and v not in p1.stderr
        assert v not in (out1 / "run_meta.json").read_text("utf-8")

    # 构造 .xlsx 人工覆盖表重跑
    cm = pd.read_csv(out1 / "tables/cluster_markers.csv")
    fib_cid = str(cm.loc[cm["cell_type"] == "Fibroblast", "cluster"].iloc[0])
    xlsx_ovr = tmp_path / "overrides.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["cluster", "cell_type"])
    ws.append([fib_cid, "Custom_CAF_Sub"])
    wb.save(xlsx_ovr)

    out2 = tmp_path / "out2"
    p2 = _run_cli(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_path),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out2),
            "--markers-file",
            str(markers_csv),
            "--annotation-overrides",
            str(xlsx_ovr),
            "--target-celltype",
            "Custom_CAF_Sub",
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
    assert p2.returncode == 0, f"{p2.stdout}\n{p2.stderr}"
    s2 = json.loads((out2 / "scrna_agent_summary.json").read_text("utf-8"))
    assert s2["target_celltype"] == "Custom_CAF_Sub"


def test_singlecell_leiden_missing_returns_20_with_two_part_chinese_error(tmp_path: Path) -> None:
    """当环境未装 GPL 包 leidenalg 时，传 --cluster-method leiden 应返回 20 与中文建议。"""
    try:
        import leidenalg  # noqa: F401
        pytest.skip("环境已安装 leidenalg，跳过缺失报错用例")
    except ImportError:
        pass

    h5ad_path, meta_csv = _build_small_h5ad(tmp_path / "leiden_test.h5ad")
    proc = _run_cli(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_path),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(tmp_path / "out_leiden"),
            "--cluster-method",
            "leiden",
            "--json",
        ],
    )
    assert proc.returncode == 20
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == "LEIDEN_NOT_INSTALLED"
    assert "louvain" in payload["suggestion"].lower()


def test_singlecell_10x_content_sha256_and_sparse_pca_reproducible(tmp_path: Path) -> None:
    """直接单元测试 10x 目录内容 SHA-256 去重一致性与隐式稀疏 PCA 确定性。"""
    rng = np.random.default_rng(99)
    mat = rng.poisson(3, size=(20, 30)).astype(np.int32)
    genes = [f"G{i}" for i in range(20)]
    bcs = [f"C{i}" for i in range(30)]
    d1 = _write_10x(tmp_path / "m1", mat, genes, bcs)
    d2 = tmp_path / "m2_copy"
    shutil.copytree(d1, d2)

    assert sc_mod.compute_content_sha256(d1) == sc_mod.compute_content_sha256(d2)

    x_csr = sparse.csr_matrix(mat.T, dtype=np.float32)
    pcs1 = sc_mod._sparse_pca(x_csr, n_components=5, seed=42)
    pcs2 = sc_mod._sparse_pca(x_csr, n_components=5, seed=42)
    assert pcs1.shape == (30, 5)
    # 奇异向量允许整列符号翻转，绝对值应完全一致
    assert np.allclose(np.abs(pcs1), np.abs(pcs2), atol=1e-4)


def test_singlecell_offline_enrichment_handles_unmatched_gmt(tmp_path: Path) -> None:
    """离线 GMT 与差异表无基因重叠时安全返回空表且不尝试联网。"""
    de_df = pd.DataFrame(
        {"gene": ["G1", "G2", "G3"], "log2FoldChange": [2.0, -1.5, 0.2], "stat": [4.0, -3.0, 0.5], "pvalue": [0.001, 0.01, 0.6], "padj": [0.003, 0.015, 0.6]}
    )
    gmt = tmp_path / "empty_overlap.gmt"
    gmt.write_text("PW_NONE\tdesc\tNONEXIST1\tNONEXIST2\tNONEXIST3\n", encoding="utf-8")
    res = sc_mod._run_offline_enrichment(de_df, gmt, seed=42)
    assert res.empty


# ---------------------------------------------------------------------------
# 二、validation.py 白盒单元测试
# ---------------------------------------------------------------------------


def test_validation_gdc_star_dir_ensembl_strip_gene_map_and_ssgsea(tmp_path: Path) -> None:
    """GDC STAR-Counts TSV 目录拼表（跳 N_* 杂行）+ Ensembl 版本剥离 + ssGSEA + tertile 三分位 + EPV>=10 多因素 Cox。"""
    n = 45
    rng = np.random.default_rng(2026)
    risk = np.linspace(-1.6, 1.6, n)
    os_months = np.round(np.exp(3.4 - 0.7 * risk + rng.normal(0, 0.3, n)), 2)
    age = rng.integers(15, 65, size=n)

    gdc_dir = tmp_path / "gdc_star_counts"
    gdc_dir.mkdir()
    sig_genes = [f"SIG{i:02d}" for i in range(1, 11)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 21)]
    all_genes = sig_genes + bg_genes

    meta_rows = []
    for idx in range(n):
        sid = f"TARGET-40-P{idx:04d}-01A"
        pid = f"TARGET-40-P{idx:04d}"
        fname = f"{sid}.rna_seq.augmented_star_gene_counts.tsv"
        lines = [
            "# gene-model: GENCODE v36",
            "gene_id\tgene_name\tunstranded\ttpm_unstranded",
            "N_unmapped\t\t1000\t0",
            "N_multimapping\t\t500\t0",
            "N_noFeature\t\t800\t0",
            "N_ambiguous\t\t200\t0",
        ]
        for g_i, g in enumerate(all_genes, 1):
            # 让特征基因随 risk 跨过背景基因中位水平，形成真实可区分的秩次变化（供 ssGSEA 评估）
            if g in sig_genes:
                base = 25.0 * math.exp(0.9 * risk[idx])
            else:
                base = 10.0 + float((g_i % 7) * 5.0)
            tpm = max(0.1, base + float(rng.normal(0, 2.0)))
            # 故意把 gene_name 留空测试 Ensembl 版本号剥离 + gene_map 映射
            lines.append(f"ENSG{g_i:011d}.12\t\t{int(tpm * 10)}\t{tpm:.4f}")
        (gdc_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
        meta_rows.append(
            {
                "sample_id": sid,
                "patient_id": pid,
                "file_name": fname,
                "os_months": os_months[idx],
                "os_event": 1 if idx < 38 else 0,  # 38 例事件 / 2 变量 -> EPV = 19 >= 10
                "age": int(age[idx]),
            }
        )

    meta_csv = tmp_path / "target_meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    gene_map_csv = tmp_path / "ensembl_map.csv"
    pd.DataFrame(
        [{"ensembl_id": f"ENSG{i:011d}", "gene_symbol": g} for i, g in enumerate(all_genes, 1)]
    ).to_csv(gene_map_csv, index=False)

    sig_txt = tmp_path / "sig.txt"
    sig_txt.write_text("# 注释行\n" + "\n".join(sig_genes) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_gdc"
    proc = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(gdc_dir),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_txt),
            "--gene-map",
            str(gene_map_csv),
            "--norm-col",
            "tpm_unstranded",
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
            "--score-method",
            "ssgsea",
            "--split-rule",
            "tertile",
            "--covariates",
            "age",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert set(res_df["model"]) == {"univariate_cox", "multivariate_cox"}
    assert res_df["ph_pvalue"].notna().all()

    meta = json.loads((out_dir / "run_meta.json").read_text("utf-8"))
    assert meta["matrix_info"]["input_mode"] == "gdc_star_counts_dir"
    assert meta["matrix_info"]["skipped_stat_rows"] == n * 4
    assert meta["matrix_info"]["n_ensembl_versions_stripped"] > 0
    assert meta["multivariate_status"]["executed"] is True

    scores_df = pd.read_csv(out_dir / "tables/patient_scores.csv")
    assert set(scores_df["score_group"]) == {"High", "Mid", "Low"}


def test_validation_binary_perfect_separation_fallback_and_same_stage_replicate_collapse(
    tmp_path: Path,
) -> None:
    """二分类完全分离时逻辑回归稳健收敛 + 中文初诊已转移剔除 + 同病程技术重复折叠 + 多探针均值聚合。"""
    n_clean = 36
    rng = np.random.default_rng(77)
    y = np.array([0] * 18 + [1] * 18)
    # 制造高度分离信号触发完全分离稳健回退
    sig = np.where(y == 1, 4.0, -4.0) + rng.normal(0, 0.05, size=n_clean)

    sig_genes = [f"GENE{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 20)]
    # 给 GENE01 造两条探针验证多探针均值聚合
    probes = ["P_GENE01_A", "P_GENE01_B"] + [f"P_{g}" for g in sig_genes[1:] + bg_genes]
    gm_rows = [{"probe_id": "P_GENE01_A", "symbol": "GENE01"}, {"probe_id": "P_GENE01_B", "symbol": "GENE01"}] + [
        {"probe_id": f"P_{g}", "symbol": g} for g in sig_genes[1:] + bg_genes
    ]

    samples = [f"S{i:02d}" for i in range(1, n_clean + 1)] + ["S01_TECH_REP", "S_BASE_MET_1", "S_BASE_MET_2"]
    meta_rows = []
    for i in range(n_clean):
        meta_rows.append(
            {
                "sample_id": f"S{i + 1:02d}",
                "patient_id": f"PT{i + 1:02d}",
                "stage": "primary",
                "met_5yr": int(y[i]),
                "baseline_met": "否",
            }
        )
    # 同病程技术重复（应按患者均值折叠，不报错）
    meta_rows.append(
        {"sample_id": "S01_TECH_REP", "patient_id": "PT01", "stage": "primary", "met_5yr": 0, "baseline_met": "否"}
    )
    # 2 例初诊已转移（中文“是” / “Yes”）
    meta_rows.append(
        {"sample_id": "S_BASE_MET_1", "patient_id": "PT_BM1", "stage": "primary", "met_5yr": 1, "baseline_met": "是"}
    )
    meta_rows.append(
        {"sample_id": "S_BASE_MET_2", "patient_id": "PT_BM2", "stage": "primary", "met_5yr": 1, "baseline_met": "Yes"}
    )

    sig_all = np.concatenate([sig, [sig[0], 3.5, 3.8]])
    mat_vals = rng.normal(6.0, 0.3, size=(len(probes), len(samples)))
    for r_i, p in enumerate(probes):
        if any(g in p for g in sig_genes):
            mat_vals[r_i, :] += sig_all
    mat_df = pd.DataFrame(mat_vals, index=probes, columns=samples)
    mat_df.insert(0, "probe", mat_df.index)

    mat_csv = tmp_path / "microarray.csv"
    meta_csv = tmp_path / "meta_bin.csv"
    gm_csv = tmp_path / "probe_map.csv"
    sig_csv = tmp_path / "sig.csv"
    mat_df.to_csv(mat_csv, index=False)
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    pd.DataFrame(gm_rows).to_csv(gm_csv, index=False)
    pd.DataFrame({"gene": sig_genes, "selected": [True] * len(sig_genes)}).to_csv(sig_csv, index=False)

    out_dir = tmp_path / "out_sep"
    proc = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_csv),
            "--signature",
            str(sig_csv),
            "--gene-map",
            str(gm_csv),
            "--output-dir",
            str(out_dir),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "met_5yr",
            "--event-col",
            "met_5yr",
            "--exclude-baseline-event-col",
            "baseline_met",
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    summary = json.loads((out_dir / "validation_agent_summary.json").read_text("utf-8"))
    assert summary["attrition"]["excluded_baseline_event_patients"] == 2
    assert summary["attrition"]["collapsed_same_stage_replicate_samples"] == 1
    assert summary["attrition"]["eligible_unique_patients"] == n_clean
    assert summary["interpretation_caveat"].strip()
    assert any("L2" in w or "完全分离" in w for w in summary["warnings"]), (
        f"完全分离启用 L2 兜底时必须写入 warnings: {summary['warnings']}"
    )
    # 校验输出文件严格 LF 换行（无 CRLF）
    assert b"\r\n" not in (out_dir / "tables/validation_results.csv").read_bytes()
    assert b"\r\n" not in (out_dir / "run_meta.json").read_bytes()

    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert float(res_df.iloc[0]["or"]) > 1.5
    assert float(res_df.iloc[0]["roc_auc"]) > 0.95
    assert "hr" not in {c.lower() for c in res_df.columns}
    assert "cox" not in res_df.to_csv(index=False).lower()


def test_validation_missing_endpoint_cols_and_continuous_downgrade(tmp_path: Path) -> None:
    """缺少终点必填列返回退出码 2；连续结局协变量过多时自动降级为单因素线性回归。"""
    p_arg = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(tmp_path / "x.csv"),
            "--metadata",
            str(tmp_path / "m.csv"),
            "--signature",
            str(tmp_path / "s.json"),
            "--output-dir",
            str(tmp_path / "o"),
            "--endpoint-type",
            "time_to_event",
            "--endpoint-name",
            "OS",
            "--json",
        ],
    )
    assert p_arg.returncode == 2
    assert json.loads(p_arg.stdout)["error_code"] == "MISSING_SURVIVAL_COLS"

    # 12 例样本 + 3 个协变量（4 个预测项，每变量仅 3 例 < 10 -> 降级单因素）
    n = 12
    rng = np.random.default_rng(11)
    sig_v = rng.normal(0, 1, size=n)
    samples = [f"S{i}" for i in range(n)]
    sig_genes = [f"SG{i}" for i in range(6)]
    bg_genes = [f"BG{i}" for i in range(10)]
    mat = pd.DataFrame(
        rng.normal(5, 0.5, size=(len(sig_genes) + len(bg_genes), n)),
        index=sig_genes + bg_genes,
        columns=samples,
    )
    for g in sig_genes:
        mat.loc[g] += sig_v * 1.5
    mat.insert(0, "gene", mat.index)
    mat_csv = tmp_path / "c_mat.csv"
    mat.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "c_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i}" for i in range(n)],
            "score_y": 5.0 + 2.0 * sig_v + rng.normal(0, 0.3, n),
            "c1": rng.normal(0, 1, n),
            "c2": rng.normal(0, 1, n),
            "c3": rng.normal(0, 1, n),
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "c_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_c = tmp_path / "out_c"
    p_c = _run_cli(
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
            str(out_c),
            "--endpoint-type",
            "continuous",
            "--endpoint-name",
            "fibrosis_score",
            "--value-col",
            "score_y",
            "--covariates",
            "c1,c2,c3",
            "--json",
        ],
    )
    assert p_c.returncode == 0, f"{p_c.stdout}\n{p_c.stderr}"
    summary = json.loads((out_c / "validation_agent_summary.json").read_text("utf-8"))
    assert summary["multivariate_status"]["downgraded_to_univariate"] is True
    res_df = pd.read_csv(out_c / "tables/validation_results.csv")
    assert list(res_df["model"]) == ["univariate_linear"]
    assert val_mod._strip_ensembl_version("ENSG00000123456.17") == "ENSG00000123456"
    if os.name == "posix":
        mode = (out_c / "tables/patient_scores.csv").stat().st_mode & 0o777
        assert mode == 0o600, f"patient_scores.csv 在 POSIX 平台须为 0o600，实际为 {oct(mode)}"


# ---------------------------------------------------------------------------
# 三、回归单测：全基因基数 BH-FDR、同患跨组配对、嵌套 FDR、time==0 记账与冲突拦截
# ---------------------------------------------------------------------------


def test_singlecell_marker_bh_fdr_uses_full_genome_denominator(tmp_path: Path) -> None:
    """标志基因 BH-FDR 须以全基因总数 n_genes 为分母，禁止初筛 Top 25 后缩水为 m=25。"""
    n_genes = 2000
    # 严格递增 p/rank 序列验证每个 rank 的精确下界 padj >= min(1.0, pval * n_genes / rank)
    pvals = [1e-6 * (i ** 2) for i in range(1, 26)]
    padjs = sc_mod._bh_adjust_with_total_tests(pvals, m_total=n_genes)
    for rank, (p, q) in enumerate(zip(pvals, padjs, strict=True), start=1):
        expected = min(1.0, p * n_genes / rank)
        assert q >= expected - 1e-12, f"rank={rank} 时 padj={q} 小于全基因分母基准 {expected}"
    # 对比错误 m=25 时会低估 80 倍
    assert padjs[0] == pytest.approx(min(1.0, pvals[0] * n_genes / 1.0))
    assert padjs[0] > pvals[0] * 25.0 * 10.0

    # 端到端构造 120 个基因验证 cluster_markers.csv 中的 padj 使用全基因分母
    rng = np.random.default_rng(123)
    n_total_genes = 120
    genes = ["COL1A1", "DCN", "CD3D", "CD3E"] + [f"BG{i:03d}" for i in range(n_total_genes - 4)]
    mat = rng.poisson(1.5, size=(60, n_total_genes)).astype(np.float32)
    mat[:30, 0] = rng.poisson(30, size=30)
    mat[:30, 1] = rng.poisson(25, size=30)
    mat[30:, 2] = rng.poisson(30, size=30)
    mat[30:, 3] = rng.poisson(25, size=30)
    adata = ad.AnnData(
        X=sparse.csr_matrix(mat),
        obs=pd.DataFrame({"cluster": ["0"] * 30 + ["1"] * 30}, index=[f"C{i}" for i in range(60)]),
        var=pd.DataFrame(index=genes),
    )
    sc_mod._sparse_normalize_log1p(adata)
    cm_df, _, _ = sc_mod._annotate_and_find_markers(
        adata, {"Fibroblast": ["COL1A1", "DCN"], "T_cell": ["CD3D", "CD3E"]}, {}
    )
    for _, grp in cm_df.groupby("cluster"):
        sorted_grp = grp.sort_values("pvalue", kind="mergesort").reset_index(drop=True)
        raw_p = sorted_grp["pvalue"].values
        ranks = np.arange(1, len(raw_p) + 1, dtype=np.float64)
        expected_q = np.clip(np.minimum.accumulate((raw_p * n_total_genes / ranks)[::-1])[::-1], 0.0, 1.0)
        assert np.allclose(sorted_grp["padj"].values, expected_q, atol=1e-12)


def test_singlecell_same_patient_cross_group_paired_pseudobulk(tmp_path: Path) -> None:
    """同一患者含 control + case（癌/癌旁配对）细胞时，须按 (patient_id, group) 拆分且自动配对建模。"""
    rng = np.random.default_rng(314)
    up_genes = [f"UPG{i:02d}" for i in range(1, 11)]
    dn_genes = [f"DNG{i:02d}" for i in range(1, 7)]
    hk_genes = [f"HK{i:02d}" for i in range(1, 21)]
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + up_genes + dn_genes + hk_genes
    g_idx = {g: i for i, g in enumerate(genes)}

    blocks = []
    obs_rows = []
    meta_rows = []
    # 3 位独立患者，每位患者同时提供 control（癌旁）与 case（癌组织）细胞
    for pid, bat_ctrl, bat_case in [("PT_A", "B1", "B2"), ("PT_B", "B2", "B1"), ("PT_C", "B1", "B2")]:
        meta_rows.append({"patient_id": pid})
        for grp, bat in [("control", bat_ctrl), ("case", bat_case)]:
            n_fib, n_t = 16, 12
            tot = n_fib + n_t
            m = rng.poisson(1.2, size=(tot, len(genes))).astype(np.float32)
            for g in hk_genes:
                m[:, g_idx[g]] = rng.poisson(14, size=tot)
            m[:, g_idx["MT-CO1"]] = rng.poisson(2, size=tot)
            m[:n_fib, g_idx["COL1A1"]] = rng.poisson(55, size=n_fib)
            m[:n_fib, g_idx["DCN"]] = rng.poisson(50, size=n_fib)
            for g in up_genes:
                m[:n_fib, g_idx[g]] = rng.poisson(48 if grp == "case" else 5, size=n_fib)
            for g in dn_genes:
                m[:n_fib, g_idx[g]] = rng.poisson(5 if grp == "case" else 42, size=n_fib)
            m[n_fib:, g_idx["CD3D"]] = rng.poisson(55, size=n_t)
            m[n_fib:, g_idx["CD3E"]] = rng.poisson(48, size=n_t)
            blocks.append(sparse.csr_matrix(m))
            for c in range(tot):
                obs_rows.append(
                    {"cell_id": f"{pid}_{grp}_C{c:03d}", "patient_id": pid, "group": grp, "batch": bat}
                )

    h5ad_path = tmp_path / "paired_within_patient.h5ad"
    ad.AnnData(
        X=sparse.vstack(blocks, format="csr"),
        obs=pd.DataFrame(obs_rows).set_index("cell_id"),
        var=pd.DataFrame(index=genes),
    ).write_h5ad(h5ad_path)
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    out_dir = tmp_path / "out_paired"
    proc = _run_cli(
        "singlecell.py",
        [
            "run",
            "--input",
            str(h5ad_path),
            "--metadata",
            str(meta_csv),
            "--output-dir",
            str(out_dir),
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
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    summary = json.loads((out_dir / "scrna_agent_summary.json").read_text("utf-8"))
    pb = summary["pseudobulk"]
    assert pb["pseudobulk_mode"] == "pydeseq2"
    assert pb["n_control_patients"] == 3
    assert pb["n_case_patients"] == 3
    assert pb["n_unique_patients"] == 3
    assert pb["n_pseudobulk_samples"] == 6
    assert pb["n_paired_patients"] == 3
    assert pb["paired_design_used"] is True
    assert pb["design_formula"] == "~ _bds_pair + _bds_group"

    # 校验损耗表中的独立患者数已去重（3 而非 6），并另列样本单元数 6
    attr_df = pd.read_csv(out_dir / "tables/scrna_attrition.csv").set_index("stage")
    assert int(attr_df.loc["pseudobulk_eligible_patients", "count"]) == 3
    assert int(attr_df.loc["pseudobulk_samples", "count"]) == 6
    assert summary["dedup_and_attrition"]["pseudobulk_eligible_patients"] == 3
    assert summary["dedup_and_attrition"]["pseudobulk_samples"] == 6

    de_df = pd.read_csv(out_dir / "tables/pseudobulk_de.csv")
    up_rows = de_df[de_df["gene"].astype(str).str.startswith("UPG")]
    assert not up_rows.empty and (up_rows["log2FoldChange"].astype(float) > 0).mean() >= 0.8


def test_singlecell_explicit_zero_elimination_and_tiny_gene_pca() -> None:
    """CSR 显式 0.0 不得虚增检出基因数，且 <=2 基因矩阵做稀疏 PCA 不抛 ValueError。"""
    # 构造含大量显式 0.0 的 CSR 矩阵（每细胞仅 5 个非零基因，但显式塞入 10 个 0.0）
    rows_idx, cols_idx, vals = [], [], []
    for c in range(12):
        for g in range(5):
            rows_idx.append(c)
            cols_idx.append(g)
            vals.append(10.0)
        for g in range(5, 15):
            rows_idx.append(c)
            cols_idx.append(g)
            vals.append(0.0)  # 显式 0.0
    x_with_zeros = sparse.csr_matrix((vals, (rows_idx, cols_idx)), shape=(12, 20), dtype=np.float32)
    assert np.diff(x_with_zeros.indptr)[0] == 15  # 清理前被虚增为 15

    adata = ad.AnnData(
        X=x_with_zeros,
        obs=pd.DataFrame({"matrix_id": ["M1"] * 12}, index=[f"C{i}" for i in range(12)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(20)]),
    )
    warns: list[str] = []
    filtered, _ = sc_mod._sparse_qc_filter(adata, warns)
    assert (filtered.obs["n_genes_by_counts"] == 5).all(), "显式 0.0 必须被 eliminate_zeros 清理"

    # 极小 2 基因矩阵不应触发 svds ValueError
    tiny_x = sparse.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [2.0, 1.0]], dtype=np.float32))
    pcs = sc_mod._sparse_pca(tiny_x, n_components=5, seed=42)
    assert pcs.shape == (4, 2)


def test_validation_separate_nested_bh_fdr_time_zero_attrition_and_n_prefix_genes(
    tmp_path: Path,
) -> None:
    """嵌套单/多因素模型分族做 BH-FDR（不按 m=2 稀释）、time==0 损耗可追溯、N_ 合法基因不被误杀。"""
    n = 44
    rng = np.random.default_rng(55)
    risk = np.linspace(-1.7, 1.7, n)
    os_months = np.round(np.exp(3.2 - 0.8 * risk + rng.normal(0, 0.25, n)), 2)
    # 故意将最后 2 例设为 time == 0，验证 attrition 记录 non_positive_time_dropped == 2
    os_months[-2:] = 0.0
    age = rng.integers(20, 70, size=n)

    # 包含 N_ 开头的合法基因名 + GDC 4 项杂行 + HTSeq 杂行
    sig_genes = ["N_VALID1", "N_VALID2", "SIG03", "SIG04", "SIG05", "SIG06", "SIG07", "SIG08"]
    bg_genes = [f"BG{i:02d}" for i in range(1, 20)]
    stat_rows = ["N_unmapped", "N_multimapping", "__no_feature"]
    all_rows = stat_rows + sig_genes + bg_genes
    samples = [f"S{i:02d}" for i in range(1, n + 1)]

    data = rng.normal(6.0, 0.5, size=(len(all_rows), n))
    for i, g in enumerate(all_rows):
        if g in sig_genes:
            data[i, :] += risk * 1.4
    df_mat = pd.DataFrame(data, index=all_rows, columns=samples)
    df_mat.insert(0, "gene", df_mat.index)
    mat_csv = tmp_path / "mat_n_valid.csv"
    df_mat.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "meta_t0.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "os_months": os_months,
            "os_event": [1] * 38 + [0] * 6,
            "age": age,
        }
    ).to_csv(meta_csv, index=False)

    # 故意构造第 2 列叫 probe、第 1 列叫 alias 的 gene_map 验证不会出现 src_col == dst_col
    gm_csv = tmp_path / "gm_edge.csv"
    pd.DataFrame(
        [{"target_name": g, "probe": g} for g in sig_genes + bg_genes]
    ).to_csv(gm_csv, index=False)

    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    out_dir = tmp_path / "out_nested"
    proc = _run_cli(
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
            str(gm_csv),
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
            "--covariates",
            "age",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"

    # 1) N_VALID1 / N_VALID2 必须正常保留匹配，GDC/HTSeq 杂行被过滤
    match_df = pd.read_csv(out_dir / "tables/gene_matching_summary.csv")
    assert match_df["matched"].all(), "N_ 开头合法基因不得被误杀"

    # 2) 单因素与多因素各自独立做 BH-FDR（单终点时各自 m=1，bh_fdr == p_value，不得混按 m=2 稀释）
    res_df = pd.read_csv(out_dir / "tables/validation_results.csv")
    assert set(res_df["model"]) == {"univariate_cox", "multivariate_cox"}
    for _, row in res_df.iterrows():
        assert float(row["bh_fdr"]) == pytest.approx(float(row["p_value"]), rel=1e-9, abs=1e-12)

    # 3) time == 0 损耗精确记账并与人数差值严格吻合
    meta = json.loads((out_dir / "run_meta.json").read_text("utf-8"))
    scores_df = pd.read_csv(out_dir / "tables/patient_scores.csv")
    assert meta["attrition"]["non_positive_time_dropped"] == 2
    assert meta["attrition"]["final_modeled_patients"] == len(scores_df) - 2
    assert any("<= 0" in w for w in meta["warnings"])


def test_validation_conflicting_patient_outcome_blocked_and_blank_first_row_filled(
    tmp_path: Path,
) -> None:
    """同患者同病程重复行：临床结局冲突返回退出码 20；首行空但次行唯一非空则正确回填。"""
    rng = np.random.default_rng(88)
    sig_genes = [f"SG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 15)]
    samples = [f"S{i:02d}" for i in range(1, 16)] + ["S01_REP"]

    mat = pd.DataFrame(rng.normal(6.0, 0.6, size=(len(sig_genes) + len(bg_genes), len(samples))), index=sig_genes + bg_genes, columns=samples)
    mat.insert(0, "gene", mat.index)
    mat_csv = tmp_path / "m.csv"
    mat.to_csv(mat_csv, index=False)
    sig_json = tmp_path / "s.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    # A) 患者 P01 两条同病程记录结局值冲突（0 vs 1）-> 返回 20
    rows_conflict = [
        {"sample_id": f"S{i:02d}", "patient_id": f"P{i:02d}", "stage": "primary", "event": i % 2}
        for i in range(1, 16)
    ]
    rows_conflict.append({"sample_id": "S01_REP", "patient_id": "P01", "stage": "primary", "event": 0})  # P01 原为 1，此处为 0
    meta_conflict = tmp_path / "meta_conflict.csv"
    pd.DataFrame(rows_conflict).to_csv(meta_conflict, index=False)

    p_conf = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_conflict),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_conflict"),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "event",
            "--json",
        ],
    )
    assert p_conf.returncode == 20
    payload = json.loads(p_conf.stdout)
    assert payload["error_code"] == "CONFLICTING_PATIENT_OUTCOME"

    # B) 患者 P01 首行缺失、次行唯一非空为 1 -> 正常回填并通过
    rows_fill = [
        {"sample_id": f"S{i:02d}", "patient_id": f"P{i:02d}", "stage": "primary", "event": ("" if i == 1 else i % 2)}
        for i in range(1, 16)
    ]
    rows_fill.append({"sample_id": "S01_REP", "patient_id": "P01", "stage": "primary", "event": 1})
    meta_fill = tmp_path / "meta_fill.csv"
    pd.DataFrame(rows_fill).to_csv(meta_fill, index=False)

    out_fill = tmp_path / "out_fill"
    p_fill = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_fill),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(out_fill),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "event",
            "--json",
        ],
    )
    assert p_fill.returncode == 0, f"{p_fill.stdout}\n{p_fill.stderr}"
    scores = pd.read_csv(out_fill / "tables/patient_scores.csv")
    p01_val = scores.loc[scores["patient_id"] == "P01", "event"].iloc[0]
    assert int(float(p01_val)) == 1

    # C) 同一患者在 exclude_baseline_event_col 上一行 1 一行 0 -> 须在剔除前拦截返回 20
    rows_bm_conflict = [
        {"sample_id": f"S{i:02d}", "patient_id": f"P{i:02d}", "stage": "primary", "event": i % 2, "baseline_met": "0.00"}
        for i in range(1, 16)
    ]
    rows_bm_conflict.append(
        {"sample_id": "S01_REP", "patient_id": "P01", "stage": "primary", "event": 1, "baseline_met": "1.00"}
    )
    meta_bm_conflict = tmp_path / "meta_bm_conflict.csv"
    pd.DataFrame(rows_bm_conflict).to_csv(meta_bm_conflict, index=False)

    p_bm = _run_cli(
        "validation.py",
        [
            "run",
            "--matrix",
            str(mat_csv),
            "--metadata",
            str(meta_bm_conflict),
            "--signature",
            str(sig_json),
            "--output-dir",
            str(tmp_path / "out_bm_conflict"),
            "--endpoint-type",
            "binary",
            "--endpoint-name",
            "relapse",
            "--event-col",
            "event",
            "--exclude-baseline-event-col",
            "baseline_met",
            "--json",
        ],
    )
    assert p_bm.returncode == 20
    assert json.loads(p_bm.stdout)["error_code"] == "CONFLICTING_PATIENT_OUTCOME"

    # D) 浮点等价归一化："0" vs "0.00" 与 "1" vs "1.00" 不误判冲突
    assert val_mod._canonicalize_outcome_value("0") == "0"
    assert val_mod._canonicalize_outcome_value("0.00") == "0"
    assert val_mod._canonicalize_outcome_value("1") == "1"
    assert val_mod._canonicalize_outcome_value("1.00") == "1"


# ---------------------------------------------------------------------------
# 四、安全审计加固单测：CSV 公式中和、全链路 symlink/越界防护、零个体隐私泄露与代理凭据脱敏
# ---------------------------------------------------------------------------


def test_csv_formula_injection_neutralization_preserves_numbers(tmp_path: Path) -> None:
    """_write_csv 对公式文本前缀单引号中和，同时完整保留合法负数/正数字符串与浮点列。"""
    df = pd.DataFrame(
        {
            "label": [
                "=cmd|' /C calc'!A0",
                "@SUM(A1:A2)",
                '+HYPERLINK("http://evil.example")',
                "=1+1",
                "-1+1",
                "\t=1+1",
                "-1.23",
                "+2.5",
                "COL1A1",
            ],
            "num_val": [-1.23, 2.5, 0.0, 1.5, -0.004, 3.14, -9.9, 100.0, 42.0],
            "=SUM(A1:A2)": [1] * 9,
            "@evil_col": ["ok"] * 9,
            "patient_id": [f"P{i}" for i in range(9)],
        }
    )

    for idx, writer in enumerate((sc_mod._write_csv, val_mod._write_csv)):
        out_csv = tmp_path / f"safe_{idx}.csv"
        writer(out_csv, df)
        reloaded = pd.read_csv(out_csv, dtype={"label": str})
        assert reloaded.loc[0, "label"].startswith("'=cmd")
        assert reloaded.loc[1, "label"] == "'@SUM(A1:A2)"
        assert reloaded.loc[2, "label"].startswith("'+HYPERLINK")
        assert reloaded.loc[3, "label"] == "'=1+1"
        assert reloaded.loc[4, "label"] == "'-1+1"
        assert reloaded.loc[5, "label"] == "'\t=1+1"
        # 合法纯数值字符串与正常文本不得误伤
        assert reloaded.loc[6, "label"] == "-1.23"
        assert reloaded.loc[7, "label"] == "+2.5"
        assert reloaded.loc[8, "label"] == "COL1A1"
        assert np.allclose(reloaded["num_val"].values, df["num_val"].values)
        # 恶意动态列名须被前缀单引号中和，正常列名不受影响
        assert "'=SUM(A1:A2)" in reloaded.columns
        assert "'@evil_col" in reloaded.columns
        assert "patient_id" in reloaded.columns
        assert "num_val" in reloaded.columns


def test_singlecell_symlink_and_manifest_relative_traversal_blocked(tmp_path: Path) -> None:
    """singlecell.py 全链路拦截输入/输出/10x 子文件 symlink 及清单相对路径越界（退出码 20）。"""
    h5ad_path, meta_csv = _build_small_h5ad(tmp_path / "base.h5ad")

    # 1) 输入 metadata 为 symlink -> 返回 20
    sym_meta = tmp_path / "sym_meta.csv"
    sym_meta.symlink_to(meta_csv)
    p1 = _run_cli(
        "singlecell.py",
        ["run", "--input", str(h5ad_path), "--metadata", str(sym_meta), "--output-dir", str(tmp_path / "o1"), "--json"],
    )
    assert p1.returncode == 20
    assert json.loads(p1.stdout)["error_code"] == "INPUT_SYMLINK_FORBIDDEN"

    # 2) 输出目录为 symlink -> 返回 20
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(real_out)
    p2 = _run_cli(
        "singlecell.py",
        ["run", "--input", str(h5ad_path), "--metadata", str(meta_csv), "--output-dir", str(sym_out), "--json"],
    )
    assert p2.returncode == 20
    assert json.loads(p2.stdout)["error_code"] == "OUTPUT_SYMLINK_FORBIDDEN"

    # 3) 清单 matrix_path 相对路径越出清单所在目录子树 -> 返回 20
    sub_dir = tmp_path / "manifest_zone"
    sub_dir.mkdir()
    manifest_trav = sub_dir / "manifest_samples.csv"
    pd.DataFrame(
        [{"matrix_id": "M_ESC", "matrix_path": "../base.h5ad", "patient_id": "P1"}]
    ).to_csv(manifest_trav, index=False)
    p3 = _run_cli(
        "singlecell.py",
        ["run", "--input", str(manifest_trav), "--metadata", str(meta_csv), "--output-dir", str(tmp_path / "o3"), "--json"],
    )
    assert p3.returncode == 20
    assert json.loads(p3.stdout)["error_code"] == "MANIFEST_PATH_TRAVERSAL"

    # 4) 10x 目录内子文件为 symlink -> 返回 20
    rng = np.random.default_rng(10)
    real_10x = _write_10x(tmp_path / "real_10x", rng.poisson(3, size=(12, 15)), [f"G{i}" for i in range(12)], [f"C{i}" for i in range(15)])
    bad_10x = sub_dir / "bad_10x"
    bad_10x.mkdir()
    shutil.copyfile(real_10x / "features.tsv.gz", bad_10x / "features.tsv.gz")
    shutil.copyfile(real_10x / "barcodes.tsv.gz", bad_10x / "barcodes.tsv.gz")
    (bad_10x / "matrix.mtx.gz").symlink_to(real_10x / "matrix.mtx.gz")
    manifest_sym_child = sub_dir / "manifest_sym_child.csv"
    pd.DataFrame(
        [{"matrix_id": "M_SYM", "matrix_path": "bad_10x", "patient_id": "P1"}]
    ).to_csv(manifest_sym_child, index=False)
    p4 = _run_cli(
        "singlecell.py",
        ["run", "--input", str(manifest_sym_child), "--metadata", str(meta_csv), "--output-dir", str(tmp_path / "o4"), "--json"],
    )
    assert p4.returncode == 20
    assert json.loads(p4.stdout)["error_code"] == "INPUT_SYMLINK_FORBIDDEN"


def test_validation_symlink_and_gdc_dir_child_symlink_blocked(tmp_path: Path) -> None:
    """validation.py 拦截输入/输出 symlink 及 GDC 目录内的符号链接子文件（退出码 20）。"""
    gdc_dir = tmp_path / "gdc_dir"
    gdc_dir.mkdir()
    real_tsv = tmp_path / "outside.tsv"
    real_tsv.write_text("gene_id\tgene_name\ttpm_unstranded\nENSG00000000001\tG1\t10.0\n", encoding="utf-8")
    (gdc_dir / "S1.tsv").symlink_to(real_tsv)

    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame([{"sample_id": "S1", "patient_id": "P1", "y": 1.0}]).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig.json"
    sig_json.write_text(json.dumps({"genes": ["G1", "G2", "G3", "G4", "G5"]}), encoding="utf-8")

    # 1) GDC 目录内包含 symlink TSV -> 返回 20
    p1 = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(gdc_dir), "--metadata", str(meta_csv), "--signature", str(sig_json),
            "--output-dir", str(tmp_path / "v_o1"), "--endpoint-type", "continuous", "--endpoint-name", "y",
            "--value-col", "y", "--json",
        ],
    )
    assert p1.returncode == 20
    assert json.loads(p1.stdout)["error_code"] == "INPUT_SYMLINK_FORBIDDEN"

    # 2) 输入 signature 为 symlink -> 返回 20
    sym_sig = tmp_path / "sym_sig.json"
    sym_sig.symlink_to(sig_json)
    p2 = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(real_tsv), "--metadata", str(meta_csv), "--signature", str(sym_sig),
            "--output-dir", str(tmp_path / "v_o2"), "--endpoint-type", "continuous", "--endpoint-name", "y",
            "--value-col", "y", "--json",
        ],
    )
    assert p2.returncode == 20
    assert json.loads(p2.stdout)["error_code"] == "INPUT_SYMLINK_FORBIDDEN"

    # 3) 输出目录为 symlink -> 返回 20
    real_out = tmp_path / "v_real_out"
    real_out.mkdir()
    sym_out = tmp_path / "v_sym_out"
    sym_out.symlink_to(real_out)
    p3 = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(real_tsv), "--metadata", str(meta_csv), "--signature", str(sig_json),
            "--output-dir", str(sym_out), "--endpoint-type", "continuous", "--endpoint-name", "y",
            "--value-col", "y", "--json",
        ],
    )
    assert p3.returncode == 20
    assert json.loads(p3.stdout)["error_code"] == "OUTPUT_SYMLINK_FORBIDDEN"


def test_privacy_no_patient_id_leak_and_proxy_cred_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """云端摘要 warnings 与冲突报错严禁泄露个体 patient_id 及临床原值，同时脱敏代理凭据与大小写变体。"""
    # 1) 代理 URL 凭据与大小写不敏感敏感环境变量脱敏
    monkeypatch.setenv("NCBI_API_KEY", "SecretKeyAbC12345")
    sample_txt = "proxy=http://alice:TopPass99@127.0.0.1:7897 socks5://u:p@host:1080 key=secretkeyabc12345"
    for redactor in (sc_mod.redact_text, val_mod.redact_text):
        cleaned = redactor(sample_txt)
        assert "alice" not in cleaned and "TopPass99" not in cleaned
        assert "u:p@" not in cleaned
        assert "secretkeyabc12345" not in cleaned.lower()
        assert "http://[REDACTED]@127.0.0.1:7897" in cleaned
        assert "socks5://[REDACTED]@host:1080" in cleaned

    # 2) singlecell.py 同患者同组跨多批次警告严禁在 scrna_agent_summary.json 中暴露 patient_id
    h5ad_path, meta_csv = _build_small_h5ad(tmp_path / "mb.h5ad")
    adata = ad.read_h5ad(h5ad_path)
    secret_pid = "PT_PRIVACY_SECRET_777"
    adata.obs["patient_id"] = adata.obs["patient_id"].astype(str).replace({"P1": secret_pid})
    p1_idx = adata.obs.index[adata.obs["patient_id"] == secret_pid]
    adata.obs.loc[p1_idx[::2], "batch"] = "B1"
    adata.obs.loc[p1_idx[1::2], "batch"] = "B2"
    adata.write_h5ad(h5ad_path)
    mdf = pd.read_csv(meta_csv)
    mdf["patient_id"] = mdf["patient_id"].astype(str).replace({"P1": secret_pid})
    mdf.to_csv(meta_csv, index=False)

    out_sc = tmp_path / "out_sc_priv"
    p_sc = _run_cli(
        "singlecell.py",
        [
            "run", "--input", str(h5ad_path), "--metadata", str(meta_csv), "--output-dir", str(out_sc),
            "--target-celltype", "Fibroblast", "--group-col", "group", "--control-group", "control",
            "--case-group", "case", "--patient-col", "patient_id", "--batch-col", "batch",
            "--min-cells-per-patient", "5", "--seed", "42", "--json",
        ],
    )
    assert p_sc.returncode == 0, f"{p_sc.stdout}\n{p_sc.stderr}"
    summary_text = (out_sc / "scrna_agent_summary.json").read_text("utf-8")
    summary_obj = json.loads(summary_text)
    assert any("共有 1 例患者" in w for w in summary_obj["warnings"])
    assert secret_pid not in summary_text
    assert secret_pid not in p_sc.stdout and secret_pid not in p_sc.stderr

    # 3) validation.py 同患冲突报错（结局冲突 + 初诊事件冲突）严禁暴露 patient_id 与临床原值
    rng = np.random.default_rng(707)
    sig_genes = [f"SG{i:02d}" for i in range(1, 9)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 15)]
    samples = [f"S{i:02d}" for i in range(1, 16)] + ["S01_DUP"]
    mat = pd.DataFrame(rng.normal(6.0, 0.5, size=(len(sig_genes) + len(bg_genes), len(samples))), index=sig_genes + bg_genes, columns=samples)
    mat.insert(0, "gene", mat.index)
    mat_csv = tmp_path / "priv_mat.csv"
    mat.to_csv(mat_csv, index=False)
    sig_json = tmp_path / "priv_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    priv_pid = "PT_HOSPITAL_PRIVATE_888"
    rows_c = [
        {"sample_id": f"S{i:02d}", "patient_id": (priv_pid if i == 1 else f"P{i:02d}"), "stage": "primary", "sev": (12.345 if i == 1 else float(i))}
        for i in range(1, 16)
    ]
    rows_c.append({"sample_id": "S01_DUP", "patient_id": priv_pid, "stage": "primary", "sev": 98.765})
    meta_c = tmp_path / "priv_meta_c.csv"
    pd.DataFrame(rows_c).to_csv(meta_c, index=False)

    p_val_c = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(mat_csv), "--metadata", str(meta_c), "--signature", str(sig_json),
            "--output-dir", str(tmp_path / "out_priv_c"), "--endpoint-type", "continuous",
            "--endpoint-name", "sev", "--value-col", "sev", "--json",
        ],
    )
    assert p_val_c.returncode == 20
    payload_c = json.loads(p_val_c.stdout)
    assert payload_c["details"]["conflict_patient_count"] == 1
    assert payload_c["details"]["column"] == "sev"
    for leak_token in (priv_pid, "12.345", "98.765"):
        assert leak_token not in p_val_c.stdout and leak_token not in p_val_c.stderr

    rows_bm = [
        {"sample_id": f"S{i:02d}", "patient_id": (priv_pid if i == 1 else f"P{i:02d}"), "stage": "primary", "ev": i % 2, "bm": "是" if i == 1 else "否"}
        for i in range(1, 16)
    ]
    rows_bm.append({"sample_id": "S01_DUP", "patient_id": priv_pid, "stage": "primary", "ev": 1, "bm": "否"})
    meta_bm = tmp_path / "priv_meta_bm.csv"
    pd.DataFrame(rows_bm).to_csv(meta_bm, index=False)

    p_val_bm = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(mat_csv), "--metadata", str(meta_bm), "--signature", str(sig_json),
            "--output-dir", str(tmp_path / "out_priv_bm"), "--endpoint-type", "binary",
            "--endpoint-name", "ev", "--event-col", "ev", "--exclude-baseline-event-col", "bm", "--json",
        ],
    )
    assert p_val_bm.returncode == 20
    payload_bm = json.loads(p_val_bm.stdout)
    assert payload_bm["details"]["conflict_patient_count"] == 1
    assert payload_bm["details"]["column"] == "bm"
    assert priv_pid not in p_val_bm.stdout and priv_pid not in p_val_bm.stderr


# ---------------------------------------------------------------------------
# 五、v0.1.1 白盒反例单测（R01 / R03 / R05 / R08）
# ---------------------------------------------------------------------------


def test_v011_r01_r03_r08_whitebox_logistic_coverage_and_empty_sig_plot(tmp_path: Path) -> None:
    """白盒验证小尺度逻辑回归单调 CI、全 NaN/全常数基因排除标签、空选中特征图标题。"""
    # 1) R01 / P1-1: 极小尺度特征正向与负向强关联 -> 保留 log_or/log_ci/or_clipped，极小 OR 不抹零且单调
    n = 60
    x = np.linspace(-0.008, 0.008, n)
    y = np.array([0] * 26 + [0, 1, 0, 1, 0, 1, 0, 1] + [1] * 26, dtype=int)
    fit_pos = val_mod._fit_logistic_robust(y, pd.DataFrame({"signature_score": x}))
    assert not fit_pos["used_l2_fallback"]
    assert fit_pos["ci_lower"] <= fit_pos["or"] <= fit_pos["ci_upper"]
    assert fit_pos["ci_lower"] > 1.0
    assert fit_pos["or_clipped"] is True
    assert fit_pos["log_or"] > 20.0
    assert 0.0 <= fit_pos["p_value"] < 0.05
    assert fit_pos["pred_probs"].shape == (n,)

    # 强保护性负向关联：OR 远小于 1e-4 时不得被 round(4) 抹为 0.0
    fit_neg = val_mod._fit_logistic_robust(1 - y, pd.DataFrame({"signature_score": x}))
    assert fit_neg["or_clipped"] is True
    assert fit_neg["log_or"] < -20.0
    assert 0.0 < fit_neg["ci_lower"] <= fit_neg["or"] <= fit_neg["ci_upper"] < 1.0

    # 2) R03: 全 NaN 标注 all_missing_excluded，全常数标注 constant_excluded
    mat = pd.DataFrame(
        {
            "S1": [1.0, np.nan, 5.0, 2.0, 3.0, 4.0, 5.0],
            "S2": [2.0, np.nan, 5.0, 3.0, 4.0, 5.0, 6.0],
            "S3": [3.0, np.nan, 5.0, 4.0, 5.0, 6.0, 7.0],
        },
        index=["G_OK1", "G_NAN", "G_CONST", "G_OK2", "G_OK3", "G_OK4", "G_OK5"],
    )
    summary_df, matched, cov_info, _ = val_mod._match_signature_with_thresholds(
        mat,
        ["G_OK1", "G_NAN", "G_CONST", "G_OK2", "G_OK3", "G_OK4", "G_OK5"],
        min_coverage=0.3,
        min_matched_genes=5,
    )
    by_gene = summary_df.set_index("signature_gene")
    assert bool(by_gene.loc["G_NAN", "matched"]) is False
    assert by_gene.loc["G_NAN", "match_method"] == "all_missing_excluded"
    assert bool(by_gene.loc["G_CONST", "matched"]) is False
    assert by_gene.loc["G_CONST", "match_method"] == "constant_excluded"
    assert cov_info["n_matched"] == 5
    assert set(matched) == {"G_OK1", "G_OK2", "G_OK3", "G_OK4", "G_OK5"}

    # 3) R08: singlecell 全部基因 selected=False 时图标题诚实标注未通过跨患者门槛
    sig_df = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3"],
            "selected": [False, False, False],
            "median_patient_lfc": [0.1, 0.05, 0.02],
            "patient_up_fraction": [0.2, 0.1, 0.0],
        }
    )
    fig_dir = tmp_path / "figs_none_passed"
    fig_info = sc_mod._plot_cross_patient_signature(sig_df, "Fibroblast", 0.6, fig_dir)
    assert "No Gene Passed Cross-Patient Consistency" in fig_info["title"]
    svg_text = (fig_dir / Path(fig_info["svg"]).name).read_text(encoding="utf-8")
    assert "No Gene Passed Cross-Patient Consistency" in svg_text


def test_v011_r05_singlecell_partial_overlap_3pairs_plus_unpaired_subsets_to_paired(
    tmp_path: Path,
) -> None:
    """R05：当存在 >=3 对跨组配对患者且混有单侧非配对患者时，自动裁剪为纯配对子集跑配对 PyDESeq2。"""
    rng = np.random.default_rng(505)
    up_genes = [f"UPG{i:02d}" for i in range(1, 11)]
    dn_genes = [f"DNG{i:02d}" for i in range(1, 7)]
    hk_genes = [f"HK{i:02d}" for i in range(1, 21)]
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + up_genes + dn_genes + hk_genes
    g_idx = {g: i for i, g in enumerate(genes)}

    blocks = []
    obs_rows = []
    # 3 对完整配对患者（P1, P2, P3）+ 2 例单侧非配对患者（P_CTRL_ONLY, P_CASE_ONLY）
    pairs = [
        ("P1", "control", "B1"),
        ("P1", "case", "B2"),
        ("P2", "control", "B2"),
        ("P2", "case", "B1"),
        ("P3", "control", "B1"),
        ("P3", "case", "B2"),
        ("P_CTRL_ONLY", "control", "B1"),
        ("P_CASE_ONLY", "case", "B2"),
    ]
    for pid, grp, bat in pairs:
        n_fib, n_t = 16, 10
        tot = n_fib + n_t
        m = rng.poisson(1.2, size=(tot, len(genes))).astype(np.float32)
        for g in hk_genes:
            m[:, g_idx[g]] = rng.poisson(14, size=tot)
        m[:, g_idx["MT-CO1"]] = rng.poisson(2, size=tot)
        m[:n_fib, g_idx["COL1A1"]] = rng.poisson(55, size=n_fib)
        m[:n_fib, g_idx["DCN"]] = rng.poisson(48, size=n_fib)
        for g in up_genes:
            m[:n_fib, g_idx[g]] = rng.poisson(46 if grp == "case" else 5, size=n_fib)
        for g in dn_genes:
            m[:n_fib, g_idx[g]] = rng.poisson(5 if grp == "case" else 42, size=n_fib)
        m[n_fib:, g_idx["CD3D"]] = rng.poisson(55, size=n_t)
        m[n_fib:, g_idx["CD3E"]] = rng.poisson(48, size=n_t)
        blocks.append(sparse.csr_matrix(m))
        for c in range(tot):
            obs_rows.append({"cell_id": f"{pid}_{grp}_C{c:03d}", "patient_id": pid, "group": grp, "batch": bat})

    h5ad_path = tmp_path / "partial_3pairs.h5ad"
    ad.AnnData(
        X=sparse.vstack(blocks, format="csr"),
        obs=pd.DataFrame(obs_rows).set_index("cell_id"),
        var=pd.DataFrame(index=genes),
    ).write_h5ad(h5ad_path)
    meta_csv = tmp_path / "meta.csv"
    pd.DataFrame([{"patient_id": p} for p in sorted({x[0] for x in pairs})]).to_csv(meta_csv, index=False)

    out_dir = tmp_path / "out_partial_3pairs"
    proc = _run_cli(
        "singlecell.py",
        [
            "run", "--input", str(h5ad_path), "--metadata", str(meta_csv), "--output-dir", str(out_dir),
            "--target-celltype", "Fibroblast", "--group-col", "group", "--control-group", "control",
            "--case-group", "case", "--patient-col", "patient_id", "--batch-col", "batch",
            "--min-cells-per-patient", "5", "--seed", "42", "--json",
        ],
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    summary = json.loads((out_dir / "scrna_agent_summary.json").read_text("utf-8"))
    pb = summary["pseudobulk"]
    assert pb["pseudobulk_mode"] == "pydeseq2"
    assert pb["paired_design_used"] is True
    assert pb["design_formula"] == "~ _bds_pair + _bds_group"
    assert pb["n_unique_patients"] == 3
    assert pb["n_pseudobulk_samples"] == 6
    assert any("部分配对子集筛选" in w for w in summary["warnings"])


def test_v011_p0_singlecell_invalid_pair_col_with_overlap_never_falls_back_to_independent(
    tmp_path: Path,
) -> None:
    """P0-1 / P1-3：存在跨组重复患者时显式传无效/含缺失 --pair-col 严禁回退独立 PyDESeq2；前导零 '01'/'1' 不合并。"""
    rng = np.random.default_rng(606)
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + [f"HK{i:02d}" for i in range(1, 21)]
    g_idx = {g: i for i, g in enumerate(genes)}

    # 3 位跨组重复患者，刻意使用含前导零编号 "01"、"1"、"02"，且显式 bad_pair 存在缺失/断裂
    specs = [
        ("01", "control", "B1", "PAIR_A"),
        ("01", "case", "B2", ""),  # 故意缺失 pair_id
        ("1", "control", "B2", "PAIR_B"),
        ("1", "case", "B1", "PAIR_B"),
        ("02", "control", "B1", "PAIR_C"),
        ("02", "case", "B2", "PAIR_C"),
    ]
    manifest_rows = []
    meta_rows = []
    for idx, (pid, grp, bat, bad_p) in enumerate(specs):
        n_fib, n_t = 16, 10
        tot = n_fib + n_t
        m = rng.poisson(1.2, size=(len(genes), tot)).astype(np.int32)
        for g in genes[5:]:
            m[g_idx[g], :] = rng.poisson(14, size=tot)
        m[g_idx["MT-CO1"], :] = rng.poisson(2, size=tot)
        m[g_idx["COL1A1"], :n_fib] = rng.poisson(55, size=n_fib)
        m[g_idx["DCN"], :n_fib] = rng.poisson(48, size=n_fib)
        m[g_idx["CD3D"], n_fib:] = rng.poisson(55, size=n_t)
        m[g_idx["CD3E"], n_fib:] = rng.poisson(48, size=n_t)
        m_dir = _write_10x(tmp_path / f"m_{idx}", m, genes, [f"S{idx}_C{c}" for c in range(tot)])
        manifest_rows.append(
            {
                "matrix_id": f"M{idx:02d}",
                "matrix_path": str(m_dir),
                "patient_id": pid,
                "sample_ids": f"S{idx:02d}",
                "group": grp,
                "batch": bat,
                "bad_pair": bad_p,
            }
        )
        meta_rows.append(
            {"patient_id": pid, "sample_id": f"S{idx:02d}", "group": grp, "batch": bat, "bad_pair": bad_p}
        )

    manifest_csv = tmp_path / "manifest_lead0.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    meta_csv = tmp_path / "meta_lead0.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    out_dir = tmp_path / "out_bad_pair"
    proc = _run_cli(
        "singlecell.py",
        [
            "run", "--input", str(manifest_csv), "--metadata", str(meta_csv), "--output-dir", str(out_dir),
            "--target-celltype", "Fibroblast", "--group-col", "group", "--control-group", "control",
            "--case-group", "case", "--patient-col", "patient_id", "--pair-col", "bad_pair",
            "--batch-col", "batch", "--min-cells-per-patient", "5", "--seed", "42", "--json",
        ],
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    summary = json.loads((out_dir / "scrna_agent_summary.json").read_text("utf-8"))
    # P1-3: "01"、"1"、"02" 须保留为 3 位独立患者，不被整数吞零合并为 2 位
    assert summary["dedup_and_attrition"]["initial_patients"] == 3
    # P0-1: 跨组重复患者 + 缺失 --pair-col 严禁回退独立 PyDESeq2，须降级 exploratory_only
    assert summary["pseudobulk"]["pseudobulk_mode"] == "exploratory_only"
    assert not (out_dir / "tables/pseudobulk_de.csv").exists()
    exp_df = pd.read_csv(out_dir / "tables/pseudobulk_exploratory.csv")
    assert exp_df["pvalue"].isna().all() and exp_df["padj"].isna().all()
    assert any("配对完整性门禁" in w or "回退" in w for w in summary["warnings"])


def test_v011_p0_validation_post_filter_coverage_and_protective_model_auc(tmp_path: Path) -> None:
    """P0-2 / P1-6：剔除基线转移样本后复核有效覆盖率（阻断）；保护性二分类统一用模型概率算 roc_auc 且保留 raw_score_auc。"""
    rng = np.random.default_rng(707)

    # 1) P0-2: 5 个特征基因里 4 个只在被剔除的初诊已转移样本有变异，在最终分析的 24 位非转移患者中全常数 -> 须返回 20
    n_keep, n_drop = 24, 6
    samples = [f"S{i:02d}" for i in range(1, n_keep + n_drop + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 6)]
    bg_genes = [f"BG{i:02d}" for i in range(1, 16)]
    all_genes = sig_genes + bg_genes
    data = rng.normal(6.0, 0.7, size=(len(all_genes), len(samples)))
    # SIG02..SIG05 在保留的 24 例里全为常数 5.0，仅在将被剔除的 6 例里加噪声
    data[1:5, :n_keep] = 5.0
    data[1:5, n_keep:] = rng.normal(9.0, 1.5, size=(4, n_drop))
    mat_df = pd.DataFrame(data, index=all_genes, columns=samples)
    mat_df.insert(0, "gene", mat_df.index)
    mat_csv = tmp_path / "post_filter_const.csv"
    mat_df.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "post_filter_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, len(samples) + 1)],
            "met_5yr": ([0] * 12 + [1] * 12 + [1] * n_drop),
            "baseline_met": ([0] * n_keep + [1] * n_drop),
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "sig5.json"
    sig_json.write_text(json.dumps({"genes": sig_genes}), encoding="utf-8")

    p_block = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(mat_csv), "--metadata", str(meta_csv), "--signature", str(sig_json),
            "--output-dir", str(tmp_path / "out_pf_block"), "--endpoint-type", "binary",
            "--endpoint-name", "met_5yr", "--event-col", "met_5yr",
            "--exclude-baseline-event-col", "baseline_met", "--json",
        ],
    )
    assert p_block.returncode == 20
    payload = json.loads(p_block.stdout)
    assert payload["error_code"] == "INSUFFICIENT_GENE_COVERAGE"
    assert payload["details"]["n_matched"] == 1

    # 2) P1-6 + P1-1: 保护性负向关联二分类 -> 单/多因素 roc_auc 均 > 0.75，raw_score_auc < 0.25，含 log_or/log_ci/or_clipped
    n_p = 80
    samples_p = [f"SP{i:02d}" for i in range(1, n_p + 1)]
    y_p = np.array([0] * 40 + [1] * 40, dtype=int)
    # 高评分对应结局 0（强烈保护性负关联）
    prot_sig = np.where(y_p == 1, -1.2, 1.2) + rng.normal(0.0, 0.5, size=n_p)
    age_p = np.where(y_p == 1, 65.0, 45.0) + rng.normal(0.0, 6.0, size=n_p)
    sig10 = [f"PSIG{i:02d}" for i in range(1, 11)]
    mat_p = rng.normal(6.0, 0.5, size=(len(sig10) + len(bg_genes), n_p))
    for i in range(len(sig10)):
        mat_p[i, :] += prot_sig * 1.4
    df_p = pd.DataFrame(mat_p, index=sig10 + bg_genes, columns=samples_p)
    df_p.insert(0, "gene", df_p.index)
    mat_p_csv = tmp_path / "prot_mat.csv"
    df_p.to_csv(mat_p_csv, index=False)
    meta_p_csv = tmp_path / "prot_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples_p,
            "patient_id": [f"PP{i:02d}" for i in range(1, n_p + 1)],
            "relapse": y_p,
            "age": np.round(age_p, 2),
        }
    ).to_csv(meta_p_csv, index=False)
    sig10_json = tmp_path / "sig10.json"
    sig10_json.write_text(json.dumps({"genes": sig10}), encoding="utf-8")

    out_prot = tmp_path / "out_prot"
    p_prot = _run_cli(
        "validation.py",
        [
            "run", "--matrix", str(mat_p_csv), "--metadata", str(meta_p_csv), "--signature", str(sig10_json),
            "--output-dir", str(out_prot), "--endpoint-type", "binary", "--endpoint-name", "relapse",
            "--event-col", "relapse", "--covariates", "age", "--seed", "42", "--json",
        ],
    )
    assert p_prot.returncode == 0, f"{p_prot.stdout}\n{p_prot.stderr}"
    res_df = pd.read_csv(out_prot / "tables/validation_results.csv")
    uv = res_df[res_df["model"] == "univariate_logistic"].iloc[0]
    mv = res_df[res_df["model"] == "multivariate_logistic"].iloc[0]
    assert float(uv["log_or"]) < 0.0 and float(uv["or"]) < 1.0
    assert float(uv["roc_auc"]) > 0.80 and float(mv["roc_auc"]) > 0.85
    assert float(uv["raw_score_auc"]) < 0.20 and float(mv["raw_score_auc"]) < 0.20
    for col in ("log_or", "log_ci_lower", "log_ci_upper", "or_clipped", "raw_score_auc"):
        assert col in res_df.columns


# ---------------------------------------------------------------------------
# 六、v0.2.0 Phase A Part 1 白盒单测（_stats_core / Cox PH / singlecell counts 层）
# ---------------------------------------------------------------------------


def test_v020_stats_core_bh_fdr_and_roc_auc_boundaries() -> None:
    """白盒核验 _stats_core.bh_fdr（空/单值/含 NaN）与 roc_auc_and_curve（ties/单类）。"""
    assert stats_core.bh_fdr([]).size == 0
    np.testing.assert_allclose(stats_core.bh_fdr([0.042]), [0.042])

    pvals = [0.001, np.nan, 0.04, 0.5]
    qvals = stats_core.bh_fdr(pvals)
    assert math.isnan(qvals[1])
    np.testing.assert_allclose(qvals[[0, 2, 3]], [0.003, 0.06, 0.5], rtol=1e-12)

    # ROC AUC 含并列得分与单类边界
    auc, fpr, tpr, _ = stats_core.roc_auc_and_curve([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9])
    assert math.isclose(auc, 0.875, rel_tol=1e-12)
    assert fpr[0] == 0.0 and tpr[0] == 0.0 and fpr[-1] == 1.0 and tpr[-1] == 1.0

    auc_single, _, _, _ = stats_core.roc_auc_and_curve([1, 1, 1], [0.2, 0.5, 0.8])
    assert math.isnan(auc_single)


def test_v020_stats_core_ols_hc3_and_partial_spearman() -> None:
    """白盒核验 OLS+HC3 验秩/不可估特征/高杠杆保护、预测带及近似偏 Spearman。"""
    rng = np.random.default_rng(2020)
    n = 50
    x = rng.normal(0.0, 1.0, size=n)
    cov = rng.normal(0.0, 1.0, size=n)
    y = 2.0 + 3.0 * x - 1.5 * cov + rng.normal(0.0, 0.6, size=n)

    # 1) 正常满秩 OLS + HC3
    X_ok = np.column_stack([np.ones(n), x, cov])
    res_ok = stats_core.fit_ols_with_hc3(y, X_ok, feature_idx=1)
    assert res_ok["design_full_rank"] is True
    assert res_ok["design_rank"] == 3
    assert res_ok["hc3_valid"] is True
    assert res_ok["hc3_ci_lower"] < res_ok["beta"] < res_ok["hc3_ci_upper"]
    assert res_ok["hc3_p_value"] < 1e-6

    # 2) 主特征自身与协变量精确共线 -> 不可估系数、SE、P 及 HC3 全部置 NaN
    X_rank_def = np.column_stack([np.ones(n), x, 2.0 * x])
    res_def = stats_core.fit_ols_with_hc3(y, X_rank_def, feature_idx=1)
    assert res_def["design_full_rank"] is False
    assert res_def["hc3_valid"] is False
    for k in ("beta", "se", "ci_lower", "ci_upper", "p_value", "hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
        assert math.isnan(res_def[k]), f"不可估列 {k} 应为 NaN，实际 {res_def[k]}"

    # 3) 单例哑变量产生 h_i = 1 -> hc3_valid=False 且 HC3 置 NaN（严禁夹断）
    singleton = np.zeros(n)
    singleton[-1] = 1.0
    X_lev = np.column_stack([np.ones(n), x, singleton])
    res_lev = stats_core.fit_ols_with_hc3(y, X_lev, feature_idx=1)
    assert res_lev["design_full_rank"] is True
    assert res_lev["max_leverage"] >= 1.0 - 1e-8
    assert res_lev["hc3_valid"] is False
    assert math.isnan(res_lev["hc3_p_value"]) and math.isnan(res_lev["hc3_se"])

    # 4) 预测带在正常与零方差输入下均不崩溃
    xg = np.linspace(-2.0, 2.0, 20)
    m_pred, lo, hi = stats_core.ols_prediction_band(x, y, xg)
    assert np.all(lo <= m_pred) and np.all(m_pred <= hi)
    m_const, lo_c, hi_c = stats_core.ols_prediction_band(np.ones(n), y, xg)
    np.testing.assert_allclose(m_const, np.mean(y))
    np.testing.assert_allclose(lo_c, hi_c)

    # 5) 近似偏 Spearman：混合数值+分类协变量及小样本/零方差边界
    z_df = pd.DataFrame({"age": cov, "site": ["A"] * 25 + ["B"] * 25})
    ps_ok = stats_core.approx_partial_spearman(x, y, z_df)
    assert ps_ok["valid"] is True
    assert ps_ok["df"] == n - 3 - 1
    assert ps_ok["rho"] > 0.8 and ps_ok["p_value"] < 1e-6

    ps_tiny = stats_core.approx_partial_spearman([1, 2, 3, 4], [2, 4, 6, 8], pd.DataFrame({"a": [1, 2, 3, 4]}))
    assert ps_tiny["valid"] is False and math.isnan(ps_tiny["rho"])
    ps_zero_var = stats_core.approx_partial_spearman(np.ones(20), y[:20], None)
    assert ps_zero_var["valid"] is False and math.isnan(ps_zero_var["rho"])


def test_v020_stats_core_logistic_lp_separation_and_scale_invariance() -> None:
    """白盒核验 LP 分离检测、缩放 1000 倍预测概率/P 值与 J Sigma J^T 协方差反算严格一致。"""
    rng = np.random.default_rng(2021)
    n = 60
    s = np.linspace(-2.0, 2.0, n)
    age = rng.normal(50.0, 10.0, size=n)
    y = np.array([0] * 25 + [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] + [1] * 25, dtype=int)

    X1 = pd.DataFrame({"signature_score": s, "age": age})
    X2 = pd.DataFrame({"signature_score": s * 1000.0, "age": age * 1000.0})

    assert stats_core.detect_separation_lp(np.column_stack([np.ones(n), s]), y) is False
    fit1 = stats_core.fit_logistic_analytic(y, X1)
    fit2 = stats_core.fit_logistic_analytic(y, X2)

    assert fit1["converged"] is True and fit2["converged"] is True
    assert fit1["separation_detected"] is False and fit1["used_l2_fallback"] is False
    np.testing.assert_allclose(fit1["pred_probs"], fit2["pred_probs"], rtol=1e-6, atol=1e-6)
    assert math.isclose(fit1["p_value"], fit2["p_value"], rel_tol=1e-6, abs_tol=1e-10)
    # 原始尺度参数与 SE 严格按 1/1000 缩放，截距完全一致
    assert math.isclose(fit1["beta"], fit2["beta"] * 1000.0, rel_tol=1e-5)
    assert math.isclose(fit1["se"], fit2["se"] * 1000.0, rel_tol=1e-5)
    assert math.isclose(fit1["params_orig"][0], fit2["params_orig"][0], rel_tol=1e-5)

    # 准完全分离触发 LP 检出与 L2 回退（不惩罚截距）
    s_sep = np.concatenate([np.linspace(-2.0, -0.3, 19), [0.0, 0.0], np.linspace(0.3, 2.0, 19)])
    y_sep = np.array([0] * 20 + [1] * 20, dtype=int)
    assert stats_core.detect_separation_lp(np.column_stack([np.ones(40), s_sep]), y_sep) is True
    fit_sep = stats_core.fit_logistic_analytic(y_sep, pd.DataFrame({"signature_score": s_sep}))
    assert fit_sep["separation_detected"] is True
    assert fit_sep["used_l2_fallback"] is True
    assert fit_sep["penalizer_used"] > 0.0


def test_v020_cox_ph_violated_cov_and_singlecell_valid_counts_layer(tmp_path: Path) -> None:
    """白盒核验真实比例风险下仅协变量违反 PH 报 violated_cov，且 singlecell 优先读取合法 layers['counts']。"""
    # 1) 真实 PH 指数基线 + 仅协变量交叉违背 PH -> ph_status == "violated_cov" 且 ph_global_p 独立于 ph_min_term_p
    from lifelines import CoxPHFitter
    from lifelines.statistics import TimeTransformers, proportional_hazard_test

    rng = np.random.default_rng(2022)
    n = 200
    score = rng.normal(0.0, 1.0, size=n)
    cov = np.array([0] * 100 + [1] * 100, dtype=int)
    # 精确分段常数风险逆变换采样：score 满足严格恒定比例风险（beta=0.2），仅 cov 在 t=10 处风险比翻转违反 PH
    e_draw = rng.exponential(scale=1.0, size=n)
    lam1 = 0.05 * np.exp(0.2 * score + 1.8 * cov)
    lam2 = 0.05 * np.exp(0.2 * score - 1.8 * cov)
    t_vals = np.where(e_draw <= 10.0 * lam1, e_draw / lam1, 10.0 + (e_draw - 10.0 * lam1) / lam2)
    df_cox = pd.DataFrame({"_time": np.maximum(t_vals, 0.05), "_event": np.ones(n), "signature_score": score, "cov": cov})
    cph = CoxPHFitter().fit(df_cox, duration_col="_time", event_col="_event")
    diag = val_mod._compute_cox_ph_diagnostics(
        cph,
        df_cox,
        proportional_hazard_test=proportional_hazard_test,
        TimeTransformers=TimeTransformers,
    )
    assert diag["ph_status"] == "violated_cov", f"应识别为 violated_cov，实际: {diag}"
    assert diag["ph_violated"] is True
    assert diag["ph_min_term_p"] < 0.05
    assert 0.0 <= diag["ph_global_p"] <= 1.0
    assert not math.isclose(diag["ph_global_p"], diag["ph_min_term_p"], rel_tol=1e-9, abs_tol=1e-12)

    # 2) singlecell: .X 为 log1p 归一化小数但 layers["counts"] 为真实非负整数 -> 优先校验并使用 layers["counts"] 成功通过
    genes = ["COL1A1", "DCN", "CD3D", "CD3E", "MT-CO1"] + [f"G{i:02d}" for i in range(1, 21)]
    n_cells = 48
    obs = pd.DataFrame(
        {
            "sample_id": [f"S{(i % 6) + 1}" for i in range(n_cells)],
            "patient_id": [f"P{(i % 6) + 1}" for i in range(n_cells)],
            "group": ["control" if (i % 6) < 3 else "case" for i in range(n_cells)],
        },
        index=[f"C{i:04d}" for i in range(n_cells)],
    )
    raw_counts = rng.poisson(lam=12, size=(n_cells, len(genes))).astype(np.float64)
    norm_x = np.log1p(raw_counts / raw_counts.sum(axis=1, keepdims=True) * 1e4)
    adata = ad.AnnData(X=norm_x, obs=obs, var=pd.DataFrame(index=genes))
    adata.layers["counts"] = raw_counts
    h5ad_ok = tmp_path / "valid_counts_layer.h5ad"
    adata.write_h5ad(h5ad_ok)
    loaded = sc_mod._read_single_unit(h5ad_ok, "M_OK")
    assert "counts" in loaded.layers
    # 验证加载后已采用真实整数计数而非归一化小数 .X
    data_arr = loaded.layers["counts"].data
    assert np.all(np.abs(data_arr - np.rint(data_arr)) <= 1e-4)


def test_v020_review_p1_numerical_audit_grouping_and_sample_alignment(tmp_path: Path) -> None:
    """白盒回归验证代码审查打回项：P1-1 常量结局、P1-2 n<p 不可估、P1-4 图表审计、P1-5 空格分组、P1-6 样本集同源及 P2 校验。"""
    rng = np.random.default_rng(2026)

    # P1-1: 常量结局 y == 0 (beta=0, se=0, rss=0) -> p_value/ci 必须为 NaN，严禁误报 0.0
    x_vec = np.linspace(-2.0, 2.0, 30)
    X_simple = np.column_stack([np.ones(30), x_vec])
    res_zero_y = stats_core.fit_ols_with_hc3(np.zeros(30), X_simple, feature_idx=1)
    assert res_zero_y["design_full_rank"] is True
    assert math.isclose(res_zero_y["beta"], 0.0, abs_tol=1e-12)
    assert math.isnan(res_zero_y["p_value"])
    assert math.isnan(res_zero_y["ci_lower"]) and math.isnan(res_zero_y["ci_upper"])
    # 对比无噪非零斜率 y = 1 + 2*x -> p_value == 0.0
    res_exact_line = stats_core.fit_ols_with_hc3(1.0 + 2.0 * x_vec, X_simple, feature_idx=1)
    assert res_exact_line["p_value"] == 0.0

    # P1-2: n < p 且 design_rank == n（瘦 SVD Vt 行数等于 rank，旧切片 V_null 为空会误判可估）
    X_wide = np.column_stack([np.ones(4), rng.normal(size=(4, 5))])
    y_wide = rng.normal(size=4)
    res_wide = stats_core.fit_ols_with_hc3(y_wide, X_wide, feature_idx=1)
    assert res_wide["design_rank"] == 4 and res_wide["design_full_rank"] is False
    assert res_wide["estimable"] is False
    assert res_wide["hc3_valid"] is False
    for k in ("beta", "se", "p_value", "hc3_se", "hc3_p_value"):
        assert math.isnan(res_wide[k]), f"n<p 不可估特征 {k} 必须为 NaN"

    # P2: fit_logistic_analytic 对 NaN/Inf 前置校验抛出 ValueError
    with pytest.raises(ValueError, match="非有限"):
        stats_core.fit_logistic_analytic(
            np.array([0, 1, 0, 1]),
            pd.DataFrame({"signature_score": [0.1, np.nan, 0.3, 0.4]}),
        )

    # P1-4: _plot_pathway_bubble 禁止混用 NES 与 -log10(FDR)；_plot_exploratory_trend 图例类别真实匹配
    pw_mixed = pd.DataFrame(
        {
            "pathway": ["PW_A", "PW_B"],
            "nes": [1.8, np.nan],
            "padj": [0.01, 0.02],
            "overlap_count": [5, 4],
        }
    )
    fig_pw_mix = sc_mod._plot_pathway_bubble(pw_mixed, "Fibroblast", tmp_path / "figs_p14")
    assert fig_pw_mix["audit"]["x_axis_units"] == ["neg_log10_fdr"]

    pw_all_nes = pw_mixed.assign(nes=[1.8, -1.5])
    fig_pw_nes = sc_mod._plot_pathway_bubble(pw_all_nes, "Fibroblast", tmp_path / "figs_p14_nes")
    assert fig_pw_nes["audit"]["x_axis_units"] == ["nes"]

    exp_pos_only = pd.DataFrame({"gene": ["G1", "G2"], "log2_fold_change_trend": [1.2, 0.5]})
    fig_exp = sc_mod._plot_exploratory_trend(exp_pos_only, "Fibroblast", "control", "case", tmp_path / "figs_p14_exp")
    assert fig_exp["audit"]["plotted_color_categories"] == ["Positive trend"]
    assert fig_exp["audit"]["legend_color_categories"] == ["Positive trend"]

    # P1-5: singlecell 分组列含前后空格（" control "/" case "）与 NaN 时不丢细胞，计数与聚合完全一致
    n_cells_p15 = 65
    genes_p15 = [f"G{i:02d}" for i in range(1, 21)]
    raw_c15 = rng.poisson(lam=10, size=(n_cells_p15, len(genes_p15))).astype(np.float32)
    pids_p15 = [f"PC{(i % 3) + 1}" for i in range(30)] + [f"PT{(i % 3) + 1}" for i in range(30)] + ["P_NA"] * 5
    grps_p15: list[object] = [" control "] * 30 + [" case "] * 30 + [np.nan] * 5
    obs_p15 = pd.DataFrame(
        {
            "patient_id": pids_p15,
            "cell_type": ["Fibroblast"] * n_cells_p15,
            "group": grps_p15,
        },
        index=[f"CELL_{i:03d}" for i in range(n_cells_p15)],
    )
    adata_p15 = ad.AnnData(
        X=sparse.csr_matrix(raw_c15),
        obs=obs_p15,
        var=pd.DataFrame(index=genes_p15),
        layers={"counts": sparse.csr_matrix(raw_c15)},
    )
    warns_p15: list[str] = []
    pb_info, _, _ = sc_mod._run_pseudobulk_de(
        adata_p15,
        target_celltype="Fibroblast",
        patient_col="patient_id",
        group_col="group",
        control_group="control",
        case_group="case",
        pair_col=None,
        batch_col=None,
        min_cells_per_patient=5,
        gmt_path=None,
        seed=42,
        tables_dir=tmp_path / "p15_tables",
        figures_dir=tmp_path / "p15_figs",
        warnings_list=warns_p15,
    )
    assert pb_info["n_control_patients"] == 3 and pb_info["n_case_patients"] == 3
    assert pb_info["group_value_counts"]["control"] == 30
    assert pb_info["group_value_counts"]["case"] == 30
    assert pb_info["group_value_counts"]["NA"] == 5
    assert pb_info["excluded_cells_other_groups"] == 5
    assert pb_info["excluded_patients_other_groups"] == 1

    # P1-6: validation 连续多因素中存在“含缺失的单水平无信息协变量”时，OLS 与近似偏 Spearman 样本集完全一致
    n_p16 = 45
    sc16 = rng.normal(0.0, 1.0, size=n_p16)
    age16 = rng.uniform(30, 70, size=n_p16)
    y16 = 10.0 + 3.0 * sc16 + 0.05 * age16 + rng.normal(0, 0.5, size=n_p16)
    const_with_na = ["OnlyLevel"] * 35 + [np.nan] * 10
    pt_df_16 = pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(n_p16)],
            "signature_score": sc16,
            "score_group": np.where(sc16 >= np.median(sc16), "High", "Low"),
            "severity": y16,
            "age": age16,
            "single_lvl_na": const_with_na,
        }
    )
    warns_16: list[str] = []
    res_16, _, _, _ = val_mod._run_continuous(
        pt_df_16,
        endpoint_name="severity",
        value_col="severity",
        covariates=["age", "single_lvl_na"],
        figures_dir=tmp_path / "p16_figs",
        warnings_list=warns_16,
    )
    mv_16 = res_16[res_16["model"] == "multivariate_linear"].iloc[0]
    assert int(mv_16["n_patients"]) == n_p16
    assert bool(mv_16["partial_spearman_valid"]) is True
    # Z = [intercept, age] -> rank(Z) = 2，df 必须为 n_p16 - 2 - 1 = 42（证明未因 single_lvl_na 丢掉 10 例）
    assert int(mv_16["partial_spearman_df"]) == n_p16 - 2 - 1


def test_v020_nonzero_constant_outcome_ols_and_prefix_collision_covariates(tmp_path: Path) -> None:
    """白盒回归验证终审复核 2 处尾巴：非零常量结局 y=5.0 防伪显著 + 前缀碰撞协变量精确溯源。"""
    # 1) 非零常量结局 y = np.full(30, 5.0)（多组随机种子）-> OLS p_value 与 HC3 统计量全部为 NaN
    y_const5 = np.full(30, 5.0, dtype=np.float64)
    for seed in (1, 7, 42, 99, 2026):
        r = np.random.default_rng(seed)
        X_rand = np.column_stack([np.ones(30), r.normal(size=30), r.normal(size=30)])
        res = stats_core.fit_ols_with_hc3(y_const5, X_rand, feature_idx=1)
        assert res["design_full_rank"] is True
        assert res["hc3_valid"] is False
        assert res["hc3_invalid_reason"] == "constant_outcome"
        for k in ("p_value", "ci_lower", "ci_upper", "hc3_se", "hc3_ci_lower", "hc3_ci_upper", "hc3_p_value"):
            assert math.isnan(res[k]), f"seed={seed} 非零常量结局 {k} 必须为 NaN，实际为 {res[k]}"

    # 2) 前缀碰撞协变量 covariates=["stage", "stage_group"]：stage 为含 10 缺失单水平无效列，stage_group 有效
    rng = np.random.default_rng(2027)
    n = 45
    sc = rng.normal(0.0, 1.0, size=n)
    stage_group = ["Early"] * 22 + ["Late"] * 23
    y_val = 12.0 + 3.2 * sc + np.where(np.array(stage_group) == "Late", 1.5, 0.0) + rng.normal(0, 0.5, size=n)
    stage_single_with_na = ["Primary"] * 35 + [np.nan] * 10

    pt_df = pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(n)],
            "signature_score": sc,
            "score_group": np.where(sc >= np.median(sc), "High", "Low"),
            "severity": y_val,
            "stage": stage_single_with_na,
            "stage_group": stage_group,
        }
    )
    warns: list[str] = []
    res_df, _, _, _ = val_mod._run_continuous(
        pt_df,
        endpoint_name="severity",
        value_col="severity",
        covariates=["stage", "stage_group"],
        figures_dir=tmp_path / "figs_prefix_collision",
        warnings_list=warns,
    )
    mv = res_df[res_df["model"] == "multivariate_linear"].iloc[0]
    assert int(mv["n_patients"]) == n
    assert bool(mv["partial_spearman_valid"]) is True
    # Z = [intercept, stage_group_Late] -> rank(Z) = 2，df 必须为 n - 2 - 1 = 42（绝不因 stage 前缀碰撞丢掉 10 例）
    assert int(mv["partial_spearman_df"]) == n - 3


# ===========================================================================
# 七、v0.3.0 白盒单测：_stats_core 共线性/VIF 与检验族 BH-FDR、validation 与 singlecell 防护
# ===========================================================================


def test_v030_stats_core_collinearity_vif_and_family_bh_fdr() -> None:
    """白盒核验 design_cond_number、主特征 VIF（单特征=1/高共线>5/完全共线=inf）与 family_bh_fdr 失败项分母。"""
    rng = np.random.default_rng(3030)
    n = 80
    x1 = rng.normal(0.0, 1.0, size=n)
    x_collin = x1 + rng.normal(0.0, 0.2, size=n)
    x_indep = rng.normal(0.0, 1.0, size=n)
    y = 5.0 + 2.0 * x1 + 0.5 * x_indep + rng.normal(0.0, 0.8, size=n)

    # 1) 单特征 OLS -> design_cond_number == 1.0, vif == 1.0
    ols_uni = stats_core.fit_ols_with_hc3(y, np.column_stack([np.ones(n), x1]), feature_idx=1)
    assert math.isclose(ols_uni["design_cond_number"], 1.0, abs_tol=1e-12)
    assert math.isclose(ols_uni["vif"], 1.0, abs_tol=1e-12)

    # 2) 多特征高共线 OLS -> vif > 5.0 且 design_cond_number > 1.0，不删变量
    ols_mv = stats_core.fit_ols_with_hc3(
        y, np.column_stack([np.ones(n), x1, x_collin, x_indep]), feature_idx=1
    )
    assert ols_mv["design_rank"] == 4
    assert ols_mv["vif"] > 5.0 and math.isfinite(ols_mv["vif"])
    assert ols_mv["design_cond_number"] > 1.0 and math.isfinite(ols_mv["design_cond_number"])

    # 3) 完全共线 OLS -> vif == inf 且 design_cond_number == inf
    ols_exact = stats_core.fit_ols_with_hc3(
        y, np.column_stack([np.ones(n), x1, 2.0 * x1]), feature_idx=1
    )
    assert math.isinf(ols_exact["vif"])
    assert math.isinf(ols_exact["design_cond_number"])

    # 4) 逻辑回归单特征与高共线 VIF / 条件数
    y_bin = (x1 + rng.normal(0.0, 0.8, size=n) > 0).astype(int)
    log_uni = stats_core.fit_logistic_analytic(y_bin, pd.DataFrame({"signature_score": x1}))
    assert math.isclose(log_uni["design_cond_number"], 1.0, abs_tol=1e-12)
    assert math.isclose(log_uni["vif"], 1.0, abs_tol=1e-12)

    log_mv = stats_core.fit_logistic_analytic(
        y_bin,
        pd.DataFrame({"signature_score": x1, "collin": x_collin, "indep": x_indep}),
    )
    assert log_mv["design_rank"] == 4
    assert log_mv["vif"] > 5.0 and math.isfinite(log_mv["vif"])
    assert log_mv["design_cond_number"] > 1.0 and math.isfinite(log_mv["design_cond_number"])

    # 5) family_bh_fdr：验证失败项（NaN/None）计入分母与标准 BH 排序公式
    m1, q1 = stats_core.family_bh_fdr(0.015, family_size=1, family_pvalues=None)
    assert m1 == 1 and math.isclose(q1, 0.015, abs_tol=1e-12)

    m20, q20 = stats_core.family_bh_fdr(0.015, family_size=20, family_pvalues=None)
    assert m20 == 20 and math.isclose(q20, 0.30, abs_tol=1e-12)

    # 5 项含 2 个失败项：[0.01, 0.02, 0.50, None, nan] -> M = 5
    # 排序有效值：p_(1)=0.01 -> 5/1*0.01=0.05; p_(2)=0.02 -> 5/2*0.02=0.05; p_(3)=0.50 -> 5/3*0.50=0.8333
    m_f, q_f = stats_core.family_bh_fdr(0.01, family_size=3, family_pvalues=[0.01, 0.02, 0.50, None, float("nan")])
    assert m_f == 5
    assert math.isclose(q_f, 0.05, abs_tol=1e-12)

    # family_size > len(family_pvalues) 时取 max -> M = 10, q_(2) = min(1, 10/2*0.02)=0.10, q_(1)=min(0.10, 10/1*0.01)=0.10
    m_big, q_big = stats_core.family_bh_fdr(0.01, family_size=10, family_pvalues=[0.01, 0.02, None])
    assert m_big == 10
    assert math.isclose(q_big, 0.10, abs_tol=1e-12)

    # current_p 为 NaN 返回 (M, NaN)
    m_nan, q_nan = stats_core.family_bh_fdr(float("nan"), family_size=4, family_pvalues=[0.1, None])
    assert m_nan == 4 and math.isnan(q_nan)


def test_v030_validation_binary_high_vif_epv10_json_family_and_cox_global_status(
    tmp_path: Path,
) -> None:
    """白盒核验 EPV>=10 条件下二分类多因素高 VIF 告警、JSON 检验族文件含失败项以及 Cox ph_global_p 违背。"""
    rng = np.random.default_rng(3031)
    n = 84
    samples = [f"S{i:02d}" for i in range(1, n + 1)]
    sig_genes = [f"SIG{i:02d}" for i in range(1, 7)]
    opp_gene = "OPP01"
    all_genes = sig_genes + [opp_gene] + [f"BG{i:02d}" for i in range(1, 15)]

    signal = np.linspace(-1.6, 1.6, n) + rng.normal(0.0, 0.2, size=n)
    collin_cov = signal + rng.normal(0.0, 0.2, size=n)
    age = np.round(rng.uniform(35, 75, size=n), 1)
    # 保证阳性/阴性各 >= 35（EPV >= 35/3 > 10），同时具显著正相关
    outcome = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=int)
    # 对中间若干样本加入小扰动避免完全分离
    flip_idx = [n // 2 - 4, n // 2 - 2, n // 2 + 1, n // 2 + 3]
    for fi in flip_idx:
        outcome[fi] = 1 - outcome[fi]

    mat = rng.normal(loc=6.0, scale=0.4, size=(len(all_genes), n))
    for i in range(len(sig_genes)):
        mat[i, :] = 6.0 + signal + rng.normal(0.0, 0.08, size=n)
    mat[len(sig_genes), :] = 6.0 - 1.5 * signal + rng.normal(0.0, 0.15, size=n)
    mat_df = pd.DataFrame(np.round(mat, 5), index=all_genes, columns=samples)
    mat_df.insert(0, "gene", mat_df.index)
    mat_csv = tmp_path / "v030_bin_mat.csv"
    mat_df.to_csv(mat_csv, index=False)

    meta_csv = tmp_path / "v030_bin_meta.csv"
    pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i:02d}" for i in range(1, n + 1)],
            "outcome": outcome,
            "collin_cov": np.round(collin_cov, 5),
            "age": age,
        }
    ).to_csv(meta_csv, index=False)
    sig_json = tmp_path / "v030_sig.json"
    sig_json.write_text(json.dumps({"genes": sig_genes + [opp_gene]}), encoding="utf-8")

    fam_json = tmp_path / "v030_fam.json"
    fam_json.write_text(json.dumps({"p_values": [0.22, 0.45, None, 0.81]}), encoding="utf-8")

    out_bin = tmp_path / "out_v030_bin"
    proc = _run_cli(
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
            "--family-pvalues-file",
            str(fam_json),
            "--expression-scale",
            "log2",
            "--seed",
            "42",
            "--json",
        ],
    )
    assert proc.returncode == 0, f"二分类高 VIF 白盒单测失败: {proc.stdout} {proc.stderr}"
    summary = json.loads((out_bin / "validation_agent_summary.json").read_text("utf-8"))
    assert summary["auc_evaluation_scope"] == "apparent_in_sample"
    assert summary["primary_result"]["is_multivariate_adjusted"] is True
    assert summary["single_test_unadjusted_across_family"] is False
    assert any("VIF" in w or "共线" in w for w in summary["warnings"])

    res_df = pd.read_csv(out_bin / "tables" / "validation_results.csv")
    mv = res_df[res_df["model"] == "multivariate_logistic"].iloc[0]
    assert int(mv["design_rank"]) == 4
    assert float(mv["vif"]) > 5.0
    assert float(mv["design_cond_number"]) > 1.0
    assert int(mv["family_n_tests"]) == 5  # 当前检验 + JSON 4 项（含 1 个 null 失败项）
    assert pd.notna(mv["apparent_roc_auc"])

    mem_df = pd.read_csv(out_bin / "tables" / "member_gene_directions.csv")
    opp_row = mem_df[mem_df["gene"] == opp_gene].iloc[0]
    assert bool(opp_row["opposes_pathway_direction"]) is True
    run_meta = json.loads((out_bin / "run_meta.json").read_text("utf-8"))
    fig_audit = run_meta["figures"][0]["audit"]
    # 完整披露至 tables/member_gene_directions.csv 后：反向总数如实记录为 1，未披露省略数为 0（不再死锁 formal）
    assert fig_audit["n_significant_opposing_members"] == 1
    assert fig_audit["omitted_opposing_members"] == 0
    assert fig_audit.get("member_directions_table") == "tables/member_gene_directions.csv"

    # P0 #1 端到端回归：含显著反向成员基因的合法 validation 产物可通过 plotting --mode draft -> formal 签发，不再死锁
    fig_id = run_meta["figures"][0]["id"]
    run_id = run_meta["run_id"]
    draft_spec = {
        "project_title": "含反向成员基因完整披露的 Formal 签发验证",
        "research_question": "检验完整披露 member_gene_directions.csv 后是否不再死锁 formal 门禁",
        "verdict": "confirmed",
        "verdict_summary": "主终点显著且全部成员基因方向已完整披露。",
        "confirmed_findings": [{"title": "二分类显著正相关", "text": "显著正相关。", "figure_id": fig_id}],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["含 1 个显著反向成员基因 OPP01，已在成员方向表完整披露。"],
        "wetlab_priorities": ["核验 OPP01 反向调控机制。"],
        "figure_notes": {fig_id: "二分类结局分布与 ROC 曲线。"},
    }
    draft_spec_path = tmp_path / "v030_opp_draft_spec.json"
    draft_spec_path.write_text(json.dumps(draft_spec, ensure_ascii=False, indent=2), encoding="utf-8")
    out_draft = tmp_path / "v030_opp_draft"
    p_draft = _run_cli(
        "plotting.py",
        [
            "report",
            "--mode",
            "draft",
            "--runs",
            str(out_bin / "run_meta.json"),
            "--summary-spec",
            str(draft_spec_path),
            "--output-dir",
            str(out_draft),
            "--json",
        ],
    )
    assert p_draft.returncode == 0, f"含反向成员 draft 失败: {p_draft.stdout} {p_draft.stderr}"
    manifest = json.loads((out_draft / "draft_review_manifest.json").read_text("utf-8"))
    chosen_b = dict(
        next(
            (b for b in manifest["fact_bindings"] if "univariate" in json.dumps(b).lower()),
            manifest["fact_bindings"][0],
        )
    )
    chosen_b["binding_id"] = "fb_opp_0"
    chosen_b["finding_index"] = 0
    chosen_b["finding_category"] = "confirmed"
    chosen_b["claimed_significant"] = True
    chosen_b["claimed_direction"] = "positive"

    formal_spec = dict(draft_spec)
    formal_spec["fact_bindings"] = [chosen_b]
    formal_spec_path = tmp_path / "v030_opp_formal_spec.json"
    formal_spec_path.write_text(json.dumps(formal_spec, ensure_ascii=False, indent=2), encoding="utf-8")
    rt_path = tmp_path / "v030_opp_redteam.json"
    rt_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "reviewer_isolated": True,
                "status": "PASS",
                "p0_open_count": 0,
                "reviewed_runs": [run_id],
                "reviewed_table_hashes": manifest["table_hashes"],
                "checklist": {k: True for k in manifest["redteam_checklist_template"]},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_formal = tmp_path / "v030_opp_formal"
    p_formal = _run_cli(
        "plotting.py",
        [
            "report",
            "--mode",
            "formal",
            "--redteam-review",
            str(rt_path),
            "--runs",
            str(out_bin / "run_meta.json"),
            "--summary-spec",
            str(formal_spec_path),
            "--output-dir",
            str(out_formal),
            "--json",
        ],
    )
    assert p_formal.returncode == 0, f"含已披露反向成员 formal 不得死锁: {p_formal.stdout} {p_formal.stderr}"


def test_v030_singlecell_gsea_perm_fdr_label_and_member_directions(tmp_path: Path) -> None:
    """白盒核验 singlecell GSEA 置换 FDR 标为 gsea_perm_fdr（不误称 BH-FDR）及成员基因反向审计表。"""
    de_df = pd.DataFrame(
        {
            "gene": ["G1", "G2", "G3", "G4", "OPP_G", "BG1", "BG2", "BG3"],
            "log2FoldChange": [2.4, 2.1, 1.9, 1.6, -2.2, 0.1, -0.1, 0.05],
            "stat": [5.5, 4.8, 4.2, 3.8, -4.9, 0.3, -0.2, 0.1],
            "pvalue": [1e-6, 1e-5, 2e-4, 5e-4, 1e-5, 0.7, 0.8, 0.9],
            "padj": [1e-5, 5e-5, 8e-4, 2e-3, 5e-5, 0.9, 0.9, 0.95],
        }
    )
    gmt_path = tmp_path / "test_pw.gmt"
    gmt_path.write_text(
        "PW_INFLAM\tdesc\tG1\tG2\tG3\tG4\tOPP_G\n"
        "PW_BG\tdesc\tBG1\tBG2\tBG3\n",
        encoding="utf-8",
    )
    warns: list[str] = []
    pw_df = sc_mod._run_offline_enrichment(de_df, gmt_path, seed=42, warnings_list=warns)
    assert "gsea_perm_fdr" in pw_df.columns
    if not pw_df.empty and (pw_df["method"] == "gseapy_prerank_offline").any():
        fig_meta = sc_mod._plot_pathway_bubble(
            pw_df,
            "Fibroblast",
            tmp_path / "figs_gsea",
            omitted_opposing_members=0,
            n_significant_opposing_members=1,
        )
        assert fig_meta["audit"]["plotted_color_categories"] == ["-log10(gsea_perm_fdr)"]
        assert fig_meta["audit"]["n_significant_opposing_members"] == 1
        assert fig_meta["audit"]["omitted_opposing_members"] == 0

    mem_df, n_sig_opp = sc_mod._compute_sc_member_gene_directions(
        de_df,
        gmt_path=gmt_path,
        pw_df=pd.DataFrame([{"pathway": "PW_INFLAM", "nes": 1.8}]),
        selected_genes=None,
        target_celltype="Fibroblast",
    )
    assert set(mem_df["gene"]) == {"G1", "G2", "G3", "G4", "OPP_G"}
    assert n_sig_opp == 1
    assert bool(mem_df.loc[mem_df["gene"] == "OPP_G", "opposes_pathway_direction"].iloc[0]) is True


def test_v030_review_fixes_tiny_p_underdetermined_10x_non_rna_and_barcode_guards(
    tmp_path: Path,
) -> None:
    """白盒回归：P1 #3 极小 P 值 BH、P1 #4 欠定矩阵与 0D/3D、P1 #5 纯非 RNA 10x、P1 #6 条形码冲突与首行 NaN 单患者、P2 路径归一化。"""
    # P1 #3：极小 P 值（< 1e-15）相对容差匹配，绝不把 1e-20 与 5e-16 混淆
    m_inc, q_inc = stats_core.family_bh_fdr(1e-20, 3, [1e-20, 5e-16, 0.5])
    assert m_inc == 3
    assert math.isclose(q_inc, 3e-20, rel_tol=1e-9, abs_tol=0.0)

    # 未包含 1e-20 时追加当前 P 值并将总分母更新为 3，不误匹配 5e-16
    m_add, q_add = stats_core.family_bh_fdr(1e-20, 2, [5e-16, 0.5])
    assert m_add == 3
    assert math.isclose(q_add, 3e-20, rel_tol=1e-9, abs_tol=0.0)

    # 0.0 仅精确匹配 0.0，不匹配 1e-20
    m_zero, q_zero = stats_core.family_bh_fdr(0.0, 2, [1e-20, 0.5])
    assert m_zero == 3 and q_zero == 0.0

    # P1 #4：欠定矩阵 (n=30, k=50) 与 0D/3D 输入均返回 (inf, inf) 且不崩溃
    rng = np.random.default_rng(3040)
    cond_u, vif_u = stats_core.compute_design_collinearity(rng.normal(size=(30, 50)), feature_idx=0)
    assert math.isinf(cond_u) and math.isinf(vif_u)

    cond_0d, vif_0d = stats_core.compute_design_collinearity(np.array(3.14), feature_idx=0)
    assert math.isinf(cond_0d) and math.isinf(vif_0d)

    cond_3d, vif_3d = stats_core.compute_design_collinearity(rng.normal(size=(4, 3, 2)), feature_idx=0)
    assert math.isinf(cond_3d) and math.isinf(vif_3d)

    # P1 #5：10x features.tsv.gz 全部为 Antibody Capture（无 Gene Expression）-> 20 / NO_GENE_EXPRESSION_FEATURES
    adt_only_dir = tmp_path / "adt_only_10x"
    adt_only_dir.mkdir(parents=True, exist_ok=True)
    adt_mat = sparse.csc_matrix(np.array([[10, 12], [8, 9], [5, 7]], dtype=np.int32))
    import gzip as _gzip
    import io as _io

    from scipy import io as _scipy_io

    buf = _io.BytesIO()
    _scipy_io.mmwrite(buf, adt_mat)
    (adt_only_dir / "matrix.mtx.gz").write_bytes(_gzip.compress(buf.getvalue()))
    (adt_only_dir / "features.tsv.gz").write_bytes(
        _gzip.compress(
            b"AB1\tADT_CD3\tAntibody Capture\n"
            b"AB2\tADT_CD19\tAntibody Capture\n"
            b"AB3\tADT_CD45\tAntibody Capture\n"
        )
    )
    (adt_only_dir / "barcodes.tsv.gz").write_bytes(_gzip.compress(b"BC1-1\nBC2-1\n"))
    with pytest.raises(sc_mod.SingleCellError) as exc_non_rna:
        sc_mod._read_10x_dir_sparse(adt_only_dir, "M_ADT")
    assert exc_non_rna.value.exit_code == 20
    assert exc_non_rna.value.error_code == "NO_GENE_EXPRESSION_FEATURES"

    # P1 #6a：单矩阵 metadata 中同条形码映射到冲突 patient_id -> 20 / CONFLICTING_MATRIX_PATIENT_ID
    genes_bc = ["COL1A1", "DCN", "CD3D", "CD3E"]
    counts_bc = rng.poisson(lam=10, size=(6, len(genes_bc))).astype(np.int32)
    h5ad_bc = tmp_path / "single_bc_conflict.h5ad"
    ad.AnnData(
        X=counts_bc,
        obs=pd.DataFrame(
            {"orig_barcode": [f"CELL_{i}" for i in range(6)]},
            index=[f"CELL_{i}" for i in range(6)],
        ),
        var=pd.DataFrame(index=genes_bc),
    ).write_h5ad(h5ad_bc)
    meta_bc_conflict = pd.DataFrame(
        [
            {"barcode": "CELL_0", "patient_id": "P_ONE"},
            {"barcode": "CELL_0", "patient_id": "P_TWO"},
            {"barcode": "CELL_1", "patient_id": "P_ONE"},
        ]
    )
    with pytest.raises(sc_mod.SingleCellError) as exc_bc:
        sc_mod._load_inputs_with_dedup(
            h5ad_bc, meta_bc_conflict, "patient_id", None, None, None
        )
    assert exc_bc.value.exit_code == 20
    assert exc_bc.value.error_code == "CONFLICTING_MATRIX_PATIENT_ID"

    # P1 #6b：单患者回退跳过首行 NaN，正确取唯一非空患者；全空 metadata 返回 MISSING_PATIENT_MAPPING
    meta_single_nan_first = pd.DataFrame([{"patient_id": np.nan}, {"patient_id": "P_ONLY"}])
    loaded_single, _, _ = sc_mod._load_inputs_with_dedup(
        h5ad_bc, meta_single_nan_first, "patient_id", None, None, None
    )
    assert set(loaded_single.obs["patient_id"].astype(str)) == {"P_ONLY"}

    meta_all_nan = pd.DataFrame([{"patient_id": np.nan}, {"patient_id": ""}])
    with pytest.raises(sc_mod.SingleCellError) as exc_all_nan:
        sc_mod._load_inputs_with_dedup(
            h5ad_bc, meta_all_nan, "patient_id", None, None, None
        )
    assert exc_all_nan.value.exit_code == 20
    assert exc_all_nan.value.error_code == "MISSING_PATIENT_MAPPING"

    # P2：normalize_path 跨平台归一化 Windows 反斜杠相对路径
    norm_win_rel = sc_mod.normalize_path(r"sub\..\outside.h5ad", tmp_path / "manifest_dir")
    assert norm_win_rel == (tmp_path / "manifest_dir" / "outside.h5ad").resolve()









