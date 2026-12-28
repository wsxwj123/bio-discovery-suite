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
