"""第二阶段 Part 1 白盒单元测试：pyproject.toml、scripts/cohort.py、scripts/plotting.py。"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(module_name: str, script_filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / script_filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


cohort = _load_script_module("bds_cohort", "cohort.py")
plotting = _load_script_module("bds_plotting", "plotting.py")


# ---------------------------------------------------------------------------
# 1. pyproject.toml 规范与零 GPL 依赖核查
# ---------------------------------------------------------------------------


def test_pyproject_toml_pep621_and_permissive_only() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    raw = pyproject_path.read_text(encoding="utf-8")

    # Python 3.10 兼容解析：检查核心字段与依赖声明
    assert 'name = "bio-discovery-suite"' in raw
    assert 'version = "0.1.0"' in raw
    assert 'license = "MIT"' in raw
    assert 'requires-python = ">=3.10"' in raw
    assert "pydeseq2>=0.5.0,<0.7.0" in raw

    for core_dep in ("numpy>=1.26", "pandas>=2.1", "h5py>=3.10", "openpyxl>=3.1"):
        assert core_dep in raw

    for analysis_dep in (
        "scanpy>=1.10",
        "anndata>=0.10",
        "lifelines>=0.29",
        "gseapy>=1.1",
        "scipy>=1.12",
        "statsmodels>=0.14",
        "scikit-learn>=1.4",
        "networkx>=3.2",
        "matplotlib>=3.8",
        "seaborn>=0.13",
    ):
        assert analysis_dep in raw

    for dev_dep in ("pytest>=8.0", "ruff>=0.6"):
        assert dev_dep in raw

    # 严禁 GPL/AGPL 强传染包
    for forbidden in (
        "leidenalg",
        "python-igraph",
        "liana",
        "decoupler",
        "infercnvpy",
        "bioservices",
        "rpy2",
    ):
        assert forbidden not in raw.lower()


# ---------------------------------------------------------------------------
# 2. cohort.py 脱敏、编号规则、URL 白名单、重定向与断点续传
# ---------------------------------------------------------------------------


def test_secret_redaction_all_env_vars_and_encoded_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = {
        "NCBI_API_KEY": "NCBI+KEY/01=A&B",
        "NCBI_EMAIL": "pi+lab@uni.example.org",
        "OPENAI_API_KEY": "sk-proj+test/1234",
        "ANTHROPIC_API_KEY": "sk-ant+test/5678",
        "GEMINI_API_KEY": "AIzaSy+Test/9012",
        "GH_TOKEN": "ghp_test+token/345",
        "GITHUB_TOKEN": "github_pat+test/678",
    }
    for k, v in secrets.items():
        monkeypatch.setenv(k, v)

    parts = []
    for k, v in secrets.items():
        parts.extend(
            [
                f"{k}={v}",
                f"q1={urllib.parse.quote(v, safe='')}",
                f"q2={urllib.parse.quote_plus(v)}",
            ]
        )
    parts.append("https://eutils.ncbi.nlm.nih.gov/test?api_key=RAW_INLINE_SECRET&token=TOK123")
    sample_text = " | ".join(parts)

    for mod in (cohort, plotting):
        redacted = mod.redact_text(sample_text)
        for v in secrets.values():
            assert v not in redacted
            assert urllib.parse.quote(v, safe="") not in redacted
            assert urllib.parse.quote_plus(v) not in redacted
        assert "RAW_INLINE_SECRET" not in redacted
        assert "TOK123" not in redacted


def test_resolve_patient_id_tcga_vs_target() -> None:
    pid, rule, ambig = cohort.resolve_patient_id("", "", "TCGA-AB-1234-01A-11R-A115-07")
    assert pid == "TCGA-AB-1234"
    assert "tcga_12" in rule and ambig is False

    pid1, rule1, ambig1 = cohort.resolve_patient_id("", "TARGET-40-PAAAB1", "TARGET-40-PAAAB1-01A-01R")
    pid2, rule2, ambig2 = cohort.resolve_patient_id("", "TARGET-40-PAAAB2", "TARGET-40-PAAAB2-01A-01R")
    assert pid1 == "TARGET-40-PAAAB1"
    assert pid2 == "TARGET-40-PAAAB2"
    assert pid1 != pid2
    assert "target_16" in rule1 and "target_16" in rule2
    assert ambig1 is False and ambig2 is False

    # 无 patient_id 与 submitter_id 时标记歧义
    pid3, _, ambig3 = cohort.resolve_patient_id("", "", "GSM12345")
    assert pid3 == "GSM12345" and ambig3 is True


def test_url_whitelist_ftp_upgrade_and_redirect_stripping() -> None:
    # ftp.ncbi.nlm.nih.gov 自动升级 HTTPS
    norm, upgraded = cohort.validate_and_normalize_url(
        "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162454/matrix/test.txt.gz"
    )
    assert upgraded is True
    assert norm.startswith("https://ftp.ncbi.nlm.nih.gov/")

    # 6 个白名单域名放行
    for host in cohort.ALLOWED_DOWNLOAD_HOSTS:
        u, up = cohort.validate_and_normalize_url(f"https://{host}/path/file.tsv")
        assert u == f"https://{host}/path/file.tsv" and up is False

    # 拦截非白名单、HTTP、非 NCBI FTP、含 userinfo
    bad_urls = [
        "https://evil.example.com/file.tsv",
        "https://eutils.ncbi.nlm.nih.gov.evil.com/file.tsv",
        "http://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        "ftp://www.ebi.ac.uk/pub/file.tsv",
        "https://user:pass@ftp.ncbi.nlm.nih.gov/file.tsv",
    ]
    for bad in bad_urls:
        with pytest.raises(cohort.CohortError) as ei:
            cohort.validate_and_normalize_url(bad)
        assert ei.value.exit_code == 40

    # 重定向逐跳复检并剥离跨主机敏感头与凭据
    handler = cohort.SafeRedirectHandler()
    orig_req = urllib.request.Request(
        "https://eutils.ncbi.nlm.nih.gov/test?api_key=SECRET",
        headers={"Authorization": "Bearer TOPSECRET", "Cookie": "sid=abc"},
    )
    with pytest.raises(cohort.CohortError) as ei2:
        handler.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.example.org/x")
    assert ei2.value.exit_code == 40

    next_req = handler.redirect_request(
        orig_req,
        None,
        302,
        "Found",
        {},
        "https://ftp.ncbi.nlm.nih.gov/pub/data.tsv?api_key=LEAK&ok=1",
    )
    assert next_req is not None
    assert "api_key" not in next_req.full_url
    assert "Authorization" not in next_req.headers
    assert "Cookie" not in next_req.headers


def test_download_streaming_resume_and_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证流式写 .part、HTTP 206 Range 断点续传与超 --max-download-gb 清理临时文件。"""
    part_file = tmp_path / "matrix.tsv.part"
    part_file.write_bytes(b"HEAD_")

    class _FakeResp:
        def __init__(self, payload: bytes, status: int, url: str) -> None:
            self._buf = io.BytesIO(payload)
            self.status = status
            self._url = url
            self.headers = {"Content-Length": str(len(payload))}

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

        def geturl(self) -> str:
            return self._url

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    captured_range: list[str | None] = []

    class _FakeOpener:
        def open(self, req: urllib.request.Request, timeout: int = 60) -> _FakeResp:
            captured_range.append(req.get_header("Range"))
            return _FakeResp(b"TAIL_CONTENT", status=206, url=req.full_url)

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _FakeOpener())

    info = cohort._download_single_url(
        "https://ftp.ncbi.nlm.nih.gov/geo/matrix.tsv",
        tmp_path,
        filename=None,
        max_bytes=1024,
        resume=True,
        idx=1,
    )
    assert captured_range == ["bytes=5-"]
    assert info["resumed"] is True
    assert info["size_bytes"] == len(b"HEAD_TAIL_CONTENT")
    final_path = Path(info["local_path"])
    assert final_path.read_bytes() == b"HEAD_TAIL_CONTENT"
    assert not part_file.exists()

    # 超出大小上限时中止并清理 .part
    with pytest.raises(cohort.CohortError) as ei:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/too_big.tsv",
            tmp_path,
            filename="too_big.tsv",
            max_bytes=4,
            resume=False,
            idx=2,
        )
    assert ei.value.exit_code == 40
    assert not (tmp_path / "too_big.tsv.part").exists()


def test_geo_series_matrix_gz_screen_and_scrna_qc_dedup(tmp_path: Path) -> None:
    """验证 GEO Series Matrix .txt.gz 离线解析与 scrna 清单路径+SHA256 双重去重 QC。"""
    sm_path = tmp_path / "GSE99999_series_matrix.txt.gz"
    lines = [
        '!Series_geo_accession\t"GSE99999"',
        '!Sample_geo_accession\t"GSM1"\t"GSM2"',
        '!Sample_title\t"Patient_A"\t"Patient_B"',
        '!Sample_organism_ch1\t"Homo sapiens"\t"Homo sapiens"',
        '!Sample_characteristics_ch1\t"treatment_status: naive"\t"treatment_status: naive"',
        "!series_matrix_table_begin",
        "ID_REF\tGSM1\tGSM2",
        "G1\t5.1\t6.2",
    ]
    with gzip.open(sm_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    out_screen = tmp_path / "sm_screen"
    rc = cohort.main(
        ["screen", "--input", str(sm_path), "--output-dir", str(out_screen), "--offline", "--json"]
    )
    assert rc == 0
    res = json.loads((out_screen / "screening_result.json").read_text(encoding="utf-8"))
    assert res["n_cohorts"] == 1
    assert res["cohorts"][0]["cohort_id"] == "GSE99999"
    assert res["cohorts"][0]["unique_patients"] == 2

    # scrna 清单双重去重 QC
    d1 = tmp_path / "m1"
    d1.mkdir()
    (d1 / "matrix.mtx").write_text("%%MatrixMarket\n1 1 1\n1 1 5\n", encoding="utf-8")
    d1_copy = tmp_path / "m1_copy"
    shutil.copytree(d1, d1_copy)
    d2 = tmp_path / "m2"
    d2.mkdir()
    (d2 / "matrix.mtx").write_text("%%MatrixMarket\n1 1 1\n1 1 9\n", encoding="utf-8")

    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {"matrix_id": "M1", "matrix_path": str(d1), "patient_id": "P1"},
            {"matrix_id": "M1_PATH_DUP", "matrix_path": str(d1.parent / "." / d1.name), "patient_id": "P1"},
            {"matrix_id": "M1_HASH_DUP", "matrix_path": str(d1_copy), "patient_id": "P1"},
            {"matrix_id": "M2", "matrix_path": str(d2), "patient_id": "P2"},
        ]
    ).to_csv(manifest, index=False)

    out_qc = tmp_path / "scrna_qc"
    rc_qc = cohort.main(
        [
            "qc",
            "--purpose",
            "scrna",
            "--matrix",
            str(manifest),
            "--metadata",
            str(manifest),
            "--patient-col",
            "patient_id",
            "--output-dir",
            str(out_qc),
            "--json",
        ]
    )
    assert rc_qc == 0
    qc_rep = json.loads((out_qc / "qc_report.json").read_text(encoding="utf-8"))
    assert qc_rep["initial_records"] == 4
    assert qc_rep["unique_matrix_units"] == 2
    assert qc_rep["duplicate_matrices_by_path"] == 1
    assert qc_rep["duplicate_matrices_by_hash"] == 1
    assert qc_rep["unique_patients"] == 2


def test_template_workbook_sheets_and_blank_confirmation_cells(tmp_path: Path) -> None:
    screening = {
        "has_ambiguity": True,
        "ambiguities": [
            {
                "cohort_id": "C1",
                "sample_id": "S1",
                "patient_id": "P1",
                "field": "treatment_status",
                "issue_type": "missing",
                "raw_value": "",
                "source": "TableS1:Row2",
                "note": "原表缺失",
            }
        ],
    }
    sc_path = tmp_path / "screening_result.json"
    sc_path.write_text(json.dumps(screening, ensure_ascii=False), encoding="utf-8")
    out_xlsx = tmp_path / "check.xlsx"
    rc = cohort.main(
        ["template", "--screening", str(sc_path), "--output", str(out_xlsx), "--only-if-ambiguous", "--json"]
    )
    assert rc == 0
    wb = openpyxl.load_workbook(out_xlsx)
    assert wb.sheetnames == ["填表说明（请先看）", "样本与临床信息核对表"]
    ws = wb["样本与临床信息核对表"]
    assert ws.cell(row=2, column=6).value is None  # 缺失原值留空
    assert ws.cell(row=2, column=8).value is None  # 人工确认值严格留空


def test_qc_continuous_outcome_and_zero_events_rejection(tmp_path: Path) -> None:
    cont_csv = tmp_path / "cont.csv"
    pd.DataFrame(
        {
            "sample_id": [f"S{i}" for i in range(1, 9)],
            "patient_id": [f"P{i}" for i in range(1, 9)],
            "severity": [1.2, 2.5, 3.1, 4.0, 2.8, 5.2, 4.7, 6.1],
        }
    ).to_csv(cont_csv, index=False)
    rc = cohort.main(
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(cont_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "continuous",
            "--value-col",
            "severity",
            "--output-dir",
            str(tmp_path / "qc_cont"),
            "--json",
        ]
    )
    assert rc == 0

    # 全删失（0 事件）应返回 20
    zero_ev_csv = tmp_path / "zero_ev.csv"
    pd.DataFrame(
        {
            "patient_id": ["P1", "P2", "P3"],
            "os_months": [10.0, 12.0, 14.0],
            "os_event": [0, 0, 0],
        }
    ).to_csv(zero_ev_csv, index=False)
    rc_zero = cohort.main(
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(zero_ev_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "qc_zero"),
            "--json",
        ]
    )
    assert rc_zero == 20


# ---------------------------------------------------------------------------
# 3. plotting.py 样式辅助、五栏报告、安全门禁与零环境变量泄露
# ---------------------------------------------------------------------------


def test_plotting_academic_style_and_save_figure(tmp_path: Path) -> None:
    plotting.apply_academic_style()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["svg.fonttype"] == "none"

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    ax.plot(np.arange(5), np.arange(5) ** 2, color=plotting.ACADEMIC_PALETTE[0])
    ax.set_title("Academic Demo")
    saved = plotting.save_figure(fig, tmp_path / "figs", "demo_plot", formats=("png", "svg", "pdf"), dpi=300)
    plt.close(fig)

    png_p = Path(saved["png"])
    svg_p = Path(saved["svg"])
    pdf_p = Path(saved["pdf"])
    assert png_p.is_file() and svg_p.is_file() and pdf_p.is_file()
    with Image.open(png_p) as img:
        assert img.info["dpi"][0] >= 295


def _create_valid_run(run_dir: Path) -> Path:
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": "HR", "value": 1.85}]).to_csv(run_dir / "tables/res.csv", index=False)
    img = Image.new("RGB", (600, 400), color=(240, 244, 248))
    img.save(run_dir / "figures/plot1.png", format="PNG", dpi=(300, 300))
    (run_dir / "figures/plot1.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>\n',
        encoding="utf-8",
    )
    meta = {
        "run_id": "unit_run_1",
        "tool": "validation.py",
        "seed": 42,
        "parameters": {"endpoint_type": "time_to_event"},
        "tables": ["tables/res.csv"],
        "figures": [{"id": "plot1", "png": "figures/plot1.png", "svg": "figures/plot1.svg"}],
    }
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def test_plotting_report_headings_negative_stop_and_no_os_environ_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NCBI_API_KEY", "UNIT_SECRET+99/KEY")
    monkeypatch.setenv("MY_CUSTOM_LOCAL_TOKEN", "LOCAL_ENV_SHOULD_NOT_BE_DUMPED")

    meta_path = _create_valid_run(tmp_path / "run_ok")
    spec = {
        "project_title": "阴性止损五栏核查",
        "research_question": "检验原假说是否在独立队列成立",
        "verdict": "negative_stop",
        "verdict_summary": "独立验证未达显著，不建议直接投入湿实验。",
        "confirmed_findings": [],
        "exploratory_clues": [],
        "negative_results": ["主终点 HR=1.02，无统计学关联"],
        "limitations_and_confounders": ["样本量有限且治疗史不均"],
        "wetlab_priorities": [],
        "figure_notes": {"plot1": "两组曲线基本重叠"},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "out_stop"
    rc = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0

    md = (out_dir / "report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. 核心发现",
        "## 2. 证据可信度",
        "## 3. 解释边界与局限",
        "## 4. 湿实验投入评估",
        "## 5. 止损与转向建议",
    ):
        assert heading in md

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert not re.search(r"<svg\b", html_text, re.I)
    assert "http://" not in html_text and "https://" not in html_text

    env_text = (out_dir / "audit_bundle/environment.json").read_text(encoding="utf-8")
    assert "UNIT_SECRET+99/KEY" not in env_text
    assert "LOCAL_ENV_SHOULD_NOT_BE_DUMPED" not in env_text


def test_plotting_report_blocks_directory_symlink_and_leaves_no_dirty_report(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run_dir_sym"
    outside = tmp_path / "outside_tables"
    outside.mkdir()
    (outside / "res.csv").write_text("a\n1\n", encoding="utf-8")

    (run_dir / "figures").mkdir(parents=True)
    img = Image.new("RGB", (600, 400), color=(240, 240, 240))
    img.save(run_dir / "figures/p.png", format="PNG", dpi=(300, 300))
    (run_dir / "figures/p.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8"
    )
    try:
        os.symlink(outside, run_dir / "tables")
    except OSError:
        pytest.skip("当前系统不允许创建目录符号链接")

    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "run_id": "sym_dir_run",
                "tables": ["tables/res.csv"],
                "figures": [{"id": "p", "png": "figures/p.png", "svg": "figures/p.svg"}],
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "目录符号链接测试",
                "research_question": "测试逐级 lstat 拦截目录 symlink",
                "verdict": "exploratory",
                "verdict_summary": "探索线索",
                "confirmed_findings": [],
                "exploratory_clues": ["线索"],
                "negative_results": [],
                "limitations_and_confounders": ["局限"],
                "wetlab_priorities": [],
                "figure_notes": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_blocked"
    rc = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 20
    assert not (out_dir / "report.md").exists()
    assert not (out_dir / "report.html").exists()
