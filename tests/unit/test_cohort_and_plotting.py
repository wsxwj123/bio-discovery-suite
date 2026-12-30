"""第二阶段 Part 1 白盒单元测试：pyproject.toml、scripts/cohort.py、scripts/plotting.py。"""

from __future__ import annotations

import base64
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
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
    assert 'version = "0.3.0"' in raw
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

    # 拦截非白名单、HTTP、非 NCBI FTP、含 userinfo / @、控制字符、非法或非 443 端口
    bad_urls = [
        "https://evil.example.com/file.tsv",
        "https://eutils.ncbi.nlm.nih.gov.evil.com/file.tsv",
        "http://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        "ftp://www.ebi.ac.uk/pub/file.tsv",
        "https://user:pass@ftp.ncbi.nlm.nih.gov/file.tsv",
        "https://@ftp.ncbi.nlm.nih.gov/file.tsv",
        "https://ftp.ncbi.nlm.nih.gov/file.tsv\r\nX-Injected: 1",
        "https://ftp.ncbi.nlm.nih.gov/file with space.tsv",
        "https://ftp.ncbi.nlm.nih.gov:8443/file.tsv",
        "https://ftp.ncbi.nlm.nih.gov:abc/file.tsv",
        "ftp://ftp.ncbi.nlm.nih.gov:2121/geo/file.tsv",
    ]
    for bad in bad_urls:
        with pytest.raises(cohort.CohortError) as ei:
            cohort.validate_and_normalize_url(bad)
        assert ei.value.exit_code == 40

    # 显式 443 端口应放行
    u443, _ = cohort.validate_and_normalize_url("https://api.gdc.cancer.gov:443/projects")
    assert u443 == "https://api.gdc.cancer.gov:443/projects"

    # 重定向逐跳复检并大小写不敏感剥离跨主机敏感头（含 Proxy-Authorization 与 unredirected_hdrs）
    handler = cohort.SafeRedirectHandler()
    orig_req = urllib.request.Request(
        "https://eutils.ncbi.nlm.nih.gov/test?api_key=SECRET&access_token=TOK",
        headers={
            "Authorization": "Bearer TOPSECRET",
            "Proxy-Authorization": "Basic c2VjcmV0",
            "Cookie": "sid=abc",
        },
    )
    orig_req.add_unredirected_header("Proxy-Authorization", "Basic dW5yZWRpcmVjdGVk")
    with pytest.raises(cohort.CohortError) as ei2:
        handler.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.example.org/x")
    assert ei2.value.exit_code == 40

    next_req = handler.redirect_request(
        orig_req,
        None,
        302,
        "Found",
        {},
        "https://ftp.ncbi.nlm.nih.gov/pub/data.tsv?api_key=LEAK&access_token=LEAK2&ok=1",
    )
    assert next_req is not None
    assert "api_key" not in next_req.full_url
    assert "access_token" not in next_req.full_url
    for hdr_map in (next_req.headers, next_req.unredirected_hdrs):
        lower_keys = {k.lower() for k in hdr_map}
        assert "authorization" not in lower_keys
        assert "proxy-authorization" not in lower_keys
        assert "cookie" not in lower_keys


def test_download_streaming_resume_and_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证流式写 .part、HTTP 206 Content-Range 校验、HTTP 416 严格校验与超限清理。"""
    part_file = tmp_path / "matrix.tsv.part"
    part_file.write_bytes(b"HEAD_")

    class _FakeResp:
        def __init__(
            self,
            payload: bytes,
            status: int,
            url: str,
            content_range: str | None = None,
        ) -> None:
            self._buf = io.BytesIO(payload)
            self.status = status
            self._url = url
            self.headers: dict[str, str] = {"Content-Length": str(len(payload))}
            if content_range is not None:
                self.headers["Content-Range"] = content_range

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

        def geturl(self) -> str:
            return self._url

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    captured_range: list[str | None] = []

    class _FakeOpener206Ok:
        def open(self, req: urllib.request.Request, timeout: int = 60) -> _FakeResp:
            captured_range.append(req.get_header("Range"))
            return _FakeResp(
                b"TAIL_CONTENT",
                status=206,
                url=req.full_url,
                content_range="bytes 5-16/17",
            )

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _FakeOpener206Ok())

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

    # 206 Content-Range 起点不匹配 -> 返回 40 拦截
    mismatch_part = tmp_path / "mismatch.tsv.part"
    mismatch_part.write_bytes(b"HEAD_")

    class _FakeOpener206Bad:
        def open(self, req: urllib.request.Request, timeout: int = 60) -> _FakeResp:
            return _FakeResp(
                b"TAIL",
                status=206,
                url=req.full_url,
                content_range="bytes 0-3/10",
            )

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _FakeOpener206Bad())
    with pytest.raises(cohort.CohortError) as ei_206:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/mismatch.tsv",
            tmp_path,
            filename="mismatch.tsv",
            max_bytes=1024,
            resume=True,
            idx=2,
        )
    assert ei_206.value.exit_code == 40
    assert not (tmp_path / "mismatch.tsv").exists()

    # 416 Content-Range: bytes */<exact_size> -> 放行视为已完整
    done_part = tmp_path / "done416.tsv.part"
    done_part.write_bytes(b"COMPLETE_DATA")

    def _make_416_opener(cr_val: str | None) -> Any:
        class _Opener416:
            def open(self, req: urllib.request.Request, timeout: int = 60) -> Any:
                hdrs = Message()
                if cr_val is not None:
                    hdrs["Content-Range"] = cr_val
                raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", hdrs, None)

        return _Opener416()

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _make_416_opener("bytes */13"))
    info_416 = cohort._download_single_url(
        "https://ftp.ncbi.nlm.nih.gov/geo/done416.tsv",
        tmp_path,
        filename="done416.tsv",
        max_bytes=1024,
        resume=True,
        idx=3,
    )
    assert info_416["resumed"] is True
    assert (tmp_path / "done416.tsv").read_bytes() == b"COMPLETE_DATA"

    # 416 Content-Range 缺失或总大小不匹配 -> 拦截返回 40，严禁替换为目标文件
    bad416_part = tmp_path / "bad416.tsv.part"
    bad416_part.write_bytes(b"TRUNCATED")
    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _make_416_opener("bytes */999"))
    with pytest.raises(cohort.CohortError) as ei_416:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/bad416.tsv",
            tmp_path,
            filename="bad416.tsv",
            max_bytes=1024,
            resume=True,
            idx=4,
        )
    assert ei_416.value.exit_code == 40
    assert not (tmp_path / "bad416.tsv").exists()
    assert bad416_part.exists()

    # 超出大小上限时中止并清理 .part
    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _FakeOpener206Ok())
    with pytest.raises(cohort.CohortError) as ei:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/too_big.tsv",
            tmp_path,
            filename="too_big.tsv",
            max_bytes=4,
            resume=False,
            idx=5,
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


# ---------------------------------------------------------------------------
# 4. 本轮安全、跨平台、统计口径与延迟导入专项回归单测
# ---------------------------------------------------------------------------


def test_secret_redaction_lowercase_percent_and_access_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "KEY+A/B=C"
    monkeypatch.setenv("NCBI_API_KEY", secret)
    low_pct = urllib.parse.quote(secret, safe="").lower()  # key%2ba%2fb%3dc
    mixed_low_pct = re.sub(
        r"%[0-9A-F]{2}", lambda m: m.group(0).lower(), urllib.parse.quote(secret, safe="")
    )
    sample = f"u1={low_pct} u2={mixed_low_pct} https://api.gdc.cancer.gov/x?access_token=MY_SECRET_TOK"
    for mod in (cohort, plotting):
        out = mod.redact_text(sample)
        assert low_pct not in out
        assert mixed_low_pct not in out
        assert "MY_SECRET_TOK" not in out


def test_plotting_report_lazy_matplotlib_and_no_import_during_report(tmp_path: Path) -> None:
    """仅核心依赖环境（阻断 matplotlib 导入）运行 plotting.py report 仍成功。"""
    meta_path = _create_valid_run(tmp_path / "run_lazy")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "延迟导入验证",
                "research_question": "确认 report 无需导入 matplotlib",
                "verdict": "exploratory",
                "verdict_summary": "探索线索",
                "confirmed_findings": [],
                "exploratory_clues": ["线索 1"],
                "negative_results": [],
                "limitations_and_confounders": ["仅限单元测试"],
                "wetlab_priorities": [],
                "figure_notes": {"plot1": "测试图"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_lazy"
    driver = (
        "import importlib.abc, sys\n"
        "class _BlockMpl(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'matplotlib' or fullname.startswith('matplotlib.'):\n"
        "            raise ModuleNotFoundError('blocked matplotlib')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMpl())\n"
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('p', {str(SCRIPTS_DIR / 'plotting.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'matplotlib' not in sys.modules\n"
        f"rc = mod.main(['report', '--runs', {str(meta_path)!r}, '--summary-spec', {str(spec_path)!r}, '--output-dir', {str(out_dir)!r}, '--json'])\n"
        "assert rc == 0 and 'matplotlib' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
    # 确认输出使用纯 \n 换行
    assert b"\r\n" not in (out_dir / "report.md").read_bytes()
    assert b"\r\n" not in (out_dir / "report.html").read_bytes()


def test_plotting_parent_symlink_and_write_target_symlink_blocked(tmp_path: Path) -> None:
    """父目录 symlink（--summary-spec）与输出目标已存在 symlink（report.md）均被拦截且不覆写外部文件。"""
    meta_path = _create_valid_run(tmp_path / "run_p")
    real_spec_dir = tmp_path / "real_spec_dir"
    real_spec_dir.mkdir()
    real_spec = real_spec_dir / "spec.json"
    real_spec.write_text(
        json.dumps(
            {
                "project_title": "测试",
                "research_question": "测试",
                "verdict": "exploratory",
                "verdict_summary": "探索",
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

    # 1) --summary-spec 所在父目录为 symlink -> 拦截返回 20
    sym_spec_dir = tmp_path / "sym_spec_dir"
    try:
        os.symlink(real_spec_dir, sym_spec_dir)
    except OSError:
        pytest.skip("当前系统不允许创建符号链接")

    rc_parent = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(sym_spec_dir / "spec.json"),
            "--output-dir",
            str(tmp_path / "out_parent_sym"),
            "--json",
        ]
    )
    assert rc_parent == 20

    # 2) 输出目录已有 report.md 指向外部敏感文件 -> 拒绝覆写并返回 20
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    out_write = tmp_path / "out_write_sym"
    out_write.mkdir()
    os.symlink(victim, out_write / "report.md")

    rc_write = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(real_spec),
            "--output-dir",
            str(out_write),
            "--json",
        ]
    )
    assert rc_write == 20
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"


def test_cohort_download_write_target_symlink_blocked(tmp_path: Path) -> None:
    """cohort.py download 拒绝向已存在 symlink 的目标或 .part 文件写入。"""
    victim = tmp_path / "outside_victim.dat"
    victim.write_text("KEEP_INTACT", encoding="utf-8")
    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()
    try:
        os.symlink(victim, dl_dir / "data.tsv.part")
    except OSError:
        pytest.skip("当前系统不允许创建符号链接")

    with pytest.raises(cohort.CohortError) as ei:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/data.tsv",
            dl_dir,
            filename="data.tsv",
            max_bytes=1024,
            resume=False,
            idx=1,
        )
    assert ei.value.exit_code == 20
    assert victim.read_text(encoding="utf-8") == "KEEP_INTACT"


def test_plotting_same_run_id_prefix_and_redacted_manifest_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多 run 归档带 r01/r02 前缀、脱敏后 manifest 哈希一致，且重复 run_id 前置拦截（20）。"""
    monkeypatch.setenv("NCBI_API_KEY", "SECRET_IN_TABLE_999")
    r1 = _create_valid_run(tmp_path / "r1")
    r2 = _create_valid_run(tmp_path / "r2")
    # 在 r1 底表中写入哨兵密钥，验证归档脱敏后 manifest 哈希按脱敏后的最终文件重算
    (tmp_path / "r1/tables/res.csv").write_text(
        "metric,value,note\nHR,1.85,key=SECRET_IN_TABLE_999\n", encoding="utf-8"
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "多队列归档与哈希一致测试",
                "research_question": "校验 r01/r02 前缀与最终哈希",
                "verdict": "confirmed",
                "verdict_summary": "验证通过",
                "confirmed_findings": ["HR=1.85"],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["测试夹具"],
                "wetlab_priorities": ["复核"],
                "figure_notes": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1) 重复 run_id 前置拦截返回 20 且不残留脏报告
    out_dup = tmp_path / "out_dup_id"
    rc_dup = plotting.main(
        [
            "report",
            "--runs",
            str(r1),
            str(r2),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dup),
            "--json",
        ]
    )
    assert rc_dup == 20
    assert not (out_dup / "report.md").exists()

    # 2) 为 r2 设置唯一 run_id 后成功归档，带 r01_/r02_ 前缀且哈希一致
    r2_meta = json.loads(r2.read_text(encoding="utf-8"))
    r2_meta["run_id"] = "unit_run_2"
    r2.write_text(json.dumps(r2_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    out_dir = tmp_path / "out_multi"
    rc = plotting.main(
        [
            "report",
            "--runs",
            str(r1),
            str(r2),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "audit_bundle/bundle_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["tables"]) == 2
    assert manifest["tables"][0]["bundle_name"].startswith("r01_")
    assert manifest["tables"][1]["bundle_name"].startswith("r02_")
    assert manifest["tables"][0]["bundle_name"] != manifest["tables"][1]["bundle_name"]
    for t_entry in manifest["tables"]:
        archived_file = out_dir / t_entry["rel_path"]
        assert archived_file.is_file()
        assert "SECRET_IN_TABLE_999" not in archived_file.read_text(encoding="utf-8")
        assert t_entry["sha256"] == plotting._sha256_file(archived_file)


def test_cohort_qc_complete_mask_epv_gdc_exact_filter_and_bulk_score_mean(tmp_path: Path) -> None:
    """验证：① 临床 QC 仅在完整病例上计 n_events/EPV；② GDC 精确过滤不误杀 N_GENE1；③ bulk_score 重复基因取均值。"""
    # 1) UTF-8 BOM CSV + 缺失时间的事件行不计入完整病例 n_events
    clin_csv = tmp_path / "bom_clin.csv"
    clin_lines = [
        "patient_id,os_months,os_event",
        "P1,12.0,1",
        "P2,18.0,0",
        "P3,,1",  # 缺少随访时间，不应计入 complete n_events
        "P4,24.0, ",  # 空白事件，不应计入 complete
    ]
    clin_csv.write_bytes(("\ufeff" + "\n".join(clin_lines) + "\n").encode("utf-8"))
    out_clin = tmp_path / "out_clin"
    rc = cohort.main(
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
            str(out_clin),
            "--json",
        ]
    )
    assert rc == 0
    rep = json.loads((out_clin / "qc_report.json").read_text(encoding="utf-8"))
    assert rep["complete_records"] == 2
    assert rep["n_events"] == 1
    assert rep["n_censored"] == 1
    assert rep["max_covariates_epv10"] == 0

    # 2) GDC 精确过滤（保留 N_CUSTOM1，跳过 N_unmapped 与 __no_feature）+ 重复基因 sum vs mean
    tsv = tmp_path / "sample1.tsv"
    tsv.write_text(
        "# comment\n"
        "gene_id\tgene_name\tunstranded\ttpm_unstranded\n"
        "N_unmapped\t\t100\t0.0\n"
        "__no_feature\t\t50\t0.0\n"
        "N_CUSTOM1\tN_CUSTOM1\t20\t4.0\n"
        "ENSG00000000001.1\tDUPG\t10\t2.0\n"
        "ENSG00000000002.1\tDUPG\t30\t6.0\n",
        encoding="utf-8",
    )
    s_de, n_skip_de = cohort._parse_single_gdc_star_file(tsv, "unstranded", dup_agg="sum")
    assert n_skip_de == 2
    assert "N_CUSTOM1" in s_de.index
    assert s_de["DUPG"] == 40

    s_score, _ = cohort._parse_single_gdc_star_file(tsv, "tpm_unstranded", dup_agg="mean")
    assert "N_CUSTOM1" in s_score.index
    assert s_score["DUPG"] == pytest.approx(4.0)


def test_output_parent_symlink_creates_zero_external_dirs_and_input_symlink_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--output-dir 父目录为 symlink 时零外部目录创建；输入路径 symlink 与 206/416 边界拦截。"""
    external_root = tmp_path / "external_target"
    external_root.mkdir()
    sym_parent = tmp_path / "sym_out_parent"
    try:
        os.symlink(external_root, sym_parent)
    except OSError:
        pytest.skip("当前系统不允许创建符号链接")

    # 1) cohort.py screen: --output-dir 位于 symlink 父目录下 -> 拒绝且外部不创建子目录
    in_csv = tmp_path / "in.csv"
    pd.DataFrame(
        [{"cohort_id": "C1", "sample_id": "S1", "patient_id": "P1", "data_type": "bulk_tpm"}]
    ).to_csv(in_csv, index=False)
    rc_screen = cohort.main(
        [
            "screen",
            "--input",
            str(in_csv),
            "--output-dir",
            str(sym_parent / "should_not_exist_screen"),
            "--offline",
            "--json",
        ]
    )
    assert rc_screen == 20
    assert not (external_root / "should_not_exist_screen").exists()

    # 2) cohort.py qc: --output-dir 位于 symlink 父目录下 -> 拒绝且外部不创建子目录
    clin_csv = tmp_path / "clin.csv"
    pd.DataFrame(
        [{"patient_id": "P1", "os_months": 10.0, "os_event": 1}, {"patient_id": "P2", "os_months": 20.0, "os_event": 0}]
    ).to_csv(clin_csv, index=False)
    rc_qc = cohort.main(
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
            str(sym_parent / "should_not_exist_qc"),
            "--json",
        ]
    )
    assert rc_qc == 20
    assert not (external_root / "should_not_exist_qc").exists()

    # 3) cohort.py 输入路径为 symlink -> 返回 20 拦截
    sym_input = tmp_path / "sym_in.csv"
    os.symlink(in_csv, sym_input)
    rc_sym_in = cohort.main(
        [
            "screen",
            "--input",
            str(sym_input),
            "--output-dir",
            str(tmp_path / "ok_out"),
            "--offline",
            "--json",
        ]
    )
    assert rc_sym_in == 20

    # 4) plotting.py report: --output-dir 父目录为 symlink -> 前置拦截且外部不建目录
    meta_path = _create_valid_run(tmp_path / "run_sym_out")
    spec_path = tmp_path / "spec_sym_out.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "输出父目录 symlink 测试",
                "research_question": "验证前置拦截",
                "verdict": "exploratory",
                "verdict_summary": "探索",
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
    rc_rep = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(sym_parent / "should_not_exist_report"),
            "--json",
        ]
    )
    assert rc_rep == 20
    assert not (external_root / "should_not_exist_report").exists()

    # 5) 206 end < start 与 416 existing_size > max_bytes 边界拦截
    part_bad_end = tmp_path / "bad_end.tsv.part"
    part_bad_end.write_bytes(b"12345")

    class _Bad206Resp:
        status = 206
        headers = {"Content-Range": "bytes 5-3/10", "Content-Length": "2"}

        def geturl(self) -> str:
            return "https://ftp.ncbi.nlm.nih.gov/geo/bad_end.tsv"

        def read(self, size: int = -1) -> bytes:
            return b""

        def __enter__(self) -> _Bad206Resp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _Bad206Opener:
        def open(self, req: urllib.request.Request, timeout: int = 60) -> _Bad206Resp:
            return _Bad206Resp()

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _Bad206Opener())
    with pytest.raises(cohort.CohortError) as ei_end:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/bad_end.tsv",
            tmp_path,
            filename="bad_end.tsv",
            max_bytes=1024,
            resume=True,
            idx=1,
        )
    assert ei_end.value.exit_code == 40

    part_big_416 = tmp_path / "big416.tsv.part"
    part_big_416.write_bytes(b"0123456789")

    class _Big416Opener:
        def open(self, req: urllib.request.Request, timeout: int = 60) -> Any:
            hdrs = Message()
            hdrs["Content-Range"] = "bytes */10"
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", hdrs, None)

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _Big416Opener())
    with pytest.raises(cohort.CohortError) as ei_big416:
        cohort._download_single_url(
            "https://ftp.ncbi.nlm.nih.gov/geo/big416.tsv",
            tmp_path,
            filename="big416.tsv",
            max_bytes=5,
            resume=True,
            idx=2,
        )
    assert ei_big416.value.exit_code == 40
    assert not (tmp_path / "big416.tsv").exists()


def test_plotting_report_inline_figures_with_findings_and_invalid_ref_blocked(
    tmp_path: Path,
) -> None:
    """图文紧贴一一对应：核心发现内直接嵌入对应图表与读图说明，无效图号前置拦截且全量防 XSS。"""
    meta_path = _create_valid_run(tmp_path / "run_inline")
    xss = '<script>alert("fig")</script>'
    spec = {
        "project_title": "图文对应排版验证",
        "research_question": "确认每条核心发现下方紧跟对应图与读图说明",
        "verdict": "confirmed",
        "verdict_summary": "主验证队列支持核心发现",
        "confirmed_findings": [
            {
                "title": f"总生存分析 {xss}",
                "text": "高特征评分与总生存期缩短显著相关（HR=1.85）。",
                "figure_id": "plot1",
            }
        ],
        "exploratory_clues": ["纯字符串旧格式条目继续兼容"],
        "negative_results": [],
        "limitations_and_confounders": ["组织评分不直接等同细胞数量增加"],
        "wetlab_priorities": ["优先开展免疫荧光共定位验证"],
        "figure_titles": {"plot1": f"总生存 Kaplan-Meier 曲线 {xss}"},
        "figure_notes": {"plot1": "横轴为随访时间，纵轴为生存率；红线低于蓝线。"},
    }
    spec_path = tmp_path / "inline_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "out_inline"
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
    sec1_pos = md.index("## 1. 核心发现")
    sec2_pos = md.index("## 2. 证据可信度")
    sec1_body = md[sec1_pos:sec2_pos]
    assert "见图 1" in sec1_body
    assert "![图 1：" in sec1_body
    assert "图 1（" in sec1_body and "读图说明" in sec1_body
    assert "## 6. 核心图表" not in md

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert '<script>alert("fig")</script>' not in html_text
    assert "&lt;script&gt;alert(&quot;fig&quot;)&lt;/script&gt;" in html_text
    h1_pos = html_text.index("<h2>1. 核心发现</h2>")
    h2_pos = html_text.index("<h2>2. 证据可信度</h2>")
    assert "<img src=" in html_text[h1_pos:h2_pos]
    assert "读图说明" in html_text[h1_pos:h2_pos]

    # 绑定不存在的 figure_id -> 前置返回 20 且不生成脏报告
    bad_spec = dict(spec)
    bad_spec["confirmed_findings"] = [{"text": "指向不存在的图", "figure_ids": ["nonexistent_fig"]}]
    bad_spec_path = tmp_path / "bad_inline_spec.json"
    bad_spec_path.write_text(json.dumps(bad_spec, ensure_ascii=False), encoding="utf-8")
    out_bad = tmp_path / "out_bad_inline"
    rc_bad = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(bad_spec_path),
            "--output-dir",
            str(out_bad),
            "--json",
        ]
    )
    assert rc_bad == 20
    assert not (out_bad / "report.md").exists()
    assert not (out_bad / "report.html").exists()


# ---------------------------------------------------------------------------
# 5. 上线前安全审计修复专项单测
# ---------------------------------------------------------------------------


def test_excel_formula_injection_neutralization_and_blank_preserved(tmp_path: Path) -> None:
    """中和 Excel 公式注入，保留纯数字与缺失留空 None，并校验字符串类型与 POSIX 0o600 权限。"""
    assert cohort._sanitize_spreadsheet_text('=HYPERLINK("http://evil","x")').startswith("'")
    assert cohort._sanitize_spreadsheet_text("+cmd|' /C calc'!A0").startswith("'")
    assert cohort._sanitize_spreadsheet_text("@SUM(1+1)").startswith("'")
    assert cohort._sanitize_spreadsheet_text("  =1+1").startswith("'")
    assert cohort._sanitize_spreadsheet_text("\t=1+1").startswith("'")
    assert cohort._sanitize_spreadsheet_text("\r-1").startswith("'")
    assert cohort._sanitize_spreadsheet_text("\n=1+1").startswith("'")
    assert cohort._sanitize_spreadsheet_text(" \n\t+cmd").startswith("'")
    assert cohort._sanitize_spreadsheet_text("-1.23") == "-1.23"
    assert cohort._sanitize_spreadsheet_text("+42.5") == "+42.5"
    assert cohort._sanitize_spreadsheet_text("naive") == "naive"
    assert cohort._sanitize_spreadsheet_text("") == ""

    screening = {
        "has_ambiguity": True,
        "ambiguities": [
            {
                "cohort_id": "=C1",
                "sample_id": "+S1",
                "patient_id": "@P1",
                "field": "treatment_status",
                "issue_type": "conflict",
                "raw_value": '=HYPERLINK("https://evil.example","click")',
                "source": "TableS1",
                "note": "-note",
            },
            {
                "cohort_id": "C2",
                "sample_id": "S2",
                "patient_id": "P2",
                "field": "os_months",
                "issue_type": "missing",
                "raw_value": "",
                "source": "TableS1",
                "note": "缺失留空测试",
            },
        ],
    }
    sc_path = tmp_path / "screening_result.json"
    sc_path.write_text(json.dumps(screening, ensure_ascii=False), encoding="utf-8")
    out_xlsx = tmp_path / "clinical_check.xlsx"
    rc = cohort.main(
        ["template", "--screening", str(sc_path), "--output", str(out_xlsx), "--only-if-ambiguous", "--json"]
    )
    assert rc == 0

    wb = openpyxl.load_workbook(out_xlsx)
    ws = wb["样本与临床信息核对表"]
    assert ws.cell(row=2, column=1).value == "'=C1"
    assert ws.cell(row=2, column=1).data_type == "s"
    assert ws.cell(row=2, column=2).value == "'+S1"
    assert ws.cell(row=2, column=3).value == "'@P1"
    assert str(ws.cell(row=2, column=6).value).startswith("'=HYPERLINK(")
    assert ws.cell(row=2, column=6).data_type == "s"
    assert ws.cell(row=2, column=8).value is None
    assert ws.cell(row=3, column=6).value is None
    assert ws.cell(row=3, column=8).value is None

    if os.name == "posix":
        assert (os.stat(out_xlsx).st_mode & 0o777) == 0o600


def test_matrix_path_relative_traversal_and_dir_symlink_blocked(tmp_path: Path) -> None:
    """清单相对路径越界、矩阵目录内 symlink 子项与 GDC 目录内 symlink 均返回 20 拦截。"""
    outside_mat = tmp_path / "outside.csv"
    outside_mat.write_text("gene,c1\nG1,1\n", encoding="utf-8")

    sub_dir = tmp_path / "manifest_dir"
    sub_dir.mkdir()
    manifest = sub_dir / "manifest.csv"
    pd.DataFrame(
        [
            {
                "cohort_id": "SC1",
                "sample_id": "S1",
                "patient_id": "P1",
                "data_type": "scrna_counts",
                "matrix_path": "../outside.csv",
            }
        ]
    ).to_csv(manifest, index=False)

    # 1) screen 相对 matrix_path 越界 -> 20
    rc_screen = cohort.main(
        ["screen", "--input", str(manifest), "--output-dir", str(tmp_path / "sc_out"), "--offline", "--json"]
    )
    assert rc_screen == 20

    # 2) scrna qc 相对 matrix_path 越界 -> 20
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
            str(tmp_path / "qc_out"),
            "--json",
        ]
    )
    assert rc_qc == 20

    # 3) compute_path_content_sha256 遍历目录时发现 symlink 子项 -> 20 / SYMLINK_FORBIDDEN
    mat_dir = tmp_path / "tenx_dir"
    mat_dir.mkdir()
    (mat_dir / "barcodes.tsv").write_text("C1\n", encoding="utf-8")
    try:
        os.symlink(outside_mat, mat_dir / "matrix.mtx")
    except OSError:
        pytest.skip("当前系统不允许创建符号链接")

    with pytest.raises(cohort.CohortError) as ei_sha:
        cohort.compute_path_content_sha256(mat_dir)
    assert ei_sha.value.exit_code == 20
    assert ei_sha.value.error_code == "SYMLINK_FORBIDDEN"

    # 4) GDC 目录包含 symlink 子文件 -> 20 / SYMLINK_FORBIDDEN
    gdc_dir = tmp_path / "gdc_sym"
    gdc_dir.mkdir()
    os.symlink(outside_mat, gdc_dir / "S1.tsv")
    meta_csv = tmp_path / "gdc_meta.csv"
    pd.DataFrame([{"sample_id": "S1", "patient_id": "P1", "file_name": "S1.tsv"}]).to_csv(
        meta_csv, index=False
    )
    rc_gdc = cohort.main(
        [
            "qc",
            "--purpose",
            "bulk_de",
            "--matrix",
            str(gdc_dir),
            "--metadata",
            str(meta_csv),
            "--sample-col",
            "sample_id",
            "--patient-col",
            "patient_id",
            "--output-dir",
            str(tmp_path / "gdc_out"),
            "--json",
        ]
    )
    assert rc_gdc == 20


def test_plotting_blocks_individual_level_table_preview_but_keeps_summary_table(
    tmp_path: Path,
) -> None:
    """主报告禁止渲染患者个体级底表行明细，汇总级统计表正常预览。"""
    run_dir = tmp_path / "run_priv"
    (run_dir / "tables").mkdir(parents=True)
    (run_dir / "figures").mkdir(parents=True)

    pd.DataFrame([{"endpoint": "OS", "hr": 2.1, "fdr": 0.01}]).to_csv(
        run_dir / "tables/validation_results.csv", index=False
    )
    pd.DataFrame(
        [
            {"patient_id": "PAT_SECRET_001", "score": 1.42, "os_months": 12.0},
            {"patient_id": "PAT_SECRET_002", "score": -0.88, "os_months": 36.0},
        ]
    ).to_csv(run_dir / "tables/patient_scores.csv", index=False)
    pd.DataFrame(
        [{"sample_id": "SAMPLE_SECRET_999", "group": "case", "age": 16}]
    ).to_csv(run_dir / "tables/custom_export.csv", index=False)
    pd.DataFrame(
        [{"case_id": "CASE_SECRET_777", "住院号": "HOSP_888", "value": 3.5}]
    ).to_csv(run_dir / "tables/expanded_fields.csv", index=False)

    img = Image.new("RGB", (600, 400), color=(240, 244, 248))
    img.save(run_dir / "figures/km.png", format="PNG", dpi=(300, 300))
    (run_dir / "figures/km.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>\n',
        encoding="utf-8",
    )
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "run_id": "priv_run",
                "tables": [
                    "tables/validation_results.csv",
                    "tables/patient_scores.csv",
                    "tables/custom_export.csv",
                    "tables/expanded_fields.csv",
                ],
                "figures": [{"id": "km", "png": "figures/km.png", "svg": "figures/km.svg"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "个体明细隔离验证",
                "research_question": "确认主报告不泄露个体行级表",
                "verdict": "confirmed",
                "verdict_summary": "汇总结果显著",
                "confirmed_findings": ["HR=2.1"],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["测试夹具"],
                "wetlab_priorities": ["复核"],
                "figure_notes": {"km": "生存曲线"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_priv"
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

    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    for text in (md_text, html_text):
        assert "PAT_SECRET_001" not in text
        assert "PAT_SECRET_002" not in text
        assert "SAMPLE_SECRET_999" not in text
        assert "CASE_SECRET_777" not in text
        assert "HOSP_888" not in text
        assert "含患者个体级明细，按隐私隔离规则仅离线归档于本地 audit_bundle/tables/，主报告不展示行级明细" in text
        # 汇总级统计表正常预览
        assert "validation_results.csv" in text
        assert "2.1" in text

    # M1: POSIX 下个体级归档底表收紧为 0o600
    if os.name == "posix":
        manifest = json.loads((out_dir / "audit_bundle/bundle_manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["tables"]:
            if entry["is_individual"]:
                archived_p = out_dir / entry["rel_path"]
                assert (os.stat(archived_p).st_mode & 0o777) == 0o600


def test_proxy_userinfo_and_case_insensitive_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """剥离代理 URL 用户凭据段，并对 >=6 字符敏感值执行大小写不敏感脱敏。"""
    monkeypatch.setenv("NCBI_API_KEY", "AbCdEf123456")
    raw_msg = (
        "proxy=http://alice:p@ssword_no@127.0.0.1:7897 "
        "socks=socks5h://proxy_user:topSecret@127.0.0.1:7897/path "
        "key_lower=abcdef123456 key_upper=ABCDEF123456"
    )
    for mod in (cohort, plotting):
        red = mod.redact_text(raw_msg)
        assert "proxy_user:topSecret@" not in red
        assert "socks5h://[REDACTED]@127.0.0.1:7897/path" in red
        assert "alice:" not in red
        assert "abcdef123456" not in red.lower()


def test_download_duplicate_filenames_deduped_and_posix_screen_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多 URL 同文件名自动附加序号防覆写；screen 产物 screening_result.json 收紧为 0o600。"""
    written_names: list[str] = []

    def _fake_dl(
        raw_url: str,
        out_dir: Path,
        *,
        filename: str | None,
        max_bytes: int | None,
        resume: bool,
        idx: int,
    ) -> dict[str, Any]:
        assert filename is not None
        written_names.append(filename)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / filename
        p.write_text(f"data_{idx}", encoding="utf-8")
        return {
            "url": raw_url,
            "upgraded_from_ftp": False,
            "local_path": str(p),
            "size_bytes": p.stat().st_size,
            "sha256": cohort._sha256_file(p),
            "resumed": False,
        }

    monkeypatch.setattr(cohort, "_download_single_url", _fake_dl)
    dl_out = tmp_path / "dl_dup"
    rc = cohort.main(
        [
            "download",
            "--url",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE1/matrix/counts.tsv.gz",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE2/matrix/counts.tsv.gz",
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE3/matrix/counts.tsv.gz",
            "--output-dir",
            str(dl_out),
            "--json",
        ]
    )
    assert rc == 0
    assert written_names == ["counts.tsv.gz", "counts_02.tsv.gz", "counts_03.tsv.gz"]
    assert len(set(written_names)) == 3

    # S1: --urls-file 显式指定重复 filename 也强制去重防覆写
    written_names.clear()
    urls_json = tmp_path / "dup_explicit_urls.json"
    urls_json.write_text(
        json.dumps(
            [
                {"url": "https://ftp.ncbi.nlm.nih.gov/geo/a.tsv", "filename": "same.tsv"},
                {"url": "https://ftp.ncbi.nlm.nih.gov/geo/b.tsv", "filename": "same.tsv"},
            ]
        ),
        encoding="utf-8",
    )
    rc_explicit = cohort.main(
        ["download", "--urls-file", str(urls_json), "--output-dir", str(tmp_path / "dl_exp"), "--json"]
    )
    assert rc_explicit == 0
    assert written_names == ["same.tsv", "same_02.tsv"]

    # 验证 screen 写出 screening_result.json 在 POSIX 下权限为 0o600
    in_csv = tmp_path / "perm_in.csv"
    pd.DataFrame(
        [{"cohort_id": "C1", "sample_id": "S1", "patient_id": "P1", "data_type": "bulk_tpm"}]
    ).to_csv(in_csv, index=False)
    sc_out = tmp_path / "perm_screen"
    rc_sc = cohort.main(
        ["screen", "--input", str(in_csv), "--output-dir", str(sc_out), "--offline", "--json"]
    )
    assert rc_sc == 0
    if os.name == "posix":
        assert (os.stat(sc_out / "screening_result.json").st_mode & 0o777) == 0o600


# ---------------------------------------------------------------------------
# 6. v0.1.1 专项回归单测（R02 / R04-cohort / R06 / R08）
# ---------------------------------------------------------------------------


def test_v011_r02_plotting_ambiguous_bare_id_and_qualified_binding(tmp_path: Path) -> None:
    """R02：多 run 重名 figure_id 裸引用返回 AMBIGUOUS_FIGURE_ID，限定 ID 精准绑定互不覆盖。"""
    def _mk_run(d: Path, run_id: str, rgb: tuple[int, int, int]) -> Path:
        (d / "tables").mkdir(parents=True)
        (d / "figures").mkdir(parents=True)
        pd.DataFrame([{"metric": "HR", "value": 1.5}]).to_csv(d / "tables/res.csv", index=False)
        Image.new("RGB", (600, 400), color=rgb).save(d / "figures/km.png", format="PNG", dpi=(300, 300))
        (d / "figures/km.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg"><text>{run_id}</text></svg>', encoding="utf-8"
        )
        mp = d / "run_meta.json"
        mp.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "tables": ["tables/res.csv"],
                    "figures": [{"id": "km_OS", "png": "figures/km.png", "svg": "figures/km.svg"}],
                }
            ),
            encoding="utf-8",
        )
        return mp

    m1 = _mk_run(tmp_path / "r1", "cohort_a", (210, 50, 50))
    m2 = _mk_run(tmp_path / "r2", "cohort_b", (40, 80, 210))

    spec_ambig = tmp_path / "spec_ambig.json"
    spec_ambig.write_text(
        json.dumps(
            {
                "project_title": "重名图拦截",
                "research_question": "检验裸 ID 歧义拦截",
                "verdict": "confirmed",
                "verdict_summary": "双队列",
                "confirmed_findings": [{"text": "发现 1", "figure_id": "km_OS"}],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["局限"],
                "wetlab_priorities": ["复核"],
                "figure_notes": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_ambig = tmp_path / "out_ambig"
    rc_ambig = plotting.main(
        [
            "report",
            "--runs",
            str(m1),
            str(m2),
            "--summary-spec",
            str(spec_ambig),
            "--output-dir",
            str(out_ambig),
            "--json",
        ]
    )
    assert rc_ambig == 20
    assert not (out_ambig / "report.md").exists()

    spec_ok = tmp_path / "spec_ok.json"
    spec_ok.write_text(
        json.dumps(
            {
                "project_title": "限定图号绑定",
                "research_question": "检验限定 ID 独立配对",
                "verdict": "confirmed",
                "verdict_summary": "双队列独立成立",
                "confirmed_findings": [
                    {"text": "发现 A", "figure_id": "cohort_a:km_OS"},
                    {"text": "发现 B", "figure_id": "cohort_b:km_OS"},
                ],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["局限"],
                "wetlab_priorities": ["复核"],
                "figure_titles": {
                    "cohort_a:km_OS": "队列 A 生存曲线",
                    "cohort_b:km_OS": "队列 B 生存曲线",
                },
                "figure_notes": {
                    "cohort_a:km_OS": "说明 A",
                    "cohort_b:km_OS": "说明 B",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_ok = tmp_path / "out_ok"
    rc_ok = plotting.main(
        [
            "report",
            "--runs",
            str(m1),
            str(m2),
            "--summary-spec",
            str(spec_ok),
            "--output-dir",
            str(out_ok),
            "--json",
        ]
    )
    assert rc_ok == 0
    md = (out_ok / "report.md").read_text(encoding="utf-8")
    assert "队列 A 生存曲线" in md and "队列 B 生存曲线" in md
    assert "说明 A" in md and "说明 B" in md


def test_v011_r04_r06_r08_cohort_patient_epv_conflict_leading_zero_and_no_echo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R04/R06/R08：前导零保留、去重患者 EPV、同患者冲突拦截、NaN/inf 拦截与非法文本零回显。"""
    # 1) 前导零保留 + 重复患者一致折叠
    clin_csv = tmp_path / "clin_dedup.csv"
    clin_csv.write_text(
        "sample_id,patient_id,os_months,os_event\n"
        + "".join(f"SA{i},01,12.0,1\n" for i in range(1, 15))
        + "SB1,1,24.0,0\n",
        encoding="utf-8",
    )
    out_dedup = tmp_path / "out_dedup"
    rc_d = cohort.main(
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
            str(out_dedup),
            "--json",
        ]
    )
    assert rc_d == 0
    rep = json.loads((out_dedup / "qc_report.json").read_text(encoding="utf-8"))
    assert rep["unique_patients"] == 2
    assert rep["n_events"] == 1
    assert rep["max_covariates_epv10"] == 0

    # 2) 同患者结局冲突 -> 20（且不泄露患者原值）
    conflict_csv = tmp_path / "clin_conflict.csv"
    conflict_csv.write_text(
        "patient_id,os_months,os_event\n"
        "SECRET_PID_42,12.0,1\n"
        "SECRET_PID_42,12.0,0\n"
        "P2,24.0,0\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc_c = cohort.main(
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(conflict_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "out_conflict"),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc_c == 20
    assert "SECRET_PID_42" not in captured.out
    assert "SECRET_PID_42" not in captured.err

    # 3) 非法二分类值零回显
    bad_bin = tmp_path / "bad_bin.csv"
    bad_bin.write_text(
        "patient_id,met\nP1,0\nP2,1\nP3,FREE_TEXT_PRIVACY_NOTE\n", encoding="utf-8"
    )
    capsys.readouterr()
    rc_b = cohort.main(
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(bad_bin),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "binary",
            "--event-col",
            "met",
            "--output-dir",
            str(tmp_path / "out_bad_bin"),
            "--json",
        ]
    )
    cap_b = capsys.readouterr()
    assert rc_b == 20
    assert "FREE_TEXT_PRIVACY_NOTE" not in cap_b.out
    assert "FREE_TEXT_PRIVACY_NOTE" not in cap_b.err

    # 4) 含 NaN / inf 的整数矩阵判定 is_raw_integer_counts 为 False
    df_nan = pd.DataFrame({"S1": [10.0, np.nan], "S2": [20.0, 30.0]}, index=["G1", "G2"])
    is_cnt, stats = cohort._check_matrix_is_raw_counts(df_nan)
    assert is_cnt is False and stats["has_non_finite"] is True and stats["n_nan"] == 1

    # 5) confirmed 空发现拦截
    meta_ok = _create_valid_run(tmp_path / "run_empty_conf")
    bad_conf = tmp_path / "bad_conf.json"
    bad_conf.write_text(
        json.dumps(
            {
                "project_title": "空发现校验",
                "research_question": "校验 confirmed 不可无发现",
                "verdict": "confirmed",
                "verdict_summary": "矛盾",
                "confirmed_findings": ["   "],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["局限"],
                "wetlab_priorities": [],
                "figure_notes": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc_conf = plotting.main(
        [
            "report",
            "--runs",
            str(meta_ok),
            "--summary-spec",
            str(bad_conf),
            "--output-dir",
            str(tmp_path / "out_bad_conf"),
            "--json",
        ]
    )
    assert rc_conf == 20


def test_v011_p0_p1_inconclusive_verdict_duplicate_run_id_and_whitelist_preview(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖 P0-3 inconclusive 第四档裁决、P1-2 DUPLICATE_RUN_ID 与汇总表白名单+个体列黑名单双保险。"""
    run_dir = tmp_path / "run_wl"
    (run_dir / "tables").mkdir(parents=True)
    (run_dir / "figures").mkdir(parents=True)
    pd.DataFrame([{"endpoint": "OS", "hr": 1.05, "fdr": 0.62}]).to_csv(
        run_dir / "tables/validation_results.csv", index=False
    )
    # 未命中汇总白名单的普通自定义表 -> 不得预览行内容
    pd.DataFrame([{"col_a": "UNLISTED_ROW_SECRET_1", "val": 9.9}]).to_csv(
        run_dir / "tables/misc_export.csv", index=False
    )
    # 文件名虽含 validation_results，但列名命中新增中文个体黑名单（患者id/门诊号）-> 强制屏蔽
    pd.DataFrame([{"患者id": "PID_CN_999", "门诊号": "OUTPAT_888", "val": 1.2}]).to_csv(
        run_dir / "tables/validation_results_with_pid.csv", index=False
    )
    Image.new("RGB", (600, 400), color=(240, 240, 245)).save(
        run_dir / "figures/km.png", format="PNG", dpi=(300, 300)
    )
    (run_dir / "figures/km.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>', encoding="utf-8"
    )
    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "run_id": "val_inc_1",
                "tables": [
                    "tables/validation_results.csv",
                    "tables/misc_export.csv",
                    "tables/validation_results_with_pid.csv",
                ],
                "figures": [{"id": "km", "png": "figures/km.png", "svg": "figures/km.svg"}],
            }
        ),
        encoding="utf-8",
    )

    spec_inc = tmp_path / "spec_inc.json"
    spec_inc.write_text(
        json.dumps(
            {
                "project_title": "证据不足暂无法裁决测试",
                "research_question": "样本量不足场景的诚实定性",
                "verdict": "inconclusive",
                "verdict_summary": "跨平台覆盖率偏低且有效事件数不足，暂无法裁决原假说是否成立。",
                "confirmed_findings": [],
                "exploratory_clues": [],
                "negative_results": [],
                "limitations_and_confounders": ["样本量与覆盖率均未达确证门槛"],
                "wetlab_priorities": [],
                "figure_notes": {"km": "置信区间宽，暂无法下结论"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_inc = tmp_path / "out_inc"
    rc = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_inc),
            "--output-dir",
            str(out_inc),
            "--json",
        ]
    )
    assert rc == 0
    md = (out_inc / "report.md").read_text(encoding="utf-8")
    html_text = (out_inc / "report.html").read_text(encoding="utf-8")

    assert "证据不足 / 暂无法裁决" in md
    assert "统计学不显著不自动等同于证明假说错误" in md
    assert "## 5. 止损与补齐数据建议" in md
    assert "暂不建议直接投入湿实验" in md
    assert "badge-inconclusive" in html_text

    # 白名单汇总表正常预览，非白名单表与含中文个体黑名单列的表均禁止行级预览
    for txt in (md, html_text):
        assert "1.05" in txt and "0.62" in txt
        assert "UNLISTED_ROW_SECRET_1" not in txt
        assert "PID_CN_999" not in txt
        assert "OUTPAT_888" not in txt

    # 验证重复 run_id 精确返回 DUPLICATE_RUN_ID
    run2 = _create_valid_run(tmp_path / "run_dup_check")
    run2_data = json.loads(run2.read_text(encoding="utf-8"))
    run2_data["run_id"] = "val_inc_1"
    run2.write_text(json.dumps(run2_data, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()
    rc_dup = plotting.main(
        [
            "report",
            "--runs",
            str(meta_path),
            str(run2),
            "--summary-spec",
            str(spec_inc),
            "--output-dir",
            str(tmp_path / "out_dup_err"),
            "--json",
        ]
    )
    cap = capsys.readouterr()
    assert rc_dup == 20
    assert json.loads(cap.out)["error_code"] == "DUPLICATE_RUN_ID"


def test_v011_p1_cohort_empty_patients_20_and_epv_minus_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖 P1-4 空有效患者返回 20/NO_VALID_PATIENTS 与 P1-5 EPV 扣除特征评分 1 自由度。"""
    # 1) patient_id 全为空白 -> 返回 20 / NO_VALID_PATIENTS（绝不抛 KeyError）
    empty_pid_csv = tmp_path / "empty_pid.csv"
    empty_pid_csv.write_text(
        "sample_id,patient_id,os_months,os_event\n"
        "S1,,12.0,1\n"
        "S2,   ,24.0,0\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc_empty = cohort.main(
        [
            "qc",
            "--purpose",
            "clinical_outcome",
            "--metadata",
            str(empty_pid_csv),
            "--patient-col",
            "patient_id",
            "--endpoint-type",
            "time_to_event",
            "--time-col",
            "os_months",
            "--event-col",
            "os_event",
            "--output-dir",
            str(tmp_path / "out_empty_pid"),
            "--json",
        ]
    )
    cap_e = capsys.readouterr()
    assert rc_empty == 20
    assert json.loads(cap_e.out)["error_code"] == "NO_VALID_PATIENTS"

    # 2) binary: 10 阳性 10 阴性 -> max_covariates_epv10 == 0；20 阳性 20 阴性 -> == 1
    bin10_csv = tmp_path / "bin10.csv"
    pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(1, 21)],
            "met": [1] * 10 + [0] * 10,
        }
    ).to_csv(bin10_csv, index=False)
    out_b10 = tmp_path / "out_b10"
    assert (
        cohort.main(
            [
                "qc",
                "--purpose",
                "clinical_outcome",
                "--metadata",
                str(bin10_csv),
                "--patient-col",
                "patient_id",
                "--endpoint-type",
                "binary",
                "--event-col",
                "met",
                "--output-dir",
                str(out_b10),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads((out_b10 / "qc_report.json").read_text(encoding="utf-8"))["max_covariates_epv10"] == 0

    bin20_csv = tmp_path / "bin20.csv"
    pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(1, 41)],
            "met": [1] * 20 + [0] * 20,
        }
    ).to_csv(bin20_csv, index=False)
    out_b20 = tmp_path / "out_b20"
    assert (
        cohort.main(
            [
                "qc",
                "--purpose",
                "clinical_outcome",
                "--metadata",
                str(bin20_csv),
                "--patient-col",
                "patient_id",
                "--endpoint-type",
                "binary",
                "--event-col",
                "met",
                "--output-dir",
                str(out_b20),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads((out_b20 / "qc_report.json").read_text(encoding="utf-8"))["max_covariates_epv10"] == 1

    # 3) time_to_event 20 事件 -> == 1；continuous 25 例 -> == 1
    surv20_csv = tmp_path / "surv20.csv"
    pd.DataFrame(
        {
            "patient_id": [f"P{i:02d}" for i in range(1, 26)],
            "os_months": [float(i) for i in range(1, 26)],
            "os_event": [1] * 20 + [0] * 5,
            "sev": [float(i) * 0.5 for i in range(1, 26)],
        }
    ).to_csv(surv20_csv, index=False)
    out_s20 = tmp_path / "out_s20"
    assert (
        cohort.main(
            [
                "qc",
                "--purpose",
                "clinical_outcome",
                "--metadata",
                str(surv20_csv),
                "--patient-col",
                "patient_id",
                "--endpoint-type",
                "time_to_event",
                "--time-col",
                "os_months",
                "--event-col",
                "os_event",
                "--output-dir",
                str(out_s20),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads((out_s20 / "qc_report.json").read_text(encoding="utf-8"))["max_covariates_epv10"] == 1

    out_c25 = tmp_path / "out_c25"
    assert (
        cohort.main(
            [
                "qc",
                "--purpose",
                "clinical_outcome",
                "--metadata",
                str(surv20_csv),
                "--patient-col",
                "patient_id",
                "--endpoint-type",
                "continuous",
                "--value-col",
                "sev",
                "--output-dir",
                str(out_c25),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads((out_c25 / "qc_report.json").read_text(encoding="utf-8"))["max_covariates_epv10"] == 1


# ---------------------------------------------------------------------------
# 7. v0.1.2 专项白盒单测：HTML Base64 PNG 内嵌与脱敏隔离
# ---------------------------------------------------------------------------


def test_v012_html_inline_png_not_corrupted_by_secret_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """脱敏规则仅作用于文本区，即使环境变量命中 PNG Base64 头部/内部子串也绝不损坏内嵌位图，且 manifest/md 零 Base64 膨胀。"""
    meta_path = _create_valid_run(tmp_path / "run_inline_redact")
    raw_png = (tmp_path / "run_inline_redact/figures/plot1.png").read_bytes()
    b64_png = base64.b64encode(raw_png).decode("ascii")
    mid_slice = b64_png[20:32]

    # 故意将两个环境变量分别设为 PNG Base64 魔数头与内部片段，测试脱敏与位图隔离
    monkeypatch.setenv("NCBI_API_KEY", "iVBORw0KGgo")
    monkeypatch.setenv("OPENAI_API_KEY", mid_slice)

    spec_path = tmp_path / "spec_inline_redact.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": f"脱敏隔离测试 iVBORw0KGgo {mid_slice}",
                "research_question": "确认 Base64 图片字节流不受 redact_text 破坏",
                "verdict": "exploratory",
                "verdict_summary": f"文本中的密钥 {mid_slice} 应被脱敏，图片字节不得受损。",
                "confirmed_findings": [],
                "exploratory_clues": [{"title": "线索", "text": "见图 1。", "figure_id": "plot1"}],
                "negative_results": [],
                "limitations_and_confounders": ["单测样本"],
                "wetlab_priorities": [],
                "figure_notes": {"plot1": "图注中出现 iVBORw0KGgo 也应被脱敏"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_inline_redact"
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

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert not re.search(r"<svg\b", html_text, re.I)

    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert len(img_srcs) == 1
    assert img_srcs[0].startswith("data:image/png;base64,")
    decoded = base64.b64decode(img_srcs[0].split(",", 1)[1], validate=True)
    assert hashlib.sha256(decoded).hexdigest() == hashlib.sha256(raw_png).hexdigest()

    # 去除合法内嵌图 src 后，整篇 HTML 文本中两个敏感值均已彻底脱敏
    html_without_img_src = re.sub(
        r'(<img\b[^>]*\bsrc=")data:image/png;base64,[A-Za-z0-9+/=]+(")',
        r"\1<IMG_DATA>\2",
        html_text,
    )
    assert "iVBORw0KGgo" not in html_without_img_src
    assert mid_slice not in html_without_img_src
    assert "[REDACTED]" in html_without_img_src

    # bundle_manifest.json 与 report.md 不含 Base64 字符串且保持既定字段结构
    manifest_raw = (out_dir / "audit_bundle/bundle_manifest.json").read_text(encoding="utf-8")
    assert "data:image/png;base64," not in manifest_raw
    assert b64_png[:24] not in manifest_raw
    manifest = json.loads(manifest_raw)
    assert len(manifest["figures"]) == 1
    assert set(manifest["figures"][0].keys()) == {
        "run_id",
        "id",
        "rel_png",
        "rel_vector",
        "vector_kind",
        "png_sha256",
        "vector_sha256",
    }

    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "data:image/png;base64," not in md_text
    assert "audit_bundle/figures/" in md_text


def test_v012_render_html_figure_card_rejects_non_png_data_uri() -> None:
    """_render_html_figure_card 仅允许严格 4 字符对齐且具 PNG 魔数头的 Base64 Data URI。"""
    fig = {
        "id": "plot1",
        "fig_num": 1,
        "display_title": "测试图",
        "note": "读图说明",
        "rel_png": "audit_bundle/figures/r01_u_01_plot1.png",
        "rel_vector": "audit_bundle/figures/r01_u_01_plot1.svg",
    }
    bad_uris = [
        "",
        "audit_bundle/figures/r01_u_01_plot1.png",
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
        "data:image/png;base64,AAAA",  # 合法 Base64 但非 PNG 魔数头
        "data:image/png;base64,iVBORw0KGgo",  # 长度非 4 的倍数
        "data:image/png;base64,iVBORw0KGgoA=",  # 错误 padding 与非 4 字节对齐
        'data:image/png;base64,iVBORw0KGgo=" onerror="alert(1)',
    ]
    for bad in bad_uris:
        with pytest.raises(plotting.PlottingError) as ei:
            plotting._render_html_figure_card(fig, bad)
        assert ei.value.exit_code == 20
        assert ei.value.error_code == "INVALID_INLINE_PNG_DATA_URI"

    # 8 字节 PNG 魔数的标准 4 字符对齐 Base64 应放行
    valid_card = plotting._render_html_figure_card(fig, "data:image/png;base64,iVBORw0KGgo=")
    assert 'src="data:image/png;base64,iVBORw0KGgo="' in valid_card


def test_v012_fake_png_blocked_preflight_and_unlinked_figure_inlined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """伪装非 PNG 文件在阶段 1 被 INVALID_PNG_FILE 拦截且零脏文件；unlinked_figures 分支同样正确内联 Base64 PNG。"""
    # 1) 伪装文本为 .png -> 阶段 1 拦截，返回 20 / INVALID_PNG_FILE，且不创建输出目录
    bad_run = tmp_path / "run_fake_png"
    (bad_run / "tables").mkdir(parents=True)
    (bad_run / "figures").mkdir(parents=True)
    pd.DataFrame([{"metric": "HR", "value": 1.2}]).to_csv(bad_run / "tables/res.csv", index=False)
    (bad_run / "figures/fake.png").write_text("NOT_A_REAL_PNG_SECRET_TEXT\n", encoding="utf-8")
    (bad_run / "figures/fake.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>\n', encoding="utf-8"
    )
    bad_meta = bad_run / "run_meta.json"
    bad_meta.write_text(
        json.dumps(
            {
                "run_id": "fake_png_run",
                "tables": ["tables/res.csv"],
                "figures": [{"id": "fake", "png": "figures/fake.png", "svg": "figures/fake.svg"}],
            }
        ),
        encoding="utf-8",
    )
    spec_path = tmp_path / "spec_unlinked.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "非 PNG 拦截与未绑定图表内联测试",
                "research_question": "检验前置 PNG 魔数拦截与 unlinked_figures Base64 内联",
                "verdict": "exploratory",
                "verdict_summary": "探索线索",
                "confirmed_findings": [],
                "exploratory_clues": ["未显式绑定 figure_id 的纯文本线索"],
                "negative_results": [],
                "limitations_and_confounders": ["单元测试"],
                "wetlab_priorities": [],
                "figure_notes": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_fake = tmp_path / "out_fake_png"
    capsys.readouterr()
    rc_fake = plotting.main(
        [
            "report",
            "--runs",
            str(bad_meta),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_fake),
            "--json",
        ]
    )
    cap_fake = capsys.readouterr()
    assert rc_fake == 20
    assert json.loads(cap_fake.out)["error_code"] == "INVALID_PNG_FILE"
    assert not out_fake.exists()

    # 2) 合法 PNG 但不绑定到任何 finding（走 unlinked_figures 分支）-> 同样正确内联 Base64 PNG
    good_meta = _create_valid_run(tmp_path / "run_unlinked_ok")
    expected_bytes = (tmp_path / "run_unlinked_ok/figures/plot1.png").read_bytes()
    out_unlinked = tmp_path / "out_unlinked_ok"
    rc_ok = plotting.main(
        [
            "report",
            "--runs",
            str(good_meta),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_unlinked),
            "--json",
        ]
    )
    assert rc_ok == 0
    html_text = (out_unlinked / "report.html").read_text(encoding="utf-8")
    assert "配套核心图表与读图说明" in html_text
    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert len(img_srcs) == 1
    assert img_srcs[0].startswith("data:image/png;base64,iVBORw0KGgo")
    decoded = base64.b64decode(img_srcs[0].split(",", 1)[1], validate=True)
    assert hashlib.sha256(decoded).hexdigest() == hashlib.sha256(expected_bytes).hexdigest()


# ---------------------------------------------------------------------------
# 8. v0.2.0 专项白盒单测：cohort 分选腔室核查与 plotting formal 证据链门禁
# ---------------------------------------------------------------------------


def test_v020_cohort_cell_sorting_audit_orthogonal_and_capability_downgrade(
    tmp_path: Path,
) -> None:
    """验证分选策略×测序材料正交双维度判定、capabilities['scrna'] 同步降级/阻断与 group_value_counts。"""
    # 1) 不兼容腔室 + nuclei 正交共存
    audit_incompat, warns_incompat = cohort._evaluate_cell_sorting_audit(
        "cd45_enriched", "nuclei", "PMID:12345 FACS CD45+ snRNA-seq", "malignant_epithelial"
    )
    assert audit_incompat["cell_sorting"] == "cd45_enriched"
    assert audit_incompat["sequencing_material"] == "nuclei"
    assert audit_incompat["compartment_compatible"] is False
    assert audit_incompat["recommendation_status"] == "incompatible_compartment"
    assert any("不兼容" in w for w in warns_incompat)
    assert any("nuclei" in w or "单细胞核" in w for w in warns_incompat)

    caps = cohort._infer_capabilities({"scrna_counts"}, unique_patients=8, has_outcome=False)
    assert caps["scrna"]["eligible"] is True and caps["scrna"]["mode"] == "standard"
    cohort._apply_sorting_audit_to_capabilities(caps, audit_incompat)
    assert caps["scrna"]["eligible"] is False
    assert caps["scrna"]["mode"] == "incompatible_compartment"

    # 2) unsorted 但缺 sorting_evidence -> 最高 exploratory_only；补齐证据 -> standard
    audit_no_ev, _ = cohort._evaluate_cell_sorting_audit(
        "unsorted", "whole_cell", "", "malignant_epithelial"
    )
    assert audit_no_ev["recommendation_status"] == "exploratory_only"
    caps_no_ev = cohort._infer_capabilities({"scrna_counts"}, unique_patients=8, has_outcome=False)
    cohort._apply_sorting_audit_to_capabilities(caps_no_ev, audit_no_ev)
    assert caps_no_ev["scrna"]["mode"] == "exploratory_only"

    audit_std, _ = cohort._evaluate_cell_sorting_audit(
        "unsorted", "whole_cell", "GEO GSE152048 Methods", "malignant_epithelial"
    )
    assert audit_std["compartment_compatible"] is True
    assert audit_std["recommendation_status"] == "standard"

    # 3) group_value_counts 完整记录 NA / Other / Unknown
    counts = cohort._compute_group_value_counts(
        pd.Series(["Unknown", "Other", "control", "control", None, "  "])
    )
    assert counts == {"Unknown": 1, "Other": 1, "control": 2, "NA": 2}


def _make_unit_formal_assets(
    tmp_path: Path,
    *,
    audit_overrides: dict[str, Any] | None = None,
    table_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    run_dir = tmp_path / "formal_run"
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)

    in_csv = run_dir / "inputs" / "expr.csv"
    in_csv.write_text("gene,S1,S2\nG1,1.0,2.0\n", encoding="utf-8")

    rows = table_rows or [
        {
            "endpoint": "OS",
            "model": "multivariate",
            "n_patients": 50,
            "n_events": 22,
            "hr": 0.62,
            "ci_lower": 0.41,
            "ci_upper": 0.93,
            "beta": -0.48,
            "p_value": 0.008,
            "bh_fdr": 0.02,
        },
        {
            "endpoint": "RFS",
            "model": "multivariate",
            "n_patients": 50,
            "n_events": 14,
            "hr": 1.15,
            "ci_lower": 0.78,
            "ci_upper": 1.69,
            "beta": 0.14,
            "p_value": 0.11,
            "bh_fdr": 0.18,
        },
    ]
    pd.DataFrame(rows).to_csv(run_dir / "tables" / "03_validation_results.csv", index=False)

    png_path = run_dir / "figures" / "fig1.png"
    Image.new("RGB", (600, 400), color=(30, 90, 150)).save(png_path, format="PNG", dpi=(300, 300))
    svg_path = run_dir / "figures" / "fig1.svg"
    svg_path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"></svg>\n', encoding="utf-8")

    audit: dict[str, Any] = {
        "source_data": "tables/03_validation_results.csv",
        "clipped_significant_points": 0,
        "plotted_color_categories": ["High", "Low"],
        "legend_color_categories": ["High", "Low"],
        "x_axis_units": ["HR"],
        "omitted_opposing_members": 0,
    }
    if audit_overrides:
        audit.update(audit_overrides)

    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": "validation.py",
                "run_id": "u_formal_1",
                "seed": 42,
                "parameters": {},
                "input_files": [
                    {
                        "role": "matrix",
                        "path": str(in_csv),
                        "sha256": plotting._sha256_file(in_csv),
                    }
                ],
                "tables": ["tables/03_validation_results.csv"],
                "figures": [
                    {
                        "id": "fig1",
                        "png": "figures/fig1.png",
                        "svg": "figures/fig1.svg",
                        "png_sha256": plotting._sha256_file(png_path),
                        "svg_sha256": plotting._sha256_file(svg_path),
                        "audit": audit,
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    rt_path = tmp_path / "redteam.json"
    rt_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "reviewer_isolated": True,
                "status": "PASS",
                "p0_open_count": 0,
                "reviewed_runs": ["u_formal_1"],
                "reviewed_table_hashes": {
                    "u_formal_1:tables/03_validation_results.csv": plotting._sha256_file(
                        run_dir / "tables" / "03_validation_results.csv"
                    )
                },
                "checklist": {k: True for k in plotting.STANDARD_REDTEAM_CHECKLIST_KEYS},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"meta": meta_path, "redteam": rt_path, "svg": svg_path, "in_csv": in_csv}


def test_v020_plotting_formal_direction_nonfinite_fidelity_and_xss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """白盒核查 formal 模式下方向相反、NaN 拦截、5 禁令细分、SVG 篡改、否定词放行与 HTML 事实卡 XSS 转义。"""
    assets = _make_unit_formal_assets(tmp_path / "case_dir")

    def _run_spec(spec_obj: dict[str, Any], out_name: str, meta_p: Path | None = None, rt_p: Path | None = None) -> tuple[int, dict[str, Any]]:
        sp = tmp_path / f"{out_name}_spec.json"
        sp.write_text(json.dumps(spec_obj, ensure_ascii=False), encoding="utf-8")
        capsys.readouterr()
        rc = plotting.main(
            [
                "report",
                "--mode",
                "formal",
                "--redteam-review",
                str(rt_p or assets["redteam"]),
                "--runs",
                str(meta_p or assets["meta"]),
                "--summary-spec",
                str(sp),
                "--output-dir",
                str(tmp_path / out_name),
                "--json",
            ]
        )
        out = capsys.readouterr().out
        return rc, json.loads(out)

    base_spec: dict[str, Any] = {
        "project_title": "Formal 白盒校验",
        "research_question": "检验保护性 HR 与次要终点未显著表述",
        "verdict": "confirmed",
        "verdict_summary": "OS 呈保护性负向关联，RFS 未达显著。",
        "confirmed_findings": [
            {"title": "OS 保护效应", "text": "高分与死亡风险降低相关。", "figure_id": "fig1"}
        ],
        "exploratory_clues": [
            {"title": "RFS 探索", "text": "未观察到显著正相关，暂不作确证结论。", "figure_id": "fig1"}
        ],
        "negative_results": [],
        "limitations_and_confounders": ["单测样本局限"],
        "wetlab_priorities": ["小规模验证"],
        "figure_notes": {"fig1": "森林图"},
        "fact_bindings": [
            {
                "binding_id": "fb_os_<script>alert(1)</script>",
                "finding_index": 0,
                "finding_category": "confirmed",
                "run_id": "u_formal_1",
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "OS", "model": "multivariate"},
                "effect_col": "hr",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": True,
                "claimed_direction": "negative",
            },
            {
                "binding_id": "fb_rfs",
                "finding_index": 0,
                "finding_category": "exploratory",
                "run_id": "u_formal_1",
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "RFS", "model": "multivariate"},
                "effect_col": "hr",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": False,
                "claimed_direction": "positive",
            },
        ],
    }

    # 1) 合法通过：否定词“未观察到显著正相关”放行 + HR=0.62 对应 negative + HTML 事实卡 XSS 全量转义
    rc_ok, pay_ok = _run_spec(base_spec, "out_ok")
    assert rc_ok == 0 and pay_ok["delivery_mode"] == "formal"
    html_ok = (tmp_path / "out_ok" / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_ok
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_ok
    assert "0.62" in html_ok and "0.02" in html_ok

    # 2) OR/HR 以 1.0 为界：HR=0.62 (<1.0) 却宣称 positive -> CLAIM_CONTRADICTS_TABLE
    spec_wrong_dir = json.loads(json.dumps(base_spec))
    spec_wrong_dir["fact_bindings"][0]["claimed_direction"] = "positive"
    rc_dir, pay_dir = _run_spec(spec_wrong_dir, "out_wrong_dir")
    assert rc_dir == 20 and pay_dir["error_code"] == "CLAIM_CONTRADICTS_TABLE"

    # 3) fdr_col 指定为未校正列 p_value -> 不在白名单内 -> FACT_BINDING_FDR_INVALID_COL
    spec_raw_p = json.loads(json.dumps(base_spec))
    spec_raw_p["fact_bindings"][0]["fdr_col"] = "p_value"
    rc_p, pay_p = _run_spec(spec_raw_p, "out_raw_p")
    assert rc_p == 20 and pay_p["error_code"] == "FACT_BINDING_FDR_INVALID_COL"

    # 4) 底表含 NaN -> FACT_BINDING_NON_FINITE
    assets_nan = _make_unit_formal_assets(
        tmp_path / "case_nan",
        table_rows=[
            {
                "endpoint": "OS",
                "model": "multivariate",
                "hr": float("nan"),
                "ci_lower": 0.4,
                "ci_upper": 0.9,
                "bh_fdr": 0.01,
            },
            {
                "endpoint": "RFS",
                "model": "multivariate",
                "hr": 1.15,
                "ci_lower": 0.78,
                "ci_upper": 1.69,
                "bh_fdr": 0.18,
            },
        ],
    )
    rc_nan, pay_nan = _run_spec(base_spec, "out_nan", meta_p=assets_nan["meta"], rt_p=assets_nan["redteam"])
    assert rc_nan == 20 and pay_nan["error_code"] == "FACT_BINDING_NON_FINITE"

    # 5) 图表保真度 5 禁令：热图未声明截断、多横轴量纲、图例漏色、Excel 源数据均返回 FIGURE_FIDELITY_VIOLATION
    for tag, bad_audit in (
        ("heatmap", {"heatmap_vmax": 2.0, "data_abs_max": 5.0, "explicit_clip_annotated": False}),
        ("xunits", {"x_axis_units": ["HR", "Beta"]}),
        ("legend", {"plotted_color_categories": ["High", "Low", "Mid"], "legend_color_categories": ["High", "Low"]}),
        ("xlsx", {"source_data": "tables/plot.xlsx"}),
        ("opposing", {"omitted_opposing_members": 2}),
    ):
        a_bad = _make_unit_formal_assets(tmp_path / f"case_{tag}", audit_overrides=bad_audit)
        rc_b, pay_b = _run_spec(base_spec, f"out_{tag}", meta_p=a_bad["meta"], rt_p=a_bad["redteam"])
        assert rc_b == 20 and pay_b["error_code"] == "FIGURE_FIDELITY_VIOLATION", f"{tag}: {pay_b}"

    # 热图截断但显式标注 explicit_clip_annotated=True 应放行
    a_clip_ok = _make_unit_formal_assets(
        tmp_path / "case_clip_ok",
        audit_overrides={"heatmap_vmax": 2.0, "data_abs_max": 5.0, "explicit_clip_annotated": True},
    )
    rc_clip_ok, _ = _run_spec(base_spec, "out_clip_ok", meta_p=a_clip_ok["meta"], rt_p=a_clip_ok["redteam"])
    assert rc_clip_ok == 0

    # 6) 事后修改 SVG -> FIGURE_HASH_MISMATCH
    a_svg = _make_unit_formal_assets(tmp_path / "case_svg_tamper")
    a_svg["svg"].write_text('<svg xmlns="http://www.w3.org/2000/svg"><!-- tampered --></svg>\n', encoding="utf-8")
    rc_svg, pay_svg = _run_spec(base_spec, "out_svg_tamper", meta_p=a_svg["meta"], rt_p=a_svg["redteam"])
    assert rc_svg == 20 and pay_svg["error_code"] == "FIGURE_HASH_MISMATCH"
    assert not (tmp_path / "out_svg_tamper").exists()


def test_v020_formal_dir_input_missing_hashes_oob_privacy_index_and_bulk_noise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖 P0-1/P0-2/P0-3/P1-3/P2：10x 目录输入、缺字段阻断、越界无泄露、隐私表拦截、索引越界与纯 Bulk 无噪声告警。"""
    singlecell_mod = _load_script_module("bds_singlecell_hash_ref", "singlecell.py")

    # 1) P0-1 + P2(反斜杠跨平台归一化)：10x 目录型输入哈希与 singlecell.compute_content_sha256 字节级一致
    assets_dir = _make_unit_formal_assets(tmp_path / "case_10x_dir")
    run_dir = assets_dir["meta"].parent
    tenx_dir = run_dir / "inputs" / "tenx_sample_01"
    tenx_dir.mkdir(parents=True, exist_ok=True)
    (tenx_dir / "matrix.mtx").write_text("%%MatrixMarket\n1 1 1\n1 1 7\n", encoding="utf-8")
    (tenx_dir / "features.tsv").write_text("G1\tTP53\tGene Expression\n", encoding="utf-8")
    (tenx_dir / "barcodes.tsv").write_text("C1-1\n", encoding="utf-8")
    (tenx_dir / ".DS_Store").write_text("ignored_hidden", encoding="utf-8")

    expected_dir_sha = singlecell_mod.compute_content_sha256(tenx_dir)
    assert plotting._compute_path_content_sha256(tenx_dir) == expected_dir_sha

    meta_obj = json.loads(assets_dir["meta"].read_text(encoding="utf-8"))
    meta_obj["input_files"] = [
        {"role": "matrix_dir", "path": "inputs\\tenx_sample_01", "sha256": expected_dir_sha}
    ]
    meta_obj["tables"] = [".\\tables\\03_validation_results.csv"]
    assets_dir["meta"].write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    valid_spec = {
        "project_title": "目录型输入与安全门禁白盒验证",
        "research_question": "检验目录型输入与隐私/越界/索引防线",
        "verdict": "confirmed",
        "verdict_summary": "OS 达显著。",
        "confirmed_findings": [{"title": "OS", "text": "高分与死亡风险降低相关。", "figure_id": "fig1"}],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["单元测试"],
        "wetlab_priorities": ["小规模验证"],
        "figure_notes": {"fig1": "森林图"},
        "fact_bindings": [
            {
                "binding_id": "fb_os",
                "finding_index": 0,
                "finding_category": "confirmed",
                "run_id": "u_formal_1",
                "table": "tables\\03_validation_results.csv",
                "row_filter": {"endpoint": "OS", "model": "multivariate"},
                "effect_col": "hr",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": True,
                "claimed_direction": "negative",
            }
        ],
    }

    def _run_formal_case(meta_p: Path, rt_p: Path, spec_dict: dict[str, Any], out_name: str) -> tuple[int, dict[str, Any], str]:
        sp = tmp_path / f"{out_name}_spec.json"
        sp.write_text(json.dumps(spec_dict, ensure_ascii=False), encoding="utf-8")
        capsys.readouterr()
        rc = plotting.main(
            [
                "report",
                "--mode",
                "formal",
                "--redteam-review",
                str(rt_p),
                "--runs",
                str(meta_p),
                "--summary-spec",
                str(sp),
                "--output-dir",
                str(tmp_path / out_name),
                "--json",
            ]
        )
        captured = capsys.readouterr()
        return rc, json.loads(captured.out), captured.err

    rc_dir_ok, pay_dir_ok, _ = _run_formal_case(assets_dir["meta"], assets_dir["redteam"], valid_spec, "out_dir_ok")
    assert rc_dir_ok == 0 and pay_dir_ok["delivery_mode"] == "formal"

    # 修改目录内文件 -> INPUT_HASH_MISMATCH 且绝不泄露 actual_sha256
    (tenx_dir / "matrix.mtx").write_text("%%MatrixMarket\n1 1 1\n1 1 99\n", encoding="utf-8")
    tampered_sha = plotting._compute_path_content_sha256(tenx_dir)
    rc_dir_bad, pay_dir_bad, err_dir_bad = _run_formal_case(
        assets_dir["meta"], assets_dir["redteam"], valid_spec, "out_dir_tampered"
    )
    assert rc_dir_bad == 20 and pay_dir_bad["error_code"] == "INPUT_HASH_MISMATCH"
    assert "actual_sha256" not in pay_dir_bad["details"]
    assert tampered_sha not in json.dumps(pay_dir_bad) and tampered_sha not in err_dir_bad

    # 2) P0-2：空 input_files / 缺 png_sha256 / 缺 svg_sha256 均强制阻断（不可静默跳过）
    a_empty_in = _make_unit_formal_assets(tmp_path / "case_empty_in")
    m_empty = json.loads(a_empty_in["meta"].read_text(encoding="utf-8"))
    m_empty["input_files"] = []
    a_empty_in["meta"].write_text(json.dumps(m_empty, ensure_ascii=False), encoding="utf-8")
    rc_ei, pay_ei, _ = _run_formal_case(a_empty_in["meta"], a_empty_in["redteam"], valid_spec, "out_empty_in")
    assert rc_ei == 20 and pay_ei["error_code"] == "INPUT_HASH_MISMATCH"

    a_no_png_sha = _make_unit_formal_assets(tmp_path / "case_no_png_sha")
    m_np = json.loads(a_no_png_sha["meta"].read_text(encoding="utf-8"))
    m_np["figures"][0].pop("png_sha256", None)
    a_no_png_sha["meta"].write_text(json.dumps(m_np, ensure_ascii=False), encoding="utf-8")
    rc_np, pay_np, _ = _run_formal_case(a_no_png_sha["meta"], a_no_png_sha["redteam"], valid_spec, "out_no_png_sha")
    assert rc_np == 20 and pay_np["error_code"] == "FIGURE_HASH_MISMATCH"
    assert "actual_png_sha256" not in pay_np["details"]

    a_no_svg_sha = _make_unit_formal_assets(tmp_path / "case_no_svg_sha")
    m_ns = json.loads(a_no_svg_sha["meta"].read_text(encoding="utf-8"))
    m_ns["figures"][0].pop("svg_sha256", None)
    a_no_svg_sha["meta"].write_text(json.dumps(m_ns, ensure_ascii=False), encoding="utf-8")
    rc_ns, pay_ns, _ = _run_formal_case(a_no_svg_sha["meta"], a_no_svg_sha["redteam"], valid_spec, "out_no_svg_sha")
    assert rc_ns == 20 and pay_ns["error_code"] == "FIGURE_HASH_MISMATCH"

    # 3) P0-3：越界 input_files[*].path -> ASSET_PATH_OUT_OF_BOUNDS 且不泄露越界绝对路径或 actual_sha256
    outside_secret = tmp_path / "outside_secret_dir" / "secret_host_file.txt"
    outside_secret.parent.mkdir(parents=True, exist_ok=True)
    outside_secret.write_text("TOP_SECRET_OUTSIDE_CONTENT\n", encoding="utf-8")
    outside_sha = plotting._sha256_file(outside_secret)

    a_oob = _make_unit_formal_assets(tmp_path / "case_oob_input")
    m_oob = json.loads(a_oob["meta"].read_text(encoding="utf-8"))
    m_oob["input_files"] = [{"role": "matrix", "path": str(outside_secret), "sha256": outside_sha}]
    a_oob["meta"].write_text(json.dumps(m_oob, ensure_ascii=False), encoding="utf-8")
    rc_oob, pay_oob, err_oob = _run_formal_case(a_oob["meta"], a_oob["redteam"], valid_spec, "out_oob_in")
    assert rc_oob == 20 and pay_oob["error_code"] == "ASSET_PATH_OUT_OF_BOUNDS"
    assert str(outside_secret) not in json.dumps(pay_oob)
    assert str(outside_secret) not in err_oob
    assert outside_sha not in json.dumps(pay_oob)
    assert "actual_sha256" not in pay_oob["details"]

    # 4) P1-3(a)：fact_bindings 绑定个体级隐私表 patient_scores.csv -> FACT_BINDING_PRIVACY_FORBIDDEN
    a_priv = _make_unit_formal_assets(tmp_path / "case_priv_bind")
    priv_csv = a_priv["meta"].parent / "tables" / "patient_scores.csv"
    pd.DataFrame(
        [{"patient_id": "P01", "endpoint": "OS", "hr": 0.62, "bh_fdr": 0.01}]
    ).to_csv(priv_csv, index=False)
    m_priv = json.loads(a_priv["meta"].read_text(encoding="utf-8"))
    m_priv["tables"].append("tables/patient_scores.csv")
    a_priv["meta"].write_text(json.dumps(m_priv, ensure_ascii=False), encoding="utf-8")
    spec_priv = json.loads(json.dumps(valid_spec))
    spec_priv["fact_bindings"][0]["table"] = "tables/patient_scores.csv"
    spec_priv["fact_bindings"][0]["row_filter"] = {"patient_id": "P01"}
    spec_priv["fact_bindings"][0].pop("ci_lower_col", None)
    spec_priv["fact_bindings"][0].pop("ci_upper_col", None)
    rc_priv, pay_priv, _ = _run_formal_case(a_priv["meta"], a_priv["redteam"], spec_priv, "out_priv_bind")
    assert rc_priv == 20 and pay_priv["error_code"] == "FACT_BINDING_PRIVACY_FORBIDDEN"

    # 5) P1-3(b)：finding_index 越界 -> FACT_BINDING_INVALID_INDEX
    a_idx = _make_unit_formal_assets(tmp_path / "case_oob_idx")
    spec_oob_idx = json.loads(json.dumps(valid_spec))
    spec_oob_idx["fact_bindings"][0]["finding_index"] = 5
    rc_idx, pay_idx, _ = _run_formal_case(a_idx["meta"], a_idx["redteam"], spec_oob_idx, "out_oob_idx")
    assert rc_idx == 20 and pay_idx["error_code"] == "FACT_BINDING_INVALID_INDEX"

    # 6) P2：纯 Bulk 队列执行 cohort.py screen 不产生“单细胞分选未知”噪声告警
    bulk_csv = tmp_path / "pure_bulk_screen.csv"
    pd.DataFrame(
        [
            {"cohort_id": "GSE_BULK_ONLY", "sample_id": "B1", "patient_id": "P1", "data_type": "bulk_tpm", "treatment_status": "naive"},
            {"cohort_id": "GSE_BULK_ONLY", "sample_id": "B2", "patient_id": "P2", "data_type": "bulk_tpm", "treatment_status": "naive"},
        ]
    ).to_csv(bulk_csv, index=False)
    out_bulk_scr = tmp_path / "out_bulk_screen"
    rc_bscr = cohort.main(
        ["screen", "--input", str(bulk_csv), "--output-dir", str(out_bulk_scr), "--offline", "--json"]
    )
    assert rc_bscr == 0
    bulk_summary = json.loads((out_bulk_scr / "cohort_agent_summary.json").read_text(encoding="utf-8"))
    assert bulk_summary.get("warnings") == [], f"纯 Bulk 队列不应输出单细胞分选噪声告警: {bulk_summary}"


# ---------------------------------------------------------------------------
# 9. v0.3.0 专项白盒单测：cohort study_hit/clearance 与 plotting draft/formal 门禁
# ---------------------------------------------------------------------------


def test_v030_cohort_online_study_hit_and_per_cohort_sorting_clearance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证在线检索 study_hit 与患者解耦、逐队列独立 cell_sorting_audit 及 qc execution_ok/scientific_clearance。"""

    class _FakeOnlineResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeOnlineResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeOnlineOpener:
        def open(self, url: str, timeout: int = 20) -> _FakeOnlineResp:
            if "eutils.ncbi.nlm.nih.gov" in url:
                return _FakeOnlineResp({"esearchresult": {"idlist": ["200123456", "200654321"]}})
            return _FakeOnlineResp(
                {
                    "data": {
                        "hits": [
                            {"project_id": "TARGET-OS", "name": "Osteosarcoma"},
                            {"project_id": "TCGA-BRCA", "name": "Breast Cancer"},
                        ]
                    }
                }
            )

    monkeypatch.setattr(cohort, "_build_safe_opener", lambda: _FakeOnlineOpener())
    online_recs = cohort._query_online_sources("Osteosarcoma", ["geo", "gdc"], "Homo sapiens")
    assert len(online_recs) == 3
    for rec in online_recs:
        assert rec["record_type"] == "study_hit"
        assert rec["patient_id"] == ""
        assert rec["sample_id"] == ""

    out_online = tmp_path / "screen_online"
    rc_on = cohort.main(
        [
            "screen",
            "--query",
            "Osteosarcoma",
            "--sources",
            "geo,gdc",
            "--output-dir",
            str(out_online),
            "--json",
        ]
    )
    assert rc_on == 0
    on_summary = json.loads((out_online / "cohort_agent_summary.json").read_text(encoding="utf-8"))
    assert on_summary["unique_patients"] == 0
    assert on_summary["ambiguity_count"] == 0
    assert all(c["record_type"] == "study_hit" and c["unique_patients"] == 0 for c in on_summary["cohorts"])

    # 逐队列独立 cell_sorting_audit（一队列不兼容阻断，另一队列兼容且有证据放行）
    multi_csv = tmp_path / "multi_scrna_screen.csv"
    pd.DataFrame(
        [
            {
                "cohort_id": "C_IMMUNE_ONLY",
                "sample_id": "S1",
                "patient_id": "P1",
                "data_type": "scrna_counts",
                "cell_sorting": "cd45_enriched",
                "sorting_evidence": "FACS CD45+",
                "target_compartment": "malignant_epithelial",
            },
            {
                "cohort_id": "C_UNSORTED",
                "sample_id": "S2",
                "patient_id": "P2",
                "data_type": "scrna_counts",
                "cell_sorting": "unsorted",
                "sorting_evidence": "Whole tissue unsorted",
                "target_compartment": "malignant_epithelial",
            },
        ]
    ).to_csv(multi_csv, index=False)
    out_multi = tmp_path / "screen_multi"
    assert cohort.main(["screen", "--input", str(multi_csv), "--output-dir", str(out_multi), "--offline", "--json"]) == 0
    multi_sum = json.loads((out_multi / "cohort_agent_summary.json").read_text(encoding="utf-8"))
    by_cid = {c["cohort_id"]: c for c in multi_sum["cohorts"]}
    assert by_cid["C_IMMUNE_ONLY"]["cell_sorting_audit"]["recommendation_status"] == "incompatible_compartment"
    assert by_cid["C_IMMUNE_ONLY"]["scientific_clearance"] == "blocked_incompatible_compartment"
    assert by_cid["C_IMMUNE_ONLY"]["capabilities"]["scrna"]["eligible"] is False
    assert by_cid["C_UNSORTED"]["cell_sorting_audit"]["recommendation_status"] == "standard"
    assert by_cid["C_UNSORTED"]["scientific_clearance"] == "cleared"

    # qc 显式区分 execution_ok 与三档 scientific_clearance
    qc_meta = tmp_path / "qc_meta.csv"
    pd.DataFrame([{"sample_id": "S1", "patient_id": "P1"}, {"sample_id": "S2", "patient_id": "P2"}]).to_csv(
        qc_meta, index=False
    )
    for tag, extra_args, expected_clearance in (
        (
            "blk",
            ["--cell-sorting", "cd45_enriched", "--sorting-evidence", "FACS", "--target-compartment", "malignant_epithelial"],
            "blocked_incompatible_compartment",
        ),
        (
            "exp_unknown",
            ["--cell-sorting", "unknown", "--target-compartment", "malignant_epithelial"],
            "exploratory_only",
        ),
        (
            "exp_no_ev",
            ["--cell-sorting", "unsorted", "--target-compartment", "malignant_epithelial"],
            "exploratory_only",
        ),
        (
            "clr",
            ["--cell-sorting", "unsorted", "--sorting-evidence", "Unsorted Methods", "--target-compartment", "malignant_epithelial"],
            "cleared",
        ),
    ):
        out_qc = tmp_path / f"qc_{tag}"
        rc_q = cohort.main(
            ["qc", "--purpose", "scrna", "--metadata", str(qc_meta), "--patient-col", "patient_id", "--output-dir", str(out_qc), *extra_args, "--json"]
        )
        assert rc_q == 0
        q_sum = json.loads((out_qc / "qc_agent_summary.json").read_text(encoding="utf-8"))
        assert q_sum["execution_ok"] is True
        assert q_sum["scientific_clearance"] == expected_clearance
        q_md = (out_qc / "qc_summary.md").read_text(encoding="utf-8")
        assert expected_clearance in q_md


def test_v030_plotting_draft_manifest_and_hardened_formal_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖 draft 自动清单、compat 诚实文案、formal 10 项规范键/审后改表/未绑定 confirmed/模型失效/合法 inconclusive 与相对根路径解析。"""
    assets = _make_unit_formal_assets(
        tmp_path / "v030_case",
        table_rows=[
            {
                "endpoint": "OS",
                "model": "multivariate",
                "n_patients": 50,
                "n_events": 22,
                "hr": 0.62,
                "ci_lower": 0.41,
                "ci_upper": 0.93,
                "p_value": 0.008,
                "bh_fdr": 0.02,
                "converged": True,
                "cox_converged": True,
                "hc3_valid": True,
                "used_l2_fallback": False,
                "penalizer_used": 0.0,
            },
            {
                "endpoint": "BAD_CONV",
                "model": "multivariate",
                "hr": 0.55,
                "ci_lower": 0.35,
                "ci_upper": 0.85,
                "bh_fdr": 0.01,
                "converged": False,
            },
            {
                "endpoint": "BAD_L2",
                "model": "multivariate",
                "hr": 0.58,
                "ci_lower": 0.38,
                "ci_upper": 0.88,
                "bh_fdr": 0.01,
                "used_l2_fallback": True,
            },
            {
                "endpoint": "BAD_PEN",
                "model": "multivariate",
                "hr": 0.59,
                "ci_lower": 0.39,
                "ci_upper": 0.89,
                "bh_fdr": 0.01,
                "penalizer_used": 0.1,
            },
        ],
    )
    run_dir = assets["meta"].parent
    # 添加个体隐私表，确认 draft 自动提取 fact_bindings 会跳过隐私表
    priv_csv = run_dir / "tables" / "patient_scores.csv"
    pd.DataFrame([{"patient_id": "P1", "beta": 1.5, "bh_fdr": 0.001}]).to_csv(priv_csv, index=False)
    meta_obj = json.loads(assets["meta"].read_text(encoding="utf-8"))
    meta_obj["tables"].append("tables/patient_scores.csv")
    assets["meta"].write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    base_spec: dict[str, Any] = {
        "project_title": "v0.3.0 交付门禁白盒验证",
        "research_question": "检验 draft 清单与 formal 全量防线",
        "verdict": "confirmed",
        "verdict_summary": "多因素 OS 显著负向保护关联。",
        "confirmed_findings": [{"title": "OS 显著", "text": "高分与死亡风险降低相关。", "figure_id": "fig1"}],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["单中心验证局限。"],
        "wetlab_priorities": ["小规模临床复核。"],
        "figure_notes": {"fig1": "森林图。"},
    }
    draft_spec_path = tmp_path / "draft_spec.json"
    draft_spec_path.write_text(json.dumps(base_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1) draft 模式产出草稿报告与 draft_review_manifest.json
    out_draft = tmp_path / "out_draft"
    capsys.readouterr()
    rc_draft = plotting.main(
        [
            "report",
            "--mode",
            "draft",
            "--runs",
            str(assets["meta"]),
            "--summary-spec",
            str(draft_spec_path),
            "--output-dir",
            str(out_draft),
            "--json",
        ]
    )
    draft_payload = json.loads(capsys.readouterr().out)
    assert rc_draft == 0 and draft_payload["delivery_mode"] == "draft"
    manifest_p = Path(draft_payload["outputs"]["draft_review_manifest"])
    assert manifest_p == out_draft / "draft_review_manifest.json" and manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest["fact_bindings"] and all(
        "patient_scores.csv" not in b["table"] for b in manifest["fact_bindings"]
    )
    assert "u_formal_1:tables/03_validation_results.csv" in manifest["table_hashes"]
    assert "u_formal_1:figures/fig1.png" in manifest["figure_hashes"]
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["draft_summary_sha256"])
    assert manifest["redteam_checklist_template"] == {
        k: False for k in plotting.STANDARD_REDTEAM_CHECKLIST_KEYS
    }
    assert "草稿模式·待独立红队审稿" in (out_draft / "report.md").read_text(encoding="utf-8")
    assert "草稿模式·待独立红队审稿" in (out_draft / "report.html").read_text(encoding="utf-8")

    # 2) compat + confirmed 严禁宣称通过完整底表/图表证据链核验
    out_compat = tmp_path / "out_compat"
    rc_compat = plotting.main(
        [
            "report",
            "--mode",
            "compat",
            "--runs",
            str(assets["meta"]),
            "--summary-spec",
            str(draft_spec_path),
            "--output-dir",
            str(out_compat),
            "--json",
        ]
    )
    assert rc_compat == 0
    compat_md = (out_compat / "report.md").read_text(encoding="utf-8")
    assert "已通过完整底表/图表证据链核验" not in compat_md
    assert "兼容模式" in compat_md and "尚未完成" in compat_md

    # 3) formal 模式各项拦截与放行
    def _run_formal(
        spec_d: dict[str, Any],
        rt_d: dict[str, Any],
        out_name: str,
        *,
        meta_p: Path | None = None,
        extra_args: list[str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        sp = tmp_path / f"{out_name}_s.json"
        rp = tmp_path / f"{out_name}_r.json"
        sp.write_text(json.dumps(spec_d, ensure_ascii=False, indent=2), encoding="utf-8")
        rp.write_text(json.dumps(rt_d, ensure_ascii=False, indent=2), encoding="utf-8")
        capsys.readouterr()
        rc = plotting.main(
            [
                "report",
                "--mode",
                "formal",
                "--redteam-review",
                str(rp),
                "--runs",
                str(meta_p or assets["meta"]),
                "--summary-spec",
                str(sp),
                "--output-dir",
                str(tmp_path / out_name),
                *(extra_args or []),
                "--json",
            ]
        )
        return rc, json.loads(capsys.readouterr().out)

    valid_rt = {
        "schema_version": "1.0",
        "reviewer_isolated": True,
        "status": "PASS",
        "p0_open_count": 0,
        "reviewed_runs": ["u_formal_1"],
        "reviewed_table_hashes": manifest["table_hashes"],
        "draft_summary_sha256": manifest["draft_summary_sha256"],
        "checklist": {k: True for k in plotting.STANDARD_REDTEAM_CHECKLIST_KEYS},
    }
    valid_formal_spec = {
        **base_spec,
        "fact_bindings": [
            {
                "binding_id": "fb_os",
                "finding_index": 0,
                "finding_category": "confirmed",
                "run_id": "u_formal_1",
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "OS", "model": "multivariate"},
                "effect_col": "hr",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": True,
                "claimed_direction": "negative",
            }
        ],
    }

    # 基线正式签发通过（含 draft_summary_sha256 一致核验）
    rc_ok, _ = _run_formal(valid_formal_spec, valid_rt, "out_v030_ok")
    assert rc_ok == 0

    # 3a) 10 个任意非规范键名凑数 -> REDTEAM_REVIEW_FAILED
    rt_fake = {**valid_rt, "checklist": {f"fake_key_{i}": True for i in range(10)}}
    rc_fk, pay_fk = _run_formal(valid_formal_spec, rt_fake, "out_v030_fk")
    assert rc_fk == 20 and pay_fk["error_code"] == "REDTEAM_REVIEW_FAILED"

    # 3b) 缺少 reviewed_table_hashes -> REDTEAM_REVIEW_FAILED
    rt_no_hashes = {k: v for k, v in valid_rt.items() if k != "reviewed_table_hashes"}
    rc_nh, pay_nh = _run_formal(valid_formal_spec, rt_no_hashes, "out_v030_nh")
    assert rc_nh == 20 and pay_nh["error_code"] == "REDTEAM_REVIEW_FAILED"

    # 3c) 审后修改 report_spec 摘要导致 draft_summary_sha256 不匹配 -> REDTEAM_HASH_MISMATCH
    tampered_spec = {**valid_formal_spec, "verdict_summary": "审后暗改的夸大结论。"}
    rc_ds, pay_ds = _run_formal(tampered_spec, valid_rt, "out_v030_ds")
    assert rc_ds == 20 and pay_ds["error_code"] == "REDTEAM_HASH_MISMATCH"

    # 3d) confirmed_findings 漏绑 1 条 -> CONFIRMED_FINDING_UNBOUND
    spec_unbound = json.loads(json.dumps(valid_formal_spec))
    spec_unbound["confirmed_findings"].append({"title": "未绑定项", "text": "搭便车。", "figure_id": "fig1"})
    rt_unbound = {**valid_rt, "draft_summary_sha256": plotting._compute_spec_summary_sha256(spec_unbound)}
    rc_ub, pay_ub = _run_formal(spec_unbound, rt_unbound, "out_v030_ub")
    assert rc_ub == 20 and pay_ub["error_code"] == "CONFIRMED_FINDING_UNBOUND"

    # 3e) 模型失效（converged=False / used_l2_fallback=True / penalizer_used>0）-> MODEL_VALIDITY_FAILED
    for bad_ep in ("BAD_CONV", "BAD_L2", "BAD_PEN"):
        spec_mv = json.loads(json.dumps(valid_formal_spec))
        spec_mv["fact_bindings"][0]["row_filter"] = {"endpoint": bad_ep, "model": "multivariate"}
        rc_mv, pay_mv = _run_formal(spec_mv, valid_rt, f"out_v030_{bad_ep}")
        assert rc_mv == 20 and pay_mv["error_code"] == "MODEL_VALIDITY_FAILED", f"{bad_ep}: {pay_mv}"

    # 3f) 合法无法检验报告（inconclusive + insufficient_evidence_no_testable_binding=True + fact_bindings=[]）放行
    spec_inconc = {
        "project_title": "证据不足合法放行",
        "research_question": "检验无绑定证据不足正式签发",
        "verdict": "inconclusive",
        "verdict_summary": "缺乏合格独立队列，暂无法裁决。",
        "insufficient_evidence_no_testable_binding": True,
        "confirmed_findings": [],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["可评估患者不足。"],
        "wetlab_priorities": ["补充独立队列。"],
        "figure_notes": {"fig1": "质控图。"},
        "fact_bindings": [],
    }
    rt_inconc = {**valid_rt, "draft_summary_sha256": plotting._compute_spec_summary_sha256(spec_inconc)}
    rc_inc, pay_inc = _run_formal(spec_inconc, rt_inconc, "out_v030_inconc")
    assert rc_inc == 0 and pay_inc["delivery_mode"] == "formal"

    # 3g) 相对 input_files[*].path 在 run_dir 不存在时，回退相对 allowed_asset_root 解析成功
    shared_root = tmp_path / "shared_asset_root"
    shared_root.mkdir()
    rel_inp = shared_root / "shared_expr.csv"
    rel_inp.write_text("gene,S1\nG1,5.0\n", encoding="utf-8")
    meta_rel = json.loads(assets["meta"].read_text(encoding="utf-8"))
    meta_rel["input_files"] = [
        {"role": "matrix", "path": "shared_expr.csv", "sha256": plotting._sha256_file(rel_inp)}
    ]
    assets["meta"].write_text(json.dumps(meta_rel, ensure_ascii=False, indent=2), encoding="utf-8")
    rc_rel, _ = _run_formal(
        valid_formal_spec,
        valid_rt,
        "out_v030_rel_root",
        extra_args=["--allowed-asset-root", str(run_dir), str(shared_root)],
    )
    assert rc_rel == 0


def test_v030_security_review_fixes_parent_boundary_model_validity_and_clearance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖安全审查 P0 #2 / P1 #7 / P1 #8：父目录单级收紧、模型失效全覆盖、图哈希重核、白名单草稿与综合 clearance。"""
    import tempfile

    # --- P0 #2: 严禁将 run_dir.parent 递归纳入 allowed_roots；仅放行非系统/临时根的单级非隐藏数据文件 ---
    proj_dir = tmp_path / "proj_workspace"
    run_parent_assets = _make_unit_formal_assets(
        proj_dir,
        table_rows=[
            {
                "endpoint": "OS",
                "model": "multivariate",
                "hr": 0.62,
                "ci_lower": 0.41,
                "ci_upper": 0.93,
                "bh_fdr": 0.02,
                "converged": True,
                "cox_converged": True,
                "hc3_valid": True,
                "design_full_rank": True,
                "separation_detected": False,
                "used_l2_fallback": False,
                "penalizer_used": 0.0,
            }
        ],
    )

    base_spec = {
        "project_title": "安全边界与有效性加固验证",
        "research_question": "验证单级父目录边界与模型有效性",
        "verdict": "confirmed",
        "verdict_summary": "OS 保护性关联。",
        "confirmed_findings": [{"title": "OS", "text": "OS 保护效应。", "figure_id": "fig1"}],
        "exploratory_clues": [],
        "negative_results": [],
        "limitations_and_confounders": ["测试局限。"],
        "wetlab_priorities": ["复核。"],
        "figure_notes": {"fig1": "森林图。"},
        "fact_bindings": [
            {
                "binding_id": "fb_os",
                "finding_index": 0,
                "finding_category": "confirmed",
                "run_id": "u_formal_1",
                "table": "tables/03_validation_results.csv",
                "row_filter": {"endpoint": "OS", "model": "multivariate"},
                "effect_col": "hr",
                "fdr_col": "bh_fdr",
                "ci_lower_col": "ci_lower",
                "ci_upper_col": "ci_upper",
                "claimed_significant": True,
                "claimed_direction": "negative",
            }
        ],
    }

    def _run_formal_with_input(
        meta_p: Path, rt_p: Path, spec_d: dict[str, Any], out_dir: Path
    ) -> tuple[int, dict[str, Any]]:
        sp = tmp_path / f"{out_dir.name}_spec.json"
        sp.write_text(json.dumps(spec_d, ensure_ascii=False, indent=2), encoding="utf-8")
        capsys.readouterr()
        rc = plotting.main(
            [
                "report",
                "--mode",
                "formal",
                "--redteam-review",
                str(rt_p),
                "--runs",
                str(meta_p),
                "--summary-spec",
                str(sp),
                "--output-dir",
                str(out_dir),
                "--json",
            ]
        )
        return rc, json.loads(capsys.readouterr().out)

    # (a) 工作区单级同目录非隐藏 .csv -> 正常放行
    sibling_csv = proj_dir / "direct_sibling_expr.csv"
    sibling_csv.write_text("gene,S1\nG1,6.5\n", encoding="utf-8")
    meta_sib = json.loads(run_parent_assets["meta"].read_text(encoding="utf-8"))
    meta_sib["input_files"] = [
        {"role": "matrix", "path": str(sibling_csv), "sha256": plotting._sha256_file(sibling_csv)}
    ]
    run_parent_assets["meta"].write_text(json.dumps(meta_sib, ensure_ascii=False, indent=2), encoding="utf-8")
    rc_sib_ok, _ = _run_formal_with_input(
        run_parent_assets["meta"], run_parent_assets["redteam"], base_spec, tmp_path / "out_sib_ok"
    )
    assert rc_sib_ok == 0

    # (b) 兄弟子目录 ../other_proj/.env 与 ../other_proj/leak.csv -> 均拦截 ASSET_PATH_OUT_OF_BOUNDS
    other_proj = proj_dir / "other_proj"
    other_proj.mkdir()
    for bad_name in (".env", "leak.csv"):
        bad_file = other_proj / bad_name
        bad_file.write_text("SECRET=1\n", encoding="utf-8")
        meta_bad = json.loads(run_parent_assets["meta"].read_text(encoding="utf-8"))
        meta_bad["input_files"] = [
            {"role": "matrix", "path": str(bad_file), "sha256": plotting._sha256_file(bad_file)}
        ]
        run_parent_assets["meta"].write_text(json.dumps(meta_bad, ensure_ascii=False, indent=2), encoding="utf-8")
        rc_b, pay_b = _run_formal_with_input(
            run_parent_assets["meta"], run_parent_assets["redteam"], base_spec, tmp_path / f"out_other_{bad_name.strip('.')}"
        )
        assert rc_b == 20 and pay_b["error_code"] == "ASSET_PATH_OUT_OF_BOUNDS"

    # (c) 直接挂在 run_dir.parent 下的隐藏文件 .env -> 拦截 ASSET_PATH_OUT_OF_BOUNDS
    hidden_env = proj_dir / ".env"
    hidden_env.write_text("API_KEY=SECRET\n", encoding="utf-8")
    meta_hid = json.loads(run_parent_assets["meta"].read_text(encoding="utf-8"))
    meta_hid["input_files"] = [
        {"role": "matrix", "path": str(hidden_env), "sha256": plotting._sha256_file(hidden_env)}
    ]
    run_parent_assets["meta"].write_text(json.dumps(meta_hid, ensure_ascii=False, indent=2), encoding="utf-8")
    rc_hid, pay_hid = _run_formal_with_input(
        run_parent_assets["meta"], run_parent_assets["redteam"], base_spec, tmp_path / "out_hidden_env"
    )
    assert rc_hid == 20 and pay_hid["error_code"] == "ASSET_PATH_OUT_OF_BOUNDS"

    # (d) 相对路径 ../direct_sibling_expr.csv 不对 run_dir.parent 回退 -> 拦截 ASSET_PATH_OUT_OF_BOUNDS
    meta_rel_up = json.loads(run_parent_assets["meta"].read_text(encoding="utf-8"))
    meta_rel_up["input_files"] = [
        {"role": "matrix", "path": "../direct_sibling_expr.csv", "sha256": plotting._sha256_file(sibling_csv)}
    ]
    run_parent_assets["meta"].write_text(json.dumps(meta_rel_up, ensure_ascii=False, indent=2), encoding="utf-8")
    rc_rel_up, pay_rel_up = _run_formal_with_input(
        run_parent_assets["meta"], run_parent_assets["redteam"], base_spec, tmp_path / "out_rel_up"
    )
    assert rc_rel_up == 20 and pay_rel_up["error_code"] == "ASSET_PATH_OUT_OF_BOUNDS"

    # (e) tempfile.gettempdir() 直接作为 run_dir.parent 时，同级文件必须拦截 ASSET_PATH_OUT_OF_BOUNDS
    sys_tmp_root = Path(tempfile.gettempdir()).resolve()
    assert plotting._is_safe_direct_parent_dir(sys_tmp_root) is False
    fake_run_under_tmp = sys_tmp_root / "bds_unit_fake_run_boundary"
    fake_sibling_in_tmp = sys_tmp_root / "bds_unit_sibling.csv"
    with pytest.raises(plotting.PlottingError) as ei_tmp:
        plotting._validate_formal_input_path_in_bounds(
            str(fake_sibling_in_tmp),
            fake_run_under_tmp,
            [fake_run_under_tmp],
            run_id="tmp_run",
            role="matrix",
            allow_direct_parent_data_file=True,
        )
    assert ei_tmp.value.exit_code == 20 and ei_tmp.value.error_code == "ASSET_PATH_OUT_OF_BOUNDS"

    # --- P1 #7: 模型有效性全覆盖 + reviewed_figure_hashes 闭环重核 + draft 仅白名单汇总表 ---
    for tag, bad_overrides in (
        ("pen_inf", {"penalizer_used": float("inf")}),
        ("pen_nan", {"penalizer_used": float("nan")}),
        ("pen_str", {"penalizer_used": "not_a_number"}),
        ("rank_false", {"design_full_rank": False}),
        ("sep_true", {"separation_detected": True}),
        ("conv_garbage", {"converged": "garbage_bool"}),
    ):
        row = {
            "endpoint": "OS",
            "model": "multivariate",
            "hr": 0.62,
            "ci_lower": 0.41,
            "ci_upper": 0.93,
            "bh_fdr": 0.02,
            "converged": True,
            "cox_converged": True,
            "hc3_valid": True,
            "design_full_rank": True,
            "separation_detected": False,
            "used_l2_fallback": False,
            "penalizer_used": 0.0,
            **bad_overrides,
        }
        a_mv = _make_unit_formal_assets(tmp_path / f"mv_{tag}", table_rows=[row])
        rc_mv, pay_mv = _run_formal_with_input(
            a_mv["meta"], a_mv["redteam"], base_spec, tmp_path / f"out_mv_{tag}"
        )
        assert rc_mv == 20 and pay_mv["error_code"] == "MODEL_VALIDITY_FAILED", f"{tag}: {pay_mv}"

    # reviewed_figure_hashes 篡改拦截 -> REDTEAM_HASH_MISMATCH
    a_fig_rt = _make_unit_formal_assets(tmp_path / "rt_fig_hash")
    rt_bad_fig = json.loads(a_fig_rt["redteam"].read_text(encoding="utf-8"))
    rt_bad_fig["reviewed_figure_hashes"] = {"u_formal_1:figures/fig1.png": "0" * 64}
    rt_bad_fig_path = tmp_path / "rt_bad_fig.json"
    rt_bad_fig_path.write_text(json.dumps(rt_bad_fig, ensure_ascii=False), encoding="utf-8")
    rc_rf, pay_rf = _run_formal_with_input(
        a_fig_rt["meta"], rt_bad_fig_path, base_spec, tmp_path / "out_bad_fig_hash"
    )
    assert rc_rf == 20 and pay_rf["error_code"] == "REDTEAM_HASH_MISMATCH"

    # draft_review_manifest 仅从白名单汇总表抽取推荐绑定，且失效模型行不标 confirmed
    a_draft_wl = _make_unit_formal_assets(
        tmp_path / "draft_wl",
        table_rows=[
            {
                "endpoint": "OS_INVALID",
                "model": "multivariate",
                "hr": 0.55,
                "ci_lower": 0.35,
                "ci_upper": 0.85,
                "bh_fdr": 0.001,
                "hc3_valid": False,
            },
            {
                "endpoint": "OS_VALID",
                "model": "multivariate",
                "hr": 0.62,
                "ci_lower": 0.41,
                "ci_upper": 0.93,
                "bh_fdr": 0.02,
                "hc3_valid": True,
            },
        ],
    )
    non_wl_csv = a_draft_wl["meta"].parent / "tables" / "misc_custom_export.csv"
    pd.DataFrame([{"endpoint": "MISC", "model": "multivariate", "beta": 2.0, "bh_fdr": 0.0001}]).to_csv(
        non_wl_csv, index=False
    )
    m_wl = json.loads(a_draft_wl["meta"].read_text(encoding="utf-8"))
    m_wl["tables"].append("tables/misc_custom_export.csv")
    a_draft_wl["meta"].write_text(json.dumps(m_wl, ensure_ascii=False, indent=2), encoding="utf-8")
    sp_wl = tmp_path / "spec_draft_wl.json"
    sp_wl.write_text(json.dumps({k: v for k, v in base_spec.items() if k != "fact_bindings"}, ensure_ascii=False), encoding="utf-8")
    out_dwl = tmp_path / "out_draft_wl"
    assert plotting.main(
        ["report", "--mode", "draft", "--runs", str(a_draft_wl["meta"]), "--summary-spec", str(sp_wl), "--output-dir", str(out_dwl), "--json"]
    ) == 0
    dwl_manifest = json.loads((out_dwl / "draft_review_manifest.json").read_text(encoding="utf-8"))
    assert all("misc_custom_export.csv" not in b["table"] for b in dwl_manifest["fact_bindings"])
    by_ep = {b["row_filter"]["endpoint"]: b for b in dwl_manifest["fact_bindings"]}
    assert by_ep["OS_VALID"]["finding_category"] == "confirmed"
    assert by_ep["OS_INVALID"]["finding_category"] != "confirmed"

    # --- P1 #8: scrna 分选合规但 batch_completely_confounded=True -> exploratory_only；纯 Bulk 传全局 cd45_enriched 不被误阻断 ---
    conf_meta = tmp_path / "scrna_batch_confounded.csv"
    pd.DataFrame(
        [
            {"sample_id": "S1", "patient_id": "P1", "group": "control", "batch": "B1"},
            {"sample_id": "S2", "patient_id": "P2", "group": "control", "batch": "B1"},
            {"sample_id": "S3", "patient_id": "P3", "group": "case", "batch": "B2"},
            {"sample_id": "S4", "patient_id": "P4", "group": "case", "batch": "B2"},
        ]
    ).to_csv(conf_meta, index=False)
    out_qc_conf = tmp_path / "out_qc_scrna_batch_conf"
    rc_qconf = cohort.main(
        [
            "qc",
            "--purpose",
            "scrna",
            "--metadata",
            str(conf_meta),
            "--patient-col",
            "patient_id",
            "--group-col",
            "group",
            "--batch-col",
            "batch",
            "--cell-sorting",
            "unsorted",
            "--sorting-evidence",
            "Whole-tissue unsorted Methods",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_qc_conf),
            "--json",
        ]
    )
    assert rc_qconf == 0
    qconf_sum = json.loads((out_qc_conf / "qc_agent_summary.json").read_text(encoding="utf-8"))
    assert qconf_sum["execution_ok"] is True
    assert qconf_sum["summary"]["batch_completely_confounded"] is True
    assert qconf_sum["scientific_clearance"] == "exploratory_only"

    mixed_csv = tmp_path / "mixed_bulk_and_scrna.csv"
    pd.DataFrame(
        [
            {"cohort_id": "BULK_COHORT", "sample_id": "B1", "patient_id": "PB1", "data_type": "bulk_tpm", "treatment_status": "naive"},
            {"cohort_id": "SCRNA_COHORT", "sample_id": "SC1", "patient_id": "PS1", "data_type": "scrna_counts", "treatment_status": "naive"},
        ]
    ).to_csv(mixed_csv, index=False)
    out_mixed = tmp_path / "out_mixed_screen"
    rc_mix = cohort.main(
        [
            "screen",
            "--input",
            str(mixed_csv),
            "--cell-sorting",
            "cd45_enriched",
            "--sorting-evidence",
            "FACS CD45+",
            "--target-compartment",
            "malignant_epithelial",
            "--output-dir",
            str(out_mixed),
            "--offline",
            "--json",
        ]
    )
    assert rc_mix == 0
    mix_sum = json.loads((out_mixed / "cohort_agent_summary.json").read_text(encoding="utf-8"))
    mix_by_cid = {c["cohort_id"]: c for c in mix_sum["cohorts"]}
    assert mix_by_cid["BULK_COHORT"]["scientific_clearance"] == "cleared"
    assert mix_by_cid["SCRNA_COHORT"]["scientific_clearance"] == "blocked_incompatible_compartment"
