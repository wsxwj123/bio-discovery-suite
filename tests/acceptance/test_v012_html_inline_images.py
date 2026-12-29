"""v0.1.2 黑盒验收测试：report.html 离线单文件 Base64 PNG 内嵌与相邻安全回归。

仅通过 subprocess 调用 scripts/plotting.py 对外 CLI 接口，零内部模块导入，零 mock。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PLOTTING_SCRIPT = REPO_ROOT / "scripts" / "plotting.py"


def _run_plotting(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PLOTTING_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_run_bundle(
    run_dir: Path,
    *,
    run_id: str,
    figures: list[tuple[str, str, tuple[int, int, int]]],
) -> tuple[Path, dict[str, str]]:
    """构造最小合规上游 run_meta.json、汇总表及多张不同像素内容的 300 dpi PNG + SVG。"""
    (run_dir / "tables").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)

    summary_csv = run_dir / "tables" / "03_validation_results.csv"
    summary_csv.write_text(
        "endpoint,n_patients,hr,p_value\nOS,50,1.42,0.031\n",
        encoding="utf-8",
    )

    fig_entries: list[dict[str, Any]] = []
    expected_hashes: dict[str, str] = {}
    for fig_id, stem, rgb in figures:
        png_path = run_dir / "figures" / f"{stem}.png"
        svg_path = run_dir / "figures" / f"{stem}.svg"
        img = Image.new("RGB", (600, 400), color=rgb)
        img.save(png_path, format="PNG", dpi=(300, 300))
        svg_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"></svg>\n',
            encoding="utf-8",
        )
        expected_hashes[fig_id] = _sha256_bytes(png_path.read_bytes())
        fig_entries.append(
            {
                "id": fig_id,
                "png": f"figures/{stem}.png",
                "svg": f"figures/{stem}.svg",
            }
        )

    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tool": "validation.py",
                "run_id": run_id,
                "seed": 42,
                "parameters": {"mode": "test"},
                "tables": ["tables/03_validation_results.csv"],
                "figures": fig_entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return meta_path, expected_hashes


def test_01_html_inline_png_standalone_portable(tmp_path: Path) -> None:
    """复现测试：单文件拷贝 report.html 至无 audit_bundle 的隔离目录后，全部图片仍可完整解码且逐字节一致。"""
    meta_path, expected_hashes = _make_run_bundle(
        tmp_path / "run_main",
        run_id="val_portable_01",
        figures=[
            ("fig_km", "01_km_curve", (30, 90, 160)),
            ("fig_roc", "02_roc_curve", (180, 60, 60)),
        ],
    )
    spec_path = tmp_path / "report_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "离线单文件 HTML 内嵌图片测试报告",
                "research_question": "验证单文件 report.html 在脱离 audit_bundle 目录后仍可完整渲染全部图表",
                "verdict": "exploratory",
                "verdict_summary": "双图均内联为 Base64 PNG，单文件分享不破图。",
                "confirmed_findings": [],
                "exploratory_clues": [
                    {
                        "title": "生存曲线趋势",
                        "text": "高分组生存趋势观察（图 1）。",
                        "figure_id": "fig_km",
                    },
                    {
                        "title": "分类区分度",
                        "text": "ROC 曲线评估（图 2）。",
                        "figure_id": "fig_roc",
                    },
                ],
                "negative_results": [],
                "limitations_and_confounders": ["单中心探索样本量有限。"],
                "wetlab_priorities": ["补充外部独立队列验证。"],
                "figure_notes": {
                    "fig_km": "生存曲线读图说明",
                    "fig_roc": "ROC 曲线读图说明",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "report_out"
    res = _run_plotting(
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
    assert res.returncode == 0, f"plotting.py 执行失败: {res.stdout} {res.stderr}"

    # 模拟用户仅复制 report.html 单独发给导师或在沙盒预览器打开
    isolated_dir = tmp_path / "isolated_viewer"
    isolated_dir.mkdir()
    standalone_html = isolated_dir / "report.html"
    shutil.copyfile(out_dir / "report.html", standalone_html)
    assert not (isolated_dir / "audit_bundle").exists()

    html_text = standalone_html.read_text(encoding="utf-8")
    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert len(img_srcs) == 2, f"应包含 2 张内嵌图，实际 {len(img_srcs)} 张"

    decoded_hashes: list[str] = []
    for src in img_srcs:
        assert src.startswith("data:image/png;base64,"), (
            f"HTML 图片必须使用 data:image/png;base64, 内联嵌入，不得依赖外链路径: {src[:80]!r}"
        )
        assert "audit_bundle/" not in src
        raw = base64.b64decode(src.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            assert im.format == "PNG"
            assert im.size == (600, 400)
        decoded_hashes.append(_sha256_bytes(raw))

    assert decoded_hashes == [expected_hashes["fig_km"], expected_hashes["fig_roc"]], (
        "report.html 内嵌图片顺序与原始 PNG 字节应一一严格匹配"
    )

    # report.md 保持轻量化相对路径引用，不塞入 Base64
    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "data:image/png;base64," not in md_text
    assert "audit_bundle/figures/" in md_text


def test_02_html_inline_png_chinese_and_space_filename(tmp_path: Path) -> None:
    """边界测试：中文与空格路径、中文空格图文件名下正确内嵌 Base64 PNG。"""
    run_dir = tmp_path / "中文队列 01"
    meta_path, expected_hashes = _make_run_bundle(
        run_dir,
        run_id="中文 run 01",
        figures=[("中文图 1", "生存 曲线图", (45, 130, 80))],
    )
    spec_path = tmp_path / "规范 文件.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": "中文空格路径测试",
                "research_question": "检验中文与空格路径下的 Base64 内嵌兼容性",
                "verdict": "inconclusive",
                "verdict_summary": "证据暂不足，需扩大队列。",
                "confirmed_findings": [],
                "exploratory_clues": [
                    {
                        "title": "中文路径图表",
                        "text": "中文文件名图片应正确内联。",
                        "figure_id": "中文图 1",
                    }
                ],
                "negative_results": [],
                "limitations_and_confounders": ["样本量有限。"],
                "wetlab_priorities": [],
                "figure_notes": {"中文图 1": "中文路径读图说明"},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "最终 报告 输出"
    res = _run_plotting(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert res.returncode == 0, f"中文空格路径执行失败: {res.stdout} {res.stderr}"

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    img_srcs = re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', html_text, re.I)
    assert len(img_srcs) == 1
    assert img_srcs[0].startswith("data:image/png;base64,")
    raw = base64.b64decode(img_srcs[0].split(",", 1)[1], validate=True)
    assert _sha256_bytes(raw) == expected_hashes["中文图 1"]


def test_03_regression_xss_protection_and_audit_bundle_intact(tmp_path: Path) -> None:
    """相邻回归测试：XSS 全量转义、禁止内联 <svg>、独立 300 dpi PNG/SVG 与 manifest 哈希保持完整。"""
    meta_path, expected_hashes = _make_run_bundle(
        tmp_path / "run_sec",
        run_id="sec_check_01",
        figures=[("fig_sec", "sec_plot", (110, 110, 110))],
    )
    spec_path = tmp_path / "spec_sec.json"
    spec_path.write_text(
        json.dumps(
            {
                "project_title": '安全回归<script>alert("x")</script>',
                "research_question": "检验安全红线与底包归档完整性",
                "verdict": "negative_stop",
                "verdict_summary": "阴性止损，且 <img src=x onerror=alert(1)> 必须被转义。",
                "confirmed_findings": [],
                "exploratory_clues": [],
                "negative_results": [
                    {
                        "title": "阴性结果",
                        "text": "主终点无显著差异。",
                        "figure_id": "fig_sec",
                    }
                ],
                "limitations_and_confounders": ["公开队列样本量有限。"],
                "wetlab_priorities": [],
                "figure_notes": {"fig_sec": "安全回归读图说明"},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_sec"
    res = _run_plotting(
        [
            "report",
            "--runs",
            str(meta_path),
            "--summary-spec",
            str(spec_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert res.returncode == 0, f"plotting.py 执行失败: {res.stdout} {res.stderr}"

    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert '<script>alert("x")</script>' not in html_text
    assert "onerror=alert(1)>" not in html_text
    assert "&lt;script&gt;" in html_text
    assert not re.search(r"<svg\b", html_text, re.I), "严禁在 HTML 中内联原始 <svg> 标签"

    manifest = json.loads((out_dir / "audit_bundle" / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == 1
    fig_rec = manifest["figures"][0]
    png_file = out_dir / fig_rec["rel_png"]
    svg_file = out_dir / fig_rec["rel_vector"]
    assert png_file.is_file() and svg_file.is_file()
    assert _sha256_bytes(png_file.read_bytes()) == expected_hashes["fig_sec"]
    assert fig_rec["png_sha256"] == expected_hashes["fig_sec"]
