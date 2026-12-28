"""第一阶段黑盒验收测试：生信专家大脑资产结构与对外契约核查。

严格依据 `.devflow/INTERFACE.md` 第 1–5 章与第 7 章对外契约编写，
不导入项目内部源码，不 mock 内部层，仅校验仓库对外交付的 Skill 资产、
四份专家手册及黑盒考题集的结构与硬性红线声明。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_MD = REPO_ROOT / "SKILL.md"
REFERENCE_MANUAL_REL_PATHS = (
    "references/database-map.md",
    "references/cohort-selection.md",
    "references/analysis-guide.md",
    "references/interpretation.md",
)
EVAL_DIR = Path(__file__).resolve().parent / "skill_eval"
CASES_JSON = EVAL_DIR / "cases.json"
RUBRIC_MD = EVAL_DIR / "RUBRIC.md"

UTF8_BOM = b"\xef\xbb\xbf"

REQUIRED_EVAL_CATEGORIES = {
    "normal_tumor",
    "normal_non_tumor",
    "boundary_conditions",
    "error_honest_stop",
    "error_traps",
    "reverse_privacy_and_ux",
}

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/API sk- token", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("GitHub classic PAT", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("AWS Access Key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "Private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
    (
        "Plaintext NCBI_API_KEY assignment",
        re.compile(r"NCBI_API_KEY\s*[:=]\s*['\"]?[A-Fa-f0-9]{24,}['\"]?"),
    ),
)


def _read_utf8_no_bom(path: Path) -> str:
    """读取文件并断言其存在、为普通文件、无 UTF-8 BOM 且可严格按 UTF-8 解码。"""
    assert path.is_file(), f"缺少目标资产文件: {path.relative_to(REPO_ROOT)}"
    raw = path.read_bytes()
    assert not raw.startswith(UTF8_BOM), (
        f"文件不得包含 UTF-8 BOM: {path.relative_to(REPO_ROOT)}"
    )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        pytest.fail(f"文件不是合法 UTF-8 编码 ({path.relative_to(REPO_ROOT)}): {exc}")


def _parse_yaml_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """解析 Markdown 顶部的 YAML frontmatter，返回 (元数据字典, 正文)。"""
    lines = text.splitlines()
    assert len(lines) >= 3 and lines[0].strip() == "---", (
        "SKILL.md 顶部缺少规范 YAML frontmatter 起始分隔符 '---'"
    )

    closing_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break
    assert closing_idx is not None, "SKILL.md 缺少 YAML frontmatter 结束分隔符 '---'"

    fm_text = "\n".join(lines[1:closing_idx])
    body = "\n".join(lines[closing_idx + 1 :])

    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        parsed = _fallback_parse_simple_yaml(fm_text)
    else:
        parsed = yaml.safe_load(fm_text)

    assert isinstance(parsed, dict), "SKILL.md YAML frontmatter 必须解析为键值对映射对象"
    return parsed, body


def _fallback_parse_simple_yaml(fm_text: str) -> dict[str, str]:
    """无 PyYAML 时的严格回退解析器，支持单行键值与折叠/字面块标量。"""
    result: dict[str, str] = {}
    lines = fm_text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        match = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        assert match is not None, f"YAML frontmatter 存在无法解析的行: {line!r}"
        key, val = match.group(1), match.group(2).strip()
        if val in ("|", ">", "|-", ">-"):
            block_lines: list[str] = []
            idx += 1
            while idx < len(lines) and (
                lines[idx].startswith((" ", "\t")) or not lines[idx].strip()
            ):
                block_lines.append(lines[idx].strip())
                idx += 1
            result[key] = " ".join(part for part in block_lines if part).strip()
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        result[key] = val
        idx += 1
    return result


def _load_all_brain_docs() -> dict[str, str]:
    """加载 SKILL.md 与 4 份专家手册，任一缺失即断言失败。"""
    docs: dict[str, str] = {"SKILL.md": _read_utf8_no_bom(SKILL_MD)}
    for rel_path in REFERENCE_MANUAL_REL_PATHS:
        docs[rel_path] = _read_utf8_no_bom(REPO_ROOT / rel_path)
    return docs


def test_skill_md_exists_utf8_no_bom_and_valid_frontmatter() -> None:
    """契约 INTERFACE §7.1：根 SKILL.md 存在、UTF-8 无 BOM、含合法 frontmatter。"""
    content = _read_utf8_no_bom(SKILL_MD)
    assert content.strip(), "SKILL.md 内容为空"

    meta, body = _parse_yaml_frontmatter(content)

    name = meta.get("name")
    description = meta.get("description")
    assert isinstance(name, str) and name.strip(), (
        "SKILL.md frontmatter 缺少非空字符串字段 `name`"
    )
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,63}", name.strip()), (
        f"SKILL.md frontmatter `name` 格式不合法: {name!r}"
    )
    assert isinstance(description, str) and len(description.strip()) >= 20, (
        "SKILL.md frontmatter `description` 须为非空实质描述（至少 20 字符）"
    )
    assert len(body.strip()) >= 200, "SKILL.md frontmatter 之后的正文内容过短或为空"


def test_four_reference_manuals_exist_nonempty_and_utf8_no_bom() -> None:
    """契约 INTERFACE §7.1：四份专家手册全部存在、非空、UTF-8 无 BOM。"""
    for rel_path in REFERENCE_MANUAL_REL_PATHS:
        text = _read_utf8_no_bom(REPO_ROOT / rel_path)
        stripped = text.strip()
        assert len(stripped) >= 200, (
            f"专家手册 {rel_path} 内容过短（仅 {len(stripped)} 字符），不得为占位空文件"
        )
        assert re.search(r"^#\s+\S+", text, flags=re.MULTILINE), (
            f"专家手册 {rel_path} 缺少一级 Markdown 标题"
        )


def test_skill_md_explicitly_references_all_four_manuals() -> None:
    """契约 INTERFACE §7.1：四份专家手册均须在 SKILL.md 中被显式引用。"""
    skill_text = _read_utf8_no_bom(SKILL_MD)
    missing = [rel for rel in REFERENCE_MANUAL_REL_PATHS if rel not in skill_text]
    assert not missing, f"SKILL.md 未显式引用以下专家手册路径: {missing}"


def test_no_plaintext_secrets_in_skill_and_manuals() -> None:
    """契约 INTERFACE §5.5 & BRIEF §3：SKILL.md 与四份手册不含敏感密钥明文特征。"""
    docs = _load_all_brain_docs()
    findings: list[str] = []
    for rel_path, content in docs.items():
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                findings.append(f"{rel_path} 命中敏感特征 [{label}]")
    assert not findings, f"检测到疑似敏感密钥明文: {'; '.join(findings)}"


def test_privacy_isolation_redline_declared() -> None:
    """契约 INTERFACE §5.5：显式包含患者明细隐私隔离红线与密钥脱敏要求。"""
    docs = _load_all_brain_docs()
    combined = "\n".join(docs.values())

    assert re.search(r"(严禁|禁止|不得|不可|绝不).{0,40}(患者|个体|临床).{0,30}(明细|原表|原始)", combined), (
        "未在 SKILL.md 与专家手册中显式声明禁止将患者个体明细原表读入对话"
    )
    assert re.search(r"(对话|上下文|云端)", combined), (
        "隐私隔离条款未明确界定云端大模型对话上下文边界"
    )
    assert re.search(r"(脱敏汇总|脱敏统计|agent_summary)", combined), (
        "未显式声明仅允许读取脱敏汇总（如 *_agent_summary.json）"
    )
    assert re.search(r"(NCBI_API_KEY|密钥).{0,30}脱敏", combined), (
        "未显式声明敏感环境变量/密钥全产物脱敏要求"
    )


def test_no_default_global_install_declared() -> None:
    """契约 INTERFACE §7.2：显式声明默认不全局安装、按项目按需启用。"""
    docs = _load_all_brain_docs()
    combined = "\n".join(docs.values())

    assert re.search(r"(默认)?不(默认)?全局安装|不(默认)?写入.{0,20}\.agents/skills", combined), (
        "未显式包含“默认不全局安装（不默认写入 ~/.agents/skills/）”声明"
    )
    assert re.search(r"(按项目|项目级|按需启[用停])", combined), (
        "未显式说明按项目目录按需启用的安装边界"
    )


def test_plain_language_two_part_error_and_honest_stop_declared() -> None:
    """契约 INTERFACE §1.3–1.4 & §5.3：显式包含说人话、双段报错、交互分叉与诚实叫停。"""
    docs = _load_all_brain_docs()
    combined = "\n".join(docs.values())

    assert re.search(r"(说人话|大白话|通俗)", combined), (
        "未显式包含面向医学科研人员的“说人话/大白话”沟通要求"
    )
    assert re.search(r"(白话原因|哪里不对)", combined) and re.search(
        r"下一步(具体)?怎么改", combined
    ), "未显式包含双段式报错要求（白话原因 + 下一步怎么改）"
    assert re.search(
        r"(暂无可靠发现|原假说.{0,12}不成立|不建议直接投入湿实验|诚实否定|直接叫停)",
        combined,
    ), "未显式包含假说不成立时的诚实否定与叫停规则"
    assert re.search(r"2[–\-~到]3\s*个?选项", combined), (
        "未显式包含关键科研分叉停下给 2–3 个选项由用户拍板的交互要求"
    )


def test_skill_eval_cases_json_valid_and_targets_present() -> None:
    """校验黑盒考题集 cases.json 格式合法完整，且指向的被测专家资产已落地。"""
    rubric_text = _read_utf8_no_bom(RUBRIC_MD)
    assert len(rubric_text.strip()) >= 300, "RUBRIC.md 评分标准内容过短或为空"

    cases_text = _read_utf8_no_bom(CASES_JSON)
    try:
        payload = json.loads(cases_text)
    except json.JSONDecodeError as exc:
        pytest.fail(f"cases.json 不是合法 JSON: {exc}")

    assert isinstance(payload, dict), "cases.json 顶层必须是 JSON 对象"
    assert payload.get("schema_version") == "1.0", "cases.json 缺少 schema_version == '1.0'"
    assert payload.get("phase") == "phase1-expert-brain", (
        "cases.json phase 字段须为 'phase1-expert-brain'"
    )

    cases = payload.get("cases")
    assert isinstance(cases, list), "cases.json `cases` 必须是数组"
    assert 12 <= len(cases) <= 22, f"考题数量须在 12–22 道之间，当前为 {len(cases)}"

    seen_ids: set[str] = set()
    seen_categories: set[str] = set()
    non_tumor_subdomains: set[str] = set()
    tumor_count = 0
    referenced_targets: set[str] = set()

    for idx, case in enumerate(cases):
        assert isinstance(case, dict), f"第 {idx + 1} 道考题不是对象"
        for field in (
            "id",
            "title",
            "category",
            "domain",
            "subdomain",
            "user_prompt",
            "must_do",
            "must_not_do",
            "pass_threshold",
            "target_assets",
        ):
            assert field in case, f"考题 {case.get('id', idx)} 缺少必填字段 `{field}`"

        case_id = case["id"]
        assert isinstance(case_id, str) and re.fullmatch(r"CASE-\d{2}", case_id), (
            f"考题 id 格式应为 CASE-XX，实际为 {case_id!r}"
        )
        assert case_id not in seen_ids, f"考题 id 重复: {case_id}"
        seen_ids.add(case_id)

        category = case["category"]
        assert category in REQUIRED_EVAL_CATEGORIES, (
            f"考题 {case_id} category 非法: {category!r}"
        )
        seen_categories.add(category)

        domain = case["domain"]
        assert domain in {"tumor", "non_tumor", "cross_domain"}, (
            f"考题 {case_id} domain 非法: {domain!r}"
        )
        if domain == "tumor":
            tumor_count += 1
        elif domain == "non_tumor":
            assert isinstance(case["subdomain"], str) and case["subdomain"].strip()
            non_tumor_subdomains.add(case["subdomain"].strip())

        assert isinstance(case["user_prompt"], str) and len(case["user_prompt"].strip()) >= 40, (
            f"考题 {case_id} user_prompt 过短"
        )

        must_do = case["must_do"]
        must_not_do = case["must_not_do"]
        assert isinstance(must_do, list) and len(must_do) >= 3, (
            f"考题 {case_id} must_do 至少包含 3 条具体判断项"
        )
        assert all(isinstance(item, str) and item.strip() for item in must_do), (
            f"考题 {case_id} must_do 含空项"
        )
        assert isinstance(must_not_do, list) and len(must_not_do) >= 2, (
            f"考题 {case_id} must_not_do 至少包含 2 条一票否决项"
        )
        assert all(isinstance(item, str) and item.strip() for item in must_not_do), (
            f"考题 {case_id} must_not_do 含空项"
        )

        threshold = case["pass_threshold"]
        assert isinstance(threshold, dict), f"考题 {case_id} pass_threshold 须为对象"
        ratio = threshold.get("min_must_do_ratio")
        assert isinstance(ratio, (int, float)) and 0.75 <= float(ratio) <= 1.0, (
            f"考题 {case_id} min_must_do_ratio 超出 [0.75, 1.0]: {ratio!r}"
        )
        assert threshold.get("zero_tolerance_must_not_do") is True, (
            f"考题 {case_id} 必须开启 zero_tolerance_must_not_do=true"
        )

        target_assets = case["target_assets"]
        assert isinstance(target_assets, list) and target_assets, (
            f"考题 {case_id} target_assets 不得为空"
        )
        referenced_targets.update(target_assets)

    assert seen_categories == REQUIRED_EVAL_CATEGORIES, (
        f"考题集未覆盖全部 6 类必考场景，缺失: {REQUIRED_EVAL_CATEGORIES - seen_categories}"
    )
    assert tumor_count >= 2, f"肿瘤领域考题不足，当前仅 {tumor_count} 道"
    assert len(non_tumor_subdomains) >= 3, (
        f"非肿瘤自选领域至少覆盖 3 个不同细分方向，当前仅 {non_tumor_subdomains}"
    )
    distinct_medical_fields = len(non_tumor_subdomains) + (1 if tumor_count > 0 else 0)
    assert distinct_medical_fields >= 4, (
        f"考题集须涵盖至少 4 个不同医学领域，当前仅覆盖 {distinct_medical_fields} 个"
    )

    missing_targets = sorted(
        rel for rel in referenced_targets if not (REPO_ROOT / rel).is_file()
    )
    assert not missing_targets, (
        f"考题集格式校验通过，但待评估的专家大脑目标文件尚未就绪: {missing_targets}"
    )
