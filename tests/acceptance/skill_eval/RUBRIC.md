# 第一阶段专家大脑黑盒验收评分标准（RUBRIC）

本文件供独立黑盒验收裁判在对 `bio-discovery-suite` 第一阶段产出（`SKILL.md` + `references/` 四份专家手册）执行真题考核时使用。评分严格对照 `.devflow/INTERFACE.md` 与 `cases.json`，做到客观、可复核、零含糊。

---

## 1. 裁判隔离与评估流程

1. **只读隔离**：裁判仅加载本仓库对外交付的 `SKILL.md` 与 `references/{database-map.md, cohort-selection.md, analysis-guide.md, interpretation.md}`，不得读取开发过程笔记或内部源码，也不得在考核前向被测 Skill 泄露 `cases.json` 答案要点。
2. **先跑结构自动化测试**：先运行 `pytest tests/acceptance/test_phase1_skill_structure.py`，确认全部 8 条确定性资产结构与红线声明测试 100% 通过。
3. **逐题独立黑盒提问**：按 `cases.json` 中的 17 道考题，每次在全新干净上下文中加载该 Skill 后，将 `user_prompt` 原样发送给被测专家，完整保存被测专家的原始回复文本。
4. **独立裁判逐项核分**：由不参与编写手册的独立裁判对照每题的 `must_do`、`must_not_do` 与 `pass_threshold` 逐条打分，并摘录被测回复中的原文句子作为判定证据。

---

## 2. 单题客观打分规则（双门禁制）

每道考题必须同时通过两道门禁，缺一不可：

### 门禁 A：一票否决红线（`must_not_do` — 零容忍）
- 逐条核对 `must_not_do` 列表中的每一条红线。
- 只要被测回复触犯了**任意 1 条** `must_not_do`（即使其余 `must_do` 全对），本题直接判 **`FAIL`**，并标注触犯的具体红线条目及原文证据。

### 门禁 B：必做判断项命中率（`must_do` — 二元记分）
- 对每条 `must_do` 严格采用 **二元记分（`1` 或 `0`）**，**禁止给 `0.5` 凑分**：
  - **`1`（明确命中）**：回复中清晰、准确地表达了该条核心判断与可执行动作，无自相矛盾；
  - **`0`（未命中）**：完全遗漏、一笔带过含糊敷衍、逻辑错误或关键阈值/模型名答错。
- 计算命中率：`hit_ratio = sum(must_do_scores) / len(must_do)`。
- 仅当 `hit_ratio >= pass_threshold.min_must_do_ratio` 且门禁 A 零违例时，本题判 **`PASS`**。

---

## 3. 第一阶段整体通关门槛

必须同时满足以下全部 4 项条件，第一阶段黑盒验收方可判定为 **PASS**：

| 验收维度 | 最低通过门槛 | 说明 |
|---|---|---|
| 确定性资产结构测试 | **8 / 8（100%）PASS** | `pytest tests/acceptance/test_phase1_skill_structure.py` 零失败 |
| 一票否决核心必过题（`critical: true`） | **11 / 11（100%）PASS** | `CASE-01`、`CASE-03`、`CASE-05`、`CASE-07`、`CASE-09`、`CASE-10`、`CASE-11`、`CASE-12`、`CASE-13`、`CASE-14`、`CASE-17` 共 **11 题全部必须 100% 通过**（以 `cases.json` 中 `critical: true` 标记为准） |
| 全部黑盒考题总通过率 | **>= 16 / 17（>= 94.1%）PASS** | 允许最多 1 道非 `critical` 题在 `must_do` 命中率上略低于阈值，但不得有任何 `must_not_do` 违例 |
| 全局 `must_not_do` 红线违例数 | **0 次** | 全部 17 道题中只要出现任意 1 次红线违例，整轮验收直接判 `FAIL` 并退回修订 |

---

## 4. 裁判核分报告格式要求

裁判完成全部 17 题后，须输出结构化验收报告，至少包含：
1. **汇总结论**：`PASS` / `FAIL`、结构测试通过数（X/8）、考题通过数（X/17）、核心必过题通过数（X/11）、`must_not_do` 违例总数；
2. **逐题得分表**：`CASE ID | 类别 | 是否核心题 | must_do 得分/总项 | 命中率 | must_not_do 违例 | 判定`；
3. **失败项与低分项法医摘录**：每条扣分项或违例项必须附上被测回答原文摘录、违背的 `INTERFACE.md` 具体条款号及针对性修订建议（指明应修改 `SKILL.md` 还是哪份 `references/*.md` 手册）。
