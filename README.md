# bio-discovery-suite（科研生信发现专家套件）

面向医学与湿实验科研人员的通用生信发现与独立验证工具包。你无需先学编程或统计公式，只要说清临床问题与疾病背景，AI 便会依据内置的专家判断规范完成研究估计目标拆解、选库调查防错、发现与验证队列分离、生物学假象反证与合规统计分析，并在证据不足或假说不成立时如实叫停。

本套件采用 **MIT License** 开源，全部代码与手册独立编写；项目直接依赖均采用 Permissive 开源协议，且跨平台 CI 持续扫描全部已安装依赖包元数据，确认不含已知 GPL/AGPL 强传染包。

---

## 1. 项目简介

- **覆盖范围**：全面支持**肿瘤学**（常见成人实体瘤、儿科肿瘤与肉瘤、血液肿瘤）与**全临床非肿瘤大类**（心血管、神经/精神、呼吸、消化/肝胆、肾内/泌尿、内分泌/代谢、骨科/风湿免疫、眼科/五官、皮肤、妇产/儿科、系统性自身免疫与感染免疫）。
- **核心架构（专家判断手册 + 精干确定性脚本）**：
  - **专家判断手册**：根目录 [`SKILL.md`](SKILL.md) 与 [`references/`](references/) 下的 4 份专题指南（选库地图与样本级溯源、研究设计与队列纳排、生物学假象反证与科室分析规范、结果判读与正式签发标准），负责把关估计目标、混杂/中介边界、生物学替代解释与统计防错。
  - **4 个确定性计算脚本**：[`scripts/cohort.py`](scripts/cohort.py)、[`scripts/singlecell.py`](scripts/singlecell.py)、[`scripts/validation.py`](scripts/validation.py)、[`scripts/plotting.py`](scripts/plotting.py)，负责公开库只读下载、患者去重与质量体检、低内存单细胞计算、跨平台多终点验证、草稿与正式报告签发及离线归档。

```text
bio-discovery-suite/
├── SKILL.md                  # 单入口专家总控流程
├── references/               # 专家判断手册（选库、纳排与设计、分析与反证、结果判读）
├── scripts/                  # 4 个确定性 Python 计算脚本
├── tests/                    # 单元测试与黑盒验收测试
├── pyproject.toml            # 纯 Permissive 依赖声明
├── LICENSE                   # MIT 开源协议
└── README.md                 # 本使用指南
```

---

## 2. 为什么值得用

### 2.1 支持三类科研起点

1. **从零探索挖掘**：你手里只有一个具体疾病和临床痛点（例如“想找骨肉瘤肺转移的关键免疫亚群”或“想查干眼症角膜上皮损伤中最突出的调控通路”），套件会协助明确估计目标、完成公开库系统检索与发现-验证分离，筛选跨患者一致且排除主要假象的候选亚群与基因程序。
2. **已有假说求证**：你已经带着明确的候选基因、通路或机制猜想来核查公开队列，套件会先与你约定最小临床有意义效应门槛与可证伪标准，以同等力度核查支持证据、反面证据与生物学替代解释，说明该假说在哪些人群与病程阶段成立、在哪些条件下不成立。
3. **未获可靠支持或假说被证伪时诚实叫停**：严格区分“证据不足·暂无法裁决（`inconclusive`）”与“阴性止损（`negative_stop`）”。当出现普通统计学不显著（尤其 95% CI 同时覆盖无效值与预设最小临床效应）、单患者主导（说明当前发现不稳健，不足以证明原假说在人群中错误）、跨平台基因覆盖率严重不足或分组与批次完全重合时，套件会客观提示“未获得可靠支持 / 暂不建议直接投入湿实验”，并说明需补齐哪些合格队列条件；只有在合格独立队列中 95% CI 已明确排除预设的有意义效应、效应方向明确相反或触发预设证伪标准时，才给出强否定与直接止损结论，避免消耗数月湿实验时间与经费。

### 2.2 仅在 4 处科研分叉问人，技术参数全自动

为避免拿一堆算法开关打扰医学研究者，套件只会在以下 4 个影响科学方向的节点停下来，用通俗中文给出 2–3 个选项、推荐理由与代价，等你拍板：

1. **问题边界或估计目标存在多义性时**：例如同样研究骨肉瘤肺转移，需先明确要看“肺转移灶本身的微环境特征（描述差异）”、“用初诊原发灶预测未来 5 年是否发生肺转移（预后预测）”，还是“评估某特征能否预测特定治疗获益（治疗获益）”。
2. **候选队列最终纳入与发现/验证划分确认**：展示检索与淘汰记录，逐一说明每个公开库能做什么、不能做什么、有哪些混杂局限，锁定发现队列与独立验证队列。
3. **临床字段确有缺失或口径冲突时**：仅当公开数据与原论文存在真实缺项或冲突时，才按需生成中文 Excel 补表请你核对；临床信息干净清晰时直接推进，不打扰你。
4. **假说被数据推翻或主验证未获支持后**：由你决定直接止损、按明确条件补齐合格队列再测，还是基于现有数据中跨患者稳健的替代线索重启独立设计。

其余技术细节（降维维度、聚类分辨率、平滑参数、随机种子、命令行参数与格式转换）全程自动按规范执行，并完整记入本地复核底包供生信老师抽查。

### 2.3 最终交付三件套

1. **图文紧贴对应的中文研究报告**：提供 Markdown 与离线自包含 HTML 双格式，按 **`draft` 草稿与待审清单 → 独立红队审稿 → `formal` 正式签发**流程交付。首页以书面化五栏汇总**核心发现 / 证据可信度 / 解释边界与局限 / 湿实验投入评估 / 后续或止损建议**，正式模式下每条核心发现均锁定对应统计底表行。
2. **汇报与投稿学术图包**：每张核心图同步输出 **300 dpi 高清位图（PNG）**与**可编辑矢量图（SVG）**，采用色盲友好学术配色。
3. **本地离线复核底包（`audit_bundle/`）**：集中归档统计底表（CSV）、数据来源编号与输入/底表 SHA-256 指纹、红队审稿记录、全部参数与随机种子、质控及患者去重损耗表，以及可复现的实际运行命令。

---

## 3. 从零安装 Python 环境

本套件要求 **Python 3.10 及以上版本**（已针对 Python 3.10 与 3.11 在 macOS、Linux、Windows 上通过跨平台验证）。

先将本仓库下载到本地（假设目录为 `bio-discovery-suite`）：

```bash
git clone https://github.com/<your-org-or-user>/bio-discovery-suite.git
cd bio-discovery-suite
```

### 依赖安装分层说明

- **核心轻量安装（默认）**：`pip install -e .`（仅安装 `numpy`、`pandas`、`h5py`、`openpyxl`），适合先做公开库筛选、断点下载、按需中文 Excel 补表与数据质量体检。
- **完整分析安装（按需）**：`pip install -e ".[analysis]"`，在核心依赖基础上追加单细胞分析、患者级 Pseudobulk 差异（`pydeseq2>=0.5.0,<0.7.0`，兼容 Python 3.10/3.11）、通路富集、生存/临床结局回归与学术绘图库。

### 方案一：使用标准 `python -m venv` + `pip`（优先推荐，零额外安装工具）

**macOS / Linux：**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
# 需要运行单细胞、统计验证与自动绘图时，按需安装完整分析依赖：
pip install -e ".[analysis]"
```

**Windows（PowerShell）：**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
# 按需安装完整分析依赖：
pip install -e ".[analysis]"
```

### 方案二：使用 `uv` 加速安装（优先通过系统包管理器获取）

**第一步：通过系统包管理器安装 `uv`（优先推荐）**

- macOS（Homebrew）：
  ```bash
  brew install uv
  ```
- Windows（WinGet，PowerShell）：
  ```powershell
  winget install --id=astral-sh.uv
  ```

> **快捷脚本备选**：若当前系统未配置 Homebrew / WinGet，也可以使用官方安装脚本（**请仅在确认域名为官方 `astral.sh` 后执行**）：
> - macOS / Linux：`curl -LsSf https://astral.sh/uv/install.sh | sh`
> - Windows（PowerShell）：`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

**第二步：创建虚拟环境并安装依赖**

**macOS / Linux：**

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -e .
# 按需安装完整分析依赖：
uv pip install -e ".[analysis]"
```

**Windows（PowerShell）：**

```powershell
uv venv --python 3.10 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e .
# 按需安装完整分析依赖：
uv pip install -e ".[analysis]"
```

### 国内网络与代理环境提示

- **使用国内 PyPI 镜像加速安装**：可在 `pip install` 或 `uv pip install` 后追加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- **配置本地代理（如 Clash，假设本地 HTTP 代理端口为 `7897`）**：
  - macOS / Linux：
    ```bash
    export HTTP_PROXY="http://127.0.0.1:7897"
    export HTTPS_PROXY="http://127.0.0.1:7897"
    ```
  - Windows（PowerShell）：
    ```powershell
    $env:HTTP_PROXY = "http://127.0.0.1:7897"
    $env:HTTPS_PROXY = "http://127.0.0.1:7897"
    ```

安装完成后，运行以下命令确认环境可用：

```bash
python scripts/cohort.py --help
```

---

## 4. 四端 AI 工具按项目启用与关闭

### 为什么默认不全局安装？

Antigravity、Codex、DeepSeek Harness 等 AI 工具都会读取用户主目录下的共享全局技能目录（如 `~/.agents/skills/`）。若把本套件放入全局目录，在日常写普通文档或非医学代码时可能发生误触发，且在不同工具之间容易出现开关互相串台。

因此本套件**强烈建议按单个科研项目目录启用**：
- 全程仅通过**纯文件夹复制与删除**完成启停；
- **不使用 Windows 上易因权限报错的软链接（symlink）**；
- **绝不修改任何 AI 工具的主配置文件**（如 `settings.json`、`config.json`、`config.toml`、`settings.yaml`）；
- 项目结束后删除该科研项目内的本套件副本，新开一次会话即可彻底实现零加载。

### 启用前准备

假设：
- 本仓库存放路径为 `<套件目录>`（例如 `/path/to/bio-discovery-suite` 或 `C:\tools\bio-discovery-suite`）；
- 你的单个科研课题文件夹为 `<科研项目>`（例如 `/path/to/my-osteosarcoma-study` 或 `C:\work\my-study`）。

为了保持目录干净，每个项目只需把本套件的 `SKILL.md`、`references/` 与 `scripts/` 复制进对应的项目级技能目录即可（下表命令均只复制这三项必要内容）。

### 四端启用与关闭速查表

| AI 工具 | 项目级技能目录（放在 `<科研项目>` 下） | 说明 |
|---|---|---|
| **Antigravity** | `.agents/skills/bio-discovery-suite/` | Antigravity 自动从当前工作区发现项目级技能 |
| **Claude Code** | `.claude/skills/bio-discovery-suite/` | 仅在当前科研项目内生效，与全局 `~/.claude/skills/` 隔离 |
| **Codex** | `.agents/skills/bio-discovery-suite/`<br>（需与 Antigravity 独立开关时可用 `.codex/skills/bio-discovery-suite/`） | 按当前工作区加载，关闭后互不影响 |
| **DeepSeek Harness (`dsh`)** | `.dsh/skills/bio-discovery-suite/` | 独立于全局 `~/.dsh/skills/` 与 `~/.agents/skills/` |

### 具体复制与删除步骤

以下以目标子目录变量 `<目标技能目录>` 为例，对照上表替换即可：
- Antigravity：`<科研项目>/.agents/skills/bio-discovery-suite`
- Claude Code：`<科研项目>/.claude/skills/bio-discovery-suite`
- Codex：`<科研项目>/.agents/skills/bio-discovery-suite`（或 `<科研项目>/.codex/skills/bio-discovery-suite`）
- DeepSeek Harness：`<科研项目>/.dsh/skills/bio-discovery-suite`

**macOS / Linux 启用：**

```bash
TARGET="<科研项目>/.claude/skills/bio-discovery-suite"   # 按所用工具替换为上表对应路径
mkdir -p "$TARGET"
cp "<套件目录>/SKILL.md" "$TARGET/"
cp -R "<套件目录>/references" "$TARGET/"
cp -R "<套件目录>/scripts" "$TARGET/"
```

**Windows（PowerShell）启用：**

```powershell
$Target = "<科研项目>\.claude\skills\bio-discovery-suite"  # 按所用工具替换为上表对应路径
New-Item -ItemType Directory -Force -Path $Target | Out-Null
Copy-Item "<套件目录>\SKILL.md" -Destination $Target
Copy-Item "<套件目录>\references" -Destination $Target -Recurse -Force
Copy-Item "<套件目录>\scripts" -Destination $Target -Recurse -Force
```

**项目结束后关闭（零加载退出）：**

只需删除上面创建的单个技能子目录，不触碰你的科研数据、输出结果或任何 AI 工具全局配置：

- macOS / Linux：
  ```bash
  rm -rf "<科研项目>/.claude/skills/bio-discovery-suite"    # 替换为实际启用的对应路径
  ```
- Windows（PowerShell）：
  ```powershell
  Remove-Item -Recurse -Force "<科研项目>\.claude\skills\bio-discovery-suite"
  ```

删除后在该项目下**新开一次对话会话**，确认技能列表中不再出现 `bio-discovery-suite` 即完成彻底关闭。若该科研项目本身使用 Git 管理，建议将本地技能副本路径（如 `.agents/skills/`、`.claude/skills/`、`.codex/skills/`、`.dsh/skills/`）和原始数据目录加入项目自己的 `.gitignore`。

---

## 5. 真实端到端使用流程

### 5.1 给 AI 的自然语言提问范例

在启用了本套件的科研项目目录下打开 AI 对话，直接用大白话说明你的课题即可：

> **肿瘤研究提问示例**：
> “我想研究高级别骨肉瘤肺转移。我目前没有锁定的目标基因，想先用公开的人体单细胞数据找出初诊原发灶里跨患者稳健的关键免疫亚群，再到独立的公开 Bulk 队列里验证它能不能预测患者后续 5 年肺转移风险和总生存期。帮我先拆清估计目标与研究边界、筛好发现和验证队列，再一步步分析，如果验证不成立就直接告诉我叫停。”

> **非肿瘤研究提问示例**：
> “我想研究干眼症患者角膜上皮损伤的炎症通路，怀疑某组干扰素相关基因与眼表疾病指数（OSDI）升高有关。请帮我找人体眼表/角膜上皮公开组织队列（不要用外周血或小鼠代替人体临床结论，并注意排查双眼相关性），设计可证伪的验证方案并告诉我现有数据支不支持继续做细胞实验。”

收到提问后，AI 会严格按五步推进：`拆题定界（估计目标、变量角色、6 项边界）→ 选库调查与样本溯源 → 队列纳排与发现/验证分离 → 调用本地脚本计算与假象反证 → 草稿报告 → 独立红队审稿 → 正式签发三件套`。

### 5.2 四个计算脚本常用命令速查

平时由 AI 自动调用脚本，无需你手敲命令；如生信老师或合作者希望在终端独立复核，以下为 4 个脚本的常用命令（运行前请确保已激活 `.venv`）。

#### 1) `scripts/cohort.py`：检索、下载、按需中文补表与按用途体检

```bash
# 在线只读检索官方白名单公开库（GEO、GDC）
python scripts/cohort.py screen \
  --query "osteosarcoma lung metastasis" \
  --sources geo,gdc \
  --organism "Homo sapiens" \
  --output-dir bio-output/screen \
  --json

# 离线模式：仅解析本地已下载的队列元数据文件
python scripts/cohort.py screen \
  --input data/local_series_matrix.txt \
  --offline \
  --output-dir bio-output/screen \
  --json

# 从官方白名单 HTTPS 站点流式断点续传下载（中断后原样重跑即可续传）
python scripts/cohort.py download \
  --url "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE162nnn/GSE162454/matrix/GSE162454_series_matrix.txt.gz" \
  --output-dir bio-output/raw \
  --max-download-gb 5 \
  --resume \
  --json

# 仅在临床字段确有缺失或冲突歧义时，生成中文核对 Excel 补表（干净队列自动跳过）
python scripts/cohort.py template \
  --screening bio-output/screen/screening_result.json \
  --output bio-output/clinical_check.xlsx \
  --only-if-ambiguous \
  --json

# 按目标分析用途执行数据质量体检（不修改原文件）
# 可选用途：scrna | bulk_de | bulk_score | clinical_outcome
python scripts/cohort.py qc \
  --purpose clinical_outcome \
  --matrix bio-output/expr_matrix.tsv \
  --metadata bio-output/clinical.csv \
  --output-dir bio-output/qc \
  --patient-col patient_id \
  --endpoint-type time_to_event \
  --time-col os_months \
  --event-col os_event \
  --time-unit months \
  --covariates age,sex \
  --json
```

#### 2) `scripts/singlecell.py`：低内存单细胞聚类、跨患者特征提取与逐亚群差异

```bash
python scripts/singlecell.py run \
  --input bio-output/manifest_samples.csv \
  --metadata bio-output/sc_metadata.csv \
  --output-dir bio-output/scrna \
  --cluster-method louvain \
  --target-celltype Myeloid \
  --group-col group \
  --control-group primary \
  --case-group metastasis \
  --patient-col patient_id \
  --batch-col batch \
  --min-cells-per-patient 10 \
  --min-patient-fraction 0.6 \
  --seed 42 \
  --json
```

> 说明：默认采用纯 BSD 协议的 `networkx` Louvain 聚类，全程保持稀疏矩阵，自动过滤 10x 中非 `Gene Expression` 特征行。内置默认标志基因表覆盖常见细胞大类（如 `Myeloid`、`T_cell`、`Fibroblast` 等）；如需注释自定义细分亚群（如巨噬细胞 `Macrophage`），请通过 `--markers-file` 传入对应标志基因 JSON。可评估独立患者 `< 2` 例时严禁导出“跨患者一致特征”；当目标亚群内任一组独立患者 `< 3` 例或分组与批次完全重合时，自动转入探索描述模式（退出码 `0`），只输出图谱与倍数趋势，不输出容易误导人的 P 值。

#### 3) `scripts/validation.py`：跨平台覆盖率核查与三类临床终点验证

```bash
# 终点类型 A：时间-事件生存结局（Cox 回归 + 预设分位 KM 曲线 + 主检验族 BH-FDR）
python scripts/validation.py run \
  --matrix bio-output/target_os_star_counts_dir \
  --metadata bio-output/target_os_clinical.csv \
  --signature bio-output/scrna/signature_genes.json \
  --output-dir bio-output/val_os \
  --endpoint-type time_to_event \
  --endpoint-name OS \
  --time-col os_months \
  --event-col os_event \
  --patient-col patient_id \
  --stage-col stage \
  --baseline-stage primary \
  --score-method zscore \
  --split-rule median \
  --covariates age,sex \
  --expression-scale linear \
  --candidate-family-size 1 \
  --seed 42 \
  --json

# 终点类型 B：二分类结局（逻辑回归 OR + 表观 ROC-AUC，剔除初诊已转移病例）
# 注：处理 GSE21257 等队列须逐例核查样本级转移月份与无事件随访，严禁拿总生存时间冒充转移时间
python scripts/validation.py run \
  --matrix bio-output/gse21257_expr.tsv \
  --metadata bio-output/gse21257_clinical.csv \
  --signature bio-output/scrna/signature_genes.json \
  --output-dir bio-output/val_met5yr \
  --endpoint-type binary \
  --endpoint-name metastasis_5yr \
  --event-col met_5yr \
  --patient-col patient_id \
  --exclude-baseline-event-col met_at_diagnosis \
  --expression-scale log2 \
  --json

# 终点类型 C：连续临床严重度指标（OLS + HC3 + 近似偏 Spearman + 共线性 VIF）
python scripts/validation.py run \
  --matrix bio-output/cornea_expr.tsv \
  --metadata bio-output/cornea_clinical.csv \
  --signature bio-output/scrna/signature_genes.json \
  --output-dir bio-output/val_osdi \
  --endpoint-type continuous \
  --endpoint-name OSDI \
  --value-col osdi_score \
  --patient-col patient_id \
  --covariates age,sex \
  --expression-scale log2 \
  --json
```

#### 4) `scripts/plotting.py`：草稿生成 → 独立红队审稿 → 正式签发主路径

正式交付报告一律采用 **三步签发主路径**（`draft` → 独立红队审稿 → `formal`），避免手工拼装统计绑定与底表哈希出错：

```bash
# 第 1 步：草稿模式（--mode draft）
# 自动产出候选草稿报告（页头标注“草稿模式·待独立红队审稿”）与 draft_review_manifest.json
# （包含程序从上游底表生成的推荐 fact_bindings、底表/图表 SHA-256 快照与 10 项标准红队清单模板）
python scripts/plotting.py report \
  --mode draft \
  --runs bio-output/scrna/run_meta.json bio-output/val_os/run_meta.json \
  --summary-spec bio-output/draft_spec.json \
  --output-dir bio-output/report_draft \
  --json

# 第 2 步：独立只读红队审稿（步骤 5A）
# 由独立审稿代理依据 draft_review_manifest.json 与上游统计底表逐项完成 10 项规范清单核查，
# 产出 bio-output/redteam_review.json（包含 10 项规范键名全为 true 及 reviewed_table_hashes），
# 并在 bio-output/formal_spec.json 中确认逐条锁定的 fact_bindings。

# 第 3 步：正式签发模式（--mode formal）
# 强校验 10 项规范红队清单、底表 SHA-256 未被审后篡改、逐条 confirmed 绑定、FDR 白名单与模型有效性，
# 全部通过后渲染底表锁定事实卡、内嵌 Base64 图包与离线复核底包；任一违规退出码 20 且零脏文件。
python scripts/plotting.py report \
  --mode formal \
  --redteam-review bio-output/redteam_review.json \
  --runs bio-output/scrna/run_meta.json bio-output/val_os/run_meta.json \
  --summary-spec bio-output/formal_spec.json \
  --output-dir bio-output/final_report \
  --json
```

> **关于 `compat` 模式与 `formal` 模式的区别**：
> - **`--mode compat`（兼容模式，默认）**：仅用于兼容旧版运行记录或本地快速预览。该模式不校验完整红队清单与底表指纹锁定，报告页头及“证据可信度”章节会醒目标注“兼容模式·尚未完成正式证据链与独立对抗审稿核验”，**不可作为正式结题交付**。
> - **`--mode formal`（正式签发模式，推荐主路径）**：强制绑定上游统计底表行、核对 10 项规范红队清单与完整底表/图表 SHA-256 指纹，确保审后未被篡改、模型收敛有效、多重校正口径无误。对于合法的证据不足或阴性止损报告（`verdict` 为 `inconclusive` / `negative_stop` 且确无可检验绑定），在 `formal_spec.json` 中显式设置 `insufficient_evidence_no_testable_binding: true` 即可正常通过 `formal` 签发。

### 5.3 退出码与双段式报错说明

全部脚本统一使用 5 档退出码，且任何拦截或异常都会同时输出**【白话原因】**与**【下一步怎么改】**：

| 退出码 | 含义 |
|---|---|
| `0` | 运行成功（含小样本探索降级或 EPV 不足自动降级为单因素模型） |
| `2` | 命令行参数缺失或取值不合法 |
| `20` | 数据体检未通过、跨平台基因覆盖率低于门槛、同患多病程未筛选、红队审稿未通过、审后底表哈希不匹配或报告证据链校验失败 |
| `40` | 外网域名不在官方白名单内或下载失败 |
| `50` | 程序内部运行异常 |

### 5.4 可选环境变量（默认零密钥即可运行）

套件无需任何 API Key 即可使用。如果频繁检索 NCBI GEO 遇到公开接口限速，可以按需在本地终端临时设置（请勿写入代码或提交至 Git）：

```bash
export NCBI_API_KEY="<你的_NCBI_API_KEY>"
export NCBI_EMAIL="researcher@example.org"
```

---

## 6. 数据隐私、安全与合规说明

1. **本地离线处理个体明细，云端只读脱敏摘要**：所有包含患者个体记录的临床表格、中文 Excel 补表与本地复核底包（`audit_bundle/`）都只在本机 Python 进程中处理和保存；云端大模型对话仅读取脚本生成的脱敏汇总文件（如 `*_agent_summary.json`），不将患者个体原表全文送入云端上下文。
2. **全产物密钥自动脱敏**：即便用户配置了可选环境变量 `NCBI_API_KEY` 或 `NCBI_EMAIL`，其原值与 URL 编码变体（含 `quote` / `quote_plus` 编码形式）都会在写入终端日志、JSON 摘要、Markdown/HTML 报告和本地复核底包前自动替换为脱敏占位符，且底包绝不导出系统环境变量快照。
3. **官方公开库只读白名单**：`scripts/cohort.py` 仅放行只读 HTTPS 访问官方生信公开数据库白名单域名（`eutils.ncbi.nlm.nih.gov`、`ftp.ncbi.nlm.nih.gov`、`api.gdc.cancer.gov`、`www.ncbi.nlm.nih.gov`、`www.ebi.ac.uk`、`api.cellxgene.cziscience.com`，并对 `ftp://ftp.ncbi.nlm.nih.gov/...` 自动升级为 HTTPS），严禁向外部服务器上传任何本地科研或临床数据。
4. **开源许可与依赖元数据持续核查**：本套件代码与专家手册按 **MIT License** 开源。项目直接依赖均选用 MIT、BSD、Apache-2.0 等 Permissive 协议包，跨平台 CI 会在每次提交时扫描当前安装环境的全部依赖包元数据与 SPDX 表达式，拦截 `leidenalg`、`python-igraph`、`liana`、`decoupler`、`infercnvpy`、`bioservices`、`rpy2` 等已知 GPL/AGPL 强传染包以及未声明许可信息的未知包（该自动化核查以发行包元数据为依据，不替代正式商业法律合规审查）。

---

## 7. 常见问题（FAQ）

### Q1：临床字段有缺失或口径冲突时，中文 Excel 补表怎么处理？

当公开队列的临床元数据本身干净明确时，套件会直接推进分析，不会打扰你。只有在检测到患者编号归属不清、治疗史冲突、初诊已转移状态缺失或随访时间单位不明等真实歧义时，才会调用 `cohort.py template --only-if-ambiguous` 在本地生成一份中文核对 Excel 补表。

- 补表会保留原始字段值及其来源位置，所有无法确认的单元格**统一留空，绝不由 AI 猜测填写**。
- 请对照原论文正文或补充附表在本地补齐空白单元格并保存，随后让本地脚本继续执行体检与验证即可。
- **切勿将包含患者个体明细的完整 Excel 补表直接粘贴到云端 AI 对话框中**。

### Q2：如何看懂报告里的四档裁决结论？

报告严格区分“数据/稳健性不足导致的未获支持”与“合格队列下的假说证伪”，所有结论按脚本裁决字段清晰归为以下四档：

- **已确认发现（`confirmed`）**：发现队列中跨患者一致上调，且在预先锁定的独立验证队列中基因覆盖率达标、主临床结局校正后依然显著且效应方向一致，同时排查了主要生物学假象。仍需牢记方法学边界：组织水平（Bulk）基因特征评分升高仅提示该基因程序整体更活跃，不能直接等同于对应细胞数量增多或已证实因果机制，仍需湿实验进一步验证。
- **探索性线索（`exploratory`）**：例如目标亚群每组独立患者不足 3 例（常见于罕见病转移灶）、多因素协变量未达到 EPV ≥ 10 门槛，或跨平台覆盖率处于 30%–50% 预警区间。这类结果可用于形成后续研究设想，适合作为预实验或扩大样本收集的参考，不能作为确证性统计结论直接下断言。
- **证据不足·暂无法裁决（`inconclusive`）**：出现普通统计学不显著（特别是 95% CI 较宽、同时覆盖无效值与预设最小临床效应时），**或看似阳性实由单患者主导（仅说明当前发现不稳健，不足以证明原假说在人群中错误）**，或因样本量/事件数不足、分组与批次完全重合、跨平台覆盖率低于 30% / 匹配基因少于 5 个导致无法有效检验。此时同样**暂不建议直接投入湿实验**，必须如实定性为“未获得可靠支持 / 暂无法裁决”，报告第 5 栏会明确列出需补齐的合格队列条件。
- **阴性止损（`negative_stop`）**：在样本量、基因覆盖率、质控与统计模型均合格的独立验证队列中，95% CI 已明确排除预设的最小临床有意义效应、效应方向与原假说明确相反，或触发预先锁定的证伪/叫停标准。此时报告给出强否定与直接止损结论，第 5 栏提供止损或替代稳健线索转向建议，绝不硬凑无依据的湿实验清单。

### Q3：在 Clash 或校园网代理环境下，如何稳定下载公开队列大文件？

1. `scripts/cohort.py download` 原生走 Python 标准库代理逻辑，并支持对大文件按块流式写入 `.part` 临时文件与 HTTP `Range` 断点续传。
2. 若终端处于 Clash 代理环境下偶发连接断开，先确认终端已导出代理环境变量（例如 `export HTTP_PROXY="http://127.0.0.1:7897" HTTPS_PROXY="http://127.0.0.1:7897"`），然后加上 `--resume` 原样重跑同一条下载命令即可从断点继续，无需从头重下。
3. 若遇到 NCBI 接口频率限制（HTTP 429），可在当前终端临时配置前文提到的可选 `NCBI_API_KEY` 与 `NCBI_EMAIL` 后重试。
