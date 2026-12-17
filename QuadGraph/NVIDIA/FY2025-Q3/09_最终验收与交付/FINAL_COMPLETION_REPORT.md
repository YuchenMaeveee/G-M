# NVIDIA FY2025 Q3 QuadGraph 最终交付报告（第六阶段）

## Material Passport

- Material ID：`NVIDIA_FY2025_Q3_FINAL_DELIVERY_V1`
- 类型：四层QuadGraph、时间感知检索和图数据库导出终验
- Verification Status：`VERIFIED`
- 数据范围：NVIDIA Corporation，FY2025 Q3
- 图谱截止时间：`2024-11-21T05:01:24Z`
- 生成时间：`2026-10-12T06:50:56Z`

## 结论

六个阶段均已完成。当前交付是一个可溯源、可按时间截止、可执行本地检索、可导入Neo4j的NVIDIA单公司单季度QuadGraph。终验检查通过 25/25 项，未发现孤立边端点、未来时点泄漏或证据偏移错误。

## 六阶段完成情况

| 阶段 | 交付 | 结果 |
|---|---|---|
| 1 | 统一文档层 | 57个文档节点：1份10-Q、1份ECC、55条财务期内新闻；270个切块仅用于处理，未当作节点。 |
| 2 | 知识图谱层 | 74个实体、56个事件、1061条知识边；24个事件保留待复核状态。 |
| 3 | 属性层 | 195个数值/客观属性节点、531条属性边、200条精确证据。 |
| 4 | 社区层与整合 | 11个候选检索社区；统一四层图 393 个节点、2,191 条边。 |
| 5 | 检索与图数据库接口 | 实际实施`as_of`历史视图、图路径展开和Neo4j导出；16个中英文基准问题命中率 100.0%。 |
| 6 | 最终验收与交付 | 独立复核数量、端点、时间、证据偏移、候选边界和文件哈希，生成图表与代表性证据路径。 |

## 最终规模

- Community Layer：11
- Document Layer：57
- Knowledge Layer：130（74个实体，56个事件）
- Attribute Layer：195
- 统一边：2191
- 精确回溯证据：337
- 候选事件：24
- 候选社区：11

## 关键验收结果

1. 四层节点数与前各阶段表一致，2,191条边的两端均存在。
2. 137条事件证据和200条属性证据全部按字符区间重新对照原文，共 337 条，无偏移错误。
3. `as_of`历史视图同时过滤节点和边。完整季度拟合的社区节点在截止日之前被禁用。
4. 24个候选事件和11个社区节点的候选边界未被消除，检索结果会继续提示状态。
5. Neo4j导入文件与统一图保持同样的节点数和边数。

## 如何呈现成果

- `final_dashboard.html`：直接用浏览器打开的总览页。
- `figures/01_four_layer_counts.png`：四层节点数。
- `figures/02_community_document_counts.png`：11个社区的文档规模。
- `figures/03_retrieval_benchmark.png`：16个中英文检索基准。
- `figures/04_representative_evidence_paths.png`：“社区→文档→事件→属性”真实路径。
- `figures/05_financial_four_layer_local_subgraph.png`：由真实财务、指引、实体和属性节点构成的可审计四层局部子图，边均来自统一图。
- `figures/06_real_multidocument_quadgraph.png`：10-Q、电话会和高证据新闻共同连接事件、实体与属性的真实多文档局部图。
- `representative_evidence_paths.csv`：图中路径的完整节点ID、边ID、关系和证据ID。
- `final_quality_checks.csv`：可逐项审查的终验结果。
- `release_manifest.json`：最终交付文件的SHA256清单。

## 边界

1. 当前只完成NVIDIA单公司、单季度图，不能由此声称跨公司或跨时间的泛化性。
2. 16个问题是本地功能冒烟测试，不是大规模QA准确率评估。
3. 社区表示披露内容相似性，不表示因果、业务联系或风险传染。
4. 本阶段未训练GFM、未运行G-Reasoner下游任务，也未生成退市预测。
5. 新闻严格限定在NVIDIA FY2025 Q3财务期（2024-07-29至2024-10-27）；`VERIFIED`表示构图、证据与接口完整，不代表外部新闻源绝对无遗漏。
