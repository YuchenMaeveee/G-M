# Microsoft FY2025 Q3 检索与图数据库接口（第五阶段）

## Material Passport

- Material ID：`MICROSOFT_FY2025_Q3_RETRIEVAL_V1`
- 类型：时间感知图检索、路径展开与Neo4j导入交付
- 状态：`VERIFIED`
- 数据版本：`microsoft_fy2025_q3_retrieval_v1.0`
- 源图版本：`microsoft_fy2025_q3_quadgraph_v1.0`
- 图谱截止时间：`2025-04-30T23:59:59Z`

第五阶段不改动四层图的事实表，而是把它变成可检索、可按时间截止、可沿边展开、可导入Neo4j的使用包。

## 完成规模

- 检索节点：417
- 时间化查询边：1804
- Neo4j节点：417
- Neo4j关系：1804
- 中英文基准查询：16
- 基准通过率：100.0%

## 文件

- `node_search_index.csv`：417个节点的搜索文本、时间、候选标记、来源文档与证据摘要。
- `edge_query_index.csv`：1,804条边的有效时间、证据ID和时间规则。
- `benchmark_queries.jsonl`：8类问题的中英文版本。
- `benchmark_expected_nodes.csv`：每个问题的预期图节点。
- `benchmark_results.jsonl`：完整检索与路径展开结果。
- `benchmark_summary.csv`：每个基准问题的命中结果。
- `benchmark_retrieval_paths.csv`：预期节点到原始文档的最短证据路径。
- `neo4j_nodes.csv` / `neo4j_relationships.csv`：Neo4j全量导入文件。
- `neo4j_constraints.cypher`：导入后约束与索引。
- `stage5_quality_report.json`：数量、时间、候选边界、Neo4j一致性和基准检索检查。
- `source_manifest.json`：输入、程序与输出的SHA256。

## 真正的时间过滤

`available_time`不再只是字段。查询时会先构建`as_of`历史视图：

1. 删除在`as_of`之后才可得的节点。
2. 删除任一端节点不可得或边的有效时间超出`as_of`的关系。
3. 社区是用完整季度图拟合的，因此只在`graph_as_of`时启用，不会在更早历史视图中泄漏未来信息。

## 查询

```powershell
& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\Microsoft_QuadGraph\FY2025_Q3\90_可复现代码\scripts\quadgraph_retrieval.py' `
  --project-root 'D:\G-M\outputs\Microsoft_QuadGraph\FY2025_Q3' `
  --query 'What Azure revenue growth guidance did Microsoft give?' `
  --as-of '2025-04-30T23:59:59Z'
```

`--candidate-policy flag`为默认值，会保留但明确标记候选节点。如果只要非候选结果，使用`--candidate-policy exclude`。

## Neo4j导入

在Neo4j库尚未创建时，使用`neo4j-admin database import full`导入两个CSV；具体参数需按本机Neo4j版本和数据库名称填写。导入后再运行`neo4j_constraints.cypher`。

## 边界

- 这是确定性本地检索基线，不是LLM答案生成器。
- 候选事件和社区节点只是检索结构，不会被升级为已确认事实。
- 当前基准验证的是Microsoft单公司、单季度图，不代表跨公司泛化性能。
