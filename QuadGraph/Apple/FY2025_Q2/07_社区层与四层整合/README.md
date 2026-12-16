# Apple FY2025 Q2 社区层与四层整合（第四阶段）

## Material Passport

- Material ID：`APPLE_FY2025_Q2_QUADGRAPH_V2`
- 类型：Community Layer与统一四层图交付
- 状态：`VERIFIED`
- 数据版本：`apple_fy2025_q2_quadgraph_v2.0`
- 图谱截止时间：`2025-05-02T23:59:59Z`
- 构建方法：图证据特征投影、TF-IDF加权、确定性平均链接层次聚类

第四阶段已经把社区层、文档层、知识图谱层和属性层整合成一个可以统一查询的Apple FY2025 Q2 QuadGraph。

社区表示“披露内容相似性”，不表示公司间存在业务关系、因果关系、风险传染或相同预测标签。所有社区节点均明确标记为候选检索结构。

## 完成规模

- 社区节点：10个
- 社区—文档边：57条
- 社区—知识/属性成员边：523条
- 社区间相似关系：38条
- 文档相似边：312条
- 社区成员溯源记录：2,768条
- 统一四层节点：424个
- 统一四层边：2,382条
- 未分配文档：0
- 自动化测试：10/10通过
- 选定聚类轮廓系数：0.40063705

## 四层统一节点

| 层级 | 节点数量 | 内容 |
|---|---:|---|
| Community | 10 | 披露内容社区 |
| Document | 57 | 1份10-Q、1份电话会、55条财务期间新闻 |
| Knowledge | 124 | 70个实体与54个事件 |
| Attribute | 233 | 财务数值、业务维度、公司规模和管理层指引 |

## 10个社区主题

社区主题包括管理层与公司治理、供应链调整、FY2025 Q2财务业绩与管理层指引、产品发布与更新、监管行动、人工智能研发、投资与资本支出、诉讼与法律争议、财务业绩新闻、合作与业务集成。

10-Q和电话会位于同一个“FY2025 Q2财务业绩、资本配置与管理层指引”社区，并连接该社区支持的属性节点。

## 文件说明

- `community_nodes.csv`：10个社区节点及主题、规模、时间范围和复核状态。
- `community_document_edges.csv`：每份文档到唯一社区的成员关系与成员得分。
- `community_member_edges.csv`：社区到实体、事件和属性节点的聚合关系。
- `community_relation_edges.csv`：由跨社区文档相似度聚合得到的社区间关系。
- `community_evidence_links.csv`：社区成员边到实体提及、事件证据或属性证据的完整路径。
- `document_similarity_edges.csv`：相似度不低于0.10的文档投影边及共享特征。
- `document_community_assignments.csv`：全部57份文档的社区分配结果。
- `community_feature_summary.csv`：每个社区的排序主题特征。
- `unified_node_registry.csv`：可以统一导入图数据库的四层节点表。
- `unified_edge_registry.csv`：可以统一导入图数据库的四层边表。
- `community_summaries.jsonl`：中英文社区摘要、代表文档和限制说明。
- `feature_catalog.jsonl`：聚类特征、权重、文档频次与去留原因。
- `stage4_quality_report.json`：聚类选择、数量、孤立边、时间、溯源和四层完整性检查。
- `source_manifest.json`：输入、程序和输出文件的SHA256校验值。

## 聚类方法

1. 从文档—实体、文档—事件和文档—属性证据中构建特征。
2. 排除几乎出现在所有文档中的`COMPANY:AAPL`，避免所有材料因Apple这一共同实体被错误聚合。
3. 对保留特征做TF-IDF加权；事件节点和事件类型权重高于一般实体。
4. 使用cosine距离和平均链接层次聚类。
5. 在6至12个候选社区数中比较惩罚后的silhouette；最终选择10个社区。
6. 每个社区至少包含2份材料；全部57份文档均被分配，社区内部相似投影保持连通。

## 跨层关系

- `Community -> Document`：`CONTAINS_DOCUMENT`
- `Community -> Entity/Event`：`HAS_KNOWLEDGE_MEMBER`
- `Community -> AttributeObservation`：`HAS_ATTRIBUTE_MEMBER`
- `Community -> Community`：`RELATED_BY_DOCUMENT_SIMILARITY`
- 文档层、知识层与属性层原有关系全部保留在统一边表中。

## 质量边界

1. 社区标题是对图特征的确定性概括，不是独立事实判断。
2. 单来源候选事件的`needs_review`状态会传播到社区，但不会被升级成已确认事实。
3. 每条社区成员边均能回溯到原始实体提及、事件证据或属性证据。
4. 当前只验证了Apple单公司、单季度；尚未验证跨公司、跨季度社区的稳定性。
5. 当前10个社区是配置范围6—12内的最优结果，不表示10是所有数据集的固定参数。

## 重建、测试与查询

```powershell
& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\scripts\build_community_layer.py' `
  --project-root 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2' `
  --config 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\00_配置与说明\community_layer_config.json'

& 'C:\Program Files\Python312\python.exe' -m unittest `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\tests\test_build_community_layer.py' -v

& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\scripts\query_apple_quadgraph.py' `
  --project-root 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2' `
  --list-communities
```
