# Apple FY2025 Q2 知识图谱层（第二阶段）

本目录是QuadGraph第二阶段的正式交付。它把第一阶段的57个文档节点和201个抽取单元转换为可审计的实体节点、事件节点及跨层知识边；抽取单元仍然不是图节点。

## 已完成内容

- 规范实体链接：70个实体节点，覆盖公司、机构、人物、产品、业务板块、地域、财务概念及政策/技术概念。
- 实体提及定位：2,403条精确提及，保留抽取单元与原文字符位置。
- 事件抽取与归并：从新闻、10-Q和电话会中提取109条事件提及，归并成54个规范事件。
- 知识边：846条，包括文档提及实体、文档支持事件、事件涉及公司/机构/人物/产品/板块/财务概念/地域等关系。
- 证据链：109条事件证据均能按字符区间精确回到第一阶段正文。
- 状态分层：27个事件由主来源或多文档支持，27个单来源、传闻性或弱支持事件保留为`CANDIDATE_REVIEW`。

## 文件

- `entity_nodes.csv`：70个规范实体节点。
- `event_nodes.csv`：54个规范事件节点；`status`和`confidence`不能省略。
- `knowledge_edges.csv`：846条可导入图数据库的正式边。
- `evidence_spans.csv`：事件证据文本及其在抽取单元、父文档中的精确字符位置。
- `entity_mentions.jsonl`：实体链接明细，是复核实体边的权威记录。
- `event_mentions.jsonl`：事件抽取及跨来源归并明细，是复核事件节点的权威记录。
- `review_queue.csv`：27个必须在训练或正式实证前复核的候选事件。
- `stage2_quality_report.json`：结构、时间、溯源、ID和孤立边检查结果。
- `source_manifest.json`：输入、生成程序及输出文件的SHA256校验值。

## 状态含义

- `AUTO_VERIFIED_MULTI_SOURCE`：至少两类文档来源支持，例如10-Q与电话会。
- `AUTO_VERIFIED_PRIMARY_SOURCE`：由10-Q或管理层电话会直接支持。
- `AUTO_VERIFIED_CORROBORATED`：至少两份文档相互印证。
- `CANDIDATE_REVIEW`：单一新闻来源、传闻/前瞻性表述或开放类型事件；可以保留在研究图中，但不能直接当作事实标签。

## 关键方法约束

1. 162条新闻候选关系只用于路由提示，直接升级为正式边的数量为0。
2. 每个正式事件均重新定位到第一阶段的原文证据；所有事件证据偏移检查均通过。
3. 新闻标题参与事件识别和同事件归并，但正式事件—实体边只使用正文证据中出现的实体。
4. 新闻只来自财务期间`2024-12-29`至`2025-03-29`；10-Q与电话会按实际公开时间保留，整体图谱仍受`graph_as_of=2025-05-02`约束。
5. 本阶段是可复现的高精度规则基线，不宣称完成了LLM语义裁决。27个候选事件已单独列队。
6. 财务概念节点不保存数值；收入、利润、毛利率、回购金额等“时点—数值”观测留给属性层。

## 关系类型

- 文档到实体：`MENTIONS`
- 文档到事件：`EVIDENCES`
- 事件到公司/机构/人物：`INVOLVES_COMPANY`、`INVOLVES_ORGANIZATION`、`INVOLVES_PERSON`
- 事件到产品/板块：`AFFECTS_PRODUCT`、`AFFECTS_SEGMENT`
- 事件到财务概念：`HAS_FINANCIAL_CONCEPT`
- 事件到地域：`OCCURRED_IN_MARKET`
- 事件到政策或技术概念：`INVOLVES_POLICY_OR_TECHNOLOGY`

## 重建与测试

```powershell
& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\scripts\build_knowledge_layer.py' `
  --project-root 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2' `
  --config 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\00_配置与说明\knowledge_layer_config.json'

& 'C:\Program Files\Python312\python.exe' -m unittest `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\tests\test_build_knowledge_layer.py' -v
```

