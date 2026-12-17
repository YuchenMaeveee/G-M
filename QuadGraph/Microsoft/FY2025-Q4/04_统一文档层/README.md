# Microsoft FY2025 Q4 统一文档层

本目录是QuadGraph第一阶段的正式交付。图中的文档节点共有39个：1份10-K、1份FY2025 Q4电话会记录和37条高相关正式新闻。

## 文件

- `document_nodes.csv`：39个文档节点的元数据视图，不保存完整正文。
- `document_nodes.jsonl`：39个文档节点的权威版本，包含完整正文。
- `extraction_units.jsonl`：仅供后续实体、事件、关系和属性抽取使用的文本单元。它们不是图节点。
- `source_manifest.json`：输入文件、输出文件和SHA256校验值。
- `stage1_quality_report.json`：第一阶段质量检查结果。

## 时间边界

- 财务期：2025-04-01至2025-06-30。
- 新闻窗口：财务期开始日至披露截止日；季末后新闻仅作披露前上下文。
- 图谱截止日：2025-07-31。
- ECC节点的`available_time`采用转录生成时间2025-07-31T01:01:35Z。

## 使用规则

后续构图读取`document_nodes.jsonl`作为Document Layer输入。`extraction_units.jsonl`只能作为处理输入，通过`source_document_id`回连文档节点，不得作为QuadGraph节点导入。
