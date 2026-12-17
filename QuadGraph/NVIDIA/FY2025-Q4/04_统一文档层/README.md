# NVIDIA FY2025 Q4 统一文档层

本目录是QuadGraph第一阶段的正式交付。图中的文档节点共有29个：1份10-K、1份FY2025 Q4电话会记录和27条高相关正式新闻。

## 文件

- `document_nodes.csv`：29个文档节点的元数据视图，不保存完整正文。
- `document_nodes.jsonl`：29个文档节点的权威版本，包含完整正文。
- `extraction_units.jsonl`：仅供后续实体、事件、关系和属性抽取使用的文本单元。它们不是图节点。
- `source_manifest.json`：输入文件、输出文件和SHA256校验值。
- `stage1_quality_report.json`：第一阶段质量检查结果。

## 时间边界

- 财务季度：2024-10-28至2025-01-26。
- 新闻窗口延伸至SEC披露日；季度结束后的新闻仅作披露前语境。
- 图谱截止日：2025-02-27。
- ECC节点的`available_time`采用转录文本生成时间，而不是电话会开始时间。
- 文档层不把未收集到的新闻视为不存在的事件。

## 使用规则

后续构图读取`document_nodes.jsonl`作为Document Layer输入。`extraction_units.jsonl`只能作为处理输入，通过`source_document_id`回连文档节点，不得作为QuadGraph节点导入。
