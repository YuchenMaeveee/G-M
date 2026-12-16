# Apple FY2025 Q4 统一文档层

本目录是QuadGraph第一阶段的正式交付。图中的文档节点共有52个：1份10-K、1份FY2025 Q4电话会记录和50条高相关正式新闻。

## 文件

- `document_nodes.csv`：52个文档节点的元数据视图，不保存完整正文。
- `document_nodes.jsonl`：52个文档节点的权威版本，包含完整正文。
- `extraction_units.jsonl`：仅供后续实体、事件、关系和属性抽取使用的文本单元。它们不是图节点。
- `source_manifest.json`：输入文件、输出文件和SHA256校验值。
- `stage1_quality_report.json`：第一阶段质量检查结果。

## 时间边界

- 财务季度：2025-06-29至2025-09-27。
- 新闻筛选范围截至2025-10-31；季度截止日后的新闻仅作为披露语境，不用于本季度标签训练。
- 图谱截止日：2025-10-31。
- ECC节点的`available_time`采用转录文本生成时间2025-10-30T23:43:06Z，而不是电话会开始时间。
- 文档层保留原始新闻库的时间覆盖限制，不把缺失新闻视为不存在的事件。

## 使用规则

后续构图读取`document_nodes.jsonl`作为Document Layer输入。`extraction_units.jsonl`只能作为处理输入，通过`source_document_id`回连文档节点，不得作为QuadGraph节点导入。
