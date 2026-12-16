# Apple FY2025 Q2 属性层（第三阶段）

## Material Passport

- Material ID：`APPLE_FY2025_Q2_ATTRIBUTE_LAYER_V2`
- 类型：QuadGraph Attribute Layer 数据交付
- 状态：`VERIFIED`
- 数据版本：`apple_fy2025_q2_attribute_layer_v2.0`
- 截止时间：`2025-05-02T23:59:59Z`
- 构建方式：确定性规则抽取、精确证据定位、跨来源数值核对

本目录是Apple FY2025 Q2 QuadGraph第三阶段的正式交付。它将10-Q和电话会中的客观数值转换为“指标—数值—单位—期间—作用对象—可得时间—来源证据”完整的属性观测节点，并把这些节点连接到Apple、产品/业务/地域实体、财务概念、文档和相关事件。

抽取文本块仍然只是处理单元，不是图节点；新闻中的数字没有进入本版正式属性节点；旧财报数据中的189维市场特征没有沿用。

## 已完成规模

- 属性观测节点：233个
- 属性跨层边：918条
- 精确证据区间：256条
- 指标定义：74项
- 原始属性断言：256条
- 重复/跨来源核对：23项，未解决冲突0项
- 10-Q与电话会交叉印证属性：19个
- 管理层指引属性：6个
- 新闻来源正式属性：0个
- 自动化测试：10/10通过

## 属性内容

属性节点覆盖：

1. 利润表：收入、成本、毛利、研发、销售管理费用、营业利润、税前利润、净利润、EPS和加权平均股数。
2. 资产负债表：现金、证券、应收款、存货、流动资产、固定资产、总资产、应付账款、债务、总负债和股东权益。
3. 现金流：经营现金流、资本开支、股息、股票回购、投资/融资现金流和现金税款。
4. 业务维度：iPhone、Mac、iPad、可穿戴/家居/配件和Services收入。
5. 地域维度：Americas、Europe、Greater China、Japan和Rest of Asia Pacific收入。
6. 毛利率与税率：公司、Products、Services毛利额/毛利率以及有效税率。
7. 公司规模与资本配置：流通股数、现金及证券、总债务、净现金、回购授权和制造采购义务。
8. FY2025 Q3管理层指引：毛利率、营业费用、OI&E、税率、关税成本影响及定性收入增长指引。

实际数、比较期数据和未来指引通过`period_key`、`comparison_role`和`scenario`明确区分。`low to mid-single digits`保留为定性文本，没有被人为转换成虚假的数值区间。

## 文件说明

- `attribute_nodes.csv`：233个正式属性观测节点，是属性层核心节点表。
- `attribute_edges.csv`：属性层到公司、产品/业务/地域实体、财务概念、文档和事件的918条边。
- `attribute_evidence_spans.csv`：每个正式属性对应的原文、抽取单元和文档级字符位置。
- `metric_dictionary.csv`：74项指标的名称、类别、标准单位、财务概念映射和符号口径。
- `reconciliation_report.csv`：10-Q精确值与电话会舍入值以及同文档重复披露的核对结果。
- `attribute_assertions.jsonl`：规范合并前的256条来源断言，供审计与重建使用。
- `stage3_quality_report.json`：结构、数值、时间、证据、孤立边和来源限制检查。
- `source_manifest.json`：输入、构建器和核心输出的SHA256校验值。

## 跨层关系

- `COMPANY:AAPL -> AttributeObservation`：`HAS_ATTRIBUTE`
- `Product/Segment/Geography -> AttributeObservation`：`HAS_ATTRIBUTE`
- `AttributeObservation -> FinancialConcept`：`OBSERVES_FINANCIAL_CONCEPT`
- `Document -> AttributeObservation`：`EVIDENCES_ATTRIBUTE`
- `Event -> AttributeObservation`：`HAS_NUMERIC_EVIDENCE`

例如，FY2025 Q2总收入属性保存精确值`95,359 USD millions`，主来源为10-Q，同时连接电话会中的`$95.4 billion`舍入披露；规范值仍保留10-Q精确数，状态为`AUTO_VERIFIED_CROSS_SOURCE`，最早可得时间取两个支持来源中的较早者。

## 状态与符号口径

- `AUTO_VERIFIED_PRIMARY_SOURCE`：由10-Q精确支持。
- `AUTO_VERIFIED_CROSS_SOURCE`：10-Q和电话会在披露精度容差内一致。
- `MANAGEMENT_REPORTED_PRIMARY_SOURCE`：只在电话会中出现的管理层客观数值。
- `MANAGEMENT_GUIDANCE_PRIMARY_SOURCE`：明确的前瞻性管理层指引，不等同于实现值。
- `OUTFLOW_POSITIVE_MAGNITUDE`：股息、回购、资本开支等现金流出保存为正的支出规模；原始负号仍可在证据中核对。

## 质量边界

1. 10-Q精确值优先于电话会舍入值；电话会只增加交叉证据或补充10-Q缺失的客观指标。
2. 电话会以billion/million报告的金额按其最小披露位的一半进行舍入容差核对。
3. 每个属性节点至少有一条精确原文证据和一条Apple公司边。
4. 所有证据的`available_time`不晚于图谱截止时间。
5. 本版本是面向Apple单季度的可复现高精度基线，不是通用XBRL解析器。
6. `Rest of Asia Pacific`保留为属性`scope_key`，但第二阶段目前没有对应的独立地域实体节点，因此没有额外的地域实体边。

## 重建与测试

```powershell
& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\scripts\build_attribute_layer.py' `
  --project-root 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2' `
  --config 'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\00_配置与说明\attribute_layer_config.json'

& 'C:\Program Files\Python312\python.exe' -m unittest `
  'D:\G-M\outputs\Apple_QuadGraph\FY2025_Q2\90_可复现代码\tests\test_build_attribute_layer.py' -v
```
