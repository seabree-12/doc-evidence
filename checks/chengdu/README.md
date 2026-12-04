# 成都案例回归验证集 v2

这套验证集用成都离婚案关联的公开材料检查 Wensu 的四个阶段。查询文书是武侯法院的案件说明及关联刑案起诉书公开末段。证据库包含告诫书、出院病情证明和伤残鉴定意见书的公开照片。

## 四层验证

| 阶段 | 输入 | 达标条件 |
| --- | --- | --- |
| `parse` 解析还原 | 文书和证据原图、法院说明分页版 | 直接检查 Wensu 解析出的文本块。核对六条主张的关键字、页覆盖，以及法院说明第 3 页的事件阅读顺序。 |
| `split` 文书单句切分 | 人工校读文本，保留测试所需的块边界和页边界 | 对照人工标注的句子和顺序。检验同块断句、同页跨块接续和跨页接续，并检查当前句子的字符偏移是否指向原块。 |
| `merge` 句子合并 | 人工标注的句子列表 | 检查当前句与相邻句按原顺序进入检索上下文，覆盖文首、文中、文末和单句文书。 |
| `trace` 证据溯源 | 原始文书及三份证据照片 | 通过 Wensu 命令重新入库和查询。核对前五中的目标段落、原图框、证据支持范围和负例状态。 |

切句和合并各用人工校读输入，前一层失败时仍可单独验证。合并测的是接收已切好的句子后如何拼接上下文，实际检索收益在溯源阶段用两种模式比较。

[cases.json](cases.json) 保存原有六条主张的证据标注和解析检查词。[text-stages.json](text-stages.json) 保存人工校读的切句、合并用例及阅读顺序标注。原图框以左上角为原点，顺序为左、上、右、下，单位为像素。图框和人工标注的交并比至少为 0.50 才达标。起诉书指控用例的告诫书只作为关联背景，其排名不计入支持证据命中率。

## 长图和第 3 页独立验收

先使用原始 JPG 和分页 PDF 单独验收两项解析修复。长图核对五个正文锚点、文字唯一性、原图位置及图片保留情况。PDF 核对第 3 页的五个锚点顺序、十行目标正文及页内坐标。

```sh
uv run --locked python checks/chengdu/layout_acceptance.py --output results/chengdu-layout-acceptance
```

输出目录须为新目录。使用 `--control` 可关闭 Wensu 的版面修正，用另一输出目录重跑相同断言，复现原有问题。独立验收通过后，再跑下列四层基线。

## 四层基线运行

从仓库根目录执行。验证材料默认取自 `data/cases/chengdu-xie-he-2024/`，保留在本地忽略目录。可复制其 `source/` 和 `evidence/` 或解压上一版固定材料包。解析和溯源会校验所用文书及照片的 SHA-256。切句和合并只需要检验用的人工校读文本及项目 Python 环境。

```sh
uv run --locked python checks/chengdu/run.py --output results/chengdu-recheck-v2
uv run --locked python checks/chengdu/run.py --stage parse
uv run --locked python checks/chengdu/run.py --stage split
uv run --locked python checks/chengdu/run.py --stage merge
uv run --locked python checks/chengdu/run.py --stage trace
```

默认 `--gate baseline` 检查已达标的项目是否退步。`--gate acceptance` 要求所选阶段全部达标。省略 `--output` 会写入临时目录。可用 `--artifacts` 指定 Docling 模型目录，用 `--model` 指定溯源所用的向量模型。

各阶段在 `report.json` 中独立记录。解析另存原始文本块 `parsed.json`。溯源另存索引和两份文书的原始 JSONL。索引每次重新生成。

```sh
uv run --locked python -m unittest discover -s checks/chengdu
uv run --locked python -m unittest discover -s tests
```
