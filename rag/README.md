# 金融数学 RAG 知识检索系统

基于 `金融数学/` 文件夹下的复习资料，构建面向期末考点的本地知识检索系统。针对**算子级别笔记（O1–O19）**做了结构感知切片，并采用**稠密向量 + BM25 混合检索 + 交叉编码器重排序**三层流水线，提升知识点检索准确率。

---

## 1. 系统架构

```
源文件 (.md / .tex / .pdf)
        ↓
  结构感知切片（按算子/标题）
        ↓
  BGE-M3 嵌入 → ChromaDB 向量库
        ↓
  查询 → 稠密检索(Top20) + BM25(Top20)
        ↓
  RRF 融合(Top30) → BGE-Reranker-v2-m3 重排(Top8)
        ↓
  返回最相关知识片段
```

### 各模块优化说明

| 模块 | 方案 | 优化点 |
|------|------|--------|
| **数据加载** | Markdown / LaTeX / PDF 三格式 | TeX 保留算子标记与公式；PDF 用 PyMuPDF 提取文本 |
| **数据切片** | 算子优先 + 段落边界 + 重叠 | 按 `O1`–`O19`、章节标题切分，避免公式被截断 |
| **嵌入模型** | `BAAI/bge-m3` | 中英双语，适合含公式的金融数学文本 |
| **向量数据库** | ChromaDB（余弦 HNSW） | 本地持久化，支持按 `operator_id` 元数据过滤 |
| **检索器** | 稠密 + BM25 + RRF | 语义检索与关键词（如 YTM、O9）互补 |
| **重排序** | `BAAI/bge-reranker-v2-m3` | 交叉编码器精排，显著提升 Top-K 准确率 |

---

## 2. 环境准备

### 要求

- Python 3.10+
- 约 4 GB 磁盘空间（模型缓存 + 向量库）
- 首次运行需联网下载模型（约 2.3 GB）

### 安装步骤

```bash
cd "金融数学/rag"

# 创建虚拟环境（仅需一次）
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

> 模型缓存默认保存在 `rag/.cache/huggingface/`，无需写入系统目录。

---

## 3. 构建索引

```bash
cd "金融数学/rag"
source .venv/bin/activate

# 首次构建（会下载嵌入模型，Apple Silicon 自动使用 MPS 加速）
python build_index.py

# 资料更新后强制重建
python build_index.py --force
```

**预期输出示例：**

```
发现源文件: 21 个
成功加载文档: 19 个
生成切片: 196 块
算子覆盖: O1–O19 ...
完成！向量库共 196 条记录。
```

### 已索引的资料

- `金融数学-期末复习算子级别笔记`（.tex / .pdf）— **核心**
- `金融数学-期末标准答案与总复习笔记`（.md / .tex / .pdf）
- `金融数学-期末模拟题与参考答案`（.md / .tex / .pdf）
- `2026春金融数学随堂测标准答案`、`2026年6月第二次测验标准答案_X1Y9`
- `第一次月考资料/` 下的讲义与习题
- `资料清单与考点覆盖.md`
- 教材 PDF、拓展资料（扫描版 PDF 若无法提取文字会自动跳过）

---

## 4. 检索查询

### 单次查询

```bash
python query.py "债券修正久期怎么算"
python query.py "远期合约中途价值"
python query.py "Sharpe比率和Sortino的区别"
```

### 按算子过滤（精确定位 O1–O19）

```bash
python query.py "息票债价格公式" -o O9
python query.py "等额本息月供" -o O17
python query.py "二叉树风险中性定价" -o O19
```

### 交互模式

```bash
python query.py -i
```

### 其他参数

```bash
# 返回前 5 条
python query.py "零息利率 bootstrap" -k 5

# JSON 输出（便于接入其他工具）
python query.py "跨式期权策略" --json

# 跳过重排序（更快，精度略低）
python query.py "名义利率换算" --no-rerank
```

---

## 5. 在 Python 中调用

```python
import sys
sys.path.insert(0, "金融数学/rag")

from query import search

results = search("Macaulay久期和凸性", top_k=5)
for r in results:
    meta = r["metadata"]
    print(meta.get("operator_id"), meta.get("source_path"))
    print(r["text"][:300])
    print("---")
```

---

## 6. 与 Cursor / AI 助手配合使用

本系统输出**检索片段**，不直接生成答案。推荐工作流：

1. 运行 `python query.py "你的问题" -k 5` 获取相关片段
2. 将检索结果粘贴到 Cursor 对话，让 AI 基于资料作答
3. 对明确考点，加 `-o O编号` 过滤，例如 `-o O11` 查久期

**提问技巧：**

| 较差 | 较好 |
|------|------|
| 债券 | 息票债价格公式，年利率 4%，剩余 4 年 |
| 期权 | 跨式策略到期损益图，标的价格服从正态分布 |
| 年金 | 普通年金现值公式 a_n，年有效利率 i |

---

## 7. 算子编号速查

| 算子 | 考点 |
|------|------|
| O1–O2 | 利率换算、连续复利 |
| O3–O4 | 年金现值/终值、递增递减年金 |
| O5–O6 | 不规则现金流、线性拟合预测 |
| O7–O8 | 远期定价、远期合约价值 |
| O9–O12 | 债券定价、YTM、久期、无套利复制 |
| O13 | 基差与套期保值 |
| O14–O15 | 期权策略、正态概率 |
| O16 | 基金评价（TWR/MWR/Sharpe 等） |
| O17–O18 | 等额本息、教育投资回本 |
| O19 | 二叉树风险中性定价 |

完整映射见 `资料清单与考点覆盖.md` 与 `config.py` 中的 `OPERATOR_TOPICS`。

---

## 8. 目录结构

```
金融数学/rag/
├── README.md              # 本说明
├── requirements.txt       # Python 依赖
├── config.py              # 模型与切片参数
├── document_loader.py     # 多格式加载
├── chunker.py             # 结构感知切片
├── embedder.py            # BGE-M3 嵌入
├── vector_store.py        # ChromaDB 封装
├── retriever.py           # 混合检索
├── reranker.py            # 交叉编码器重排
├── build_index.py         # 建索引 CLI
├── query.py               # 查询 CLI
├── chroma_db/             # 向量库（构建后生成）
├── bm25_cache.pkl         # BM25 索引缓存
└── .cache/huggingface/    # 模型缓存
```

---

## 9. 调优参数

编辑 `config.py` 可调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 嵌入模型 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排序模型 |
| `CHUNK_SIZE` | 900 | 切片最大字符数 |
| `CHUNK_OVERLAP` | 150 | 切片重叠 |
| `DENSE_TOP_K` / `BM25_TOP_K` | 20 | 各路检索候选数 |
| `RERANK_TOP_K` | 8 | 最终返回条数 |

修改后需执行 `python build_index.py --force` 重建索引。

---

## 10. 常见问题

**Q: 首次构建很慢？**  
A: 需下载约 2 GB 模型。Apple Silicon Mac 会自动使用 MPS GPU；纯 CPU 约需 10–30 分钟。

**Q: 某些 PDF 没有被索引？**  
A: 扫描版 PDF 无文字层时无法提取，建议优先使用同名的 `.tex` / `.md` 文件。

**Q: 检索结果不相关？**  
A: 尝试：① 加算子过滤 `-o O编号`；② 使用更具体的关键词；③ 确认已 `--force` 重建索引。

**Q: 如何更新资料？**  
A: 将新文件放入 `金融数学/` 目录，然后 `python build_index.py --force`。

---

## 11. 快速上手（三步）

```bash
cd "金融数学/rag"
source .venv/bin/activate
pip install -r requirements.txt          # 仅首次
python build_index.py                    # 仅首次或资料变更后
python query.py "第二次月考债券YTM怎么求" -o O9
```
