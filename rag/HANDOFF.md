# 金融数学 RAG — 任务交接文档

> 生成日期：2026-06-08  
> 用途：将本任务迁移到性能更好的主机后，把本文档发给 Cursor，让其继续完成剩余工作。

---

## 一、任务目标

为 `金融数学/` 文件夹下的期末复习资料建立**本地 RAG 知识检索系统**，优化向量库、数据加载、切片、嵌入、混合检索、重排序，用于精准检索 O1–O19 算子知识点。

---

## 二、当前进度（已完成）

### ✅ 代码已全部写好

路径：`金融数学/rag/`

| 文件 | 作用 |
|------|------|
| `config.py` | 模型、切片、检索参数；O1–O19 考点映射 |
| `document_loader.py` | 加载 `.md` / `.tex` / `.pdf`（PyMuPDF） |
| `chunker.py` | **结构感知切片**：按算子/章节标题切分，保留元数据 |
| `embedder.py` | `BAAI/bge-m3` 嵌入，自动选 CUDA/MPS/CPU |
| `vector_store.py` | ChromaDB 持久化，余弦相似度 |
| `retriever.py` | 稠密检索 + BM25 + RRF 融合 |
| `reranker.py` | `BAAI/bge-reranker-v2-m3` 交叉编码器重排 |
| `env_setup.py` | HF 缓存目录、设备检测 |
| `build_index.py` | 建索引 CLI |
| `query.py` | 查询 CLI（支持 `-o O9` 算子过滤、交互模式） |
| `requirements.txt` | Python 依赖 |
| `README.md` | 中文使用说明（已写好） |

### ✅ 数据加载与切片已验证

- 发现源文件：**21 个**
- 成功加载文档：**19 个**（2 个 PDF 可能为扫描版无文字层）
- 生成切片：**196 块**
- 算子覆盖：**O1–O19 均有对应块**（O16 仅 1 块，可后续优化）

### ✅ 依赖曾在本机安装成功

- 虚拟环境：`金融数学/rag/.venv`（Python 3.13）
- **不建议跨机复制 `.venv`**，新主机应重新 `pip install`

### ✅ 部分模型已缓存

- `rag/.cache/huggingface/models--BAAI--bge-m3/` 已下载（嵌入模型）
- **重排序模型 `bge-reranker-v2-m3` 尚未下载**

### ✅ 使用文档

- `README.md` 已包含安装、建索引、查询、算子速查、调参说明

---

## 三、当前阻塞（未完成）

| 项目 | 状态 | 说明 |
|------|------|------|
| **向量索引构建** | ❌ 未完成 | `build_index.py --force` 在嵌入阶段极慢/中断 |
| **ChromaDB 数据** | ❌ 空库 | `store.count == 0`，索引未写入 |
| **BM25 缓存** | ❌ 不存在 | `bm25_cache.pkl` 未生成 |
| **检索功能验证** | ❌ 未测 | `query.py` 因空库无法运行 |
| **重排序模型** | ❌ 未下载 | 首次查询时才下载 |

### 阻塞原因

原主机（Apple Silicon Mac）上 `BAAI/bge-m3` 即使用 MPS，对 196 块文本的嵌入仍极慢（单 batch 长时间无进展）。**代码逻辑无已知 bug，瓶颈在算力与首次模型推理。**

---

## 四、新主机 Cursor 待办清单（按顺序执行）

### 步骤 0：复制文件

将以下内容复制到新主机（路径保持一致即可）：

```
2026期末考试资料/
└── 金融数学/
    ├── （全部复习资料 .md/.tex/.pdf）
    └── rag/
        ├── *.py, requirements.txt, README.md, HANDOFF.md
        └── .cache/huggingface/   # 可选，省去重新下载 bge-m3
```

**不要复制**（在新机构建）：
- `rag/.venv/`
- `rag/chroma_db/`（空库/半成品，建议删除后重建）
- `rag/bm25_cache.pkl`（不存在）

---

### 步骤 1：环境搭建

```bash
cd "金融数学/rag"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

若有 NVIDIA GPU，确认 `python -c "import torch; print(torch.cuda.is_available())"` 为 `True`。

---

### 步骤 2：构建索引（核心任务）

```bash
cd "金融数学/rag"
source .venv/bin/activate
python build_index.py --force
```

**成功标志：**
```
完成！向量库共 196 条记录。
```

然后验证：
```bash
python -c "from vector_store import VectorStore; print(VectorStore().count)"
# 应输出 196
```

---

### 步骤 3：检索冒烟测试

```bash
python query.py "债券修正久期怎么算" -o O11
python query.py "远期合约中途价值" -o O8
python query.py "Sharpe和Sortino区别" -o O16
python query.py "等额本息月供公式" -o O17
```

检查：返回结果应来自算子笔记/月考答案，且 `operator_id` 与 `-o` 过滤一致。

---

### 步骤 4：（可选）优化与修补

1. **O16 仅 1 块**：检查 `chunker.py` 对基金评价讲义的切分，考虑按小节再拆
2. **扫描版 PDF**：`金融数学 第5版.pdf`、`金融数学(1).pdf` 若无可提取文字，在 README 中注明或补充 OCR
3. **GPU 批大小**：有 CUDA 时可在 `config.py` 将 `EMBED_BATCH_SIZE` 调至 32–64
4. **添加 `.gitignore`**（若入库 git）：
   ```
   rag/.venv/
   rag/chroma_db/
   rag/.cache/
   rag/bm25_cache.pkl
   rag/__pycache__/
   ```

---

## 五、给新主机 Cursor 的 Prompt（可直接粘贴）

```
请继续完成「金融数学 RAG」任务。阅读 金融数学/rag/HANDOFF.md 和 README.md。

当前状态：代码已全部写好，但索引未构建成功（chroma count=0）。
请在当前机器上：
1. 新建 venv 并 pip install -r requirements.txt
2. 运行 python build_index.py --force，直到输出「向量库共 196 条记录」
3. 用 query.py 对 O9/O11/O16/O17 做检索冒烟测试
4. 若测试通过，汇报结果；若 O16 检索差，优化 chunker 对基金评价讲义的切片
5. 不要改动无关代码，不要重写已有模块
```

---

## 六、关键配置速查

```python
# config.py
EMBEDDING_MODEL = "BAAI/bge-m3"           # ~2.3GB
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3" # 首次查询下载
CHUNK_SIZE = 900
DENSE_TOP_K = 20
BM25_TOP_K = 20
RERANK_TOP_K = 8
```

设备优先级：`CUDA > MPS > CPU`（见 `env_setup.py`）

---

## 七、验收标准

- [ ] `build_index.py --force` 成功，向量库 ≥ 196 条
- [ ] `bm25_cache.pkl` 已生成
- [ ] `query.py "债券YTM"` 返回 O9 相关内容
- [ ] `query.py "久期" -o O11` 算子过滤生效
- [ ] README.md 中的示例命令均可运行
