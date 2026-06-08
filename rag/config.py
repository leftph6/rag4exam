"""金融数学 RAG 系统配置。"""
from pathlib import Path

# 路径
RAG_ROOT = Path(__file__).resolve().parent
DATA_ROOT = RAG_ROOT.parent
CHROMA_DIR = RAG_ROOT / "chroma_db"
BM25_CACHE = RAG_ROOT / "bm25_cache.pkl"
HF_CACHE_DIR = RAG_ROOT / ".cache" / "huggingface"

# 向量库
COLLECTION_NAME = "finance_math_knowledge"

# 嵌入模型：中英双语 + 公式语境，适合金融数学资料
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024
EMBED_BATCH_SIZE = 16
EMBED_NORMALIZE = True  # 余弦检索前 L2 归一化

# 重排序模型
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_K = 8  # 重排后返回条数

# 检索
DENSE_TOP_K = 20
BM25_TOP_K = 20
HYBRID_TOP_K = 30  # 融合后送入重排器的候选数
RRF_K = 60  # Reciprocal Rank Fusion 常数

# 切片
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 80
MAX_CHUNK_SIZE = 1400

# 支持的源文件
SUPPORTED_EXTENSIONS = {".md", ".tex", ".pdf"}

# 跳过的目录/文件模式
SKIP_DIRS = {"rag", "__pycache__", ".git"}
SKIP_SUFFIXES = {".log", ".aux", ".toc", ".out"}

# 算子考点映射（用于元数据增强与过滤）
OPERATOR_TOPICS = {
    "O1": "利率等价、名义利率、连续复利、复利折现累积",
    "O2": "名义利率与有效利率换算",
    "O3": "普通年金、预付年金、年金现值终值",
    "O4": "递增年金、递减年金、连续年金",
    "O5": "不规则现金流估值、ACT/365",
    "O6": "最小二乘拟合、现金流预测",
    "O7": "股票远期定价",
    "O8": "远期合约中途价值",
    "O9": "债券定价、YTM",
    "O10": "零息利率、bootstrap",
    "O11": "久期、修正久期、凸性",
    "O12": "债券无套利复制",
    "O13": "基差、点价、套期保值",
    "O14": "看涨看跌期权到期损益、跨式策略",
    "O15": "正态盈利概率与期望",
    "O16": "TWR、MWR、Sharpe、Sortino、Calmar、基金评价",
    "O17": "分次支付年金、等额本息摊还表",
    "O18": "教育投资回本最低工资",
    "O19": "二叉树风险中性定价",
}
