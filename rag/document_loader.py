"""多格式文档加载：Markdown / LaTeX / PDF。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # pymupdf

from config import DATA_ROOT, SKIP_DIRS, SKIP_SUFFIXES, SUPPORTED_EXTENSIONS


@dataclass
class RawDocument:
    """加载后的原始文档。"""

    text: str
    source_path: str
    source_type: str
    title: str = ""
    extra_meta: dict = field(default_factory=dict)


def discover_source_files(root: Path | None = None) -> list[Path]:
    """递归发现可索引的源文件。"""
    root = root or DATA_ROOT
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def load_document(path: Path) -> RawDocument | None:
    """按扩展名分发加载。"""
    suffix = path.suffix.lower()
    rel = str(path.relative_to(DATA_ROOT))
    if suffix == ".md":
        text = path.read_text(encoding="utf-8", errors="ignore")
        return RawDocument(text=text, source_path=rel, source_type="md", title=_extract_md_title(text))
    if suffix == ".tex":
        text = _load_tex(path)
        return RawDocument(text=text, source_path=rel, source_type="tex", title=_extract_tex_title(text))
    if suffix == ".pdf":
        text, pages = _load_pdf(path)
        if not text.strip():
            return None
        return RawDocument(
            text=text,
            source_path=rel,
            source_type="pdf",
            title=path.stem,
            extra_meta={"pdf_pages": pages},
        )
    return None


def load_all_documents(root: Path | None = None) -> list[RawDocument]:
    """批量加载全部源文件。"""
    docs: list[RawDocument] = []
    for path in discover_source_files(root):
        doc = load_document(path)
        if doc and doc.text.strip():
            docs.append(doc)
    return docs


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _extract_md_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return ""


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

_LATEX_DROP_ENVS = (
    "documentclass", "usepackage", "geometry", "hypersetup", "pdfstringdefDisableCommands",
    "newcommand", "renewcommand", "setlist", "setlength", "pgfplotsset", "title", "author", "date",
    "maketitle", "tableofcontents", "newpage", "begin{document}", "end{document}",
)

_LATEX_CMD_REPLACEMENTS = [
    (r"\\textbf\{([^}]*)\}", r"\1"),
    (r"\\key\{([^}]*)\}", r"【\1】"),
    (r"\\op\{([^}]*)\}", r"【算子 \1】"),
    (r"\\ans\{([^}]*)\}", r"答案：\1"),
    (r"\\texttt\{([^}]*)\}", r"\1"),
    (r"\\emph\{([^}]*)\}", r"\1"),
    (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\mathrm\{([^}]*)\}", r"\1"),
    (r"\\mathbf\{([^}]*)\}", r"\1"),
    (r"\\bm\{([^}]*)\}", r"\1"),
    (r"\\overline\{([^}]*)\}", r"\1"),
    (r"\\ddot\{([^}]*)\}", r"\1"),
    (r"\\boxed\{([^}]*)\}", r"\1"),
    (r"\\section\*?\{([^}]*)\}", r"\n## \1\n"),
    (r"\\subsection\*?\{([^}]*)\}", r"\n### \1\n"),
    (r"\\subsubsection\*?\{([^}]*)\}", r"\n#### \1\n"),
    (r"\\item\s*", "- "),
    (r"\\\\", "\n"),
    (r"\\,", " "),
    (r"\\qquad", "  "),
    (r"\\quad", " "),
    (r"\\%", "%"),
    (r"\\_", "_"),
    (r"\\&", "&"),
    (r"\\rightarrow", "→"),
    (r"\\longrightarrow", "→"),
    (r"\\ln", "ln"),
    (r"\\exp", "exp"),
    (r"\\Prob", "P"),
    (r"\\E", "E"),
    (r"\\Phi", "Φ"),
    (r"\\varphi", "φ"),
    (r"\\delta", "δ"),
    (r"\\varepsilon", "ε"),
    (r"\\sigma", "σ"),
    (r"\\rho", "ρ"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\gamma", "γ"),
    (r"\\lambda", "λ"),
    (r"\\mu", "μ"),
    (r"\\pi", "π"),
    (r"\\theta", "θ"),
    (r"\\infty", "∞"),
    (r"\\cdot", "·"),
    (r"\\times", "×"),
    (r"\\leq", "≤"),
    (r"\\geq", "≥"),
    (r"\\neq", "≠"),
    (r"\\approx", "≈"),
    (r"\\pm", "±"),
]


def _load_tex(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return _clean_tex(raw)


def _extract_tex_title(text: str) -> str:
    m = re.search(r"\\title\{([^}]+)\}", text)
    if m:
        return re.sub(r"\\\\", " ", m.group(1)).strip()
    return ""


def _clean_tex(raw: str) -> str:
    text = raw

    # 去掉注释
    text = re.sub(r"(?m)^%.*$", "", text)

    # 去掉常见环境（保留 longtable 内容）
    for env in ("tikzpicture", "axis", "figure", "center", "enumerate", "itemize"):
        text = re.sub(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", "", text, flags=re.DOTALL)

    text = re.sub(r"\\begin\{longtable\}.*?(\\end\{longtable\}|\\bottomrule\s*)", _table_to_text, text, flags=re.DOTALL)

    # 数学环境转为可读块
    text = re.sub(r"\\\[(.*?)\\\]", r"\n[公式] \1\n", text, flags=re.DOTALL)
    text = re.sub(r"\$\$(.*?)\$\$", r"\n[公式] \1\n", text, flags=re.DOTALL)
    text = re.sub(r"\$([^$]+)\$", r" \1 ", text)

    for pattern, repl in _LATEX_CMD_REPLACEMENTS:
        text = re.sub(pattern, repl, text)

    # 删除剩余命令
    text = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _table_to_text(match: re.Match) -> str:
    block = match.group(0)
    rows = re.findall(r"([^\\&\n]+)", block)
    cleaned = []
    for cell in rows:
        cell = cell.strip()
        if not cell or cell in {"\\toprule", "\\midrule", "\\bottomrule", "\\endhead", "\\\\"}:
            continue
        if "tabular" in cell or "longtable" in cell:
            continue
        cleaned.append(cell)
    return "\n".join(cleaned) + "\n"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _load_pdf(path: Path) -> tuple[str, int]:
    """提取 PDF 文本；扫描版可能为空。"""
    parts: list[str] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            page_text = page.get_text("text").strip()
            if page_text:
                parts.append(f"## 第 {i + 1} 页\n\n{page_text}")
    return "\n\n".join(parts), len(parts)
