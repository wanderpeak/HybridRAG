# RAG 知识库问答系统

一个本地 RAG 知识库问答系统：把 PDF/TXT 文档切块入库（ChromaDB），用 BM25 + 向量混合检索相关内容，交给 DeepSeek 生成回答，带一个 Gradio 网页对话界面。

将任意中文 PDF/TXT 文档放入 `documents/` 目录即可构建专属知识库，适合用作个人学习复习、文档检索问答助手。

## 功能特性

- **PDF 解析**：基于 PyMuPDF，文本版 PDF 直接抽取文字；损坏的 PDF 会先尝试用 pikepdf 修复再解析
- **扫描版 OCR**：自动检测文字过少且含图片的页面（判定为扫描页），用 RapidOCR 识别；正文里的插图也会单独提取并 OCR，文字以 `[图N]` 标注追加到对应页
- **表格提取**：用 pdfplumber 提取表格转成 Markdown，跨页表格自动检测表头并合并
- **BM25 + 向量混合检索**：BM25 负责精确关键词（术语、专有名词），向量负责语义相似，EnsembleRetriever 用 RRF 融合两路结果
- **Gradio 对话界面**：网页聊天，支持多轮提问，检索内容携带文件名和页码供模型参考
- **一键重建知识库**：documents 目录内容更新后点一下按钮即可重建

## 环境要求

- Python 3.10 及以上版本
- 首次运行需联网下载嵌入模型（约 1.3GB，代码已内置 hf-mirror 镜像，国内网络可直接使用）
- DeepSeek API Key（[platform.deepseek.com](https://platform.deepseek.com) 申请）

安装依赖：

```bash
pip install langchain langchain-community langchain-core langchain-classic langchain-text-splitters langchain-huggingface langchain-openai chromadb sentence-transformers gradio pymupdf pdfplumber pikepdf python-dotenv rapidocr-onnxruntime rank-bm25
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/wanderpeak/HybridRAG.git
cd HybridRAG
```

### 2. 安装依赖

见上面的 pip install 命令。

### 3. 配置 .env

在项目根目录建一个 `.env` 文件（可参考下面的 .env.example）：

```env
# .env.example
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

三个变量的说明：

| 变量 | 说明 |
|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek 平台申请的 API Key，必填 |
| `DEEPSEEK_BASE_URL` | DeepSeek 的接口地址，填 `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 模型名，默认 `deepseek-chat`，不填代码里也是这个默认值 |

### 4. 放入文档

把 PDF / TXT 文件丢进 `documents/` 目录即可，启动时会自动扫描。目录不存在就手动建一个。

### 5. 运行

```bash
python main.py
```

首次运行会自动下载 `BAAI/bge-large-zh-v1.5` 嵌入模型并构建知识库，之后启动直接加载已有向量库。

## 使用说明

启动后浏览器会自动打开 `http://127.0.0.1:7860`（没自动开就手动访问）。

![RAG 知识库问答系统界面](docs/screenshot.png)

### 页面布局

从上到下四块：

- **标题区**：系统名称和一句话说明
- **重建知识库 + 状态**：左边是「🔄 重建知识库（文档更新后点这个）」按钮，右边的状态框显示当前状态（初始为 "知识库已就绪..."），点击重建后等待完成，状态框会显示重建结果
- **对话区**：你的问题在右侧气泡，回答在左侧。回答通常会分点说明，代码相关问题会附带代码块，检索到的内容会携带文件名和页码信息，模型回答时会参考这些来源
- **输入区**：底部输入框（回车或点「发送」都能提交），旁边是「清空对话」按钮

### 操作说明

1. **日常提问**：直接在输入框打字，回车发送。比如「八皇后算法怎么处理？」「HashMap 的底层实现原理是什么」。文档里没有的内容，模型会回答找不到，不会瞎编
2. **文档更新后**：往 `documents/` 里增删文件后，点一下「🔄 重建知识库」，等状态框提示完成即可，期间不用重启程序
3. **多轮追问**：直接接着问就行，比如先问「快速排序怎么写」，再问「时间复杂度呢」，模型会结合上文回答
4. **清空对话**：点「清空对话」，聊天记录清零，重新开始

提问建议直接问文档里的内容，效果最稳。文档里没有的内容，模型会回答找不到。

## 项目结构

```
HybridRAG/
├── main.py               # 主程序：PDF加载/OCR/表格提取/向量库/混合检索/Gradio界面
├── bm25_retriever.py     # 自定义 BM25 检索器（继承 LangChain BaseRetriever）
├── .env                  # 环境变量（需自行创建）
├── .env.example          # .env 模板
├── docs/
│   └── screenshot.png    # 界面截图
├── documents/            # 放 PDF / TXT 文档
│   ├── xxx.pdf
│   └── xxx.txt
└── chroma_db/            # ChromaDB 向量库持久化目录
```

## 混合检索说明

基于 LangChain 的 `EnsembleRetriever` 实现 BM25 稀疏检索与向量稠密检索的融合，兼顾关键词精确匹配与语义相似度召回。

### 检索链路

- **BM25 稀疏检索**（`bm25_retriever.py`）：基于 `rank_bm25` 的 `BM25Okapi` 实现。中文文本无天然空格分隔，采用字符级切分（`list(query)`）构建索引，在技术文档场景下对专有名词、术语缩写等关键词的匹配精度稳定，且无需引入额外分词器，避免分词错误向检索结果传播。BM25 索引语料与写入 ChromaDB 的向量语料为同一份分块，通过索引下标可直接取回 `source` / `page` 等元数据。
- **向量稠密检索**：基于 ChromaDB + `bge-large-zh-v1.5` 嵌入模型，对查询与文档块生成语义向量，通过余弦相似度召回语义相关内容。
- **结果融合**：`EnsembleRetriever` 内部采用 RRF（Reciprocal Rank Fusion）算法，每路结果按排名计分 `weight / (k + rank)`（`k=60`），两路分数相加后重排取 Top-N，排名越靠前的结果贡献越大。

### 权重配置

`weights = [0.5, 0.5]` 表示 BM25 与向量两路各占一半权重（顺序对应代码中 `[BM25, 向量]`）。偏向关键词精确匹配（如术语、报错信息检索）可调大第一项；偏向语义理解（如自然语言提问、概念查询）可调大第二项。

### 索引持久化策略

BM25 索引驻留内存、不落盘存储。程序启动时若检测到 ChromaDB 知识库已存在但 BM25 索引未构建，会自动从向量库读回全量文档并重建索引，确保两路检索数据一致。


## 注意事项

- **`chroma_db/` 是本地生成的向量库**，可以随时删除，下次启动或点击「重建知识库」会自动重新构建
- **首次运行需联网下载嵌入模型**（约 1.3GB），下载完成后后续运行可离线使用
- **扫描页会自动触发 OCR**：程序会自动检测文字层缺失的页面并调用 RapidOCR 识别，扫描页较多时首次构建耗时较长，纯文本 PDF 解析较快
- **文档较多时首次构建耗时较长**：包含 PDF 解析、OCR 识别、向量化三个阶段，期间请留意控制台日志，构建完成后后续启动为秒级加载
- **更换嵌入模型后需删除 `chroma_db/` 重新构建**：不同模型生成的向量维度不同，无法混用

## 常见问题

**Q：嵌入模型下载超时 / 连不上 HuggingFace？**

国内网络可以走镜像，运行前设置环境变量：

```bash
# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python main.py
```

或者直接手动从 HuggingFace 把 `BAAI/bge-large-zh-v1.5` 下载到本地，改代码里的 `model_name` 指向本地路径。

**Q：报 API Key 相关错误（401 / AuthenticationError）？**

按顺序检查：

1. `.env` 里的 `DEEPSEEK_API_KEY` 是否复制完整，前面有没有多余的空格或引号
2. `.env` 是不是放在项目根目录（和 main.py 同级）
3. DeepSeek 账户里还有没有余额

**Q：重建知识库很慢 / 卡住？**

多半是在 OCR 扫描页。看控制台日志，每本书会打印「扫描页检测: N页需OCR」。纯文本书秒过，扫描书正常要几分钟一本。

**Q：启动报端口占用（7860）？**

说明已经有一个实例在跑。找到之前的进程关掉，或者换端口：把 `main.py` 末尾的 `demo.launch(inbrowser=True, share=False)` 加上 `server_port=7861` 之类的参数。

**Q：问答结果不理想？**

先点一次「重建知识库」确保索引和文档同步。还不行的话可以调 `main.py` 里的检索参数（`BM25Retriever` 的 `k`、`EnsembleRetriever` 的 `weights`），或者换 `chunk_size` 试试。
