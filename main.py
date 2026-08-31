import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import glob

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import gradio as gr
import fitz
from langchain_core.documents import Document
from rapidocr_onnxruntime import RapidOCR
from rank_bm25 import BM25Okapi
from langchain_classic.retrievers import EnsembleRetriever
import bm25_retriever

load_dotenv()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

ocr_engine = RapidOCR()

LLM = ChatOpenAI(
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    api_key = os.getenv("DEEPSEEK_API_KEY"),
    base_url = os.getenv("DEEPSEEK_BASE_URL"),
    temperature= 0.1
)

# EMBEDDINGS = HuggingFaceEmbeddings(
#     model_name="BAAI/bge-small-zh-v1.5",
#     model_kwargs={"device": "cpu"},
#     encode_kwargs={"normalize_embeddings": True}
# )

EMBEDDINGS = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-large-zh-v1.5",
    model_kwargs = {"device": "cpu"},
    encode_kwargs = {"normalize_embeddings": True},
)


TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    separators =[ "\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""]
)

RAG_PROMPT = ChatPromptTemplate.from_template("""你是一个专业的文档问答助手。请你根据以下检索到的文档内容回答用户的问题。

要求：
1. 只根据提供的文档内容回答，不要编造文档中没有的信息
2. 如果文档中没有相关内容，直接回答“根据提供的文档，无法找到信息”
3. 回答时尽量引用文档原文，关键信息标注来源
4. 用中文回答

【检索到的内容】
{context}

【用户问题】
{question}

【你的回答】
""")

def try_repair_pdf(pdf_path):
    """尝试修复损坏的PDF，返回修复后的字节数据，失败返回None"""
    import io
    try:
        import pikepdf
        with pikepdf.open(pdf_path, allow_overwriting_input = False) as pdf:
            buf = io.BytesIO()
            pdf.save(buf)
            return buf.getvalue()
    except Exception as e:
        pass
    return None

def ocr_page(pdf_data, page_num):
    """对单页做OCR：渲染成高分辨率图片 → rapidocr识别文字"""
    doc = fitz.open(stream = pdf_data, filetype = "pdf")
    try:
        page = doc[page_num]
        # 2倍分辨率渲染，提高OCR准确率
        pix = page.get_pixmap(matrix = fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()

    result,_ = ocr_engine(img_bytes)

    if result:
        text = [line[1] for line in result if line and len(line) >= 2]
        return "\n".join(text)
    return ""

def ocr_image(image_bytes):
    """对单张图片字节做OCR，返回文字"""
    try:
        result, _ = ocr_engine(image_bytes)  # 直接传bytes，返回(结果,耗时)
        if not result:
            return ""
        return "\n".join([line[1] for line in result if line and len(line) >= 2])
    except Exception as e:
        print(f"    图片OCR失败: {e}")
        return ""


def table_to_markdown(table):
    """二维列表表格 → Markdown格式文本"""
    if not table:
        return ""
    cleaned = [[str(cell).strip() if cell else "" for cell in row] for row in table]
    header = cleaned[0]
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in cleaned[1:]:
        while len(row) < len(header):
            row.append("")
        lines.append("| " + " | ".join(row[:len(header)]) + " |")
    return "\n".join(lines)


def extract_tables(pdf_data, pdf_name):
    """用pdfplumber提取表格，自动合并跨页表格"""
    import io
    import pdfplumber

    table_docs = []
    pending_table = None  # 缓存上一页未结束的表格

    def flush_pending():
        """将缓存的跨页表格作为独立表格输出（兜底，防止丢失）"""
        nonlocal pending_table
        if pending_table is not None:
            table_docs.append(Document(
                page_content = table_to_markdown(pending_table["rows"]),
                metadata={
                    "source": pdf_name,
                    "page": str(pending_table["start_page"]),
                    "is_table": True
                }
            ))
            pending_table = None

    with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
        for page_num, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            if not tables:
                flush_pending()  # 本页无表格，缓存表不可能有延续，直接输出
                continue

            for table_idx, table in enumerate(tables):
                # 有缓存表时，单行可能是跨页延续的最后一行，不过滤
                if pending_table is None:
                    if not table or len(table) < 2:
                        continue
                else:
                    if not table:
                        continue

                # ===== 检测：当前表格是不是上一页表格的延续 =====
                if pending_table is not None:
                    if table[0] == pending_table["header"]:
                        # 表头匹配 → 是延续表，去掉重复表头后合并
                        table = table[1:]
                        merged = pending_table["rows"] + table
                        start_page = pending_table["start_page"]
                        pending_table = None
                        table_docs.append(Document(
                            page_content=table_to_markdown(merged),
                            metadata={"source": pdf_name, "page": f"{start_page}-{page_num+1}", "is_table": True}
                        ))
                        continue
                    else:
                        # 表头不匹配 → 不是延续，先输出缓存表，再正常处理当前表
                        flush_pending()
                        if len(table) < 2:
                            continue

                # ===== 检测：当前表格是不是在页面底部（可能跨到下一页）=====
                is_last_on_page = (table_idx == len(tables) - 1)
                if is_last_on_page and page_num < len(pdf.pages) - 1:
                    # 缓存起来，等下一页判断是否续表
                    pending_table = {
                        "header": table[0],
                        "rows": table,
                        "start_page": page_num + 1
                    }
                    continue

                # 普通表格，直接转Markdown
                table_docs.append(Document(
                    page_content=table_to_markdown(table),
                    metadata={"source": pdf_name, "page": page_num + 1, "is_table": True}
                ))

        # 所有页处理完，仍有缓存说明它没有跨页延续，直接输出
        flush_pending()

    return table_docs

def load_documents():
    documents = []
    pdf_files = sorted(glob.glob(os.path.join(DOCUMENTS_DIR, "*.pdf")))
    print(f"\n发现{len(pdf_files)}个pdf文件")

    for i, pdf_path in enumerate(pdf_files, 1):
        pdf_data = None
        pdf_name = os.path.basename(pdf_path)
        print(f"\n[{i}/{len(pdf_files)}]加载pdf：{pdf_name}")
        doc = None
        try:
            try:
                doc = fitz.open(pdf_path)
            except Exception:
                # 直接打开失败，尝试修复
                print(f"    直接打开失败，尝试修复...")
                pdf_data = try_repair_pdf(pdf_path)
                if pdf_data:
                    try:
                        doc = fitz.open(stream = pdf_data, filetype = "pdf")
                        print(f"    修复成功！")
                    except Exception as e2:
                        print(f"    修复后仍失败: {e2}")
                        continue
                else:
                    print(f"    无法修复，跳过")
                    continue

            try:
                before_count = len(documents)  # 记录处理前的数量
                # 先收集所有页，标记哪些需要OCR（扫描版pdf）
                pages_data = []
                ocr_pages = []
                for page_num in range(len(doc)):
                    text = doc[page_num].get_text().strip()
                    images = doc[page_num].get_images()
                    need_ocr = (len(text) < 50 and len(images) > 0)
                    pages_data.append((page_num, text, need_ocr))
                    if need_ocr:
                        ocr_pages.append(page_num)

                if ocr_pages:
                    print(f"    扫描页检测: {len(ocr_pages)}页为纯图片扫描页，正在整页OCR...")
                    # 准备pdf_data给OCR用（如果是直接打开的，需要读文件）
                    if pdf_data is None:
                        with open(pdf_path, "rb") as f:
                            pdf_data = f.read()
                    page_idx_map = {pn: idx for idx, (pn, _, _) in enumerate(pages_data)}
                    ocr_ok = 0
                    for page_num in ocr_pages:
                        try:
                            ocr_text = ocr_page(pdf_data, page_num)
                            if ocr_text.strip():
                                idx = page_idx_map[page_num]
                                pages_data[idx] = (page_num, ocr_text, False)
                                ocr_ok += 1
                        except Exception as e:
                            print(f"    第{page_num + 1}页OCR失败: {e}")
                    print(f"    OCR完成: {ocr_ok}/{len(ocr_pages)}页成功")

                # ===== 新增：正规PDF含图片时，单独提取图片文字 =====
                print(f"    图片文字提取: 正在扫描各页嵌入图片...")
                for idx, (page_num, text, need_ocr) in enumerate(pages_data):
                    images = doc[page_num].get_images(full = True)
                    if not images:
                        continue
                    img_texts = []
                    for img_i, image in enumerate(images):
                        xref = image[0]
                        base = doc.extract_image(xref)
                        if(base["width"] < 50 or base["height"] < 50):# 跳过装饰小图
                            continue
                        t = ocr_image(base["image"])
                        if t.strip():
                            img_texts.append(f"[图{img_i+1}]\n{t.strip()}")
                    if img_texts:
                        pages_data[idx] = (page_num, text + "\n\n" + "\n\n".join(img_texts), need_ocr)
                        print(f"    图片文字: 第{page_num + 1}页提取到{len(img_texts)}张图的文字")

                # 转成Document
                for page_num, text, _ in pages_data:
                    if text.strip():
                        documents.append(Document(
                            page_content = text,
                            metadata = {"source": pdf_name, "page": page_num + 1}
                        ))

                # 提取表格（含跨页合并）
                try:
                    if pdf_data is None:
                        with open(pdf_path, "rb") as f:
                            pdf_data = f.read()
                    table_docs = extract_tables(pdf_data, pdf_name)
                    if table_docs:
                        documents.extend(table_docs)
                        print(f"    提取表格: {len(table_docs)}个")
                except Exception as e:
                    print(f"    表格提取跳过: {e}")

                added = len(documents) - before_count
                print(f"    ✅ 成功，本文件新增 {added} 个片段（共 {len(pages_data)} 页）")
            finally:
                if doc is not None:
                    doc.close()
        except Exception as e:
            print(f"    ❌ 解析失败，已跳过: {e}")

    for txt_path in glob.glob(os.path.join(DOCUMENTS_DIR, "*.txt")):
        try:
            print(f"加载 TXT: {os.path.basename(txt_path)}")
            loader = TextLoader(txt_path, encoding="utf-8")
            documents.extend(loader.load())
        except Exception as e:
            print(f"    ❌ TXT加载失败: {e}")

    return documents

def build_vector_db():
    print("=" * 50)
    print("开始构建知识库...")

    documents = load_documents()
    if not documents:
        print(f"⚠️ documents 文件夹里没有找到 PDF 或 TXT 文件！")
        return None

    pdf_pages = sum(1 for d in documents if d.metadata.get("source", "").endswith(".pdf") and not d.metadata.get("is_table"))
    tables = sum(1 for d in documents if d.metadata.get("is_table"))
    txt_files = sum(1 for d in documents if d.metadata.get("source", "").endswith(".txt"))
    print(f"共加载 {len(documents)} 个文档片段（PDF页 {pdf_pages} + 表格 {tables} + TXT {txt_files}）")

    chunks = TEXT_SPLITTER.split_documents(documents)
    print(f"分块后共{len(chunks)}个文本块")

    # 构建 BM25 索引（和向量库用同一份分块）
    bm25_retriever.BM25_DOCS = [(doc.page_content, doc.metadata) for doc in chunks]
    corpus = [list(doc.page_content) for doc in chunks]
    bm25_retriever.BM25_INDEX = BM25Okapi(corpus)
    print(f"BM25 索引构建完成，共 {len(chunks)} 个文本块")

    vector_db = Chroma.from_documents(
        documents = chunks,
        embedding = EMBEDDINGS,
        persist_directory = CHROMA_DB_DIR,
    )
    vector_db.persist()

    print(f"✅ 知识库构建完成，已保存到 {CHROMA_DB_DIR}")
    print("=" * 50)
    return vector_db

def get_vector_db():
    if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
        print("加载已有知识库...")
        vector_db = Chroma(
            persist_directory = CHROMA_DB_DIR,
            embedding_function = EMBEDDINGS,
        )

        # 从 ChromaDB 读回所有文档，重建 BM25 索引
        if bm25_retriever.BM25_INDEX is None:
            all_data = vector_db.get()
            all_docs = all_data["documents"]
            all_metadatas = all_data["metadatas"]
            bm25_retriever.BM25_DOCS = list(zip(all_docs, all_metadatas))
            corpus = [list(text) for text in all_docs]
            bm25_retriever.BM25_INDEX = BM25Okapi(corpus)
            print(f"BM25 索引已从知识库重建，共 {len(all_docs)} 个文本块")
        return vector_db

    else:
        return build_vector_db()

def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[来源：{doc.metadata.get('source','未知')}，第{doc.metadata.get('page','?')}页]\n{doc.page_content}"
        for doc in docs
    )

def create_rag_chain(vector_db):
    # 向量检索：多取候选，融合后截断
    vec_retriever = vector_db.as_retriever(search_kwargs = {"k" : 10})
    # BM25 检索
    bm_retriever = bm25_retriever.BM25Retriever(k = 10)
    # 混合检索：weights = [BM25权重, 向量权重]
    ensemble_retriever = EnsembleRetriever(
        retrievers = [bm_retriever, vec_retriever],
        weights = [0.5, 0.5],
        number_of_results = 6,
    )
    rag_chain = (
        {"context": ensemble_retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | LLM
        | StrOutputParser()
    )
    return rag_chain


def answer_question(question, history):
    if not question.strip():
        return "", history

    vector_db = get_vector_db()
    if vector_db is None:
        # 错误消息也作为 assistant 回复加入历史
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ 请先在 documents 文件夹放入 PDF 或 TXT 文件，然后重启程序。"})
        return "", history

    rag_chain = create_rag_chain(vector_db)
    answer = rag_chain.invoke(question)

    # 新版格式：分两条加入，user 和 assistant 各一条
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return "", history


def rebuild_knowledge_base():
    import shutil
    if os.path.exists(CHROMA_DB_DIR):
        shutil.rmtree(CHROMA_DB_DIR)

    vector_db = build_vector_db()
    if vector_db:
        return "✅ 知识库重建完成！现在可以提问了。"
    else:
        return "❌ 重建失败，请检查 documents 文件夹里是否有文件。"



if __name__ == "__main__":
    get_vector_db()
    with gr.Blocks(title="RAG 知识库问答系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 📚 RAG 知识库问答系统")
        gr.Markdown("基于本地文档的智能问答，支持 PDF 和 TXT 格式。")
        with gr.Row():
            rebuild_btn = gr.Button("🔄 重建知识库（文档更新后点这个）")
            status_text = gr.Textbox(label="状态", value="知识库已就绪...")

        chatbot = gr.Chatbot(height=500, label="对话")
        msg = gr.Textbox(label="输入你的问题", placeholder="例如：文档里讲了什么核心内容？")

        with gr.Row():
            submit_btn = gr.Button("发送", variant="primary")
            clear_btn = gr.Button("清空对话")

        submit_btn.click(answer_question, inputs=[msg, chatbot], outputs=[msg, chatbot])
        msg.submit(answer_question, inputs=[msg, chatbot], outputs=[msg, chatbot])
        clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])
        rebuild_btn.click(rebuild_knowledge_base, outputs=status_text)
    print("\n🚀 启动 RAG 问答系统...")
    print("浏览器会自动打开，如果没打开请手动访问 http://127.0.0.1:7860")
    demo.launch(inbrowser=True, share=False)
