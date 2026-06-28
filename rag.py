from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

DATA_DIR = "data/career"
INDEX_DIR = "faiss_index"
BULLET_PREFIXES = ("- ", "• ", "* ")


def _embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-small")


def _load_raw_documents(data_dir: str) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(Path(data_dir).glob("**/*")):
        if path.suffix.lower() == ".pdf":
            documents.extend(PyPDFLoader(str(path)).load())
        elif path.suffix.lower() in (".txt", ".md"):
            documents.extend(TextLoader(str(path), encoding="utf-8").load())
    return documents


def _split_into_bullets(documents: list[Document]) -> list[Document]:
    """Split each loaded document into one chunk per accomplishment bullet,
    prefixed with the most recent non-bullet line (job title/section header)
    so each chunk stays self-contained for retrieval."""
    chunks: list[Document] = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        header = ""
        doc_chunks: list[Document] = []
        for raw_line in doc.page_content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(BULLET_PREFIXES):
                bullet = line.lstrip("-•* ").strip()
                content = f"{header}: {bullet}" if header else bullet
                doc_chunks.append(
                    Document(page_content=content, metadata={"source": source, "section": header})
                )
            else:
                header = line
        chunks.extend(doc_chunks if doc_chunks else [doc])
    return chunks


def load_documents(data_dir: str = DATA_DIR) -> list[Document]:
    raw_docs = _load_raw_documents(data_dir)
    return _split_into_bullets(raw_docs)


def build_vectorstore(docs: list[Document]) -> FAISS:
    vectorstore = FAISS.from_documents(docs, _embeddings())
    vectorstore.save_local(INDEX_DIR)
    return vectorstore


def load_vectorstore() -> FAISS | None:
    if not Path(INDEX_DIR).exists():
        return None
    return FAISS.load_local(INDEX_DIR, _embeddings(), allow_dangerous_deserialization=True)
