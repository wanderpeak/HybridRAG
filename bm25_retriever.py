from typing import List
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

BM25_INDEX = None
BM25_DOCS = []

class BM25Retriever(BaseRetriever):
    k: int = 10

    def _get_relevant_documents(
            self,
            query: str,
            *,
            run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        if BM25_INDEX is None or not BM25_DOCS:
            return []
        tokenized_query = list(query)
        scores = BM25_INDEX.get_scores(tokenized_query)
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:self.k]
        results = []
        for idx in top_indices:
            text, metadata = BM25_DOCS[idx]
            results.append(Document(page_content = text, metadata = metadata))
        return results