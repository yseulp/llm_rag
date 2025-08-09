# retriever_sparse.py

from langchain.retrievers import BM25Retriever
from langchain.schema import Document

def get_sparse_retriever(split_docs, k=10):
    
    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = k

    return bm25_retriever
