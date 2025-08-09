from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List, Tuple
from langchain.schema import Document

# modell laden (Cross-Encoder) Huggingface
model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def rerank(query: str, docs: List[Document], top_k: int = 5) -> List[Document]:

    # query-doc combination
    inputs = [f"{query} [SEP] {doc.page_content}" for doc in docs]
    tokenized = tokenizer(inputs, padding=True, truncation=True, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**tokenized)
        scores = outputs.logits.squeeze()

    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    reranked = [doc for doc, score in scored_docs[:top_k]]
    return reranked
