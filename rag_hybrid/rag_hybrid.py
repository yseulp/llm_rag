# rag_hybrid.py

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOllama
from retriever_dense import get_dense_retriever
from retriever_sparse import get_sparse_retriever
from retriever_dense import get_dense_retriever
from retriever_sparse import get_sparse_retriever
from langchain.schema import Document
from glob import glob
import time

def get_hybrid_retriever(split_docs, k=10, embedding_model_name="fine-tuned-embedder"):

    dense = get_dense_retriever(split_docs, embedding_model_name=embedding_model_name, k=k)
    sparse = get_sparse_retriever(split_docs, k=k)

    def retrieve(query: str) -> list[Document]:
        dense_docs = dense.get_relevant_documents(query)
        sparse_docs = sparse.get_relevant_documents(query)

        # Redundante entfernen 
        combined = {doc.page_content: doc for doc in dense_docs + sparse_docs}
        result = list(combined.values())[:k]

        # Terminalausgabe
        print("📄 Gefundene Dokumente (Hybrid):\n")
        for i, doc in enumerate(result, 1):
            print(f"--- Dokument {i} ---")
            print(doc.page_content[:500])  
            print()

        return result
        #return list(combined.values())[:k]

    return retrieve


# PDF 
pdf_files = glob("pdfs/*.pdf")
documents = []
for pdf_path in pdf_files:
    loader = PyPDFLoader(pdf_path)
    documents.extend(loader.load())
    print("✅ Gefundene PDFs:", pdf_path)

# Text split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
split_docs = text_splitter.split_documents(documents)

# Hybrid Retriever holen
hybrid_retrieve = get_hybrid_retriever(split_docs, k=10, embedding_model_name="fine-tuned-embedder")

# LLM (Ollama)
llm = ChatOllama(model="mistral")

# Chat loop
chat_history = []
print("Frag mich über die PDF! (exit zum Beenden)\n")

while True:
    query = input("Du: ")
    if query.lower() in ("exit", "quit"):
        break

    start_time = time.time()

    # Hybrid Retriever holen
    docs = hybrid_retrieve(query)

    # Kontext zusammenstellen
    context = "\n\n".join([doc.page_content for doc in docs])
    print("context:", context)

    # weiterleiten an LLM
    prompt = f"Frage: {query}\n\nKontext:\n{context}\n\nAntwort:"
    result = llm.invoke(prompt)

    end_time = time.time()
    elapsed = end_time - start_time

    print(f"Bot: {result.content}\n")
    print(f"⏱️ Antwortzeit: {elapsed:.2f} Sekunden\n")

    # Historie speichern 
    chat_history.append((query, result.content))

