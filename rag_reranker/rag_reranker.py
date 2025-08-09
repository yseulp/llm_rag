# rag_hybrid.py

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOllama
from langchain.schema import Document
from glob import glob
from rerank_crossencoder import rerank
import time


# PDF 
pdf_files = glob("../pdfs/*.pdf")
documents = []
for pdf_path in pdf_files:
    loader = PyPDFLoader(pdf_path)
    documents.extend(loader.load())
    print("✅ Gefundene PDFs:", pdf_path)

# Text split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
split_docs = text_splitter.split_documents(documents)

# LLM (Ollama)
llm = ChatOllama(model="mistral",
                temperature=0,2, 
                top_p =0.9, 
                max_tokens=400,   
                stop=["\n\n", "Frage:"],
                )

# Chat loop
chat_history = []
print("Frag mich über die PDF! (exit zum Beenden)\n")

while True:
    query = input("Du: ")
    if query.lower() in ("exit", "quit"):
        break

    start_time = time.time()

    print(f"❓ split_docs enthält {len(split_docs)} Einträge.")
    reranked_docs = rerank(query, split_docs, top_k=5)
    # Kontext zusammenstellen
    context = "\n\n".join([doc.page_content for doc in reranked_docs])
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

