from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain.chains import ConversationalRetrievalChain 
from glob import glob 
import time 
from retriever_sparse import get_sparse_retriever

pdf_files = glob("pdfs/*.pdf") 

# Dokumente laden 
documents = []
for pdf_path in pdf_files: 
    loader = PyPDFLoader(pdf_path)
    documents.extend(loader.load())
    print("✅ Gefundene PDFs:", pdf_path)

# text split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
split_docs = text_splitter.split_documents(documents) 

# Embedding 
embedding_model = HuggingFaceEmbeddings(model_name="fine-tuned-embedder")

# Vektor-Datenbank aus Dokumenten laden 
vectorstore = FAISS.from_documents(split_docs, embedding_model)

# LLM for ollama 
llm = ChatOllama(model="mistral")

# LLM for LM Studio 
"""
llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    model="mistral", 
)
"""

# RAG-Chain 
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    #retriever=vectorstore.as_retriever(search_kwargs={"k": 10})
    retriever = get_sparse_retriever(split_docs, k=10)
)

# Chat
chat_history = []
print("Frag mich über die PDF! (exit zum Beenden)\n")
while True:
    query = input("Du: ")
    if query.lower() in ("exit", "quit"):
        break

    start_time = time.time()
    # RAG-Chain aufrufen 
    result = qa_chain.invoke({"question": query, "chat_history": chat_history})
    answer = result["answer"]

    end_time = time.time()
    elapsed_time = end_time - start_time 
    print(f"Bot: {answer}\n")
    print(f"⏱️ Antwortzeit: {elapsed_time:.2f} Sekunden\n")

    # Historie aktualisieren
    chat_history.append((query, answer))
