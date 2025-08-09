# retriever_dense.py

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

#geht das nicht dynamischer? 
def get_dense_retriever(split_docs, embedding_model_name="fine-tuned-embedder", k=10):
    # load embedding_model
    embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
    
    # create FAISS vectorstore
    vectorstore = FAISS.from_documents(split_docs, embedding_model)
    
    # return Retriever
    return vectorstore.as_retriever(search_kwargs={"k": k})
