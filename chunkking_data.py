from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_doc import load_doc
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
multilingual_embedding = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large")

"""
def chunk_doc(q: str,chunk_size=300, chunk_overlap=50):
    data = load_doc()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunk = splitter.split_documents(data)
    #print(chunk[3])
    
    persist_directory ="D:/AA/RAG/RAG/"
    vectordb = Chroma.from_documents(documents=chunk, embedding=multilingual_embedding, persist_directory=persist_directory)
    a = vectordb.similarity_search_with_relevance_scores(q , k=3)
    return a[0][0].page_content

"""

def build_vectordb():
    data = load_doc()
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(data)

    return Chroma.from_documents(
        documents=chunks,
        embedding=multilingual_embedding,
        persist_directory="D:/AA/RAG/RAG/"
    )

vectordb = build_vectordb()

def chunk_doc(q: str):
    results = vectordb.similarity_search_with_relevance_scores(q, k=3)
    if not results or results[0][1] < 0.75:
        return None

    return results[0][0].page_content
