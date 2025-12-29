import json
import os
from typing import List
from dotenv import load_dotenv
from openai import AzureOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from utils import file_path


def get_chunks_from_data(folder_name:str):
    chunker = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for file_name in os.listdir(folder_name):
        pdfloader = PyPDFLoader(os.path.join(folder_name, file_name))
        data = pdfloader.load()
        chunks.extend(chunker.split_documents(data))
    return chunks

def get_embeddings(embedding_client:AzureOpenAI, chunks:list):
    embeddings = embedding_client.embeddings.create(
        input=[chunk.page_content for chunk in chunks],
        model="text-embedding-3-small" # 1536 dimensions
    ).data
    return embeddings

def save_knowledge_base(embeddings:List, chunks:List):
    knowledge_base = []
    counter = 0
    for i in range(len(embeddings)):
        knowledge_base.append({
            "id": str(counter),
            "embeddings": embeddings[i].embedding,
            "content": chunks[i].page_content
        })
        counter += 1
    if os.path.exists(file_path):
        os.remove(file_path)
        print("Old knowledge base removed.")

    with open(file_path, "w") as f:
        json.dump(knowledge_base, f)
        print("Knowledge base created as knowledge_base.json")


if __name__=="__main__":
    load_dotenv()
    embedding_model_api_key = os.getenv("EMBEDDING_API_KEY")
    embedding_model_api_version = os.getenv("EMBEDDING_API_VERSION")
    embedding_model_endpoint = os.getenv("EMBEDDING_END_POINT")

    embedding_client = AzureOpenAI(
        api_key=embedding_model_api_key,
        api_version=embedding_model_api_version,
        azure_endpoint=embedding_model_endpoint
    )

    chunks = get_chunks_from_data("./rag_venv/data")
    embeddings = get_embeddings(embedding_client, chunks)
    save_knowledge_base(embeddings, chunks)