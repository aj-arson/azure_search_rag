import os
from typing import List
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI

load_dotenv()
service_endpoint = os.getenv("VECTOR_SEARCH_ENDPOINT")
index_name = "rag-vector-index"
api_key = os.getenv("VECTOR_SEARCH_KEY")

embedding_model_api_key = os.getenv("EMBEDDING_API_KEY")
embedding_model_api_version = os.getenv("EMBEDDING_API_VERSION")
embedding_model_endpoint = os.getenv("EMBEDDING_END_POINT")

embedding_client = AzureOpenAI(
    api_key=embedding_model_api_key,
    api_version=embedding_model_api_version,
    azure_endpoint=embedding_model_endpoint
)

def get_embeddings(model_input, embedding_client:AzureOpenAI=embedding_client):
    embeddings = embedding_client.embeddings.create(
            input=model_input,
            model="text-embedding-3-small" # 1536 dimensions
        ).data[0].embedding
    return embeddings

def get_vector_query(text:List[str]|str, k:int=3, do_exhaustively:bool=False):
    return VectorizedQuery(vector=get_embeddings(text), k_nearest_neighbors=k, fields="embeddings", exhaustive=do_exhaustively)

text = input("Search text: ")

# vector search
search_client = SearchClient(endpoint=service_endpoint, index_name=index_name, credential=AzureKeyCredential(api_key))
results = search_client.search(search_text=None, vector_queries=[get_vector_query(text)], select=["content"], top=2)

for idx, result in enumerate(results):
    print(idx, " <-----> ", result)

print("="*30)

# Hybrid search => Vector search + text search
search_client = SearchClient(endpoint=service_endpoint, index_name=index_name, credential=AzureKeyCredential(api_key))
results = search_client.search(search_text=text, vector_queries=[get_vector_query(text, do_exhaustively=True)], select=["content"], top=2)

for idx, result in enumerate(results):
    print(idx, " <-----> ", result)