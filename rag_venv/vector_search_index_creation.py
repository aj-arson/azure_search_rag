import json
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SimpleField, 
    SearchableField, 
    SearchField,
    SearchIndex,
    SearchFieldDataType, 
    VectorSearch, 
    HnswAlgorithmConfiguration, 
    HnswParameters, 
    VectorSearchAlgorithmMetric, 
    VectorSearchAlgorithmKind,
    ExhaustiveKnnAlgorithmConfiguration,
    ExhaustiveKnnParameters,
    VectorSearchProfile)
from utils import file_path
import os
from dotenv import load_dotenv

load_dotenv()
service_endpoint = os.getenv("VECTOR_SEARCH_ENDPOINT")
index_name = "rag-vector-index"
api_key = os.getenv("VECTOR_SEARCH_KEY")

index_client = SearchIndexClient(endpoint=service_endpoint, credential=AzureKeyCredential(api_key))

fields = [SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="content", type=SearchFieldDataType.String, searchable=True),
            SearchField(name="embeddings", type=SearchFieldDataType.Collection(SearchFieldDataType.Single), vector_search_dimensions=1536, 
                        searchable=True, vector_search_profile_name="HnswProfile")]

vector_search  = VectorSearch(profiles=[VectorSearchProfile(name="HnswProfile",
                                                                          algorithm_configuration_name="customHnsw"),
                                            VectorSearchProfile(name="ExhaustiveKnnProfile",
                                                                          algorithm_configuration_name="customExhaustiveKnn")],
                                algorithms=[HnswAlgorithmConfiguration(name="customHnsw", 
                                                                    kind=VectorSearchAlgorithmKind.HNSW, 
                                                                    parameters=HnswParameters(
                                                                        m=4,
                                                                        ef_search=400,
                                                                        ef_construction=500,
                                                                        metric=VectorSearchAlgorithmMetric.COSINE
                                                                        )
                                                                    ),
                                            ExhaustiveKnnAlgorithmConfiguration(name="customExhaustiveKnn",
                                                                                kind=VectorSearchAlgorithmKind.EXHAUSTIVE_KNN,
                                                                                parameters=ExhaustiveKnnParameters(
                                                                                    metric=VectorSearchAlgorithmMetric.COSINE
                                                                                    )
                                                                                )
                                            ]
                                        )

index = SearchIndex(name=index_name, fields=fields, vector_search=vector_search)
result = index_client.create_or_update_index(index=index)

search_client = SearchClient(endpoint=service_endpoint, index_name=index_name, credential=AzureKeyCredential(api_key))

with open(file_path, 'r') as f:
    docs = json.load(f)

result = search_client.upload_documents(docs)
print(len(docs))