from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Qdrant
from qdrant_client import QdrantClient

from .config import settings


def get_embeddings():
    return OpenAIEmbeddings(model=settings.embedding_model)


def get_qdrant():
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )
    return client


def build_vector_store(docs):
    vs = Qdrant.from_documents(
        docs,
        embedding=get_embeddings(),
        url=settings.qdrant_url,
        prefer_grpc=False,
        collection_name=settings.collection_name,
        api_key=settings.qdrant_api_key,
    )
    return vs
