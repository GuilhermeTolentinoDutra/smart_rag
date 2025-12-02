from pydantic import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "rag-smartstack"
    model_name: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    top_k: int = 8

    class Config:
        env_file = ".env"


settings = Settings()
