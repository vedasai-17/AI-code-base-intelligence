from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    ollama_url: str = "http://host.docker.internal:11434"
    ollama_model: str = "qwen2.5-coder:3b"
    pinecone_api_key: str
    pinecone_index_name: str = "codebase-intelligence"
    redis_url: str = "redis://redis:6379/0"
    rag_cache_ttl_seconds: int = 900
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # LLM
    llm_provider: str = "ollama"  # ollama | gemini
    llm_timeout_seconds: float = 120.0
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Vectorless tree index
    tree_summary_mode: str = "structural"  # structural | llm
    tree_navigation_mode: str = "lexical"  # lexical | llm
    tree_beam_width: int = 3

    # Agentic RAG
    agent_max_steps: int = 5
    agent_max_evidence: int = 8
    agent_read_max_lines: int = 120

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        
    )


settings = Settings()