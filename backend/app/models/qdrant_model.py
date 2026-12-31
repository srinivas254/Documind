
import os

from dotenv import load_dotenv
from qdrant_client import AsyncQdrantClient

load_dotenv()

client = AsyncQdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    check_compatibility=False
)

my_database_url = os.getenv("DATABASE_URL")
my_test_db_url = os.getenv("TEST_DATABASE_URL")
ollama_base_url = os.getenv("OLLAMA_BASE_URL")

COLLECTION_NAME = "documents_rag"

DENSE_VECTOR_NAME = "documents_dense_vector"
SPARSE_VECTOR_NAME = "documents_sparse_vector"

TOP_K = 3

TEST_COLLECTION_NAME = "documind_test"