import os
import logging
from typing import List, Dict

from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant_vectoer_db")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
PRODUCT_COLLECTION = "rag_chatbot_vector_database_products"

class Retriever:
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL):
        logger.info("Initializing retriever embedding model: %s", embedding_model_name)
        self.embedder = SentenceTransformer(embedding_model_name)
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    def embed_query(self, query: str):
        return self.embedder.encode(query).tolist()

    def retrieve(self, query: str, collection_name: str=PRODUCT_COLLECTION, top_k: int = 5) -> List[Dict]:
        """Return top_k documents from Qdrant for the given query.

        Each returned dict contains `id`, `score`, and `payload`.
        """
        vec = self.embed_query(query)
        try:    
                logger.info(
                    "Searching collection=%s top_k=%s",
                    collection_name,
                    top_k
                )
                response = self.client.query_points(
                    collection_name=collection_name,
                    query=vec,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False,
                )
                hits = response.points
                ######################## DEBUG LOGGING ########################
                logger.info("QUERY = %s", query)#
                logger.info("VECTOR DIM = %s", len(vec))#
                logger.info("VECTOR SAMPLE = %s", vec[:5])#
        except Exception as e:
            logger.error("Error querying Qdrant: %s", e)
            return []

        results = []
        for hit in hits:
            point_id = getattr(hit, "id", None)
            score = getattr(hit, "score", 0.0)
            payload = getattr(hit, "payload", None)
            if payload is None and isinstance(hit, dict):
                payload = hit.get("payload")
            results.append({
                "id": point_id,
                "score": float(score) if score is not None else 0.0,
                "payload": payload or {},
            })

        return results


_default_retriever = None


def get_default_retriever() -> Retriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever()
    return _default_retriever
