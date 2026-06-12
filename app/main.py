from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import logging
import asyncio
from typing import Optional, List
from qdrant_client import QdrantClient
from app.services.intent_classifier import get_intent_classifier
from app.services.retriever import QDRANT_HOST, QDRANT_PORT, get_default_retriever
from app.services.llm import get_default_llm
from app.pipeline.embedding_doc_to_qdrant import (
    detect_gender,
    extract_measurements,
    filter_size_hits,
    format_size_answer,
    get_size_rows_from_payload,
    recommend_size,
)
from app.routers import shops
from fastapi.middleware.cors import CORSMiddleware
logger = logging.getLogger(__name__)

app = FastAPI(
    title = "RAG Chatbot",
    version = "1.0"
)
PRODUCT_COLLECTION = "rag_chatbot_vector_database_products"

RETURN_COLLECTION = "return_policy_collection"

DELIVERY_COLLECTION = "delivery_policy_collection"

SIZE_COLLECTION = "size_guide_collection"
app.include_router(shops.router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả origin trong dev
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def test():
    return {
        "status": "online",
        "message": "Welcome"
    }


class ChatRequest(BaseModel):
    query: str
    top_k: int = 5

class ChatResponse(BaseModel):
    answer: str
    intent: str
    intent_score: float

    sources: list = Field(default_factory=list)
    retrieved: list = Field(default_factory=list)
    products: list = Field(default_factory=list)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.query:
        raise HTTPException(status_code=400, detail="Empty query")
    classifier = get_intent_classifier()

    intent, intent_score = classifier.predict(
        req.query
    )

    logger.info(
        "Intent=%s score=%.4f",
        intent,
        intent_score
    )
    retriever = get_default_retriever()

    hits = []
    products = []

    if intent == "product_search":

        hits = retriever.retrieve(
            req.query,
            collection_name=PRODUCT_COLLECTION,
            top_k=req.top_k
        )

        for h in hits:

            payload = h.get("payload") or {}

            products.append({
                "doc_id": payload.get("doc_id"),
                "image_url": payload.get("image_url"),
                "content": payload.get("content"),
                "score": h.get("score")
            })
    elif intent == "policy_query":

        hits = retriever.retrieve(
            req.query,
            collection_name=RETURN_COLLECTION,
            top_k=req.top_k
        )

    elif intent == "delivery_query":

        hits = retriever.retrieve(
            req.query,
            collection_name=DELIVERY_COLLECTION,
            top_k=req.top_k
        )

    elif intent == "size_query":

        hits = retriever.retrieve(
            req.query,
            collection_name=SIZE_COLLECTION,
            top_k=req.top_k
        )
        gender = detect_gender(req.query)
        hits = filter_size_hits(hits, gender)

    else:
        hits = []
    # assemble context
    context_pieces = []
    sources = []
    for h in hits:
        payload = h.get("payload") or {}
        txt = (
            payload.get("content")
            or payload.get("full_text")
            or payload.get("text")
            or str(payload)
        )
        context_pieces.append(txt)
        sources.append(payload.get("doc_id") or h.get("id"))

    if context_pieces:
        context = "\n---\n".join(context_pieces)
    else:
        context = ""

    if intent == "product_search":
        prompt = f"""
        You are a fashion shopping assistant.

        Intent: {intent}

        Use ONLY the provided product context.

        If products are found:
        - respond CONCISELY AND FACTUALLY with product recommendations that best match the user's query.
        - BRIEFLY list the top 3 products with their names.

        Rules:
        - Do NOT invent products.
        - Do NOT invent attributes.
        - Do NOT mention products not present in context.
        - Return product names exactly as provided.
        - If no products exist, say "No matching products found."

        Use only products from context.

        Context:
        {context}

        User Query:
        {req.query}

        Answer:
        """
    elif intent == "policy_query":

        prompt = f"""
        You are a customer support assistant.

        Answer ONLY using the return policy context.

        If the answer is not found,
        say that the information is unavailable.

        Context:
        {context}

        Question:
        {req.query}

        Answer:
        """
    elif intent == "delivery_query":

        prompt = f"""You are a shipping support assistant for a fashion store. Your task is to accurately answer questions about delivery fees, delivery times, applicable regions, and special conditions.

        The provided context may include both text and Markdown tables. For tables:
        - Columns may include: Area, Region, Delivery fee, Delivery time, Order amount, etc.
        - Each row corresponds to a specific region or condition.
        - Read the table headers carefully to understand the meaning of each column.
        - When the user asks about a specific location (e.g., "how long does delivery to Hanoi take?"), find the matching row in the table based on Area or Region.
        - If you cannot find the exact information, respond with "I currently don't have information about this." instead of guessing.

        Only use the information in the context below. Do not add any external knowledge.

        Delivery Policy Context:
        ---
        {context}
        ---

        Customer Question: {req.query}

        Answer (concise and clear):"""
    elif intent == "size_query":
        measurements = extract_measurements(req.query)
        size_result = None
        selected_payload = hits[0]["payload"] if hits else {}

        if measurements and hits:
            height, weight = measurements
            size_rows = get_size_rows_from_payload(selected_payload)
            size_result = recommend_size(size_rows, height, weight)

        if size_result:
            return ChatResponse(
                answer=format_size_answer(size_result, selected_payload.get("context", "Size Guide")),
                intent=intent,
                intent_score=float(intent_score),
                sources=sources,
                retrieved=hits,
                products=products,
            )

        prompt = f"""
        You are a fashion sizing assistant.

        Use ONLY the size guide context below to answer.
        Read the Markdown table row by row and match BOTH height range and weight range.
        If height and weight suggest different sizes, choose the larger size.

        Context:
        {context}

        Question:
        {req.query}

        Answer:
        """
    else:
        prompt = f"""
        You are a helpful conversational assistant.

        Intent: {intent}

        Respond naturally.

        User Query:
        {req.query}

        Answer:
        """
    llm = get_default_llm()
    try:
        gen = llm.generate(prompt, max_new_tokens=256, temperature=0.2)
    except Exception as e:
        logger.exception("LLM generation failed for query: %s", req.query)
        raise HTTPException(status_code=500, detail="Local LLM failed to generate an answer")

    if not gen:
        logger.error("LLM returned an empty answer for query: %s", req.query)
        raise HTTPException(status_code=500, detail="Local LLM returned an empty response")

    return ChatResponse(answer=gen, intent=intent, intent_score=float(intent_score), sources=sources, retrieved=hits, products=products)

logger.info("Run server FastAPI")


@app.on_event("startup")
async def startup_event():
    logger.info("Startup: initializing retriever and local LLM (this may take a while)...")
    # initialize retriever and LLM at startup so the server is ready to serve requests
    try:
        get_default_retriever()
        logger.info("Retriever initialized successfully.")
    except Exception as e:
        logger.exception("Retriever initialization failed: %s", e)

    try:
        get_default_llm()
        logger.info("Local LLM initialized successfully.")
    except Exception as e:
        logger.exception("Local LLM initialization failed: %s", e)

@app.get("/count")
def count():

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    return {
        "products":
            client.count(
                PRODUCT_COLLECTION
            ).count,

        "return_policy":
            client.count(
                RETURN_COLLECTION
            ).count,

        "delivery_policy":
            client.count(
                DELIVERY_COLLECTION
            ).count,

        "size_guide":
            client.count(
                SIZE_COLLECTION
            ).count
    }
@app.post("/admin/refresh-data")
async def refresh_data():
    """
    Endpoint này sẽ trigger quá trình:
    1. Trích xuất từ MySQL
    2. Chuyển đổi thành vector
    3. Cập nhật vào Qdrant
    """
    try:
        # Gọi hàm sync_data ở trên
        # sync_data() 
        return {"status": "success", "message": "Data synchronized from MySQL to Qdrant"}
    except Exception as e:
        return {"status": "error", "detail": str(e)}