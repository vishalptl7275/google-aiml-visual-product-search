from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Google AI-ML Visual Product Search API", version="1.0.0")

class SearchRequest(BaseModel):
    query_category: str
    top_k: int = 3

@app.get("/health")
def health():
    return {"status": "ok", "model": "MobileNetV2-TFLite-INT8"}

@app.post("/api/v1/product-search")
def product_search(req: SearchRequest):
    return {"query": req.query_category, "top_k": req.top_k, "status": "ready"}
