
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_engine import rag_engine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "uploads"), exist_ok=True)

app = FastAPI(
    title="Document Q&A System",
    description="A Retrieval-Augmented Generation application",
    version="1.0.0"
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/")
def home():
    return FileResponse(
        os.path.join(STATIC_DIR, "index.html")
    )


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "message": "Document Q&A API is running",
        "indexed_chunks": rag_engine.collection.count()
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):

    allowed_extensions = {
        ".pdf", ".docx", ".txt", ".md", ".markdown"
    }

    filename = os.path.basename(file.filename or "")
    extension = os.path.splitext(filename)[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, TXT and Markdown files are supported."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must be below 15 MB."
        )

    try:
        result = rag_engine.index_document(
            filename,
            content
        )

        return {
            "success": True,
            "message": "Document processed and indexed successfully.",
            "data": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )


@app.post("/api/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if len(question) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Question must be below 1000 characters."
        )

    top_k = max(1, min(request.top_k, 8))

    try:
        result = rag_engine.ask_question(
            question,
            top_k
        )

        return {
            "success": True,
            "question": question,
            **result
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question processing failed: {str(error)}"
        )


@app.get("/api/documents")
def get_documents():

    return {
        "documents": rag_engine.list_documents(),
        "total_chunks": rag_engine.collection.count()
    }


@app.delete("/api/documents/{source_id}")
def delete_document(source_id: str):

    existing = rag_engine.collection.get(
        where={"source_id": source_id},
        include=["metadatas"]
    )

    if not existing["ids"]:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    rag_engine.collection.delete(
        where={"source_id": source_id}
    )

    return {
        "success": True,
        "message": "Document removed from the index."
    }
