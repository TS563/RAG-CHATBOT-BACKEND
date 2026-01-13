from pathlib import Path


from fastapi import APIRouter, HTTPException, Request, UploadFile, File

from app.schemas import ChatRequest
from app.rag.loader import load_and_split_pdfs
from app.rag.vectorstore import create_vectorstore
from app.rag.chain import create_rag_chain

router = APIRouter()


@router.post("/chat")
def chat(request: Request, body: ChatRequest):
    """Answer a question using the most recently uploaded PDF if available,
    otherwise fall back to the default documents loaded at startup.
    """
    
    rag_chain = getattr(request.app.state, "uploaded_rag_chain", None)
    if rag_chain is None:
        
        rag_chain = getattr(request.app.state, "rag_chain", None)

    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG chain not initialized")

    result = rag_chain.invoke({"query": body.question})

    return {
        "answer": result["result"],
        "sources": [doc.metadata for doc in result["source_documents"]],
    }


UPLOAD_DIR = Path("data/uploaded")


@router.post("/upload")
async def upload_pdf(request: Request, file: UploadFile = File(...)):
    """Upload a PDF from the frontend, save it, and rebuild the RAG index."""
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    file_path = UPLOAD_DIR / file.filename

    
    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    
    documents = load_and_split_pdfs(str(UPLOAD_DIR))
    vectorstore = create_vectorstore(documents)
    rag_chain = create_rag_chain(vectorstore)

    
    request.app.state.uploaded_vectorstore = vectorstore
    request.app.state.uploaded_rag_chain = rag_chain

    return {
        "filename": file.filename,
        "message": "PDF uploaded and indexed successfully",
    }
