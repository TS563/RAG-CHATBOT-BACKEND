from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.rag.loader import load_and_split_pdfs
from app.rag.vectorstore import create_vectorstore
from app.rag.chain import create_rag_chain

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    
    documents = load_and_split_pdfs("data/pdf")
    vectorstore = create_vectorstore(documents)
    rag_chain = create_rag_chain(vectorstore)

    
    app.state.vectorstore = vectorstore
    app.state.rag_chain = rag_chain


@app.get("/")
def health_check():
    return {"status": "RAG chatbot running"}


from app.api import router 

app.include_router(router)
