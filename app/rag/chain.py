from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA
from app.config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL

def create_rag_chain(vectorstore):
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0.2
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )

    return qa_chain
