import os
from fastapi import FastAPI
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langserve import add_routes
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_community.vectorstores import FAISS

## Models
embedder = NVIDIAEmbeddings(model="nvidia/llama-3.2-nv-embedqa-1b-v2", truncate="END")
instruct_llm = ChatNVIDIA(model="meta/llama-3.1-8b-instruct")

## Load your saved vector store
os.system("tar xzvf docstore_index.tgz")
docstore = FAISS.load_local(
    "docstore_index",
    embedder,
    allow_dangerous_deserialization=True
)

## RAG Prompt
chat_prompt = ChatPromptTemplate.from_template(
    "You are a document chatbot. Help the user as they ask questions about documents."
    " The user asked: {input}\n\n"
    " Relevant document context:\n{context}\n\n"
    " Answer only from the context above. Cite sources. Be conversational.\n\n"
    "Answer:"
)

## FastAPI app
app = FastAPI(
    title="LangChain Server",
    version="1.0",
    description="RAG server for NVIDIA DLI course assessment",
)

## Endpoint 1: Basic chat
add_routes(app, instruct_llm, path="/basic_chat")

## Endpoint 2: Retriever
retriever = docstore.as_retriever()
add_routes(app, retriever, path="/retriever")

## Endpoint 3: Generator
generator_chain = chat_prompt | instruct_llm | StrOutputParser()
add_routes(app, generator_chain, path="/generator")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9012)
