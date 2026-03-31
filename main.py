from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask_question
from rag_optimized import rag_chat_bot
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):
    answer = ask_question(query.question)
    return {"answer": answer}

@app.post("/chat")
def ask(query: Query):
    answer = rag_chat_bot(query.question)
    return {"answer": answer}