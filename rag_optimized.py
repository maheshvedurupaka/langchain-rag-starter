# python
# uvicorn main:app --reload
# python -m http.server 3000

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langfuse import observe, get_client
from langfuse.langchain import CallbackHandler

# ─────────────────────────────────────────────
# 1. ENV SETUP
# ─────────────────────────────────────────────
def load_env():
    load_dotenv()
    required_keys = [
        "OPENAI_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
    ]
    for key in required_keys:
        value = os.getenv(key)
        if value is not None:
            os.environ[key] = value
        else:
            print(f"Error: {key} not found. Please set it in .env")
            exit(1)

# ─────────────────────────────────────────────
# 2. LANGFUSE SETUP
# ─────────────────────────────────────────────
@observe(name="langfuse_init")
def init_langfuse():
    client = get_client()
    if client.auth_check():
        print("Langfuse client is authenticated and ready!")
    else:
        print("Authentication failed. Please check your credentials and host.")
        exit(1)
    return client

# ─────────────────────────────────────────────
# 3. DOCUMENT LOADING
# ─────────────────────────────────────────────
@observe(name="document_loader")
def load_documents(file_path: str):
    loader = TextLoader(file_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s) from '{file_path}'")
    return documents

# ─────────────────────────────────────────────
# 4. TEXT SPLITTING
# ─────────────────────────────────────────────
@observe(name="text_splitter")
def split_documents(documents, chunk_size: int = 300, chunk_overlap: int = 30):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s)")
    return chunks

# ─────────────────────────────────────────────
# 5. VECTOR STORE (FAISS)
# ─────────────────────────────────────────────
@observe(name="vector_store_builder")
def build_vector_store(chunks, embedding_model: str = "text-embedding-ada-002"):
    embeddings = OpenAIEmbeddings(model=embedding_model)
    db = FAISS.from_documents(chunks, embeddings)
    print(f"Vector store built with {db.index.ntotal} vectors")
    return db

# ─────────────────────────────────────────────
# 6. RETRIEVER
# ─────────────────────────────────────────────
@observe(name="retriever_builder")
def build_retriever(db, search_type: str = "mmr", k: int = 3, fetch_k: int = 10):
    retriever = db.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k, "fetch_k": fetch_k},
    )
    print(f"Retriever configured: type={search_type}, k={k}, fetch_k={fetch_k}")
    return retriever

# ─────────────────────────────────────────────
# 7. PROMPT TEMPLATE
# ─────────────────────────────────────────────
@observe(name="prompt_builder")
def build_prompt():
    prompt = ChatPromptTemplate.from_template("""
Use only the context to answer.
If unknown, say "I don't know."

Context: {context}

Question: {question}
""")
    return prompt

# ─────────────────────────────────────────────
# 8. DOCUMENT FORMATTER
# ─────────────────────────────────────────────
@observe(name="doc_formatter")
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ─────────────────────────────────────────────
# 9. LLM
# ─────────────────────────────────────────────
@observe(name="llm_builder")
def build_llm(langfuse_handler, model: str = "gpt-3.5-turbo", temperature: float = 0):
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        callbacks=[langfuse_handler],
    )
    print(f"LLM initialized: model={model}, temperature={temperature}")
    return llm

# ─────────────────────────────────────────────
# 10. RAG CHAIN BUILDER
# ─────────────────────────────────────────────
@observe(name="rag_chain_builder")
def build_rag_chain(retriever, prompt, llm):
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("RAG chain assembled")
    return chain

# ─────────────────────────────────────────────
# 11. QUERY HANDLER
# ─────────────────────────────────────────────
@observe(name="ask_question")
def ask_question(qa_chain, query: str, langfuse_handler) -> str:
    print(f"Query: {query}")
    response = qa_chain.invoke(query, config={"callbacks": [langfuse_handler]})
    print(f"Response: {response}")
    return response

# ─────────────────────────────────────────────
# MAIN — PIPELINE ORCHESTRATION
# ─────────────────────────────────────────────
@observe(name="rag_pipeline")
def rag_chat_bot():
    # Step 1: Env
    load_env()

    # Step 2: Langfuse
    langfuse_client = init_langfuse()
    langfuse_handler = CallbackHandler()

    # Step 3: Load & process documents
    documents = load_documents("data.txt")
    chunks    = split_documents(documents)

    # Step 4: Build vector store & retriever
    db        = build_vector_store(chunks)
    retriever = build_retriever(db)

    # Step 5: Build chain components
    prompt    = build_prompt()
    llm       = build_llm(langfuse_handler)
    qa_chain  = build_rag_chain(retriever, prompt, llm)

    # Step 6: Run a sample query
    answer = ask_question(qa_chain, "What is this document about?", langfuse_handler)
    return answer


if __name__ == "__main__":
    rag_chat_bot()