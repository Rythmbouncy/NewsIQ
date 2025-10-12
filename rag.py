import os
import json
import requests
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma.vectorstores import Chroma


def _warmup_mistral():
    """Run a silent one-token inference to preload weights"""
    try:
        pipe = get_mistral_pipeline()
        _ = pipe("Hello")
        print("[Warm-up] ✅ Mistral 7B loaded and ready.")
    except Exception as e:
        print(f"[Warm-up] ⚠️ Skipped: {e}")

#

def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


_mistral_pipe = None


def get_mistral_pipeline():
    """
    Returns a callable that queries the local Ollama Mistral model.
    Requires 'ollama serve' to be running and model pulled:
      ollama pull mistral:7b-instruct-q4_K_M
    """
    global _mistral_pipe
    if _mistral_pipe is not None:
        return _mistral_pipe

    def ollama_generate(prompt: str) -> str:
        data = {"model": "mistral:7b-instruct-q4_K_M", "prompt": prompt}
        response = requests.post("http://localhost:11434/api/generate", json=data, stream=True)
        output = ""
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line.decode("utf-8"))
                output += chunk.get("response", "")
        return output.strip()

    _mistral_pipe = ollama_generate
    return _mistral_pipe


def build_vector_store_from_text(article_text: str, embedding_model: HuggingFaceEmbeddings):
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_text(article_text)
    metadatas = [{"chunk_index": i} for i in range(len(chunks))]
    vector_store = Chroma.from_texts(texts=chunks, embedding=embedding_model, metadatas=metadatas)
    return vector_store


def rag_answer(article_text: str, question: str) -> str:
    embedding_model = get_embedding_model()
    pipe = get_mistral_pipeline()

    vector_store = build_vector_store_from_text(article_text, embedding_model)
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 3})
    docs = retriever.invoke(question)
    context_text = "\n\n".join([d.page_content if hasattr(d, "page_content") else str(d) for d in docs])

    prompt = f"""
Use the pieces of information provided in the context to provide a comprehensive summary or answer the question about the article.
If you don't know the answer, say you don't know. Do not invent.
Answer strictly from the context. If the context does not fully answer the question, answer only from the parts that do.
Start the answer directly, concise and accurate. No small talk.

Context:
{context_text}

Question: {question}
"""

    answer = pipe(prompt)
    return answer.strip()

