
from time import perf_counter

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from src.data_loader import reports_to_documents
from src.llm import get_llm, get_embeddings, get_text


ANSWER_PROMPT = ChatPromptTemplate.from_template("""
You are a Cyber Threat Intelligence (CTI) analyst.

Answer the question using ONLY the provided context.

Instructions:
- Do not use external knowledge.
- Do not invent entities, relationships or facts.
- If the context is insufficient, state that clearly.
- Cite the relevant report IDs in your answer.
- Provide a clear and concise answer.

Context:
{context}

Question:
{question}

Answer:
""")


class ClassicRAG:

    def __init__(self, reports, k: int = 2, *, collection_name="cti_classic_rag"):
        self.k = k
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        documents = reports_to_documents(reports)

        start = perf_counter()

        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            ids=[
                doc.metadata["report_id"]
                for doc in documents
            ],
            collection_name=collection_name,
            collection_metadata={"hnsw:space": "cosine"}
        )

        self.indexing_time = perf_counter() - start

    def retrieve(self, question: str):
        return self.vector_store.similarity_search(
            question,
            k=self.k
        )

    def answer(self, question: str) -> dict:

        total_start = perf_counter()

        # 1. Retrieval
        retrieval_start = perf_counter()

        documents = self.retrieve(question)

        retrieval_time = perf_counter() - retrieval_start

        # 2. Context preparation
        context = "\n\n".join(
            f"[{doc.metadata['report_id']}]\n"
            f"{doc.page_content}"
            for doc in documents
        )

        # 3. Answer generation
        generation_start = perf_counter()

        messages = ANSWER_PROMPT.format_messages(
            context=context,
            question=question
        )

        response = self.llm.invoke(messages)

        answer_text = get_text(response)

        generation_time = perf_counter() - generation_start
        total_time = perf_counter() - total_start

        # 4. Experimental results
        return {
            "system": "Classic RAG",
            "question": question,
            "answer": answer_text,
            "retrieved_report_ids": [
                doc.metadata["report_id"]
                for doc in documents
            ],
            "retrieved_document_count": len(documents),
            "context": context,
            "context_characters": len(context),
            "indexing_time_seconds": self.indexing_time,
            "retrieval_time_seconds": retrieval_time,
            "generation_time_seconds": generation_time,
            "total_time_seconds": total_time,
            "usage_metadata": getattr(
                response, "usage_metadata", None
            )
        }
