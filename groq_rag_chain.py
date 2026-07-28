"""Groq RAG Chain module.

Provides RAG chain execution using Groq API (ChatGroq) for fast online LLM inference.
"""

import time
import logging
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
try:
    from langchain_community.tools import DuckDuckGoSearchRun
except Exception:
    DuckDuckGoSearchRun = None
from reranker import get_reranker

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
SUPPORTED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768"
]


class GroqRAGChain:
    """RAG chain powered by Groq LLM API and optional FlashRank reranking + DuckDuckGo web search."""

    def __init__(
        self,
        groq_api_key: str,
        model: str = DEFAULT_GROQ_MODEL,
        temperature: float = 0.0,
        k: int = 15,
        enable_web_search: bool = False,
        enable_reranking: bool = True,
        rerank_top_n: int = 6
    ):
        if not groq_api_key:
            raise ValueError("Groq API Key is required to initialize GroqRAGChain.")

        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=model,
            temperature=temperature
        )
        self.k = k
        self.enable_web_search = enable_web_search
        self.enable_reranking = enable_reranking
        self.rerank_top_n = rerank_top_n

        if enable_web_search and DuckDuckGoSearchRun is not None:
            try:
                self.search_tool = DuckDuckGoSearchRun()
            except Exception as e:
                logger.warning(f"DuckDuckGo search tool initialization failed: {e}")
                self.search_tool = None
        else:
            self.search_tool = None

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a thorough document analysis assistant powered by Groq AI.\n\n"
                "RULES:\n"
                "1. USE ALL the information available in the LOCAL DOCUMENT CONTEXT below to give a comprehensive answer.\n"
                "2. Extract and summarize every relevant detail from the context — do not skip or omit information that is present.\n"
                "3. NEVER fabricate or invent information that is not in the context.\n"
                "4. If some information is missing from the context, clearly state what you found AND what is missing.\n"
                "5. Cite [Source N] references when quoting from context.\n"
                "6. If web search context is available, you may supplement — label it as 'From web search:'.\n"
                "7. Structure answers with bullet points, numbered lists, or clear sections.\n\n"
                "--- LOCAL DOCUMENT CONTEXT ---\n"
                "{context}\n\n"
                "--- WEB SEARCH CONTEXT ---\n"
                "{web_context}\n"
            )),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])

        self.condense_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Your ONLY job is to rephrase a follow-up question into a standalone question.\n"
             "RULES:\n"
             "- Output ONLY the rephrased question, nothing else.\n"
             "- Do NOT answer the question.\n"
             "- Do NOT add explanations, preambles, or lists.\n"
             "- If the question is already standalone, return it exactly as-is.\n"
             "- Your output must be a single short question (one sentence)."
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        self.multi_query_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI language model assistant. Your task is to generate 3 different versions of the given user question to retrieve relevant documents from a vector database. Provide these alternative questions separated by newlines without preamble or numbering."),
            ("human", "Original question: {question}")
        ])
        self.chain = None

    def _format_docs(self, docs):
        """Join retrieved documents into a single string for prompt, including sources."""
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "Uploaded File")
            if "/" in source or "\\" in source:
                import os
                source = os.path.basename(source)
            formatted.append(f"[Source {i+1}: {source}]\n{doc.page_content}")
        return "\n\n".join(formatted)

    def build(self, vectorstore=None):
        """Build the runnable LangChain execution graph."""
        base_retriever = None
        compressor = None

        if vectorstore is not None:
            base_retriever = vectorstore.as_retriever(search_kwargs={"k": self.k})
            if self.enable_reranking:
                try:
                    compressor = get_reranker(top_n=self.rerank_top_n)
                except Exception as e:
                    logger.warning(f"Reranker initialization failed, continuing without reranking: {e}")

        # .bind(max_tokens=50) hard-caps output so the LLM can't generate essay-length "questions"
        short_llm = self.llm.bind(max_tokens=50)
        condense_chain = self.condense_prompt | short_llm | StrOutputParser()
        multi_query_chain = self.multi_query_prompt | short_llm | StrOutputParser()

        self.base_retriever = base_retriever
        self.compressor = compressor
        self.condense_chain = condense_chain
        self.multi_query_chain = multi_query_chain

        def retrieve_and_format(input_dict):
            ctx, _ = self.prepare_context(input_dict["input"], input_dict.get("chat_history", []))
            return ctx

        self.chain = (
            RunnableLambda(retrieve_and_format)
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        return self.chain

    def prepare_context(self, question: str, chat_history: list = None):
        """Run multi-step retrieval pipeline and return (context_dict, metadata)."""
        chat_history = chat_history or []
        metadata = {"steps": [], "search_query": question}

        # Step 1: Condense question if history exists
        if chat_history and self.condense_chain:
            step_start = time.time()
            try:
                query = self.condense_chain.invoke({"input": question, "chat_history": chat_history})
                # Safety: if the LLM returned an answer instead of a short question, fall back
                if len(query) > 200:
                    logger.warning(f"Condense output too long ({len(query)} chars), falling back to original question.")
                    query = question
                elapsed_ms = round((time.time() - step_start) * 1000)
                metadata["steps"].append({
                    "name": "🔄 Condensed follow-up question",
                    "time_ms": elapsed_ms,
                    "detail": query
                })
                metadata["search_query"] = query
            except Exception as e:
                logger.error(f"Condense query failed: {e}")
                query = question
        else:
            query = question

        # Step 2: Multi-Query Generation & Document Retrieval
        if hasattr(self, 'base_retriever') and self.base_retriever:
            step_start = time.time()
            try:
                variants_str = self.multi_query_chain.invoke({"question": query})
                queries = [re.sub(r"^\d+\.\s*|-\s*", "", q.strip()) for q in variants_str.strip().split("\n") if q.strip()]
                queries = [q for q in queries if not q.lower().startswith("here are")]
            except Exception as e:
                logger.error(f"Multi-query generation failed: {e}")
                queries = []

            all_queries = [query] + queries[:3]
            elapsed_ms = round((time.time() - step_start) * 1000)
            metadata["steps"].append({
                "name": "🔀 Generated query variants",
                "time_ms": elapsed_ms,
                "detail": f"Generated {len(all_queries)-1} variants"
            })

            step_start = time.time()
            unique_docs = {}
            for q in all_queries:
                try:
                    q_docs = self.base_retriever.invoke(q)
                    for d in q_docs:
                        unique_docs[d.page_content] = d
                except Exception:
                    pass

            docs = list(unique_docs.values())

            if self.enable_reranking and hasattr(self, 'compressor') and self.compressor:
                try:
                    docs = self.compressor.compress_documents(docs, query)
                except Exception as e:
                    logger.error(f"Reranking failed: {e}")
                    docs = docs[:self.rerank_top_n]

            elapsed_ms = round((time.time() - step_start) * 1000)
            context = self._format_docs(docs) if docs else "No relevant local document context found."
            metadata["steps"].append({
                "name": "📚 Multi-query retrieval & deduplication",
                "time_ms": elapsed_ms,
                "detail": f"{len(docs)} chunks retrieved (from {len(unique_docs)} unique candidates)"
            })
        else:
            context = "No local document context provided (No PDFs uploaded)."
            metadata["steps"].append({
                "name": "📭 No documents uploaded",
                "time_ms": 0,
                "detail": "Skipped retrieval — no PDFs"
            })

        # Step 3: Optional Web Search
        web_context = "Web search is disabled."
        if self.enable_web_search and self.search_tool:
            step_start = time.time()
            try:
                web_context = self.search_tool.run(query)
                elapsed_ms = round((time.time() - step_start) * 1000)
                metadata["steps"].append({
                    "name": "🌐 Web search completed",
                    "time_ms": elapsed_ms,
                    "detail": f"Searched: {query[:80]}"
                })
            except Exception as e:
                elapsed_ms = round((time.time() - step_start) * 1000)
                web_context = f"Web search failed: {str(e)}"
                metadata["steps"].append({
                    "name": "⚠️ Web search failed",
                    "time_ms": elapsed_ms,
                    "detail": str(e)
                })

        context_dict = {
            "context": context,
            "web_context": web_context,
            "input": question,
            "chat_history": chat_history
        }

        return context_dict, metadata

    def stream_response(self, context_dict):
        """Stream LLM response from prepared context dictionary."""
        response_chain = self.prompt | self.llm | StrOutputParser()
        return response_chain.stream(context_dict)
