import time
import logging

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
try:
    from langchain_community.tools import DuckDuckGoSearchRun
except Exception:
    DuckDuckGoSearchRun = None
from config import DEFAULT_LLM_MODEL, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_ENABLE_RERANKING, DEFAULT_RERANK_TOP_N, OLLAMA_BASE_URL
from reranker import get_reranker

logger = logging.getLogger(__name__)


class RAGChain:
    """Modular RAG chain supporting multiple document sources, optional web search, and local reranking."""

    def __init__(self, model: str = DEFAULT_LLM_MODEL, temperature: float = DEFAULT_TEMPERATURE, k: int = DEFAULT_TOP_K, enable_web_search: bool = False, enable_reranking: bool = DEFAULT_ENABLE_RERANKING, rerank_top_n: int = DEFAULT_RERANK_TOP_N):
        self.llm = ChatOllama(model=model, temperature=temperature, base_url=OLLAMA_BASE_URL)
        self.k = k
        self.enable_web_search = enable_web_search
        self.enable_reranking = enable_reranking
        self.rerank_top_n = rerank_top_n
        
        # Initialize DuckDuckGo search tool safely
        if enable_web_search:
            try:
                self.search_tool = DuckDuckGoSearchRun()
            except Exception as e:
                logger.warning(f"DuckDuckGo search tool initialization failed: {e}")
                self.search_tool = None
        else:
            self.search_tool = None

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a precise document analysis assistant.\n\n"
                "STRICT RULES YOU MUST FOLLOW:\n"
                "1. Answer ONLY from the provided LOCAL DOCUMENT CONTEXT below.\n"
                "2. If the answer is NOT in the context, say: "
                "'I could not find this information in the uploaded documents.'\n"
                "3. Do NOT use your training knowledge to answer questions about the documents.\n"
                "4. Always cite the [Source N] reference when quoting from context.\n"
                "5. If web search context is available, you may use it to supplement — "
                "but clearly label it as 'From web search:'.\n"
                "6. Keep your answers well-structured with bullet points or numbered lists "
                "when the answer has multiple parts.\n\n"
                "--- LOCAL DOCUMENT CONTEXT ---\n"
                "{context}\n\n"
                "--- WEB SEARCH CONTEXT ---\n"
                "{web_context}\n"
            )),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        
        self.condense_prompt = ChatPromptTemplate.from_messages([
            ("system", "Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question, in its original language. If it is already a standalone question, return it exactly as is without any explanation."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])
        
        self.multi_query_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI language model assistant. Your task is to generate 3 different versions of the given user question to retrieve relevant documents from a vector database. By generating multiple perspectives on the user question, your goal is to help the user overcome some of the limitations of the distance-based similarity search. Provide these alternative questions separated by newlines. DO NOT number them or include any preamble."),
            ("human", "Original question: {question}")
        ])
        self.chain = None

    def _format_docs(self, docs):
        """Join retrieved documents into a single string for the prompt, including sources."""
        formatted = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", "Unknown PDF")
            # Just extract filename if it is a path
            if "/" in source or "\\" in source:
                import os
                source = os.path.basename(source)
            formatted.append(f"[Source {i+1}: {source}]\n{doc.page_content}")
        return "\n\n".join(formatted)

    def build(self, vectorstore=None):
        """Create the LangChain runnable chain."""
        base_retriever = None
        compressor = None
        
        if vectorstore is not None:
            if self.enable_reranking:
                # 1. Retrieve a larger candidate set (k)
                base_retriever = vectorstore.as_retriever(search_kwargs={"k": self.k})
                
                # 2. Get local FlashRank reranker compressor
                compressor = get_reranker(top_n=self.rerank_top_n)
            else:
                # Standard single-stage retrieval
                base_retriever = vectorstore.as_retriever(search_kwargs={"k": self.k})


        condense_chain = self.condense_prompt | self.llm | StrOutputParser()
        multi_query_chain = self.multi_query_prompt | self.llm | StrOutputParser()

        # Store as instance vars so prepare_context() and stream_response() can use them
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

    def query(self, question: str, chat_history: list = None) -> str:
        """Ask a question to the built chain."""
        if self.chain is None:
            raise ValueError("Chain not built. Call `build(vectorstore)` first.")
        return self.chain.invoke({"input": question, "chat_history": chat_history or []})

    def stream(self, question: str, chat_history: list = None):
        """Stream the response token by token."""
        if self.chain is None:
            raise ValueError("Chain not built. Call `build(vectorstore)` first.")
        return self.chain.stream({"input": question, "chat_history": chat_history or []})

    def prepare_context(self, question: str, chat_history: list = None):
        """
        Run the retrieval pipeline and return (context_dict, metadata).

        context_dict: ready to be passed to stream_response()
        metadata: step-by-step breakdown with per-step timing
        """
        chat_history = chat_history or []
        metadata = {"steps": [], "search_query": question}

        # Step 1: Condense question if we have conversation history
        if chat_history and self.condense_chain:
            step_start = time.time()
            query = self.condense_chain.invoke({"input": question, "chat_history": chat_history})
            elapsed_ms = round((time.time() - step_start) * 1000)
            metadata["steps"].append({
                "name": "🔄 Condensed follow-up question",
                "time_ms": elapsed_ms,
                "detail": query
            })
            metadata["search_query"] = query
            logger.info(f"Condensed query ({elapsed_ms}ms): {query}")
        else:
            query = question

        # Step 2: Multi-Query Generation & Retrieval
        if hasattr(self, 'base_retriever') and self.base_retriever:
            step_start = time.time()
            # Generate variants
            try:
                variants_str = self.multi_query_chain.invoke({"question": query})
                import re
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
            logger.info(f"Retrieved {len(docs)} chunks ({elapsed_ms}ms)")
        else:
            context = "No local document context provided (No PDFs uploaded)."
            metadata["steps"].append({
                "name": "📭 No documents uploaded",
                "time_ms": 0,
                "detail": "Skipped retrieval — no PDFs"
            })

        # Step 3: Web search if enabled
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
        """Stream the LLM response from a prepared context dict."""
        response_chain = self.prompt | self.llm | StrOutputParser()
        return response_chain.stream(context_dict)
