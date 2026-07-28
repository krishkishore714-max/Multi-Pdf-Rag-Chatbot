from vector_store import VectorStore
from rag_chain import RAGChain


def main():
    print("Loading saved vector database from disk...")
    vs = VectorStore()
    vectordb = vs.load_existing_vectorstore()

    print("Building RAG pipeline with FlashRank reranking enabled...")
    # Retrieve 8 candidates and rerank down to the top 3 most relevant context chunks
    rag = RAGChain(enable_reranking=True, k=8, rerank_top_n=3)
    rag.build(vectordb)

    query = "give me a summary of the document"
    print(f"\nSending Query: '{query}'")
    answer = rag.query(query)

    print("\nLLM RESPONSE:")
    print(answer)



if __name__ == "__main__":
    main()