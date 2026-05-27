import argparse
import sys

from app import app
from src.config import LANGCHAIN_TRACING
from src.document_processor import process_documents
from src.vector_store import create_vector_store, load_vector_store
from src.retriever import retrieve


def cmd_ingest():
    chunks = process_documents()
    if not chunks:
        return
    create_vector_store(chunks)
    print("Ingestion complete.")


def cmd_query(args):
    collection = load_vector_store()
    if collection is None:
        print("No vector store found. Run 'ingest' first.")
        return

    if args.query:
        _run_query(collection, args.query, args)
    else:
        print("Enter your question (or 'quit' to exit):")
        for line in sys.stdin:
            query = line.strip()
            if not query or query.lower() == "quit":
                break
            _run_query(collection, query, args)
            print("\nEnter another question (or 'quit'):")


def _run_query(collection, query: str, args):
    results = retrieve(
        collection,
        query,
        search_type=args.search_type,
        rerank=not args.no_rerank,
        k=args.k,
    )
    print(f"\nQuery: {query}")
    print(f"Search: {args.search_type} | Rerank: {not args.no_rerank}")
    print("-" * 60)
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        score_str = f" Score: {score:.4f}" if score != 0.0 else ""
        print(f"\n[{i}]{score_str}")
        print(f"Source: {source}")
        print(f"Content: {doc.page_content[:300]}...")
    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Simple RAG Application")
    parser.add_argument("--query", "-q", help="Query string (omit for interactive mode)")
    parser.add_argument(
        "--search-type",
        choices=["similarity", "keyword", "hybrid", "mmr"],
        default="hybrid",
        help="Search method (default: hybrid)",
    )
    parser.add_argument("--no-rerank", action="store_true", help="Disable cross-encoder reranking")
    parser.add_argument("--k", type=int, default=5, help="Number of results (default: 5)")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("ingest", help="Load, clean, chunk documents and build vector store")

    args = parser.parse_args()

    if LANGCHAIN_TRACING:
        print("LangSmith tracing enabled.")

    if args.command == "ingest":
        cmd_ingest()
    elif args.query:
        cmd_query(args)
    else:
        print("RAG Application - Place .txt/.pdf files in data/, then:\n")
        print("  python main.py ingest               Process documents")
        print("  python main.py -q \"your question\"    Single query")
        print("  python main.py                       Interactive query mode")
        print("  python main.py --search-type keyword -q \"...\"   Keyword search")
        print("  python main.py --search-type similarity --no-rerank -q \"...\"")


if __name__ == "__main__":
    main()
