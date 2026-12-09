"""Bootstrap the KB with the generated nutrition textbook and test the Retriever agent."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge_base import KnowledgeBase
from agents.retriever import RetrieverAgent
from scripts.load_nutrition_book import generate_book

def main():
    # 1. Generate the textbook dataset
    print("📚 Generating Nutrition Textbook dataset...")
    generate_book()

    # 2. Initialize Knowledge Base
    print("\n🗄️ Initializing Knowledge Base...")
    kb = KnowledgeBase()
    
    # 3. Index all chapters
    print("\n⚙️ Indexing pipeline started...")
    doc_dir = ROOT / "sample_docs" / "nutrition"
    for file in doc_dir.glob("*.md"):
        result = kb.add_document(file)
        print(f"   -> {result.message}")
    
    stats = kb.stats()
    print(f"\n📊 Index Stats: {stats.num_documents} docs, {stats.num_chunks} chunks. Status: {stats.status}")

    # 4. Test the RetrieverAgent
    print("\n🔍 Testing RetrieverAgent with a complex query...")
    agent = RetrieverAgent(kb, top_k=3)
    
    class MockState:
        question = "What are the essential amino acids and how much protein do athletes need?"
        subquestions = []
        evidence = []
        past_queries = []
        events = []
        retrieval_round = 0

    state = MockState()
    output = agent.run(state)

    print(f"   -> {output['summary']}")
    print("\n--- Top Retrieved Chunks ---")
    for chunk in output.get("chunks", []):
        print(f"[{chunk['chunk_id']}] {chunk['doc_name']} (Page {chunk['page']}) | Score: {chunk['score']:.3f}")
        print(f"\"{chunk['text']}\"\n")

if __name__ == "__main__":
    main()