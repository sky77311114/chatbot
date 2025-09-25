from retriever import Retriever
from generator import generate_answer

def main():
    print("🤖 Chatbot ready. Type 'exit' to quit.")
    r = Retriever()
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        hits = r.search(q)
        ans = generate_answer(hits, q)
        print("\nBot:", ans)

if __name__ == "__main__":
    main()
