"""Run the four required evaluation questions and print retrieval + answers.

Part A uses cat-facts.txt (top_n=3); Part B uses cat-db-fiction-confusing.txt
(top_n=5), matching the reporting table in the assignment README.
"""

import demo


def run(kb, top_n, questions):
    print("\n" + "=" * 78)
    print(f"KNOWLEDGE BASE: {kb}  (top_n={top_n})")
    print("=" * 78)
    dataset = demo.load_dataset(kb)
    demo.build_database(dataset)
    print(f"{len(demo.VECTOR_DB)} chunks embedded.")
    for number, q in questions:
        print("\n" + "-" * 78)
        print(f"Q{number}: {q}")
        print("-" * 78)
        demo.answer_query(q, top_n=top_n)


run(
    "cat-facts.txt",
    3,
    [
        (1, "What additional organ allows a cat to smell besides its nose, and where is that organ located?"),
        (2, "A cat is nine years old. Based on the knowledge base, approximately how many years of its life has it been awake?"),
    ],
)

run(
    "cat-db-fiction-confusing.txt",
    5,
    [
        (3, "Which Luna needs rabbit-based food, and what color collar does she wear?"),
        (4, "Can Juniper attend the adoption event scheduled for 2026-05-02? Explain the evidence for your answer."),
    ],
)
