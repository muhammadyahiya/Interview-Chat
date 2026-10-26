"""Built-in content bank: quiz questions, coding challenges and learning resources.

Skills are keyed by a short slug. Each learning resource is either a ``url``
(external reading) or a ``byte`` (a short inline lesson of a few minutes).
"""
from __future__ import annotations

SKILLS: dict[str, dict] = {
    "python": {"name": "Python", "aliases": ["python", "django", "flask", "fastapi", "pandas"]},
    "sql": {"name": "SQL & Databases", "aliases": ["sql", "postgres", "mysql", "database", "oracle"]},
    "algorithms": {"name": "Data Structures & Algorithms", "aliases": ["algorithm", "data structure", "leetcode", "dsa"]},
    "system_design": {"name": "System Design", "aliases": ["system design", "microservice", "scalab", "distributed", "kafka"]},
    "ml": {"name": "ML / AI Basics", "aliases": ["machine learning", "deep learning", "llm", "pytorch", "tensorflow", "nlp"]},
}

QUESTIONS: list[dict] = [
    {"id": "py1", "skill": "python", "q": "What does `list(range(3))` return?", "options": ["[1, 2, 3]", "[0, 1, 2]", "[0, 1, 2, 3]", "(0, 1, 2)"], "answer": 1, "explain": "range(3) yields 0, 1, 2."},
    {"id": "py2", "skill": "python", "q": "Which type is immutable?", "options": ["list", "dict", "set", "tuple"], "answer": 3, "explain": "Tuples cannot be modified after creation."},
    {"id": "py3", "skill": "python", "q": "What does the `with` statement primarily provide?", "options": ["Loop control", "Context management (setup/cleanup)", "Exception suppression only", "Multithreading"], "answer": 1, "explain": "`with` uses __enter__/__exit__ for deterministic cleanup."},
    {"id": "py4", "skill": "python", "q": "What is the GIL?", "options": ["A garbage collector", "A lock allowing one thread to execute bytecode at a time in CPython", "A type checker", "A package manager"], "answer": 1, "explain": "The Global Interpreter Lock limits CPU-bound thread parallelism in CPython."},
    {"id": "sql1", "skill": "sql", "q": "Which clause filters grouped rows?", "options": ["WHERE", "HAVING", "ORDER BY", "LIMIT"], "answer": 1, "explain": "HAVING filters after GROUP BY aggregation."},
    {"id": "sql2", "skill": "sql", "q": "Which JOIN keeps all rows from the left table?", "options": ["INNER JOIN", "LEFT JOIN", "CROSS JOIN", "SELF JOIN only"], "answer": 1, "explain": "LEFT JOIN preserves unmatched left rows with NULLs."},
    {"id": "sql3", "skill": "sql", "q": "What does an index mainly improve?", "options": ["Write speed", "Read/lookup speed", "Storage size", "Row ordering guarantees"], "answer": 1, "explain": "Indexes speed lookups at the cost of extra writes/storage."},
    {"id": "sql4", "skill": "sql", "q": "ACID's 'I' stands for?", "options": ["Integrity", "Isolation", "Indexing", "Idempotence"], "answer": 1, "explain": "Isolation: concurrent transactions don't see partial results."},
    {"id": "alg1", "skill": "algorithms", "q": "Average time complexity of binary search?", "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"], "answer": 1, "explain": "Each step halves the search space."},
    {"id": "alg2", "skill": "algorithms", "q": "Which structure gives O(1) average lookup by key?", "options": ["Linked list", "Hash table", "Binary heap", "Stack"], "answer": 1, "explain": "Hash tables map keys to buckets."},
    {"id": "alg3", "skill": "algorithms", "q": "BFS is typically implemented with a...", "options": ["Stack", "Queue", "Heap", "Trie"], "answer": 1, "explain": "A FIFO queue gives level-order traversal."},
    {"id": "alg4", "skill": "algorithms", "q": "Worst-case time of quicksort?", "options": ["O(n log n)", "O(n)", "O(n^2)", "O(log n)"], "answer": 2, "explain": "Bad pivots degrade to quadratic time."},
    {"id": "sd1", "skill": "system_design", "q": "What is the primary purpose of a load balancer?", "options": ["Encrypt data", "Distribute traffic across servers", "Store sessions only", "Compile code"], "answer": 1, "explain": "It spreads requests to improve availability and throughput."},
    {"id": "sd2", "skill": "system_design", "q": "CAP theorem: during a partition you choose between...", "options": ["Cost and Performance", "Consistency and Availability", "Caching and Persistence", "Concurrency and Atomicity"], "answer": 1, "explain": "Under partition, a system trades consistency for availability or vice versa."},
    {"id": "sd3", "skill": "system_design", "q": "A cache-aside strategy means...", "options": ["App checks cache, loads from DB on miss and populates cache", "DB writes go only to cache", "Cache is never invalidated", "Cache replaces the DB"], "answer": 0, "explain": "The application manages cache population lazily."},
    {"id": "sd4", "skill": "system_design", "q": "Why use a message queue between services?", "options": ["To decouple and buffer work asynchronously", "To avoid authentication", "To replace databases", "To reduce code size"], "answer": 0, "explain": "Queues decouple producers/consumers and absorb bursts."},
    {"id": "ml1", "skill": "ml", "q": "Overfitting means the model...", "options": ["Performs well on training but poorly on unseen data", "Underperforms everywhere", "Has too few parameters", "Is too fast"], "answer": 0, "explain": "It memorises training noise instead of generalising."},
    {"id": "ml2", "skill": "ml", "q": "Which metric suits imbalanced classification best?", "options": ["Accuracy only", "Precision/Recall/F1", "Mean squared error", "R^2"], "answer": 1, "explain": "Accuracy hides minority-class failure."},
    {"id": "ml3", "skill": "ml", "q": "What is RAG?", "options": ["Retrieval-Augmented Generation", "Random Agent Graph", "Recurrent Attention Gate", "Rule-based AI Grammar"], "answer": 0, "explain": "RAG grounds LLM output in retrieved documents."},
    {"id": "ml4", "skill": "ml", "q": "Purpose of a train/validation split?", "options": ["Speed up training", "Estimate generalisation and tune hyper-parameters", "Reduce dataset size", "Remove outliers"], "answer": 1, "explain": "Validation data gives an unbiased performance estimate."},
]

CHALLENGES: list[dict] = [
    {
        "id": "c_two_sum", "skill": "algorithms", "title": "Two Sum", "function": "two_sum",
        "prompt": "Return the indices `[i, j]` (i < j) of the two numbers in `nums` that add up to `target`. Exactly one solution exists.",
        "starter": "def two_sum(nums, target):\n    pass\n",
        "tests": [[[[2, 7, 11, 15], 9], [0, 1]], [[[3, 2, 4], 6], [1, 2]], [[[3, 3], 6], [0, 1]]],
    },
    {
        "id": "c_palindrome", "skill": "python", "title": "Palindrome check", "function": "is_palindrome",
        "prompt": "Return True if the string is a palindrome, ignoring case and non-alphanumeric characters.",
        "starter": "def is_palindrome(s):\n    pass\n",
        "tests": [[["A man, a plan, a canal: Panama"], True], [["race a car"], False], [[""], True]],
    },
    {
        "id": "c_rev_words", "skill": "python", "title": "Reverse words", "function": "reverse_words",
        "prompt": "Reverse the order of words in a sentence; collapse repeated spaces to one.",
        "starter": "def reverse_words(s):\n    pass\n",
        "tests": [[["the sky is blue"], "blue is sky the"], [["  hello   world  "], "world hello"], [["a"], "a"]],
    },
    {
        "id": "c_valid_parens", "skill": "algorithms", "title": "Valid parentheses", "function": "is_valid",
        "prompt": "Given a string of `()[]{}`, return True if brackets are balanced and correctly nested.",
        "starter": "def is_valid(s):\n    pass\n",
        "tests": [[["()[]{}"], True], [["(]"], False], [["([{}])"], True], [["(("], False]],
    },
]

# kind: "url" (external link) or "byte" (short inline lesson)
RESOURCES: dict[str, list[dict]] = {
    "python": [
        {"id": "r_py_tut", "kind": "url", "title": "Official Python Tutorial", "url": "https://docs.python.org/3/tutorial/", "minutes": 45},
        {"id": "r_py_byte1", "kind": "byte", "title": "Mutable vs immutable in 3 minutes", "minutes": 3,
         "body": "Lists, dicts and sets are mutable: changing them in place affects every reference. Tuples, strings and ints are immutable. Beware mutable default arguments: use `None` and create the object inside the function."},
        {"id": "r_py_byte2", "kind": "byte", "title": "Context managers & the GIL", "minutes": 4,
         "body": "`with` guarantees cleanup via __enter__/__exit__. The GIL lets one thread run Python bytecode at a time, so use multiprocessing or async I/O for scale."},
    ],
    "sql": [
        {"id": "r_sql_url", "kind": "url", "title": "SQLBolt interactive lessons", "url": "https://sqlbolt.com/", "minutes": 40},
        {"id": "r_sql_byte", "kind": "byte", "title": "JOINs, HAVING and indexes", "minutes": 4,
         "body": "WHERE filters rows before grouping, HAVING after. LEFT JOIN keeps all left rows. Indexes speed reads but slow writes. ACID: Atomicity, Consistency, Isolation, Durability."},
    ],
    "algorithms": [
        {"id": "r_alg_url", "kind": "url", "title": "NeetCode roadmap", "url": "https://neetcode.io/roadmap", "minutes": 60},
        {"id": "r_alg_byte", "kind": "byte", "title": "Big-O cheat sheet", "minutes": 3,
         "body": "Binary search O(log n); hash lookup O(1) avg; BFS uses a queue, DFS a stack; quicksort O(n log n) avg but O(n^2) worst. Use a dict for two-sum style problems."},
    ],
    "system_design": [
        {"id": "r_sd_url", "kind": "url", "title": "System Design Primer", "url": "https://github.com/donnemartin/system-design-primer", "minutes": 90},
        {"id": "r_sd_byte", "kind": "byte", "title": "Caching, queues and CAP", "minutes": 4,
         "body": "Cache-aside: read cache, on miss read DB and fill cache. Queues decouple services and absorb spikes. CAP: under a network partition choose consistency or availability."},
    ],
    "ml": [
        {"id": "r_ml_url", "kind": "url", "title": "Google ML Crash Course", "url": "https://developers.google.com/machine-learning/crash-course", "minutes": 120},
        {"id": "r_ml_byte", "kind": "byte", "title": "Overfitting, metrics and RAG", "minutes": 4,
         "body": "Overfitting: great on train, poor on new data; fix with more data, regularisation, validation splits. Prefer precision/recall/F1 for imbalanced data. RAG retrieves documents to ground LLM answers."},
    ],
}
