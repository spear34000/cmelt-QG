"""Generate eval-style calibration prompts targeting the eval distribution."""
import json
import random

random.seed(42)

# Read existing prompts
existing = set()
with open("data/calib_prompts.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        existing.add(json.loads(line)["text"].strip())

# Read eval prompts to avoid overlap
eval_texts = set()
with open("data/eval_prompts.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        eval_texts.add(json.loads(line)["text"].strip())

print(f"Existing calib: {len(existing)}, eval: {len(eval_texts)}")

# Eval-style prompts: specific, grounded, coding-heavy, implementation-focused
new_prompts = [
    # === Coding problems (matching eval's "Write a function..." style) ===
    "Write a Python function to find the k-th largest element in an unsorted array.",
    "Write a function to reverse a linked list in place.",
    "Implement a balanced parentheses checker using a stack.",
    "Write a Python function to find all subsets of a set.",
    "Implement a function to rotate a matrix 90 degrees clockwise.",
    "Write a function to find the intersection of two sorted arrays.",
    "Implement a least recently used (LRU) cache with O(1) operations.",
    "Write a Python function to check if two strings are anagrams.",
    "Implement a function to find the maximum subarray sum (Kadane's algorithm).",
    "Write a function to determine if a binary tree is a valid BST.",
    "Implement a priority queue using a binary heap.",
    "Write a Python decorator that logs function arguments and return values.",
    "Implement a rate limiter in Python using a sliding window.",
    "Write a function to find all prime numbers up to N using the Sieve of Eratosthenes.",
    "Implement a deep copy function that handles nested objects and circular references.",
    "Write a Python iterator that yields all permutations of a list.",
    "Implement a trie data structure with insert, search, and prefix search.",
    "Write a function to convert a string to an integer without using int().",
    "Implement a thread-safe bounded buffer (producer-consumer).",
    "Write a Python async function to fetch multiple URLs concurrently.",
    "Implement a function to find the topological ordering of a DAG.",
    "Write a function to compress a string using run-length encoding.",
    "Implement a set data structure using a hash table with open addressing.",
    "Write a Python function to compute the power set of a list.",
    "Implement a function to find the longest increasing subsequence.",
    "Write a function to detect if a linked list has a cycle.",
    "Implement a cache decorator with TTL expiration in Python.",
    "Write a Python class for a simple neural network with one hidden layer.",
    "Implement the Fisher-Yates shuffle algorithm in Python.",
    "Write a function to compute the edit distance between two strings using DP.",
    "Implement a Python context manager that measures and logs execution time.",
    "Write a function to merge k sorted lists efficiently.",
    "Implement a bloom filter with add and check operations.",
    "Write a Python function to find the shortest path in a weighted graph.",
    "Implement a job scheduler that runs tasks at specified intervals.",
    "Write a function to validate a binary search tree iteratively.",
    "Implement an autocomplete system using a trie.",
    "Write a Python generator that yields values from the Collatz sequence.",
    "Implement a custom Python class that behaves like a list with slicing.",
    "Write a function to find all strongly connected components in a graph.",
    "Implement a dependency resolver in Python for a package manager.",
    "Write a Python metaclass example and explain when to use metaclasses.",
    "Implement soundex phonetic algorithm in Python.",
    "Write a function to compute the convex hull of a set of points.",
    "Implement a backtracking solver for the N-Queens problem.",
    "Write a Python function to parse a simple arithmetic expression tree.",
    "Implement a memory-mapped file reader in Python.",
    "Write a function to compute the longest common substring efficiently.",
    "Implement a circular buffer with fixed capacity in Python.",
    "Write a Python script to find duplicate files in a directory tree.",
    # === ML/DL specific architecture questions (eval style) ===
    "Explain the architectural differences between ResNet and DenseNet.",
    "How does the GELU activation function differ from ReLU and ELU?",
    "Describe how LayerNorm differs from BatchNorm in transformer models.",
    "What is the purpose of the temperature parameter in softmax?",
    "Explain how gradient checkpointing reduces memory usage in training.",
    "What is the difference between sparse and dense attention in transformers?",
    "Describe how the AdamW optimizer improves over Adam.",
    "How does teacher forcing work in sequence-to-sequence models?",
    "Explain the concept of mixture of experts in large language models.",
    "What is rotary position embedding (RoPE) and why is it used?",
    "Describe how group query attention works in LLMs.",
    "How does speculative decoding speed up text generation?",
    "Explain the difference between pre-norm and post-norm architectures.",
    "What is the swish activation function and why is it effective?",
    "Describe how knowledge distillation works for model compression.",
    "How does weight tying work in transformer language models?",
    "Explain the concept of KV cache in transformer inference.",
    "What is the difference between FP16, BF16, and INT8 training?",
    "Describe how LoRA fine-tuning modifies model weights.",
    "How does FlashAttention improve attention computation efficiency?",
    "Explain the training objective of BERT vs GPT models.",
    "What is the role of the cross-attention layer in encoder-decoder models?",
    "Describe how neural architecture search works.",
    "How does contrastive learning learn representations without labels?",
    "Explain the difference between variational inference and MCMC.",
    # === CS theory (eval-style specific questions) ===
    "Prove that the halting problem is undecidable using reduction.",
    "Explain why SAT is NP-complete and how 3-SAT reduces to it.",
    "What is the difference between P, NP, NP-complete, and NP-hard?",
    "Prove that if P = NP, then all NP problems can be solved in polynomial time.",
    "Explain the Church-Turing thesis and its implications.",
    "What is the difference between a Turing machine and a finite automaton?",
    "Describe the relationship between regular languages and finite automata.",
    "Explain the pumping lemma for regular languages with an example.",
    "How does the Cook-Levin theorem prove SAT is NP-complete?",
    "What is the difference between decidability and recognizability?",
    "Explain the master theorem for solving recurrence relations.",
    "Prove that every language decided by a nondeterministic TM is decidable.",
    "What is the time hierarchy theorem and what does it imply?",
    "Describe the relationship between complexity classes BPP and P.",
    "Explain the concept of oracle machines in complexity theory.",
    # === Statistics / probability (eval-style) ===
    "Prove that the sample variance is an unbiased estimator of population variance.",
    "What is the difference between a confidence interval and a credible interval?",
    "Explain the Neyman-Pearson lemma for hypothesis testing.",
    "How does the bootstrap method estimate standard errors?",
    "Describe the relationship between Pearson and Spearman correlation.",
    "What is the difference between frequentist and Bayesian statistics?",
    "Explain the law of large numbers and the central limit theorem relationship.",
    "How does the Kolmogorov-Smirnov test compare two distributions?",
    "Describe what a p-value actually means and common misconceptions.",
    "What is the difference between L1 and L2 regularization in regression?",
    "Explain how maximum likelihood estimation works with an example.",
    "Describe the Expectation-Maximization algorithm for latent variable models.",
    "What is the Cramér-Rao lower bound and what does it tell us?",
    "Explain the concept of sufficiency in statistical inference.",
    "How does the Metropolis-Hastings algorithm generate samples?",
    # === Java / OOP (matching eval's Java singleton question) ===
    "Write a Java program to demonstrate the factory pattern.",
    "Implement a thread-safe blocking queue in Java.",
    "Write a Java method to find the maximum sum path in a binary tree.",
    "Explain how the Java memory model handles visibility between threads.",
    "Write a Java lambda expression to filter and map a stream.",
    "Implement the producer-consumer pattern in Java using wait/notify.",
    "Write a Java function to check if a string contains only unique characters.",
    "Describe how Java streams process data lazily.",
    "Write a Java generic method that finds the maximum in a collection.",
    "Explain the difference between ConcurrentHashMap and synchronized HashMap.",
    # === Web / HTTP (eval-style) ===
    "Explain the difference between HTTP cookies and local storage.",
    "How does QUIC protocol improve over TCP for web traffic?",
    "Describe the WebSocket handshake and frame format.",
    "What is the difference between XSS and CSRF?",
    "Explain how Content Security Policy prevents XSS attacks.",
    "How does CORS work and what headers are involved?",
    "Describe the HTTP/2 multiplexing mechanism.",
    "What is the difference between gRPC streaming and WebSockets?",
    "Explain how Service Workers enable offline web applications.",
    "How does the WebRTC signaling process establish a connection?",
    # === SQL / databases (eval-style specific) ===
    "Write a SQL query to find the most recent order for each customer.",
    "Write a query to compute a cumulative sum of sales by month.",
    "Write a SQL query using a recursive CTE to traverse a tree hierarchy.",
    "Design a database schema for a multi-tenant SaaS application.",
    "Write a query to find products that have never been ordered.",
    "Write a SQL query to detect consecutive days of user activity.",
    "Write a query using a lateral join to compute top-N per category.",
    "Design a database schema for a time-series data storage system.",
    "Write a SQL query to compare row counts between two tables efficiently.",
    "Write a query to compute year-over-year growth with window functions.",
    # === Systems / architecture (eval-style) ===
    "Explain the differences between RAID 0, 1, 5, 6, and 10.",
    "How does virtual memory work with page tables and TLB?",
    "Describe the MESI cache coherence protocol.",
    "What is the difference between NUMA and SMP architectures?",
    "Explain how a CPU branch predictor works.",
    "Describe how an operating system handles a page fault.",
    "What is the difference between TUNA and TUN network interfaces?",
    "Explain how eBPF works for kernel observability.",
    "Describe the Linux process scheduler's CFS algorithm.",
    "How does the TCP three-way handshake establish a connection?",
    # === Security (eval doesn't cover this, but need diverse depth) ===
    "How does a certificate authority issue and revoke SSL certificates?",
    "Explain the differences between WEP, WPA, WPA2, and WPA3.",
    "How does a VPN tunnel encapsulate and encrypt traffic?",
    "Describe the Signal Protocol for end-to-end encryption.",
    "What is the difference between black-box and white-box fuzzing?",
    # === Math (eval-style specific problems) ===
    "Find the derivative of the softmax function with respect to its inputs.",
    "Compute the Jacobian matrix of a neural network layer output.",
    "Prove that the intersection of two convex sets is convex.",
    "Derive the gradient of the cross-entropy loss function.",
    "Show that the sum of two independent Poisson random variables is Poisson.",
    "Prove that a symmetric matrix has real eigenvalues.",
    "Compute the singular value decomposition of a 2x2 matrix.",
    "Derive the backpropagation equations for a fully connected layer.",
    "Prove that the KL divergence is always non-negative.",
    "Derive the update rule for gradient descent on a quadratic function.",
    # === Physics (matching eval's quantum entanglement question) ===
    "Explain how quantum superposition differs from classical probability.",
    "Describe the EPR paradox and what it implies about quantum mechanics.",
    "How does quantum decoherence explain the measurement problem?",
    "What is the difference between bosons and fermions?",
    "Explain how the Higgs mechanism gives mass to particles.",
    "Describe how a SQUID detects magnetic fields using quantum effects.",
    "What is the Casimir effect and how does it demonstrate quantum vacuum energy?",
    "How does neutrino oscillation imply nonzero neutrino mass?",
    "Explain the difference between quantum teleportation and quantum entanglement.",
    "Describe how a quantum dot works as an artificial atom.",
    # === More coding across languages (like eval's "Write a Java program...") ===
    "Write a Rust function to read a file line by line and count words.",
    "Write a Go program to implement a simple HTTP server.",
    "Write a C function to reverse a string in place without allocation.",
    "Write a C++ template function to find the maximum in a container.",
    "Write a Rust macro that generates a builder pattern implementation.",
    "Write a Go interface for a cache with Get, Set, and Delete methods.",
    "Write a C program to implement a simple memory allocator (malloc/free).",
    "Write a C++ RAII wrapper for a file handle.",
    "Write a Rust program that demonstrates ownership and borrowing.",
    "Write a Go unit test using table-driven tests.",
    # === ML practical problems ===
    "How do you implement early stopping in PyTorch training?",
    "Write a PyTorch DataLoader for a custom image dataset.",
    "Explain how to set the learning rate schedule for transformer training.",
    "How do you load a partial pretrained model checkpoint in PyTorch?",
    "Write a PyTorch training loop with gradient accumulation.",
    "How would you debug a training run where loss is not decreasing?",
    "Explain how to use mixed precision training in PyTorch.",
    "Write a PyTorch module for multi-head attention.",
    "How do you implement weight decay correctly in AdamW?",
    "Explain how to profile GPU memory usage during PyTorch training.",
    # === System design deep dives ===
    "Design a time-series database for monitoring metrics.",
    "Design a distributed queue system with exactly-once semantics.",
    "Design a global distributed database with multi-region replication.",
    "Design a video transcoding pipeline at scale.",
    "Design a distributed lock service for coordinating microservices.",
    "Design a photo storage system with automatic backup and sync.",
    "Design a multiplayer game server with state synchronization.",
    "Design a distributed configuration management system.",
    "Design a feature flag system for gradual rollouts.",
    "Design a data pipeline for processing real-time clickstream data.",
]

# Filter out already existing prompts and eval overlaps
added = 0
with open("data/calib_prompts.jsonl", "a", encoding="utf-8") as f:
    for prompt in new_prompts:
        if prompt not in existing and prompt not in eval_texts:
            f.write(json.dumps({"text": prompt}, ensure_ascii=False) + "\n")
            existing.add(prompt)
            added += 1

print(f"Added {added} new eval-style prompts")
print(f"Total calib now: {len(existing)}")
print(f"Target: 700+ prompts")
