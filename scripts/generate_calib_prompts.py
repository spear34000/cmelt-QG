"""Generate additional diverse calibration prompts for C-MELT-QG."""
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

categories = {
    "python_coding": [
        "Write a Python function to find all anagrams in a list of strings.",
        "Implement a LRU cache in Python using OrderedDict.",
        "Write a Python generator that yields Fibonacci numbers indefinitely.",
        "Implement a simple neural network layer in NumPy.",
        "Write a Python function to merge two sorted lists.",
        "Create a Python class for a thread-safe counter.",
        "Write a Python decorator that caches function results.",
        "Implement binary search in Python iteratively and recursively.",
        "Write a Python script to download all images from a URL.",
        "Create a Python context manager for timing code execution.",
        "Implement a queue using two stacks in Python.",
        "Write a Python function to find the longest palindromic substring.",
        "Implement merge sort in Python.",
        "Write a Python function to check if a string is a valid palindrome.",
        "Create a simple REST API client in Python using requests.",
        "Write a Python script to parse a CSV file and compute statistics.",
        "Implement a trie data structure in Python.",
        "Write a function to compute edit distance between two strings.",
        "Implement a simple HTTP server in Python without frameworks.",
        "Write a Python function to flatten a nested dictionary.",
        "Create a Python iterator that yields prime numbers.",
        "Implement the Singleton pattern in Python.",
        "Write a Python function to detect cycles in a directed graph.",
        "Implement a simple pub-sub event system in Python.",
        "Write Python code to solve the knapsack problem using dynamic programming.",
        "Create a Python class for a basic neural network with backpropagation.",
        "Write a Python function to find the median of two sorted arrays.",
        "Implement topological sorting in Python.",
        "Write a Python script to monitor CPU and memory usage.",
        "Create a Python decorator for retrying failed function calls.",
    ],
    "sql_data": [
        "Write a SQL query to find duplicate emails in a users table.",
        "Write a SQL query to compute running total of sales by date.",
        "Design a database schema for an e-commerce platform.",
        "Write a SQL query to find employees earning more than their managers.",
        "Write a SQL query to pivot rows to columns.",
        "Write a query to find the second highest salary in each department.",
        "Write a CTE to compute recursive organizational hierarchy.",
        "Write a SQL query to compare current and previous month sales.",
        "Design a normalized schema for a library management system.",
        "Write a query to find customers who purchased all products in a category.",
        "Write a SQL query to compute moving average over 7 days.",
        "Design a database for a social media platform with posts and comments.",
        "Write a query to find orphaned records across two tables.",
        "Write a SQL query to calculate customer lifetime value.",
        "Write a query to partition data by date ranges.",
        "Design a database for a ride-sharing application.",
        "Write a SQL query to find frequently bought together products.",
        "Write a query to compute cohort retention analysis.",
        "Write a SQL query to find gaps in sequential numbers.",
        "Write a query to aggregate data into weekly buckets.",
    ],
    "math_reasoning": [
        "Prove that the square root of 2 is irrational.",
        "Solve the system of equations: 2x + 3y = 7, 4x - y = 5.",
        "What is the probability of getting exactly 3 heads in 5 coin flips?",
        "Find the derivative of f(x) = x^3 * ln(x).",
        "Compute the integral of e^x * sin(x) dx.",
        "Prove that there are infinitely many prime numbers.",
        "Solve the recurrence relation T(n) = 2T(n/2) + n.",
        "Find the eigenvalues of the matrix [[2, 1], [1, 2]].",
        "What is the sum of the first 100 natural numbers?",
        "Explain Bayes theorem with a concrete example.",
        "Compute the determinant of a 3x3 matrix using cofactor expansion.",
        "Prove the triangle inequality for real numbers.",
        "Solve the differential equation dy/dx = y * cos(x).",
        "Find the limit of (1 + 1/n)^n as n approaches infinity.",
        "Explain the pigeonhole principle with examples.",
        "Compute the GCD of 1234 and 5678 using Euclid algorithm.",
        "What is the expected value of a fair six-sided die roll?",
        "Prove that the sum of angles in a triangle is 180 degrees.",
        "Solve the congruence 3x ≡ 5 (mod 7).",
        "Find the Taylor series expansion of e^x around x=0.",
    ],
    "ml_ai": [
        "Explain the bias-variance tradeoff in machine learning.",
        "What is the difference between bagging and boosting?",
        "How does dropout regularization work in neural networks?",
        "Explain the attention mechanism in transformer models.",
        "What is the difference between L1 and L2 regularization?",
        "Describe how GANs work and their training process.",
        "Explain the concept of embedding in NLP.",
        "How does k-means clustering initialize centroids?",
        "Explain the forward and backward pass in a fully connected network.",
        "What is the role of the softmax function in classification?",
        "Describe how batch normalization works during training and inference.",
        "Explain the difference between supervised, unsupervised, and reinforcement learning.",
        "How does spectral clustering work?",
        "Explain the concept of position encoding in transformers.",
        "What is the difference between cross-entropy and KL divergence?",
        "Describe how to train a word2vec model.",
        "Explain the problem of catastrophic forgetting in continual learning.",
        "How does beam search work in sequence generation?",
        "Describe the architecture of a diffusion model.",
        "Explain how gradient clipping prevents exploding gradients.",
    ],
    "system_design": [
        "Design a URL shortening service like TinyURL.",
        "Design a distributed key-value store.",
        "Design a real-time chat application.",
        "Design a content delivery network (CDN).",
        "Design a rate limiter for an API.",
        "Design a web crawler that can scale to billions of pages.",
        "Design a notification system for millions of users.",
        "Design a leaderboard for a multiplayer game.",
        "Design a file storage system like Google Drive.",
        "Design a recommendation engine for an e-commerce site.",
        "Design a real-time analytics dashboard.",
        "Design a distributed logging system.",
        "Design a parking lot management system.",
        "Design a hotel reservation system.",
        "Design an API gateway for microservices.",
        "Design a distributed task scheduler.",
        "Design a caching layer for a database-backed application.",
        "Design a payment processing system with idempotency.",
        "Design a search autocomplete system.",
        "Design a distributed transaction system with two-phase commit.",
    ],
    "creative_writing": [
        "Write a short poem about the night sky.",
        "Describe a world where time flows backward.",
        "Write a conversation between a human and an AI that gained consciousness.",
        "Compose a limerick about a programmer.",
        "Write an opening paragraph for a mystery novel set in a library.",
        "Describe the taste of rain in poetic language.",
        "Write a short dialogue between two stars in the night sky.",
        "Create a haiku about debugging code.",
        "Write a story about a painter who can enter their paintings.",
        "Describe a sunset from the perspective of a mountain.",
        "Write a letter from Mars to Earth.",
        "Compose a short fable about patience.",
        "Write a description of a city heard from its sounds alone.",
        "Create a dialogue between fire and water.",
        "Write about a library where books contain memories instead of words.",
        "Describe the feeling of discovering something new.",
        "Write a short story about a clockmaker who builds impossible clocks.",
        "Compose a letter from a tree to a bird.",
        "Write a one-paragraph story about the last book in existence.",
        "Describe a dream in which you can breathe underwater.",
    ],
    "general_knowledge": [
        "What causes the seasons on Earth?",
        "Explain the greenhouse effect in simple terms.",
        "What is the difference between prokaryotic and eukaryotic cells?",
        "How does a bill become a law in the United States?",
        "What is the theory of plate tectonics?",
        "Explain the concept of supply and demand in economics.",
        "What is the difference between weather and climate?",
        "How does vaccination work to prevent diseases?",
        "What is the origin of the Moon according to current scientific theories?",
        "Explain how photosynthesis converts sunlight into energy.",
        "What caused the fall of the Roman Empire?",
        "How do black holes form and what happens near their event horizon?",
        "What is the difference between DNA and RNA?",
        "Explain how the stock market works.",
        "What was the Industrial Revolution and how did it change society?",
        "How does a WiFi network transmit data wirelessly?",
        "What are renewable energy sources and why are they important?",
        "Explain the process of natural selection.",
        "What is the water cycle and why is it important?",
        "How does encryption protect data on the internet?",
    ],
    "javascript_web": [
        "Explain closures in JavaScript with examples.",
        "Write a React component for a searchable dropdown.",
        "What is the difference between var, let, and const in JavaScript?",
        "Write a JavaScript function to deep clone an object.",
        "Explain how the event loop works in Node.js.",
        "Write a Vue 3 composable for handling form validation.",
        "What are JavaScript Promises and how do they work?",
        "Write a CSS grid layout for a responsive dashboard.",
        "Explain the virtual DOM in React.",
        "Write a JavaScript debounce function.",
        "Create a custom React hook for fetching data.",
        "What is the difference between localStorage and sessionStorage?",
        "Write a TypeScript type for a Redux action.",
        "Explain how CSS specificity works.",
        "Write a JavaScript function to group an array of objects by key.",
        "Create a simple counter using React hooks.",
        "What is the JavaScript event delegation pattern?",
        "Write a Node.js middleware for authentication.",
        "Explain the difference between controlled and uncontrolled components in React.",
        "Write a JavaScript function to throttle API calls.",
    ],
    "algorithms": [
        "Explain how Dijkstra's algorithm works with an example.",
        "Compare quick sort and merge sort in terms of time and space complexity.",
        "Explain the A* search algorithm for pathfinding.",
        "What is dynamic programming and when should you use it?",
        "Explain the Floyd-Warshall algorithm for all-pairs shortest paths.",
        "How does the Knuth-Morris-Pratt string matching algorithm work?",
        "Explain the concept of a Bloom filter and its applications.",
        "What is the Union-Find data structure and how does path compression work?",
        "Explain how a consistent hashing ring works.",
        "Describe the algorithm for finding connected components in a graph.",
        "Explain the Huffman coding algorithm for data compression.",
        "How does the RSA encryption algorithm work?",
        "Explain the simplex method for linear programming.",
        "What is the difference between BFS and DFS?",
        "Explain the concept of locality-sensitive hashing.",
        "How does the PageRank algorithm compute importance scores?",
        "Describe the algorithm for generating all permutations of a set.",
        "Explain how the Lempel-Ziv compression algorithm works.",
        "What is the Ford-Fulkerson method for maximum flow?",
        "Explain how simulated annealing works for optimization problems.",
    ],
    "physics_science": [
        "Explain Newton's three laws of motion with examples.",
        "What is Einstein's theory of special relativity?",
        "Describe the standard model of particle physics.",
        "What is the difference between fission and fusion in nuclear physics?",
        "Explain the concept of entropy in thermodynamics.",
        "How does the double-slit experiment demonstrate wave-particle duality?",
        "What is the uncertainty principle in quantum mechanics?",
        "Explain the Doppler effect with examples from sound and light.",
        "Describe how an MRI machine works using magnetic resonance.",
        "What is the cosmological redshift and what does it tell us about the universe?",
        "Explain how a laser works, from population inversion to stimulated emission.",
        "What is Schrodinger's cat thought experiment trying to demonstrate?",
        "Describe the life cycle of a star from formation to death.",
        "Explain Faraday's law of electromagnetic induction.",
        "What is the difference between conductors, semiconductors, and insulators?",
        "How does the Large Hadron Collider accelerate and collide particles?",
        "Explain the concept of dark matter and dark energy.",
        "What is the principle of conservation of energy?",
        "Describe how superconductivity works at low temperatures.",
        "Explain the Pauli exclusion principle and its consequences for matter.",
    ],
    "git_devops": [
        "Explain the Git branching strategy for continuous deployment.",
        "Write a Dockerfile for a Python Flask application.",
        "What is the difference between a merge and a rebase in Git?",
        "Write a GitHub Actions workflow for CI/CD.",
        "Explain how Kubernetes manages container orchestration.",
        "Write a Terraform script to provision an AWS EC2 instance.",
        "What is the difference between blue-green and canary deployment?",
        "Write a Docker Compose file for a web app with a database.",
        "Explain how to set up a reverse proxy with Nginx.",
        "Write a bash script to back up a PostgreSQL database.",
        "What is the difference between a git merge conflict and how to resolve it?",
        "Write an Ansible playbook to configure a web server.",
        "Explain how Prometheus and Grafana work for monitoring.",
        "Write a git pre-commit hook to run tests.",
        "What is the difference between Docker volumes and bind mounts?",
        "Write a Makefile for a Python project with test and lint targets.",
        "Explain how to set up a VPN tunnel.",
        "Write a script to rotate log files on Linux.",
        "What is infrastructure as code and what are its benefits?",
        "Write a systemd service file for a Python application.",
    ],
    "languages": [
        "Translate 'Good morning, how was your sleep?' to French.",
        "Translate 'Where is the nearest train station?' to German.",
        "Translate 'I would like to order two coffees please.' to Italian.",
        "Translate 'Thank you for your hospitality.' to Spanish.",
        "Translate 'Can you help me find this address?' to Japanese.",
        "Translate 'What time does the museum open?' to Mandarin Chinese.",
        "Translate 'This food is delicious!' to Korean.",
        "Translate 'How much does this cost?' to Arabic.",
        "Translate 'Please write down your phone number.' to Russian.",
        "Translate 'I am allergic to peanuts.' to Portuguese.",
        "Translate 'It is a beautiful day today.' to Dutch.",
        "Translate 'Could you repeat that more slowly?' to Thai.",
        "Translate 'What is your name and where are you from?' to Hindi.",
        "Translate 'I need to go to the airport.' to Turkish.",
        "Translate 'Happy birthday to you!' to Swedish.",
        "Translate 'Please call a doctor immediately.' to Polish.",
        "Translate 'How long does it take to get there?' to Greek.",
        "Translate 'Is there a vegetarian restaurant nearby?' to Vietnamese.",
        "Translate 'The view from here is spectacular.' to Hebrew.",
        "Translate 'I will meet you at the cafe at 3 PM.' to Bengali.",
    ],
    "data_science": [
        "Explain the difference between correlation and causation with examples.",
        "How do you handle missing values in a dataset?",
        "What is feature engineering and why is it important?",
        "Explain the bias introduced by survivorship bias in data analysis.",
        "How does principal component analysis work for dimensionality reduction?",
        "What is the difference between Type I and Type II errors in statistics?",
        "Explain how to detect and handle outliers in a dataset.",
        "What is A/B testing and how do you determine statistical significance?",
        "Explain the concept of overfitting and how to prevent it.",
        "How does the chi-squared test work for independence?",
        "What is the difference between one-hot encoding and label encoding?",
        "Explain how to handle imbalanced datasets in classification.",
        "What is the Central Limit Theorem and why is it important?",
        "Describe the process of data cleaning for a real-world dataset.",
        "How does t-SNE work for visualizing high-dimensional data?",
        "Explain the concept of p-hacking and how to avoid it.",
        "What is the difference between bag of words and TF-IDF?",
        "Explain the Elbow method for determining optimal k in k-means.",
        "How do you evaluate the performance of a regression model?",
        "Explain what selection bias is and how it affects model performance.",
    ],
    "security": [
        "What is the OWASP Top 10 and why is it important?",
        "Explain how SQL injection attacks work and how to prevent them.",
        "What is cross-site scripting (XSS) and how can it be mitigated?",
        "Explain the principles of zero-trust security architecture.",
        "How does OAuth 2.0 work for API authentication?",
        "What is a man-in-the-middle attack and how to defend against it?",
        "Explain HTTPS and TLS handshake in detail.",
        "What are JSON Web Tokens and how are they used?",
        "Describe how to secure a REST API against common attacks.",
        "What is the difference between symmetric and asymmetric encryption?",
        "Explain how password hashing should be implemented securely.",
        "What is a DDoS attack and what mitigation strategies exist?",
        "Describe the principle of least privilege in security.",
        "How does two-factor authentication improve security?",
        "Explain what a CSRF attack is and how to prevent it.",
        "What are the security implications of using public WiFi?",
        "Describe how to securely store API keys and secrets.",
        "What is a buffer overflow attack and how does it work?",
        "Explain the concept of defense in depth in cybersecurity.",
        "How does SSL certificate validation work in a browser?",
    ],
    "api_design": [
        "Design a RESTful API for a blogging platform.",
        "What are GraphQL subscriptions and how do they differ from REST?",
        "Design an API for a real-time stock market ticker.",
        "How do you handle API versioning?",
        "Write an OpenAPI specification for a user management API.",
        "What is gRPC and how does it compare to REST?",
        "Design an API for a food delivery service.",
        "How do you implement rate limiting for an API?",
        "Write a GraphQL schema for a social media application.",
        "What is the difference between SOAP and REST?",
        "Design an API for a flight booking system.",
        "How do you document an API effectively?",
        "Write a WebSocket API specification for a chat application.",
        "What are webhooks and how are they different from polling?",
        "Design a paginated API that handles millions of records.",
        "How do you handle error responses consistently in an API?",
        "Design an API for a music streaming service.",
        "What is HATEOAS and how does it relate to REST?",
        "Design an API for a task management application.",
        "How do you implement idempotency in API endpoints?",
    ],
}

all_new = []
total_needed = 500 - len(existing)
print(f"Need {total_needed} more prompts")

for cat, prompts in categories.items():
    for prompt in prompts:
        if prompt not in existing and prompt not in eval_texts:
            all_new.append(prompt)
            existing.add(prompt)

# Add from general pool
general_pool = [
    "What is the difference between ACID and BASE in databases?",
    "Explain how blockchain consensus mechanisms work.",
    "Write a function to check if a number is a perfect square.",
    "Describe the CAP theorem in distributed systems.",
    "How does git bisect help find bugs?",
    "Explain the concept of technical debt and how to manage it.",
    "What is functional programming and what are its benefits?",
    "Write a script to monitor disk usage and send alerts.",
    "Explain how to design a fault-tolerant system.",
    "What are the SOLID principles in object-oriented design?",
    "How does WebRTC enable peer-to-peer communication?",
    "Explain the concept of idempotence in distributed systems.",
    "Write a function to perform matrix multiplication in Python.",
    "Describe how circuit breakers work in microservices.",
    "What is event sourcing and when would you use it?",
    "Explain the difference between horizontal and vertical scaling.",
    "How does a load balancer distribute traffic?",
    "Write a regular expression to validate email addresses.",
    "Explain how sharding works in databases.",
    "What is the CQRS pattern and what problems does it solve?",
    "Describe how to implement a retry mechanism with exponential backoff.",
    "How does Docker networking work between containers?",
    "Explain what serverless computing is and its tradeoffs.",
    "Write a Python script to scrape a website and extract data.",
    "What is the difference between TCP and UDP in networking?",
    "Explain how a CDN delivers content faster.",
    "How does autoscaling work in cloud computing?",
    "Write a function to compute SHA256 hash of a file.",
    "Describe the actor model in concurrent computing.",
    "What is a message queue and when would you use one?",
    "Explain the Saga pattern for distributed transactions.",
    "How does a service mesh like Istio work?",
    "Write a Python script to detect faces in an image.",
    "What is the difference between declarative and imperative programming?",
    "Explain how garbage collection works in Go.",
    "Write a function to transpose a matrix in place.",
    "Describe the observer design pattern with examples.",
    "How does NAT traversal work for peer-to-peer connections?",
    "What is the difference between WPA2 and WPA3?",
    "Explain how to optimize a database query using indexes.",
]

for prompt in general_pool:
    if prompt not in existing and prompt not in eval_texts:
        all_new.append(prompt)
        existing.add(prompt)

# Fill remaining with category variations
fillers = [
    f"Explain the concept of {c} in {d}."
    for c in ["polymorphism", "encapsulation", "inheritance", "abstraction",
               "recursion", "iteration", "caching", "memoization",
               "concurrency", "parallelism", "serialization", "normalization",
               "vectorization", "regularization", "tokenization", "lemmatization",
               "depreciation", "amortization", "diversification", "optimization"]
    for d in ["computer science", "software engineering", "machine learning"]
]

for prompt in fillers:
    if len(all_new) >= total_needed:
        break
    if prompt not in existing and prompt not in eval_texts:
        all_new.append(prompt)
        existing.add(prompt)

# Fill remaining with simple questions
more_fillers = [
    f"What is the best way to {v} in {lang}?"
    for v in ["sort a list", "find duplicates", "parse JSON", "handle errors",
               "read a file", "write tests", "debug code", "manage state",
               "cache results", "validate input", "format output", "log messages"]
    for lang in ["Python", "JavaScript", "Java", "Go", "Rust"]
]

for prompt in more_fillers:
    if len(all_new) >= total_needed:
        break
    if prompt not in existing and prompt not in eval_texts:
        all_new.append(prompt)
        existing.add(prompt)

print(f"Generated {len(all_new)} new prompts")
print(f"Total calib: {len(existing)}")

# Append to file
with open("data/calib_prompts.jsonl", "a", encoding="utf-8") as f:
    for prompt in all_new:
        f.write(json.dumps({"text": prompt}, ensure_ascii=False) + "\n")

print(f"Appended {len(all_new)} prompts to data/calib_prompts.jsonl")
