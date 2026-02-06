Web-to-Knowledge-Graph RAG Tutor

Author: Shuhan Cai

This is a tutoring prototype that crawls web content → extracts concepts → builds a concept graph (Neo4j) + resources store (MongoDB) → answers questions using a retrieved knowledge subgraph.
Key idea: instead of standard “vector-only RAG”, it uses a graph-structured retrieval pipeline to improve traceability (which URL/paragraph supports which concept) and enable subgraph-based constrained answering.

Answers to three questions:
![question1](1.jpeg)
![question2](2.jpeg)
![question3](3.jpeg)

### Why this project

Typical RAG pipelines retrieve chunks with embeddings and synthesize answers, but often suffer from:

weak provenance (“which source supports this claim?”)

poor multi-hop reasoning across related concepts

hard-to-debug retrieval errors


This project explores a concept graph + resource linkage approach:

Concept nodes and edges represent semantic relations between concepts

Resource nodes represent original text blocks/URLs and connect to concepts

Question answering uses subgraph expansion + pruning, then LLM constrained to retrieved subgraph


### Architecture (high-level)

#### Data ingestion

1. Crawl target website(s)

2. Clean + normalize text (remove boilerplate, fix encoding, etc.)

3. Split into paragraph-level blocks (minimum semantic unit)


#### Concept extraction + graph building

4. For each block, use LLM to extract concepts + attributes

5. Global deduplication of concepts (string + embedding similarity)

6. For each concept, infer related concepts using embeddings/LLM → create edges

7. Persist:

Neo4j: concepts, edges, resource nodes, concept↔resource links

MongoDB: metadata / IDs / auxiliary lookup tables (fast retrieval)


#### Community clustering (topic structure)

8. Build communities of concepts using an overlap-weighted similarity:

Similarity weight = % URL overlap between two concepts

Motivation: concepts frequently co-occurring across the same sources tend to belong to the same teachable topic cluster


#### Question answering

9. Given a natural language question:

extract candidate concepts (LLM + embeddings)

locate seed nodes in Neo4j

expand via edges to form a subgraph (bounded k-hop)

prune weakly related nodes (threshold / heuristic)


#### Summarize / explain using ONLY the subgraph


#### UI (Gradio) shows:

structured answer

supporting URLs

community clustering report for navigation


### Key design choices & trade-offs

#### Graph-RAG vs Vector-RAG

Pros: better explainability, multi-hop traversal, debuggable retrieval

Cons: higher build cost (concept extraction + edge inference), graph quality depends on extraction accuracy

#### Storage split: Neo4j + MongoDB

Neo4j: best for traversals and subgraph queries

MongoDB: efficient for metadata and document/resource lookup

Trade-off: dual persistence adds complexity but improves query ergonomics

#### API-based LLM usage

Due to limited local hardware, the pipeline uses hosted LLM APIs for extraction/summarization.
The code is written to allow swapping models/providers.