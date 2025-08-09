import pdfplumber
import pandas as pd
from pathlib import Path 
import subprocess
import os 
import json
import networkx as nx 
import matplotlib.pyplot as plt 
from sentence_transformers import SentenceTransformer, util

CACHE_FILE = "extraction.json"
EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

# PDF einlesen und Seiteninhalt extrahieren 
def extract_text_from_pdf(pdf_path: str) -> pd.DataFrame:
    """
    Reads a PDF file and extracts the full text, returning it as a DataFrame
    with one row per page.

    Args:
        pdf_path (str): Path to the PDF file.

    Returns:
        pd.DataFrame: A DataFrame where each row contains the text of a single page.
                      The column name is "text".
    """
    pdf_file = Path(pdf_path)
    assert pdf_file.exists(), f"file doesn't exist: {pdf_path}"

    pages_text = []

    with pdfplumber.open(pdf_file) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text)
            else:
                pages_text.append("")  

    df = pd.DataFrame(pages_text, columns=["text"])
    return df


# Text Chunking 
def chunk_text(df: pd.DataFrame, chunk_size: int = 300, overlap: int = 50) -> pd.DataFrame:
    """
    Chunks the text column into overlapping chunks of roughly `chunk_size` words.
    """
    chunks = []
    for idx, row in df.iterrows():
        words = row["text"].split()
        i = 0
        while i < len(words):
            chunk = words[i:i + chunk_size]
            chunks.append(" ".join(chunk))
            i += chunk_size - overlap

    chunk_df = pd.DataFrame(chunks, columns=["text"])
    return chunk_df

# LLM-Prompt zur Extraktion
GRAPH_EXTRACTION_PROMPT = """
== TASK ==
Given a piece of text and a list of entity types, extract:
1. Entities with name, type, and detailed description
2. Relationships between entities, including a strength score

== DEFINITION OF ENTITY ==
An entity is any important **concept, actor, process, or organization** mentioned in the text that plays a meaningful role in the domain.
Each entity must have:
- A clear and distinguishable name
- A valid type from this list: [{entity_types}]
- A comprehensive description of what it is or does

== DEFINITION OF RELATIONSHIP ==
A relationship exists between two entities if they are **explicitly connected** in the text, such as:
- Action or usage (e.g., uses, applies, enables, reduces)
- Structural inclusion (e.g., is part of, contains)
- Purpose or causality (e.g., leads to, helps, improves)

Each relationship must include:
- The two entity names
- A clear explanation of the relation
- A strength score (0.0 to 1.0)

== OUTPUT FORMAT ==
Use **only** the following format. Do **not** include explanations, markdown, or bullet points.

Each entity:
**(entity|<entity_name>|<entity_type>|<entity_description>)**

Each relationship:
**(relationship|<source_entity>|<target_entity>|<relationship_description>|<relationship_strength>)**

Separate entries with **newlines**.
End the output with the word: **END**

== EXAMPLE INPUT ==
Text:
"Toyota uses the Kaizen methodology to reduce waste in Lean Production."

== EXAMPLE OUTPUT ==
**(entity|Toyota|ORGANIZATION|A multinational company known for applying Lean Production principles)**  
**(entity|Kaizen|CONCEPT|A methodology of continuous improvement focused on reducing inefficiencies)**  
**(entity|Lean Production|PROCESS|A production approach that minimizes waste and increases efficiency)**  
**(relationship|Toyota|Kaizen|Toyota applies the Kaizen methodology to improve production|0.9)**  
**(relationship|Kaizen|Lean Production|Kaizen supports Lean Production by reducing waste|0.85)**  
END

== YOUR INPUT ==
Entity_types: {entity_types}  
Text: {input_text}  
Output:

"""

# Ollama aufrufen 
def call_ollama_graph_prompt(prompt: str, model: str = "llama3") -> str:

    result = subprocess.run(
        ["ollama", "run", model],
        input=prompt.encode("utf-8"),
        capture_output=True,
        env={**os.environ, "OLLAMA_STOP": "END"}
    )

    if result.returncode != 0:
        print("Ollama Error:", result.stderr.decode())
        return ""

    return result.stdout.decode()

# Ergebnisse mit Cache laden/speichern 
def extract_with_cache(chunk_df: pd.DataFrame, cache_file:str) -> list[str]: 
    if os.path.exists(cache_file):
        print(f"Loading cached results from {cache_file}")
        with open(cache_file, "r") as f:
            return json.load(f)

    print("Starting entitiy & relation extraction")
    all_results=[]

    for i, row in chunk_df.iterrows():
        chunk = row["text"]

        prompt = GRAPH_EXTRACTION_PROMPT.format(
            entity_types="ORGANIZATION, PERSON, GEO, CONCEPT, PROCESS",
            input_text=chunk,
            tuple_delimiter="|",
            record_delimiter="\n",
            completion_delimiter="END"
        )

        print(f"\n Processing chunk {i + 1}/{len(chunk_df)}...\n")
        result = call_ollama_graph_prompt(prompt)

        print(f" Result from chunk {i+1}:")
        print(result[:500]) 

        all_results.append(result)

    with open(cache_file, "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results

# Knowledge Graph aufbauen 
def build_graph_from_extracted_data(all_results: list[str]) -> nx.DiGraph:
    G = nx.DiGraph()

    for result in all_results:
        if not result or "entity" not in result:
            continue

        for line in result.split("\n"):
            if line.startswith("**(") and line.endswith(")**"):
                try:
                    line_clean = line.strip("**()")
                    parts = line_clean.split("|")
                    if parts[0] == "entity":
                        _, name, type_, description = parts
                        G.add_node(name.strip(), type=type_.strip(), description=description.strip())
                    elif parts[0] == "relationship":
                        _, source, target, rel_desc, rel_score = parts
                        try:
                            score = float(re.search(r"[\d.]+", rel_score).group())
                        except:
                            score = 0.5
                        G.add_edge(source.strip(), target.strip(), description=rel_desc.strip(), weight=float(rel_score))
                except Exception as e:
                    print(f" Skipping line due to error: {e}\nLine: {line}")
                    continue

    return G

# Relevante Fakten im Graph finden 
"""
def filter_relevant_nodes(G: nx.DiGraph, query: str) -> list[str]:
    keywords = ["method", "prozess", "process", "mapping", "identifizieren", "reduzieren", "waste"]
    query = query.lower()
    results = []

    for node, data in G.nodes(data=True):
        desc = data.get("description", "").lower()
        if any(k in desc or k in node.lower() for k in keywords):
            results.append(f"{node} ({data.get('type')}): {data.get('description')}")

    return results


from sentence_transformers import SentenceTransformer, util


def filter_relevant_nodes(G: nx.DiGraph, query: str, top_k: int = 5) -> list[str]:

    # Beschreibungstexte der Knoten vorbereiten
    node_texts = []
    node_lookup = []

    for node, data in G.nodes(data=True):
        description = data.get("description", "")
        full_text = f"{node} ({data.get('type')}): {description}"
        node_texts.append(full_text)
        node_lookup.append((node, data))

    # embedding von Frage und Knotentexten
    query_embedding = EMBEDDING_MODEL.encode(query, convert_to_tensor=True)
    node_embeddings = EMBEDDING_MODEL.encode(node_texts, convert_to_tensor=True)

    # Ähnlichkeit berechnen
    similarities = util.cos_sim(query_embedding, node_embeddings)[0]
    top_results = similarities.topk(k=top_k)

    # Ergebnisse zusammenstellen
    relevant = []
    for score, idx in zip(top_results.values, top_results.indices):
        node, data = node_lookup[int(idx)]
        desc = data.get("description", "")
        relevant.append(f"{node} ({data.get('type')}): {desc} [Score: {score:.3f}]")

    return relevant

""" 
def kwowledgegraph_query_search(G: nx.DiGraph, query: str, top_k: int = 3, neighbor_hops: int = 3) -> str:
    node_texts = []
    node_lookup = []

    for node, data in G.nodes(data=True):
        description = data.get("description", "")
        full_text = f"{node} ({data.get('type')}): {description}"
        node_texts.append(full_text)
        node_lookup.append((node, data))

    query_embedding = EMBEDDING_MODEL.encode(query, convert_to_tensor=True)
    node_embeddings = EMBEDDING_MODEL.encode(node_texts, convert_to_tensor=True)

    similarities = util.cos_sim(query_embedding, node_embeddings)[0]
    top_results = similarities.topk(k=top_k)

    facts = []

    for score, idx in zip(top_results.values, top_results.indices):
        node, data = node_lookup[int(idx)]
        desc = data.get("description", "")
        facts.append(f"{node} ({data.get('type')}): {desc} [Score: {score:.3f}]")

        # 1-hop outgoing
        for neighbor in G.successors(node):
            edge_data = G.get_edge_data(node, neighbor)
            neighbor_data = G.nodes[neighbor]
            facts.append(f"{node} → {neighbor} ({neighbor_data.get('type')}): {G.nodes[neighbor].get('description')} [{edge_data.get('description')}, strength={edge_data.get('weight')}]")

        # 1-hop incoming
        for neighbor in G.predecessors(node):
            edge_data = G.get_edge_data(neighbor, node)
            neighbor_data = G.nodes[neighbor]
            facts.append(f"{neighbor} → {node} ({neighbor_data.get('type')}): {neighbor_data.get('description')} [{edge_data.get('description')}, strength={edge_data.get('weight')}]")

    return facts



# Graphbasierte/ Fließende Antwort generieren 
def generate_natural_language_answer_from_graph(G: nx.DiGraph, user_question: str) -> str:
    facts = kwowledgegraph_query_search(G, user_question, top_k=3, neighbor_hops=3)

    if not facts:
        return "Ich konnte keine passenden Methoden im Graphen finden."

    facts_str = "\n".join(facts)

    prompt = f"""
    Du bist ein Lean Production Experte. Jemand hat folgende Frage gestellt:

    Frage: {user_question}

    Basierend **ausschließlich** auf den folgenden Auszügen aus einem Wissensgraphen, beantworte die Frage:

    {facts_str}

    - Nutze nur die bereitgestellten Informationen.
    - Füge kein zusätzliches Wissen hinzu.
    - Keine Definitionen, wenn sie nicht in den Fakten stehen.
    - Antworte in natürlichem, verständlichem Deutsch.
    - Antworte im Stil eines Tutors
    - Füge ein kurzes Beispiel aus den Fakten hinzu
    - Halte die Antwort kompakt und informativ.
    """

    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt.encode("utf-8"),
        capture_output=True
    )

    if result.returncode != 0:
        return "Fehler beim Generieren der Antwort."

    return result.stdout.decode().strip()

# Cli Conversation 
def start_cli_conversation(G: nx.DiGraph):
    print("🧠 Willkommen im Graph-basierten QA-System!")
    print("❓ Stelle eine Frage (oder 'exit' zum Beenden):")

    while True:
        user_input = input("\n💬 Du: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Auf Wiedersehen!")
            break

        answer = generate_natural_language_answer_from_graph(G, user_input)

        print("\n🤖 Antwort in natürlicher Sprache:\n")
        print(answer)

# Visualisierung - optimal 
def visualize_graph(G: nx.DiGraph, output_path="graph.jpg"):

    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(14, 10))

    node_labels = {node: f"{node}\n({G.nodes[node].get('type', 'N/A')})" for node in G.nodes}
    edge_labels = {(u, v): G.edges[u, v]['description'] for u, v in G.edges}

    nx.draw(G, pos, with_labels=True, labels=node_labels, node_color='skyblue', node_size=3000, font_size=8, font_weight='bold', edge_color='gray')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, label_pos=0.5)

    plt.title("Knowledge Graph from PDF", fontsize=15)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Graph saved to {output_path}")



if __name__ == "__main__":
    pdf_path = "Waste_Reduction.pdf"
    df = extract_text_from_pdf(pdf_path)

    chunk_df = chunk_text(df, chunk_size=500, overlap=50)

    print(" First few chunks:")
    print(chunk_df.head())
    print(f"\n Total chunks created: {len(chunk_df)}")

    CACHE_FILE = "graph_extraction_results.json" 
    results = extract_with_cache(chunk_df, CACHE_FILE)

    with open ("graph_extraction_results.json") as f:
        results = json.load(f)

    G = build_graph_from_extracted_data(results)

    print("📊 All nodes in graph:")
    for n, d in G.nodes(data=True):
        print(f"- {n} ({d.get('type')}): {d.get('description')}")
    visualize_graph(G, output_path="knowledge_graph.jpg")
    start_cli_conversation(G)




