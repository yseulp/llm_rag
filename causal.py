import spacy
import networkx as nx
import matplotlib.pyplot as plt

# load spacy language model
nlp = spacy.load("en_core_web_sm")

# example causal sentences 
text = """
It rains, so the ground gets wet.  
She studies hard, so she passes the test.  
The power went out because of the storm.  
He ate too much and then got sick.  
The sun sets, and then it gets dark.  
If you water the plant, it grows.  
"""

# Keyword patterns for detecting causal relationships
cause_effect_keywords = [
    ("because", "→"),
    ("due to", "→"),
    ("results in", "→"),
    ("causes", "→"),
    ("if", "→"),
    ("when", "→"),
    ("so", "→"),
]

# Create a directed graph
G = nx.DiGraph()

# Process each sentence line by line
for sent in text.strip().split('\n'):
    lower_sent = sent.lower().replace(',', '')
    matched = False

    for kw, arrow in cause_effect_keywords:
        if kw in lower_sent:
            parts = lower_sent.split(kw)
            if len(parts) == 2:
                cause = parts[0].strip().capitalize()
                effect = parts[1].strip().capitalize()
                G.add_node(cause)
                G.add_node(effect)
                G.add_edge(cause, effect, label=kw)
                matched = True
                break

    if not matched:
        print(f"⚠️ No causal keyword found: {sent}")


# Visualize the graph
pos = nx.kamada_kawai_layout(G)
plt.figure(figsize=(12, 8))  # Bigger figure

nx.draw(
    G, pos,
    with_labels=True,
    node_color='lightblue',
    node_size=3000,
    font_size=12,
    font_weight='bold',
    edgecolors='black',
    arrows=True
)

edge_labels = nx.get_edge_attributes(G, 'label')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10)
nx.draw_networkx_edges(G, pos, width=2, edge_color='gray', arrows=True)

plt.title("Causal Graph", fontsize=16)
plt.savefig("causal_graph.png")

