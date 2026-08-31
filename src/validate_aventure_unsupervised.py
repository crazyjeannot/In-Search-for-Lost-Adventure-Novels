"""
=============================================================================
VALIDATION NON SUPERVISÉE DES ROMANS D'AVENTURES
=============================================================================
Protocole expérimental pour vérifier la cohérence des 1771 romans d'aventures
identifiés par le classifieur supervisé, en utilisant les mean embeddings.

Auteur: [Jean Barré]
Date: 2025
=============================================================================
"""

import os
import glob
import json
import random
import pickle
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity

import networkx as nx
import igraph as ig
import leidenalg

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """Configuration du protocole expérimental."""
    
    # Chemins des fichiers
    AVENTURE_LABELS_PATH = "results/corpus_aventure_final_1771.csv"
    EMBEDDINGS_DIR = "EMBEDDINGS_OUTPUT/"
    METADATA_PATH = "corpus_metadata.csv"  # Ajuster selon votre fichier
    OUTPUT_DIR = "results/validation_unsupervised/"
    
    # Paramètres expérimentaux
    K_VALUES = [3, 5, 7, 10, 15, 20]  # Valeurs de k à tester
    K_DEFAULT = 5
    N_BOOTSTRAP = 10  # Nombre de répétitions bootstrap
    OUTLIER_PERCENTILE = 5  # Percentile pour identifier les outliers
    RANDOM_SEED = 42
    
    # Périodes temporelles pour l'analyse diachronique
    TIME_PERIODS = [
        (1850, 1880),
        (1880, 1910),
        (1910, 1940),
        (1940, 1970),
        (1970, 2000),
    ]


# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def load_embeddings_from_jsonl(file_path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Charge les embeddings depuis un fichier JSONL.
    
    Returns:
        embeddings: Array de shape (n_chunks, d)
        texts: Liste des textes des chunks
    """
    embeddings = []
    texts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            embeddings.append(record["embedding"])
            texts.append(record.get("text", ""))
    return np.array(embeddings), texts


def load_all_mean_embeddings(
    embeddings_dir: str,
    title_list: Optional[List[str]] = None,
    cache_path: Optional[str] = None
) -> Dict[str, np.ndarray]:
    """
    Charge tous les mean embeddings depuis le répertoire.
    
    Args:
        embeddings_dir: Répertoire contenant les fichiers JSONL
        title_list: Si fourni, ne charge que ces titres
        cache_path: Si fourni, utilise/sauvegarde le cache
    
    Returns:
        dict: title -> mean_embedding (np.array de shape (d,))
    """
    # Vérifier le cache
    if cache_path and os.path.exists(cache_path):
        print(f"Chargement du cache depuis {cache_path}...")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    
    mean_embeddings = {}
    file_list = glob.glob(os.path.join(embeddings_dir, "*.jsonl"))
    
    for file_path in tqdm(file_list, desc="Chargement des embeddings"):
        # Extraire le titre du nom de fichier
        title = os.path.basename(file_path).replace("_embeddings.jsonl", "")
        
        # Filtrer si title_list fourni
        if title_list is not None and title not in title_list:
            continue
        
        try:
            embeddings, _ = load_embeddings_from_jsonl(file_path)
            if len(embeddings) > 0:
                mean_embeddings[title] = np.mean(embeddings, axis=0)
        except Exception as e:
            print(f"Erreur pour {title}: {e}")
    
    # Sauvegarder le cache
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(mean_embeddings, f)
        print(f"Cache sauvegardé dans {cache_path}")
    
    return mean_embeddings


def extract_year_from_title(title: str) -> Optional[int]:
    """Extrait l'année du titre (format: YYYY_Auteur_Titre)."""
    try:
        return int(title.split('_')[0])
    except (ValueError, IndexError):
        return None


# =============================================================================
# CONSTRUCTION DE GRAPHES
# =============================================================================

def graph_cosine_clustering_knn(
    embeddings: np.ndarray,
    k: int = 5,
    return_similarity_matrix: bool = True
) -> Tuple[nx.Graph, Optional[np.ndarray]]:
    """
    Construit un graphe k-NN pondéré par similarité cosinus.
    
    Args:
        embeddings: Array de shape (n_nodes, d)
        k: Nombre de plus proches voisins
        return_similarity_matrix: Si True, retourne aussi la matrice de similarité
    
    Returns:
        G: Graphe NetworkX
        sim_matrix: Matrice de similarité (ou None)
    """
    # Normaliser les embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized_embeddings = embeddings / (norms + 1e-10)
    
    # Calculer la matrice de similarité
    sim_matrix = cosine_similarity(normalized_embeddings)
    
    num_nodes = embeddings.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    
    # Pour chaque nœud, connecter aux k plus proches voisins
    for i in range(num_nodes):
        sims = sim_matrix[i].copy()
        sims[i] = -1  # Exclure soi-même
        top_k_indices = np.argsort(sims)[-k:]
        
        for j in top_k_indices:
            weight = sim_matrix[i, j]
            if G.has_edge(i, j):
                G[i][j]['weight'] += weight
            else:
                G.add_edge(i, j, weight=weight)
    
    if return_similarity_matrix:
        return G, sim_matrix
    return G, None


def compute_leiden_partition(G: nx.Graph) -> Dict[int, int]:
    """
    Applique l'algorithme Leiden pour la détection de communautés.
    
    Returns:
        dict: node_id -> community_id
    """
    # Convertir en igraph
    ig_graph = ig.Graph.from_networkx(G)
    
    # Récupérer les poids
    if 'weight' in ig_graph.es.attributes():
        weights = ig_graph.es['weight']
    else:
        weights = None
    
    # Appliquer Leiden
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.ModularityVertexPartition,
        weights=weights
    )
    
    # Convertir en dict
    node_to_community = {}
    for comm_id, community in enumerate(partition):
        for node in community:
            node_to_community[node] = comm_id
    
    return node_to_community


def compute_modularity(G: nx.Graph, partition: Dict[int, int]) -> float:
    """Calcule la modularité d'une partition."""
    communities = {}
    for node, comm in partition.items():
        communities.setdefault(comm, set()).add(node)
    community_list = list(communities.values())
    return nx.community.modularity(G, community_list)


# =============================================================================
# MÉTRIQUES D'ÉVALUATION
# =============================================================================

def compute_homophily(G: nx.Graph, labels: Dict[int, str]) -> float:
    """
    Calcule l'homophilie du graphe.
    
    L'homophilie est la proportion d'arêtes connectant des nœuds de même classe.
    - homophilie > 0.5 : les classes sont séparées
    - homophilie ≈ 0.5 : les classes sont mélangées
    """
    same_class_edges = 0
    total_edges = 0
    
    for u, v in G.edges():
        total_edges += 1
        if labels.get(u) == labels.get(v):
            same_class_edges += 1
    
    return same_class_edges / total_edges if total_edges > 0 else 0.0


def compute_similarity_stats(
    sim_matrix: np.ndarray,
    idx_group1: List[int],
    idx_group2: Optional[List[int]] = None
) -> Dict[str, float]:
    """
    Calcule les statistiques de similarité pour un ou deux groupes.
    
    Args:
        sim_matrix: Matrice de similarité complète
        idx_group1: Indices du premier groupe
        idx_group2: Indices du second groupe (si None, intra-groupe1)
    
    Returns:
        dict avec mean, std, median, min, max, q25, q75
    """
    if idx_group2 is None:
        # Intra-groupe : triangulaire supérieure
        sub_matrix = sim_matrix[np.ix_(idx_group1, idx_group1)]
        n = len(idx_group1)
        values = sub_matrix[np.triu_indices(n, k=1)]
    else:
        # Inter-groupe : toutes les paires
        sub_matrix = sim_matrix[np.ix_(idx_group1, idx_group2)]
        values = sub_matrix.flatten()
    
    return {
        'mean': np.mean(values),
        'std': np.std(values),
        'median': np.median(values),
        'min': np.min(values),
        'max': np.max(values),
        'q25': np.percentile(values, 25),
        'q75': np.percentile(values, 75),
    }


def identify_outliers(
    sim_matrix: np.ndarray,
    titles: List[str],
    percentile: float = 5
) -> List[Tuple[str, float]]:
    """
    Identifie les romans les plus éloignés du reste du groupe.
    
    Returns:
        Liste de (titre, similarité_moyenne) triée par similarité croissante
    """
    # Similarité moyenne de chaque roman avec les autres
    mean_sims = []
    n = len(titles)
    
    for i in range(n):
        # Exclure la diagonale (similarité avec soi-même)
        sims = np.concatenate([sim_matrix[i, :i], sim_matrix[i, i+1:]])
        mean_sims.append(np.mean(sims))
    
    mean_sims = np.array(mean_sims)
    threshold = np.percentile(mean_sims, percentile)
    
    outliers = []
    for i, (title, sim) in enumerate(zip(titles, mean_sims)):
        if sim <= threshold:
            outliers.append((title, sim))
    
    return sorted(outliers, key=lambda x: x[1])


def identify_infiltrated(
    G: nx.Graph,
    labels: Dict[int, str],
    titles: List[str],
    target_label: str = 'aventure',
    threshold: float = 0.8
) -> List[Tuple[str, float]]:
    """
    Identifie les romans "random" dont la majorité des voisins sont des "aventure".
    
    Ce sont potentiellement des faux négatifs du classifieur supervisé.
    """
    infiltrated = []
    
    for node in G.nodes():
        if labels.get(node) == target_label:
            continue  # On cherche les random infiltrés
        
        neighbors = list(G.neighbors(node))
        if len(neighbors) == 0:
            continue
        
        # Proportion de voisins "aventure"
        aventure_neighbors = sum(1 for n in neighbors if labels.get(n) == target_label)
        prop = aventure_neighbors / len(neighbors)
        
        if prop >= threshold:
            infiltrated.append((titles[node], prop))
    
    return sorted(infiltrated, key=lambda x: -x[1])


# =============================================================================
# VISUALISATIONS
# =============================================================================

def visualize_graph_plotly(
    G: nx.Graph,
    titles: List[str],
    labels: Dict[int, str],
    partition: Optional[Dict[int, int]] = None,
    title: str = "Graphe de similarité",
    output_path: Optional[str] = None,
    color_by: str = 'label'  # 'label' ou 'partition'
) -> go.Figure:
    """
    Crée une visualisation interactive du graphe avec Plotly.
    """
    # Layout
    pos = nx.spring_layout(G, seed=42, k=1/np.sqrt(len(G.nodes())))
    
    # Edges
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.3, color='#888'),
        hoverinfo='none',
        mode='lines',
        name='Edges'
    )
    
    # Nodes
    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]
    
    if color_by == 'label':
        # Couleurs par label (aventure vs random)
        color_map = {'aventure': 'orange', 'random': 'green'}
        node_colors = [color_map.get(labels.get(node, 'unknown'), 'gray') for node in G.nodes()]
    else:
        # Couleurs par partition Leiden
        if partition:
            n_communities = len(set(partition.values()))
            colors = plt.cm.tab20(np.linspace(0, 1, n_communities))
            node_colors = [f'rgb({int(colors[partition.get(node, 0)][0]*255)},{int(colors[partition.get(node, 0)][1]*255)},{int(colors[partition.get(node, 0)][2]*255)})' for node in G.nodes()]
        else:
            node_colors = ['blue'] * len(G.nodes())
    
    # Hover text
    node_text = []
    for node in G.nodes():
        t = titles[node] if node < len(titles) else f"Node {node}"
        label = labels.get(node, 'unknown')
        comm = partition.get(node, -1) if partition else -1
        degree = G.degree(node)
        node_text.append(f"Titre: {t}<br>Label: {label}<br>Communauté: {comm}<br>Degré: {degree}")
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        text=node_text,
        marker=dict(
            color=node_colors,
            size=8,
            line=dict(width=0.5, color='white')
        ),
        name='Nodes'
    )
    
    # Figure
    fig = go.Figure(data=[edge_trace, node_trace])
    
    # Legend traces
    if color_by == 'label':
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(color='orange', size=10),
            name='Aventure'
        ))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(color='green', size=10),
            name='Random'
        ))
    
    fig.update_layout(
        title=title,
        showlegend=True,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=1200,
        height=900
    )
    
    if output_path:
        pio.write_html(fig, output_path.replace('.png', '.html'))
        pio.write_image(fig, output_path, format='png', scale=2)
        print(f"Visualisation sauvegardée: {output_path}")
    
    return fig


def plot_similarity_distributions(
    sim_intra_aventure: np.ndarray,
    sim_intra_random: np.ndarray,
    sim_inter: np.ndarray,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Trace les distributions des similarités.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Histogrammes
    ax.hist(sim_intra_aventure, bins=50, alpha=0.6, label='Intra-Aventure', color='orange', density=True)
    ax.hist(sim_intra_random, bins=50, alpha=0.6, label='Intra-Random', color='green', density=True)
    ax.hist(sim_inter, bins=50, alpha=0.6, label='Inter (Aventure-Random)', color='purple', density=True)
    
    # Moyennes
    ax.axvline(np.mean(sim_intra_aventure), color='orange', linestyle='--', linewidth=2, label=f'Mean Intra-Av: {np.mean(sim_intra_aventure):.3f}')
    ax.axvline(np.mean(sim_intra_random), color='green', linestyle='--', linewidth=2, label=f'Mean Intra-Rd: {np.mean(sim_intra_random):.3f}')
    ax.axvline(np.mean(sim_inter), color='purple', linestyle='--', linewidth=2, label=f'Mean Inter: {np.mean(sim_inter):.3f}')
    
    ax.set_xlabel('Similarité Cosinus', fontsize=12)
    ax.set_ylabel('Densité', fontsize=12)
    ax.set_title('Distribution des Similarités : Aventure vs Random', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Distribution sauvegardée: {output_path}")
    
    return fig


def plot_k_sensitivity(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Trace la sensibilité au paramètre k.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Homophilie vs k
    axes[0].plot(results_df['k'], results_df['homophily'], 'o-', color='blue', linewidth=2, markersize=8)
    axes[0].axhline(0.5, color='red', linestyle='--', label='Baseline (random)')
    axes[0].set_xlabel('k (nombre de voisins)', fontsize=12)
    axes[0].set_ylabel('Homophilie', fontsize=12)
    axes[0].set_title('Homophilie en fonction de k', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Modularité vs k
    axes[1].plot(results_df['k'], results_df['modularity'], 's-', color='green', linewidth=2, markersize=8)
    axes[1].set_xlabel('k (nombre de voisins)', fontsize=12)
    axes[1].set_ylabel('Modularité', fontsize=12)
    axes[1].set_title('Modularité Leiden en fonction de k', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Sensibilité k sauvegardée: {output_path}")
    
    return fig


def plot_temporal_analysis(
    temporal_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> plt.Figure:
    """
    Trace l'analyse temporelle.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Similarité moyenne par période
    periods = temporal_df['period'].astype(str)
    axes[0].bar(periods, temporal_df['mean_similarity'], color='orange', alpha=0.7)
    axes[0].set_xlabel('Période', fontsize=12)
    axes[0].set_ylabel('Similarité moyenne intra-période', fontsize=12)
    axes[0].set_title('Cohérence du genre par période', fontsize=14)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Nombre de romans par période
    axes[1].bar(periods, temporal_df['n_novels'], color='steelblue', alpha=0.7)
    axes[1].set_xlabel('Période', fontsize=12)
    axes[1].set_ylabel('Nombre de romans', fontsize=12)
    axes[1].set_title('Distribution temporelle des romans d\'aventures', fontsize=14)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Analyse temporelle sauvegardée: {output_path}")
    
    return fig


# =============================================================================
# PHASES EXPÉRIMENTALES
# =============================================================================

class AventureValidator:
    """
    Classe principale pour la validation non supervisée des romans d'aventures.
    """
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.results = {}
        
        # Créer le répertoire de sortie
        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
        
        # Données (seront chargées par load_data)
        self.aventure_titles = None
        self.random_titles = None
        self.all_embeddings = None
        self.embeddings_aventure = None
        self.embeddings_random = None
        self.embeddings_all = None
        self.titles_all = None
        self.labels = None
        self.labels_dict = None
    
    def load_data(self):
        """Phase 0 : Chargement des données."""
        print("\n" + "="*80)
        print("PHASE 0 : CHARGEMENT DES DONNÉES")
        print("="*80)
        
        # Charger les labels aventure
        print(f"\nChargement des labels depuis {self.config.AVENTURE_LABELS_PATH}...")
        df_label = pd.read_csv(self.config.AVENTURE_LABELS_PATH, index_col=0)
        self.aventure_titles = df_label.index.tolist()
        print(f"  → {len(self.aventure_titles)} romans d'aventures")
        
        # Charger tous les embeddings
        print(f"\nChargement des embeddings depuis {self.config.EMBEDDINGS_DIR}...")
        cache_path = os.path.join(self.config.OUTPUT_DIR, "mean_embeddings_cache.pkl")
        self.all_embeddings = load_all_mean_embeddings(
            self.config.EMBEDDINGS_DIR,
            cache_path=cache_path
        )
        print(f"  → {len(self.all_embeddings)} romans avec embeddings")
        
        # Filtrer les aventures disponibles
        self.aventure_titles = [t for t in self.aventure_titles if t in self.all_embeddings]
        print(f"  → {len(self.aventure_titles)} romans d'aventures avec embeddings")
        
        # Sélectionner les romans random
        non_aventure_titles = [t for t in self.all_embeddings.keys() if t not in self.aventure_titles]
        random.seed(self.config.RANDOM_SEED)
        n_random = len(self.aventure_titles)
        self.random_titles = random.sample(non_aventure_titles, min(n_random, len(non_aventure_titles)))
        print(f"  → {len(self.random_titles)} romans random sélectionnés")
        
        # Construire les matrices d'embeddings
        self.embeddings_aventure = np.array([self.all_embeddings[t] for t in self.aventure_titles])
        self.embeddings_random = np.array([self.all_embeddings[t] for t in self.random_titles])
        self.embeddings_all = np.vstack([self.embeddings_aventure, self.embeddings_random])
        
        self.titles_all = self.aventure_titles + self.random_titles
        self.labels = ['aventure'] * len(self.aventure_titles) + ['random'] * len(self.random_titles)
        self.labels_dict = {i: label for i, label in enumerate(self.labels)}
        
        print(f"\n  Dimensions finales:")
        print(f"    - embeddings_aventure: {self.embeddings_aventure.shape}")
        print(f"    - embeddings_random: {self.embeddings_random.shape}")
        print(f"    - embeddings_all: {self.embeddings_all.shape}")
        
        self.results['phase0'] = {
            'n_aventure': len(self.aventure_titles),
            'n_random': len(self.random_titles),
            'embedding_dim': self.embeddings_aventure.shape[1]
        }
    
    def phase1_internal_coherence(self):
        """Phase 1 : Analyse de cohérence interne (aventure seul)."""
        print("\n" + "="*80)
        print("PHASE 1 : ANALYSE DE COHÉRENCE INTERNE")
        print("="*80)
        
        results = {}
        
        # 1.1 Matrice de similarité intra-aventure
        print("\n[1.1] Calcul de la matrice de similarité intra-aventure...")
        sim_aventure = cosine_similarity(self.embeddings_aventure)
        n = len(self.aventure_titles)
        sim_values = sim_aventure[np.triu_indices(n, k=1)]
        
        stats = {
            'mean': np.mean(sim_values),
            'std': np.std(sim_values),
            'median': np.median(sim_values),
            'min': np.min(sim_values),
            'max': np.max(sim_values),
            'q25': np.percentile(sim_values, 25),
            'q75': np.percentile(sim_values, 75),
        }
        results['similarity_stats'] = stats
        
        print(f"\n  Statistiques de similarité intra-aventure:")
        print(f"    Mean:   {stats['mean']:.4f}")
        print(f"    Std:    {stats['std']:.4f}")
        print(f"    Median: {stats['median']:.4f}")
        print(f"    [Q25, Q75]: [{stats['q25']:.4f}, {stats['q75']:.4f}]")
        print(f"    [Min, Max]: [{stats['min']:.4f}, {stats['max']:.4f}]")
        
        # 1.2 Graphe k-NN et clustering Leiden
        print(f"\n[1.2] Construction du graphe k-NN (k={self.config.K_DEFAULT})...")
        G_aventure, _ = graph_cosine_clustering_knn(
            self.embeddings_aventure, 
            k=self.config.K_DEFAULT,
            return_similarity_matrix=False
        )
        
        # Ajouter les titres aux nœuds
        for i, title in enumerate(self.aventure_titles):
            G_aventure.nodes[i]['title'] = title
        
        print("  Application de Leiden...")
        partition_aventure = compute_leiden_partition(G_aventure)
        n_communities = len(set(partition_aventure.values()))
        modularity = compute_modularity(G_aventure, partition_aventure)
        
        results['leiden'] = {
            'n_communities': n_communities,
            'modularity': modularity,
            'community_sizes': dict(pd.Series(list(partition_aventure.values())).value_counts())
        }
        
        print(f"\n  Résultats Leiden (aventure seul):")
        print(f"    Nombre de communautés: {n_communities}")
        print(f"    Modularité: {modularity:.4f}")
        print(f"    Tailles des communautés: {results['leiden']['community_sizes']}")
        
        # Visualisation
        print("\n  Génération de la visualisation...")
        output_path = os.path.join(self.config.OUTPUT_DIR, "phase1_aventure_only.png")
        visualize_graph_plotly(
            G_aventure,
            self.aventure_titles,
            {i: 'aventure' for i in range(len(self.aventure_titles))},
            partition_aventure,
            title=f"Graphe des romans d'aventures (k={self.config.K_DEFAULT}, {n_communities} communautés)",
            output_path=output_path,
            color_by='partition'
        )
        
        self.results['phase1'] = results
        self.sim_aventure = sim_aventure
        self.partition_aventure = partition_aventure
        
        return results
    
    def phase2_comparative_analysis(self):
        """Phase 2 : Analyse comparative (aventure vs random)."""
        print("\n" + "="*80)
        print("PHASE 2 : ANALYSE COMPARATIVE (AVENTURE VS RANDOM)")
        print("="*80)
        
        results = {}
        
        # 2.1 Graphe mixte
        print(f"\n[2.1] Construction du graphe mixte ({len(self.titles_all)} romans)...")
        G_all, sim_all = graph_cosine_clustering_knn(
            self.embeddings_all,
            k=self.config.K_DEFAULT,
            return_similarity_matrix=True
        )
        
        # Ajouter métadonnées aux nœuds
        for i, title in enumerate(self.titles_all):
            G_all.nodes[i]['title'] = title
            G_all.nodes[i]['label'] = self.labels[i]
        
        # 2.2 Homophilie
        print("\n[2.2] Calcul de l'homophilie...")
        homophily = compute_homophily(G_all, self.labels_dict)
        results['homophily'] = homophily
        print(f"    Homophilie: {homophily:.4f}")
        print(f"    (>0.5 = séparation, ≈0.5 = mélange)")
        
        # 2.3 Similarités intra/inter
        print("\n[2.3] Calcul des similarités intra/inter classes...")
        n_av = len(self.aventure_titles)
        n_rd = len(self.random_titles)
        
        # Intra-aventure
        sim_intra_av = sim_all[:n_av, :n_av][np.triu_indices(n_av, k=1)]
        # Intra-random
        sim_intra_rd = sim_all[n_av:, n_av:][np.triu_indices(n_rd, k=1)]
        # Inter
        sim_inter = sim_all[:n_av, n_av:].flatten()
        
        results['similarities'] = {
            'intra_aventure': {
                'mean': np.mean(sim_intra_av),
                'std': np.std(sim_intra_av)
            },
            'intra_random': {
                'mean': np.mean(sim_intra_rd),
                'std': np.std(sim_intra_rd)
            },
            'inter': {
                'mean': np.mean(sim_inter),
                'std': np.std(sim_inter)
            }
        }
        
        print(f"\n    Similarité intra-aventure: {results['similarities']['intra_aventure']['mean']:.4f} (±{results['similarities']['intra_aventure']['std']:.4f})")
        print(f"    Similarité intra-random:   {results['similarities']['intra_random']['mean']:.4f} (±{results['similarities']['intra_random']['std']:.4f})")
        print(f"    Similarité inter:          {results['similarities']['inter']['mean']:.4f} (±{results['similarities']['inter']['std']:.4f})")
        
        # Ratio de séparabilité
        ratio = results['similarities']['inter']['mean'] / results['similarities']['intra_aventure']['mean']
        results['separability_ratio'] = ratio
        print(f"\n    Ratio inter/intra-aventure: {ratio:.4f}")
        print(f"    (<1 = bonne séparation)")
        
        # 2.4 Leiden sur graphe mixte
        print("\n[2.4] Clustering Leiden sur graphe mixte...")
        partition_all = compute_leiden_partition(G_all)
        n_communities_all = len(set(partition_all.values()))
        modularity_all = compute_modularity(G_all, partition_all)
        
        results['leiden_mixed'] = {
            'n_communities': n_communities_all,
            'modularity': modularity_all
        }
        print(f"    Nombre de communautés: {n_communities_all}")
        print(f"    Modularité: {modularity_all:.4f}")
        
        # Analyser la composition des communautés
        community_composition = {}
        for node, comm in partition_all.items():
            label = self.labels[node]
            community_composition.setdefault(comm, {'aventure': 0, 'random': 0})
            community_composition[comm][label] += 1
        
        # Pureté des communautés
        purities = []
        for comm, counts in community_composition.items():
            total = counts['aventure'] + counts['random']
            purity = max(counts['aventure'], counts['random']) / total
            purities.append(purity)
        
        results['leiden_mixed']['mean_purity'] = np.mean(purities)
        print(f"    Pureté moyenne des communautés: {np.mean(purities):.4f}")
        
        # Visualisations
        print("\n  Génération des visualisations...")
        
        # Graphe coloré par label
        output_path = os.path.join(self.config.OUTPUT_DIR, "phase2_mixed_by_label.png")
        visualize_graph_plotly(
            G_all,
            self.titles_all,
            self.labels_dict,
            partition_all,
            title=f"Graphe mixte (Aventure vs Random, homophilie={homophily:.3f})",
            output_path=output_path,
            color_by='label'
        )
        
        # Graphe coloré par communauté
        output_path = os.path.join(self.config.OUTPUT_DIR, "phase2_mixed_by_community.png")
        visualize_graph_plotly(
            G_all,
            self.titles_all,
            self.labels_dict,
            partition_all,
            title=f"Graphe mixte coloré par communauté Leiden ({n_communities_all} communautés)",
            output_path=output_path,
            color_by='partition'
        )
        
        # Distribution des similarités
        output_path = os.path.join(self.config.OUTPUT_DIR, "phase2_similarity_distributions.png")
        plot_similarity_distributions(
            sim_intra_av,
            sim_intra_rd,
            sim_inter,
            output_path=output_path
        )
        
        self.results['phase2'] = results
        self.G_all = G_all
        self.sim_all = sim_all
        self.partition_all = partition_all
        
        return results
    
    def phase3_robustness(self):
        """Phase 3 : Tests de robustesse."""
        print("\n" + "="*80)
        print("PHASE 3 : TESTS DE ROBUSTESSE")
        print("="*80)
        
        results = {}
        
        # 3.1 Bootstrap : stabilité avec différents échantillons random
        print(f"\n[3.1] Bootstrap ({self.config.N_BOOTSTRAP} itérations)...")
        bootstrap_homophilies = []
        non_aventure_all = [t for t in self.all_embeddings.keys() if t not in self.aventure_titles]
        
        for i in tqdm(range(self.config.N_BOOTSTRAP), desc="Bootstrap"):
            # Nouveau sample random
            random_sample = random.sample(non_aventure_all, len(self.aventure_titles))
            emb_random = np.array([self.all_embeddings[t] for t in random_sample])
            emb_all = np.vstack([self.embeddings_aventure, emb_random])
            
            # Graphe
            G, _ = graph_cosine_clustering_knn(emb_all, k=self.config.K_DEFAULT, return_similarity_matrix=False)
            
            # Homophilie
            labels_dict = {i: 'aventure' if i < len(self.aventure_titles) else 'random' 
                          for i in range(len(emb_all))}
            h = compute_homophily(G, labels_dict)
            bootstrap_homophilies.append(h)
        
        results['bootstrap'] = {
            'homophilies': bootstrap_homophilies,
            'mean': np.mean(bootstrap_homophilies),
            'std': np.std(bootstrap_homophilies),
            'ci_95': (np.percentile(bootstrap_homophilies, 2.5), np.percentile(bootstrap_homophilies, 97.5))
        }
        
        print(f"\n    Homophilie moyenne: {results['bootstrap']['mean']:.4f} (±{results['bootstrap']['std']:.4f})")
        print(f"    IC 95%: [{results['bootstrap']['ci_95'][0]:.4f}, {results['bootstrap']['ci_95'][1]:.4f}]")
        
        # 3.2 Sensibilité au k
        print(f"\n[3.2] Sensibilité au paramètre k...")
        k_results = []
        
        for k in tqdm(self.config.K_VALUES, desc="Test k"):
            G, _ = graph_cosine_clustering_knn(self.embeddings_all, k=k, return_similarity_matrix=False)
            h = compute_homophily(G, self.labels_dict)
            partition = compute_leiden_partition(G)
            m = compute_modularity(G, partition)
            n_comm = len(set(partition.values()))
            
            k_results.append({
                'k': k,
                'homophily': h,
                'modularity': m,
                'n_communities': n_comm
            })
        
        results['k_sensitivity'] = pd.DataFrame(k_results)
        print(f"\n    Résultats:")
        print(results['k_sensitivity'].to_string(index=False))
        
        # Visualisation
        output_path = os.path.join(self.config.OUTPUT_DIR, "phase3_k_sensitivity.png")
        plot_k_sensitivity(results['k_sensitivity'], output_path=output_path)
        
        self.results['phase3'] = results
        
        return results
    
    def phase4_temporal(self):
        """Phase 4 : Analyse temporelle."""
        print("\n" + "="*80)
        print("PHASE 4 : ANALYSE TEMPORELLE")
        print("="*80)
        
        results = {}
        
        # Extraire les années
        years = [extract_year_from_title(t) for t in self.aventure_titles]
        valid_indices = [i for i, y in enumerate(years) if y is not None]
        
        print(f"\n  {len(valid_indices)}/{len(self.aventure_titles)} romans avec année valide")
        
        temporal_data = []
        
        for start, end in self.config.TIME_PERIODS:
            # Indices des romans dans cette période
            period_indices = [i for i in valid_indices if start <= years[i] < end]
            
            if len(period_indices) < 2:
                continue
            
            # Sous-matrice de similarité
            period_sim = self.sim_aventure[np.ix_(period_indices, period_indices)]
            n = len(period_indices)
            sim_values = period_sim[np.triu_indices(n, k=1)]
            
            temporal_data.append({
                'period': f"{start}-{end}",
                'start': start,
                'end': end,
                'n_novels': len(period_indices),
                'mean_similarity': np.mean(sim_values),
                'std_similarity': np.std(sim_values)
            })
            
            print(f"\n  Période {start}-{end}:")
            print(f"    Nb romans: {len(period_indices)}")
            print(f"    Similarité moyenne: {np.mean(sim_values):.4f} (±{np.std(sim_values):.4f})")
        
        results['temporal'] = pd.DataFrame(temporal_data)
        
        # Visualisation
        if len(temporal_data) > 0:
            output_path = os.path.join(self.config.OUTPUT_DIR, "phase4_temporal.png")
            plot_temporal_analysis(results['temporal'], output_path=output_path)
        
        self.results['phase4'] = results
        
        return results
    
    def phase5_outliers(self):
        """Phase 5 : Identification des outliers."""
        print("\n" + "="*80)
        print("PHASE 5 : IDENTIFICATION DES OUTLIERS")
        print("="*80)
        
        results = {}
        
        # 5.1 Romans aventure isolés
        print(f"\n[5.1] Identification des romans aventure isolés (bottom {self.config.OUTLIER_PERCENTILE}%)...")
        outliers_aventure = identify_outliers(
            self.sim_aventure,
            self.aventure_titles,
            percentile=self.config.OUTLIER_PERCENTILE
        )
        
        results['outliers_aventure'] = outliers_aventure
        print(f"\n    {len(outliers_aventure)} outliers identifiés:")
        for title, sim in outliers_aventure[:10]:
            print(f"      - {title}: sim_moy={sim:.4f}")
        
        # 5.2 Romans random "infiltrés"
        print(f"\n[5.2] Identification des romans random 'infiltrés' (>=80% voisins aventure)...")
        infiltrated = identify_infiltrated(
            self.G_all,
            self.labels_dict,
            self.titles_all,
            target_label='aventure',
            threshold=0.8
        )
        
        results['infiltrated_random'] = infiltrated
        print(f"\n    {len(infiltrated)} romans random infiltrés:")
        for title, prop in infiltrated[:10]:
            print(f"      - {title}: {prop*100:.1f}% voisins aventure")
        
        # Sauvegarder les listes
        outliers_df = pd.DataFrame(outliers_aventure, columns=['title', 'mean_similarity'])
        outliers_df.to_csv(os.path.join(self.config.OUTPUT_DIR, "phase5_outliers_aventure.csv"), index=False)
        
        infiltrated_df = pd.DataFrame(infiltrated, columns=['title', 'prop_aventure_neighbors'])
        infiltrated_df.to_csv(os.path.join(self.config.OUTPUT_DIR, "phase5_infiltrated_random.csv"), index=False)
        
        print(f"\n    Listes sauvegardées dans {self.config.OUTPUT_DIR}")
        
        self.results['phase5'] = results
        
        return results
    
    def generate_report(self):
        """Génère un rapport récapitulatif."""
        print("\n" + "="*80)
        print("GÉNÉRATION DU RAPPORT")
        print("="*80)
        
        report = []
        report.append("# RAPPORT DE VALIDATION NON SUPERVISÉE")
        report.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Phase 0
        report.append("## Phase 0 : Données")
        report.append(f"- Romans d'aventures: {self.results['phase0']['n_aventure']}")
        report.append(f"- Romans random: {self.results['phase0']['n_random']}")
        report.append(f"- Dimension embeddings: {self.results['phase0']['embedding_dim']}")
        report.append("")
        
        # Phase 1
        if 'phase1' in self.results:
            report.append("## Phase 1 : Cohérence interne")
            stats = self.results['phase1']['similarity_stats']
            report.append(f"- Similarité intra-aventure: {stats['mean']:.4f} (±{stats['std']:.4f})")
            report.append(f"- Communautés Leiden: {self.results['phase1']['leiden']['n_communities']}")
            report.append(f"- Modularité: {self.results['phase1']['leiden']['modularity']:.4f}")
            report.append("")
        
        # Phase 2
        if 'phase2' in self.results:
            report.append("## Phase 2 : Analyse comparative")
            report.append(f"- **Homophilie: {self.results['phase2']['homophily']:.4f}** (>0.5 = séparation)")
            sims = self.results['phase2']['similarities']
            report.append(f"- Sim intra-aventure: {sims['intra_aventure']['mean']:.4f}")
            report.append(f"- Sim intra-random: {sims['intra_random']['mean']:.4f}")
            report.append(f"- Sim inter: {sims['inter']['mean']:.4f}")
            report.append(f"- Ratio inter/intra: {self.results['phase2']['separability_ratio']:.4f}")
            report.append("")
        
        # Phase 3
        if 'phase3' in self.results:
            report.append("## Phase 3 : Robustesse")
            bootstrap = self.results['phase3']['bootstrap']
            report.append(f"- Homophilie bootstrap: {bootstrap['mean']:.4f} (±{bootstrap['std']:.4f})")
            report.append(f"- IC 95%: [{bootstrap['ci_95'][0]:.4f}, {bootstrap['ci_95'][1]:.4f}]")
            report.append("")
        
        # Phase 5
        if 'phase5' in self.results:
            report.append("## Phase 5 : Outliers")
            report.append(f"- Outliers aventure: {len(self.results['phase5']['outliers_aventure'])}")
            report.append(f"- Random infiltrés: {len(self.results['phase5']['infiltrated_random'])}")
            report.append("")
        
        # Conclusion
        report.append("## Conclusion")
        if 'phase2' in self.results:
            h = self.results['phase2']['homophily']
            if h > 0.7:
                report.append("✅ Les romans d'aventures forment un groupe **bien séparé** des romans random.")
            elif h > 0.55:
                report.append("⚠️ Les romans d'aventures montrent une **séparation modérée** des romans random.")
            else:
                report.append("❌ Les romans d'aventures ne sont **pas clairement séparés** des romans random.")
        
        report_text = "\n".join(report)
        
        # Sauvegarder
        report_path = os.path.join(self.config.OUTPUT_DIR, "rapport_validation.md")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\nRapport sauvegardé: {report_path}")
        
        # Sauvegarder les résultats complets en pickle
        results_path = os.path.join(self.config.OUTPUT_DIR, "all_results.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)
        print(f"Résultats sauvegardés: {results_path}")
    
    def run_all(self):
        """Exécute toutes les phases du protocole."""
        self.load_data()
        self.phase1_internal_coherence()
        self.phase2_comparative_analysis()
        self.phase3_robustness()
        self.phase4_temporal()
        self.phase5_outliers()
        self.generate_report()
        
        print("\n" + "="*80)
        print("PROTOCOLE TERMINÉ")
        print("="*80)
        print(f"\nTous les résultats sont dans: {self.config.OUTPUT_DIR}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Configuration personnalisée (ajuster selon vos chemins)
    config = Config()
    
    # Lancer le protocole complet
    validator = AventureValidator(config)
    validator.run_all()
