#!/usr/bin/env python3
"""
Quick plotting script for existing embeddings
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import os
import argparse

def load_embeddings(filename):
    """Load embeddings from JSON file"""
    with open(filename, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    embeddings = []
    texts = []
    
    for tweet_data in data['tweet_embeddings']:
        embeddings.append(tweet_data['embedding'])
        texts.append(tweet_data['text'])
    
    return np.array(embeddings), texts, data['metadata']

def plot_embeddings(embeddings, texts, metadata, n_clusters=5):
    """Create comprehensive plots"""
    print(f"Plotting {len(texts)} tweets...")
    print(f"Model: {metadata.get('model_name', 'Unknown')}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    
    # 1. Basic PCA plot
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Basic scatter
    plt.subplot(1, 3, 1)
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
               alpha=0.6, s=50, c='blue', edgecolors='black', linewidth=0.5)
    plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%})')
    plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.title('Tweet Embeddings (PCA)')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Clustered
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(embeddings)
    
    plt.subplot(1, 3, 2)
    colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
    
    for i in range(n_clusters):
        mask = cluster_labels == i
        plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                   c=[colors[i]], label=f'C{i}', alpha=0.7, s=50)
    
    # Plot cluster centers
    centers_2d = pca.transform(kmeans.cluster_centers_)
    plt.scatter(centers_2d[:, 0], centers_2d[:, 1], 
               c='red', marker='x', s=200, linewidths=3)
    
    plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%})')
    plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.title(f'Clustered ({n_clusters} groups)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Embedding norms
    plt.subplot(1, 3, 3)
    norms = np.linalg.norm(embeddings, axis=1)
    plt.hist(norms, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('Embedding Norm')
    plt.ylabel('Count')
    plt.title('Embedding Magnitudes')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print cluster analysis
    print(f"\nCluster Analysis ({n_clusters} clusters):")
    for i in range(n_clusters):
        cluster_tweets = [texts[j] for j in range(len(texts)) if cluster_labels[j] == i]
        print(f"\nCluster {i} ({len(cluster_tweets)} tweets):")
        for j, tweet in enumerate(cluster_tweets[:2]):  # Show first 2 tweets
            print(f"  - {tweet[:60]}...")

def parse_arguments():
    parser = argparse.ArgumentParser(description="Quick plotting for tweet embeddings")
    parser.add_argument('--file', '-f', type=str, help='Embedding file to plot (e.g., hashtag_embeddings.json)')
    parser.add_argument('--clusters', '-c', type=int, default=5, help='Number of clusters (default: 5)')
    return parser.parse_args()

def main():
    args = parse_arguments()
    
    if args.file:
        # Use specified file
        if not os.path.exists(args.file):
            print(f"File not found: {args.file}")
            return
        filename = args.file
    else:
        # Find embedding files automatically
        embedding_files = [f for f in os.listdir('.') if '_embeddings.json' in f]
        
        if not embedding_files:
            print("No embedding files found!")
            print("Usage: python quick_plot.py --file your_embeddings.json")
            print("Or run: python simple_embeddings.py --file your_tweets.json")
            return
        
        if len(embedding_files) > 1:
            print("Multiple embedding files found:")
            for i, f in enumerate(embedding_files):
                print(f"  {i+1}. {f}")
            print(f"\nUsing: {embedding_files[0]}")
            print("Specify with: python quick_plot.py --file filename.json")
        
        filename = embedding_files[0]
    
    print(f"Loading: {filename}")
    
    try:
        # Load and plot
        embeddings, texts, metadata = load_embeddings(filename)
        plot_embeddings(embeddings, texts, metadata, n_clusters=args.clusters)
        
        print(f"\nStatistics:")
        print(f"- Total tweets: {len(texts)}")
        print(f"- Embedding dimension: {embeddings.shape[1]}")
        print(f"- Average norm: {np.mean(np.linalg.norm(embeddings, axis=1)):.3f}")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the file contains tweet embeddings in the expected format.")

if __name__ == "__main__":
    main()