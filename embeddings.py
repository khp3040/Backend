#!/usr/bin/env python3
"""
Simple tweet embeddings using Sentence Transformers only
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import os
import re
import argparse
from typing import List, Dict

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Install sentence-transformers: pip install sentence-transformers")

class SimpleTweetEmbeddings:
    """Simple tweet embeddings using Sentence Transformers"""
    
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """Initialize with sentence transformer model"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers")
        
        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print("Model loaded successfully!")
    
    def preprocess_tweet(self, text: str) -> str:
        """Clean tweet text"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove user mentions
        text = re.sub(r'@\w+', '', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Remove special characters but keep hashtags and basic punctuation
        text = re.sub(r'[^\w\s#.,!?-]', '', text)
        return text.strip()
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts"""
        if not texts:
            return np.array([])
        
        # Preprocess texts
        processed_texts = [self.preprocess_tweet(text) for text in texts]
        
        # Generate embeddings
        embeddings = self.model.encode(processed_texts, convert_to_numpy=True)
        return embeddings
    
    def process_tweets_file(self, filename: str) -> Dict:
        """Process tweets from JSON file"""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File not found: {filename}")
        
        # Load tweets
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        tweets = data.get('tweets', [])
        if not tweets:
            print("No tweets found in file")
            return {}
        
        print(f"Processing {len(tweets)} tweets...")
        
        # Extract tweet texts
        tweet_texts = [tweet.get('text', '') for tweet in tweets]
        
        # Generate embeddings
        embeddings = self.get_embeddings(tweet_texts)
        
        # Create results
        results = {
            'metadata': {
                'model_name': self.model_name,
                'total_tweets': len(tweets),
                'embedding_dimension': embeddings.shape[1] if len(embeddings) > 0 else 0,
                'source_file': filename
            },
            'tweets': tweets,
            'embeddings': embeddings,
            'tweet_texts': tweet_texts
        }
        
        # Save embeddings
        output_filename = filename.replace('.json', '_simple_embeddings.json')
        embeddings_data = {
            'metadata': results['metadata'],
            'tweet_embeddings': []
        }
        
        for i, (tweet, embedding) in enumerate(zip(tweets, embeddings)):
            tweet_embedding = {
                'id': tweet.get('id', i),
                'text': tweet.get('text', ''),
                'username': tweet.get('username', ''),
                'hashtag': tweet.get('hashtag', ''),
                'embedding': embedding.tolist()
            }
            embeddings_data['tweet_embeddings'].append(tweet_embedding)
        
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(embeddings_data, f, indent=2, ensure_ascii=False)
        
        print(f"Embeddings saved to: {output_filename}")
        print(f"Embedding dimension: {results['metadata']['embedding_dimension']}")
        
        return results
    
    def plot_2d_pca(self, embeddings: np.ndarray, tweet_texts: List[str], 
                    title="Tweet Embeddings PCA", figsize=(12, 8)):
        """Plot 2D PCA visualization"""
        # Reduce dimensions with PCA
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings)
        
        # Create plot
        plt.figure(figsize=figsize)
        plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                   alpha=0.6, s=50, c='blue', edgecolors='black', linewidth=0.5)
        
        plt.xlabel(f'PCA Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PCA Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title(f'{title}\nModel: {self.model_name} | Tweets: {len(tweet_texts)}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return embeddings_2d, pca
    
    def plot_clustered_2d(self, embeddings: np.ndarray, tweet_texts: List[str], 
                         n_clusters=5, figsize=(12, 8)):
        """Plot 2D PCA with clustering"""
        # PCA reduction
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings)
        
        # Clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Plot
        plt.figure(figsize=figsize)
        colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
        
        for i in range(n_clusters):
            mask = cluster_labels == i
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                       c=[colors[i]], label=f'Cluster {i}', alpha=0.7, s=50,
                       edgecolors='black', linewidth=0.5)
        
        # Plot cluster centers
        centers_2d = pca.transform(kmeans.cluster_centers_)
        plt.scatter(centers_2d[:, 0], centers_2d[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')
        
        plt.xlabel(f'PCA Component 1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        plt.ylabel(f'PCA Component 2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        plt.title(f'Tweet Clustering (PCA)\nModel: {self.model_name} | '
                 f'Clusters: {n_clusters} | Tweets: {len(tweet_texts)}')
        
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Print cluster samples
        print(f"\nCluster Analysis:")
        for i in range(n_clusters):
            cluster_tweets = [tweet_texts[j] for j in range(len(tweet_texts)) if cluster_labels[j] == i]
            print(f"\nCluster {i} ({len(cluster_tweets)} tweets):")
            for j, tweet in enumerate(cluster_tweets[:3]):  # Show first 3 tweets
                print(f"  {j+1}. {tweet[:80]}...")
        
        return embeddings_2d, cluster_labels
    
    def find_similar_tweets(self, embeddings: np.ndarray, tweet_texts: List[str], 
                           query: str, top_k=5):
        """Find tweets similar to query"""
        # Get query embedding
        query_embedding = self.get_embeddings([query])[0]
        
        # Calculate similarities
        similarities = cosine_similarity([query_embedding], embeddings)[0]
        
        # Get top similar tweets
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        print(f"\nTop {top_k} tweets similar to: '{query}'")
        print("-" * 60)
        
        results = []
        for i, idx in enumerate(top_indices, 1):
            similarity = similarities[idx]
            tweet = tweet_texts[idx]
            print(f"{i}. [{similarity:.3f}] {tweet}")
            results.append({
                'rank': i,
                'similarity': similarity,
                'text': tweet,
                'index': idx
            })
        
        return results
    
    def analyze_file(self, filename: str, n_clusters=5, query=None):
        """Complete analysis of tweet file"""
        print(f"Analyzing file: {filename}")
        print("=" * 50)
        
        # Process tweets
        results = self.process_tweets_file(filename)
        
        if not results:
            return
        
        embeddings = results['embeddings']
        tweet_texts = results['tweet_texts']
        
        # 1. Basic 2D plot
        print("\n1. Creating 2D PCA visualization...")
        self.plot_2d_pca(embeddings, tweet_texts)
        
        # 2. Clustered plot
        print(f"\n2. Creating clustered visualization ({n_clusters} clusters)...")
        self.plot_clustered_2d(embeddings, tweet_texts, n_clusters)
        
        # 3. Similarity search
        if query:
            print(f"\n3. Finding tweets similar to: '{query}'")
            self.find_similar_tweets(embeddings, tweet_texts, query)
        
        # 4. Basic statistics
        print(f"\n4. Embedding Statistics:")
        print(f"   - Embedding dimension: {embeddings.shape[1]}")
        print(f"   - Average embedding norm: {np.mean(np.linalg.norm(embeddings, axis=1)):.3f}")
        print(f"   - Embedding variance: {np.var(embeddings):.6f}")
        
        # 5. Similarity matrix sample
        if len(embeddings) <= 100:
            print(f"\n5. Average pairwise similarity: {np.mean(cosine_similarity(embeddings)):.3f}")
        
        return results

def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(description="Simple Tweet Embeddings with Sentence Transformers")
    parser.add_argument('file', nargs='?', help='Input tweets JSON file')
    parser.add_argument('--model', default='all-MiniLM-L6-v2', 
                       help='Sentence transformer model name')
    parser.add_argument('--clusters', type=int, default=5, help='Number of clusters')
    parser.add_argument('--query', help='Find similar tweets to this query')
    
    args = parser.parse_args()
    
    # Determine input file
    if args.file:
        input_file = args.file
    else:
        # Auto-detect tweet files
        tweet_files = [f for f in os.listdir('.') if f.endswith('_tweets.json')]
        
        if not tweet_files:
            print("No tweet files found!")
            print("Usage: python simple_embeddings.py <tweets_file.json>")
            print("Or first run: python scraper.py --hashtag bitcoin --count 100")
            return
        
        if len(tweet_files) > 1:
            print("Multiple tweet files found:")
            for i, f in enumerate(tweet_files):
                print(f"  {i+1}. {f}")
            print(f"\nUsing: {tweet_files[0]}")
            print("Specify with: python simple_embeddings.py filename.json")
        
        input_file = tweet_files[0]
    
    try:
        # Initialize embeddings
        embedder = SimpleTweetEmbeddings(model_name=args.model)
        
        # Analyze file
        embedder.analyze_file(input_file, n_clusters=args.clusters, query=args.query)
        
        print("\nAnalysis complete!")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()