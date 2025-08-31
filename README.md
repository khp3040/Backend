# Twitter Hashtag Scraper & Embeddings Analyzer

A comprehensive toolkit for scraping Twitter hashtags and analyzing tweet content using machine learning embeddings and sentiment analysis.

## Features

- **Twitter Scraping**: Scrape tweets by hashtag with session management
- **Tweet Embeddings**: Generate semantic embeddings using Sentence Transformers
- **Visualization**: 2D PCA plots and clustering analysis
- **Sentiment Analysis**: Optional FinBERT integration for financial sentiment
- **Quick Plotting**: Fast visualization of existing embeddings

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Install Playwright browsers:
```bash
python -m playwright install
```

## Quick Start

### 1. Login to Twitter
```bash
python scraper.py --login
```
This opens a browser window for manual login and saves your session.

### 2. Scrape Tweets
```bash
# Scrape 500 tweets for #bitcoin
python scraper.py --hashtag bitcoin --count 500

# Run headless (no GUI)
python scraper.py --hashtag bitcoin --count 1000 --headless

# Skip sentiment analysis
python scraper.py --hashtag bitcoin --count 500 --no-sentiment
```

### 3. Generate Embeddings
```bash
# Analyze scraped tweets
python simple_embeddings.py bitcoin_tweets.json

# With custom clustering
python simple_embeddings.py bitcoin_tweets.json --clusters 8

# Find similar tweets
python simple_embeddings.py bitcoin_tweets.json --query "bullish sentiment"

# Use different model
python simple_embeddings.py bitcoin_tweets.json --model all-mpnet-base-v2
```

### 4. Quick Visualization
```bash
# Plot existing embeddings
python quick_plot.py --file bitcoin_simple_embeddings.json

# Custom cluster count
python quick_plot.py --file bitcoin_simple_embeddings.json --clusters 6

# Auto-detect embeddings file
python quick_plot.py
```

## File Structure

```
├── scraper.py              # Main Twitter scraper
├── simple_embeddings.py    # Embedding generation & analysis
├── quick_plot.py          # Fast embedding visualization
├── finbert_analyzer.py    # Financial sentiment analysis
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Generated Files

- `{hashtag}_tweets.json` - Raw scraped tweets
- `{hashtag}_simple_embeddings.json` - Tweet embeddings
- `{hashtag}_sentiment_analysis.json` - Sentiment analysis results
- `session_state.json` - Twitter login session

## Usage Examples

### Basic Workflow
```bash
# 1. Login once
python scraper.py --login

# 2. Scrape tweets
python scraper.py --hashtag ethereum --count 1000

# 3. Generate embeddings
python simple_embeddings.py ethereum_tweets.json

# 4. Quick plot
python quick_plot.py --file ethereum_simple_embeddings.json
```

### Advanced Analysis
```bash
# Scrape with custom settings
python scraper.py --hashtag defi --count 2000 --headless

# Advanced embedding analysis
python simple_embeddings.py defi_tweets.json \
  --model all-mpnet-base-v2 \
  --clusters 10 \
  --query "yield farming risks"

# Custom visualization
python quick_plot.py --file defi_simple_embeddings.json --clusters 10
```

### Batch Processing
```bash
# Scrape multiple hashtags
python scraper.py --hashtag bitcoin --count 500
python scraper.py --hashtag ethereum --count 500
python scraper.py --hashtag defi --count 500

# Analyze all
python simple_embeddings.py bitcoin_tweets.json
python simple_embeddings.py ethereum_tweets.json
python simple_embeddings.py defi_tweets.json
```

## Command Reference

### scraper.py
```bash
python scraper.py --login                    # Login and save session
python scraper.py --hashtag HASHTAG         # Scrape hashtag
python scraper.py --clear-session           # Clear saved session

Options:
  --count N         # Number of tweets (default: 1000)
  --headless        # Run without GUI
  --no-sentiment    # Skip sentiment analysis
```

### simple_embeddings.py
```bash
python simple_embeddings.py FILE.json       # Generate embeddings

Options:
  --model MODEL     # Sentence transformer model
  --clusters N      # Number of clusters (default: 5)
  --query TEXT      # Find similar tweets
```

### quick_plot.py
```bash
python quick_plot.py --file FILE.json       # Plot embeddings

Options:
  --clusters N      # Number of clusters (default: 5)
```

## Available Models

### Sentence Transformer Models
- `all-MiniLM-L6-v2` (default) - Fast, good quality
- `all-mpnet-base-v2` - Higher quality, slower
- `all-distilroberta-v1` - Balanced performance
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual

### FinBERT Sentiment Analysis
Automatically detects financial sentiment in tweets:
- **Positive**: Bullish, optimistic sentiment
- **Negative**: Bearish, pessimistic sentiment  
- **Neutral**: Factual, balanced content

## Troubleshooting

### Common Issues

**"No session found"**
```bash
python scraper.py --login
```

**"No embedding files found"**
```bash
python simple_embeddings.py your_tweets.json
```

**Import errors**
```bash
pip install -r requirements.txt
playwright install chromium
```

**Rate limiting**
- The scraper includes automatic delays
- Use `--headless` for faster scraping
- Reduce `--count` if experiencing issues

### Session Management
```bash
# Clear session if login issues
python scraper.py --clear-session
python scraper.py --login
```

## Output Analysis

### Embedding Plots
- **Blue dots**: Individual tweets in 2D space
- **Colored clusters**: Grouped similar tweets
- **Red X**: Cluster centers
- **PCA percentages**: Variance explained by each axis

### Cluster Analysis
Each cluster represents tweets with similar semantic content:
- **Cluster 0**: Often general/neutral tweets
- **Cluster 1-N**: Specific topics or sentiments
- Sample tweets shown for each cluster

### Similarity Search
Find tweets semantically similar to your query:
- **Similarity score**: 0.0 (different) to 1.0 (identical)
- **Ranked results**: Most similar tweets first

## Performance Tips

1. **Start small**: Use `--count 100` for testing
2. **Use headless**: Add `--headless` for faster scraping
3. **Choose models wisely**: 
   - `all-MiniLM-L6-v2` for speed
   - `all-mpnet-base-v2` for quality
4. **Batch processing**: Scrape multiple hashtags separately

## Requirements

- Python 3.8+
- 4GB+ RAM (for larger datasets)
- Twitter account (for scraping)

