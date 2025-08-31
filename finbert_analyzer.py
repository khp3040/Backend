import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import argparse
import os
from datetime import datetime
import re

class FinBERTAnalyzer:
    def __init__(self):
        """Initialize FinBERT model for financial sentiment analysis"""
        print("Loading FinBERT model...")
        
        # Use ProsusAI/finbert model - specifically trained for financial sentiment
        model_name = "ProsusAI/finbert"
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            self.model.eval()
            
            print(f"FinBERT loaded successfully on {self.device}")
            
        except Exception as e:
            print(f"Error loading FinBERT: {e}")
            print("Try: pip install transformers torch")
            raise
    
    def clean_tweet_text(self, text):
        """Clean tweet text for better analysis"""
        if not text:
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags for cleaner analysis (keep the text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)  # Keep hashtag text, remove #
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.strip()
    
    def analyze_sentiment(self, text):
        """Analyze sentiment of a single text using FinBERT"""
        if not text or len(text.strip()) < 3:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
            }
        
        # Clean the text
        cleaned_text = self.clean_tweet_text(text)
        
        if not cleaned_text:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
            }
        
        try:
            # Tokenize and predict
            inputs = self.tokenizer(cleaned_text, return_tensors="pt", 
                                  truncation=True, max_length=512, padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predictions = predictions.cpu().numpy()[0]
            
            # FinBERT labels: [positive, negative, neutral]
            labels = ['positive', 'negative', 'neutral']
            scores = {labels[i]: float(predictions[i]) for i in range(len(labels))}
            
            # Get dominant sentiment
            sentiment = max(scores, key=scores.get)
            confidence = scores[sentiment]
            
            return {
                'sentiment': sentiment,
                'confidence': confidence,
                'scores': scores
            }
            
        except Exception as e:
            print(f"Error analyzing text: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {'positive': 0.33, 'negative': 0.33, 'neutral': 0.34}
            }
    
    def analyze_tweets_file(self, input_file, output_file=None):
        """Analyze sentiment for all tweets in a JSON file"""
        
        if not os.path.exists(input_file):
            print(f"File not found: {input_file}")
            return
        
        print(f"Loading tweets from {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        tweets = data.get('tweets', [])
        if not tweets:
            print("No tweets found in file")
            return
        
        print(f"Analyzing {len(tweets)} tweets...")
        
        # Analyze each tweet
        analyzed_tweets = []
        sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
        
        for i, tweet in enumerate(tweets):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(tweets)} tweets analyzed")
            
            # Analyze sentiment
            sentiment_result = self.analyze_sentiment(tweet.get('text', ''))
            
            # Add sentiment data to tweet
            tweet_with_sentiment = tweet.copy()
            tweet_with_sentiment.update({
                'sentiment': sentiment_result['sentiment'],
                'sentiment_confidence': sentiment_result['confidence'],
                'sentiment_scores': sentiment_result['scores'],
                'analyzed_at': datetime.now().isoformat()
            })
            
            analyzed_tweets.append(tweet_with_sentiment)
            sentiment_counts[sentiment_result['sentiment']] += 1
        
        # Calculate overall statistics
        total_tweets = len(analyzed_tweets)
        sentiment_percentages = {
            sentiment: (count / total_tweets) * 100 
            for sentiment, count in sentiment_counts.items()
        }
        
        # Prepare output data
        output_data = {
            'hashtag': data.get('hashtag', 'unknown'),
            'analysis_summary': {
                'total_tweets': total_tweets,
                'sentiment_distribution': sentiment_counts,
                'sentiment_percentages': sentiment_percentages,
                'analyzed_at': datetime.now().isoformat(),
                'model_used': 'ProsusAI/finbert'
            },
            'tweets': analyzed_tweets
        }
        
        # Save results
        if not output_file:
            hashtag = data.get('hashtag', 'tweets').replace('#', '')
            output_file = f"{hashtag}_sentiment_analysis.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        # Print summary
        print(f"\nAnalysis Complete!")
        print(f"Sentiment Distribution:")
        print(f"  Positive: {sentiment_counts['positive']} ({sentiment_percentages['positive']:.1f}%)")
        print(f"  Negative: {sentiment_counts['negative']} ({sentiment_percentages['negative']:.1f}%)")
        print(f"  Neutral:  {sentiment_counts['neutral']} ({sentiment_percentages['neutral']:.1f}%)")
        print(f"Results saved to: {output_file}")
        
        return output_data
    
    def create_sentiment_report(self, analysis_files):
        """Create a comprehensive sentiment report from multiple analysis files"""
        
        all_data = []
        
        for file in analysis_files:
            if os.path.exists(file):
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    all_data.append(data)
        
        if not all_data:
            print("No valid analysis files found")
            return
        
        # Create summary report
        report = {
            'report_generated': datetime.now().isoformat(),
            'hashtags_analyzed': len(all_data),
            'summary': []
        }
        
        print(f"\nSENTIMENT REPORT")
        print("=" * 50)
        
        for data in all_data:
            hashtag = data.get('hashtag', 'unknown')
            summary = data.get('analysis_summary', {})
            
            report['summary'].append({
                'hashtag': hashtag,
                'total_tweets': summary.get('total_tweets', 0),
                'sentiment_percentages': summary.get('sentiment_percentages', {}),
                'dominant_sentiment': max(summary.get('sentiment_distribution', {}), 
                                        key=summary.get('sentiment_distribution', {}).get)
            })
            
            # Print individual hashtag summary
            percentages = summary.get('sentiment_percentages', {})
            print(f"\n#{hashtag}:")
            print(f"  Total tweets: {summary.get('total_tweets', 0)}")
            print(f"  Positive: {percentages.get('positive', 0):.1f}%")
            print(f"  Negative: {percentages.get('negative', 0):.1f}%")
            print(f"  Neutral:  {percentages.get('neutral', 0):.1f}%")
        
        # Save report
        with open('sentiment_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\nFull report saved to: sentiment_report.json")
        return report

def parse_arguments():
    parser = argparse.ArgumentParser(description="FinBERT Tweet Sentiment Analyzer")
    
    parser.add_argument('--file', type=str, help='Single tweet JSON file to analyze')
    parser.add_argument('--files', nargs='+', help='Multiple tweet JSON files to analyze')
    parser.add_argument('--output', type=str, help='Output file name (optional)')
    parser.add_argument('--report', action='store_true', help='Generate summary report from analysis files')
    parser.add_argument('--text', type=str, help='Analyze single text string')
    
    return parser.parse_args()

def main():
    args = parse_arguments()
    
    print("FinBERT Tweet Sentiment Analyzer")
    print("=" * 40)
    
    # Initialize analyzer
    analyzer = FinBERTAnalyzer()
    
    # Analyze single text
    if args.text:
        result = analyzer.analyze_sentiment(args.text)
        print(f"\nText: {args.text}")
        print(f"Sentiment: {result['sentiment']} (confidence: {result['confidence']:.3f})")
        print(f"Scores: {result['scores']}")
        return
    
    # Analyze single file
    if args.file:
        analyzer.analyze_tweets_file(args.file, args.output)
        return
    
    # Analyze multiple files
    if args.files:
        for file in args.files:
            print(f"\nAnalyzing {file}...")
            analyzer.analyze_tweets_file(file)
        
        # Generate report if requested
        if args.report:
            analysis_files = [f.replace('.json', '_sentiment_analysis.json') for f in args.files]
            analyzer.create_sentiment_report(analysis_files)
        return
    
    # If no arguments, look for tweet files in current directory
    tweet_files = [f for f in os.listdir('.') if f.endswith('_tweets.json')]
    
    if tweet_files:
        print(f"Found {len(tweet_files)} tweet files:")
        for i, file in enumerate(tweet_files, 1):
            print(f"  {i}. {file}")
        
        choice = input(f"\nAnalyze all files? (y/n): ").strip().lower()
        if choice == 'y':
            for file in tweet_files:
                print(f"\nAnalyzing {file}...")
                analyzer.analyze_tweets_file(file)
            
            # Generate summary report
            analysis_files = [f.replace('_tweets.json', '_sentiment_analysis.json') for f in tweet_files]
            analyzer.create_sentiment_report(analysis_files)
    else:
        print("No tweet files found. Use --file or --files arguments.")

if __name__ == "__main__":
    main()