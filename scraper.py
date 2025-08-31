import asyncio
from playwright.async_api import async_playwright
import json
import time
import argparse
import sys
import os

# Optional FinBERT integration
try:
    from finbert_analyzer import FinBERTAnalyzer
    FINBERT_AVAILABLE = True
except ImportError:
    FINBERT_AVAILABLE = False

class WebScraper:
    def __init__(self, headless=True, timeout=120000, session_file="session_state.json"):
        self.headless = headless
        self.timeout = timeout
        self.session_file = session_file
        self.browser = None
        self.context = None
        self.page = None
    
    async def start(self, load_session=True):
        """Initialize browser and page"""
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=self.headless)
        
        if load_session and self.session_exists():
            self.context = await self.browser.new_context(storage_state=self.session_file)
        else:
            self.context = await self.browser.new_context()
        
        self.page = await self.context.new_page()
        self.page.set_default_timeout(self.timeout)
    
    async def close(self):
        """Clean up resources"""
        if self.context:
            await self.context.close()
        if self.browser:
            await self.browser.close()
        if self.playwright:
            await self.playwright.stop()
    
    def session_exists(self):
        """Check if session file exists"""
        return os.path.exists(self.session_file)
    
    async def save_session(self):
        """Save current session state"""
        if self.context:
            await self.context.storage_state(path=self.session_file)
            print(f"Session saved to {self.session_file}")
    
    async def clear_session(self):
        """Clear saved session"""
        if os.path.exists(self.session_file):
            os.remove(self.session_file)
            print(f"Session cleared: {self.session_file}")
    
    async def navigate_to(self, url):
        """Navigate to URL"""
        await self.page.goto(url, wait_until='domcontentloaded')
        await asyncio.sleep(3)

# Login function
async def login_and_save():
    scraper = WebScraper(headless=False)
    
    try:
        await scraper.start(load_session=False)
        
        print("Opening X.com for login...")
        await scraper.navigate_to("https://x.com")
        
        print("\n" + "="*50)
        print("MANUAL LOGIN REQUIRED")
        print("="*50)
        print("1. Login manually in the browser window")
        print("2. Press Enter here when logged in")
        print("="*50)
        
        input("Press Enter after login...")
        
        await scraper.save_session()
        
    finally:
        await scraper.close()

# Single hashtag scraping
async def scrape_hashtag(hashtag, max_tweets=1000, headless=True):
    scraper = WebScraper(headless=headless, timeout=180000)
    
    try:
        if not scraper.session_exists():
            print("No session found. Run: python scraper.py --login")
            return []
        
        await scraper.start(load_session=True)
        
        search_url = f"https://x.com/search?q={hashtag}&src=typed_query&f=live"
        await scraper.navigate_to(search_url)
        
        tweets_data = []
        seen_tweet_ids = set()
        scroll_count = 0
        max_scrolls = max_tweets // 10
        no_new_tweets_count = 0
        
        print(f"Scraping #{hashtag} (target: {max_tweets} tweets)")
        
        while len(tweets_data) < max_tweets and scroll_count < max_scrolls and no_new_tweets_count < 5:
            scroll_count += 1
            previous_count = len(tweets_data)
            
            # Scroll to load more content
            await scraper.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await asyncio.sleep(3)
            
            # Get tweet elements
            tweet_elements = await scraper.page.query_selector_all('article[data-testid="tweet"]')
            
            for tweet in tweet_elements:
                if len(tweets_data) >= max_tweets:
                    break
                
                try:
                    # Get tweet ID for deduplication
                    tweet_link = await tweet.query_selector('a[href*="/status/"]')
                    tweet_id = None
                    if tweet_link:
                        href = await tweet_link.get_attribute('href')
                        if href and '/status/' in href:
                            tweet_id = href.split('/status/')[-1].split('?')[0]
                    
                    if tweet_id and tweet_id in seen_tweet_ids:
                        continue
                    
                    # Extract tweet text
                    tweet_text_elem = await tweet.query_selector('[data-testid="tweetText"]')
                    tweet_text = await tweet_text_elem.text_content() if tweet_text_elem else ""
                    
                    if not tweet_text or len(tweet_text.strip()) < 10:
                        continue
                    
                    # Extract user info
                    username_elem = await tweet.query_selector('[data-testid="User-Name"] a')
                    username = await username_elem.text_content() if username_elem else "Unknown"
                    
                    handle_elem = await tweet.query_selector('[data-testid="User-Name"] span:has-text("@")')
                    handle = await handle_elem.text_content() if handle_elem else ""
                    
                    # Extract timestamp
                    time_elem = await tweet.query_selector('time')
                    timestamp = await time_elem.get_attribute('datetime') if time_elem else ""
                    
                    # Extract engagement metrics
                    reply_elem = await tweet.query_selector('[data-testid="reply"] span')
                    retweet_elem = await tweet.query_selector('[data-testid="retweet"] span')
                    like_elem = await tweet.query_selector('[data-testid="like"] span')
                    
                    replies = await reply_elem.text_content() if reply_elem else "0"
                    retweets = await retweet_elem.text_content() if retweet_elem else "0"
                    likes = await like_elem.text_content() if like_elem else "0"
                    
                    # Create tweet data
                    tweet_data = {
                        "id": len(tweets_data) + 1,
                        "tweet_id": tweet_id,
                        "username": username.strip(),
                        "handle": handle.strip(),
                        "text": tweet_text.strip(),
                        "timestamp": timestamp,
                        "replies": replies.strip() or "0",
                        "retweets": retweets.strip() or "0",
                        "likes": likes.strip() or "0",
                        "hashtag": f"#{hashtag}",
                        "scraped_at": time.time()
                    }
                    
                    tweets_data.append(tweet_data)
                    if tweet_id:
                        seen_tweet_ids.add(tweet_id)
                    
                    # Progress update
                    if len(tweets_data) % 100 == 0:
                        print(f"Progress: {len(tweets_data)}/{max_tweets} tweets")
                
                except Exception:
                    continue
            
            # Check progress
            new_tweets = len(tweets_data) - previous_count
            if new_tweets == 0:
                no_new_tweets_count += 1
            else:
                no_new_tweets_count = 0
            
            # Rate limiting break
            if scroll_count % 10 == 0:
                await asyncio.sleep(10)
        
        # Save results
        filename = f"{hashtag}_tweets.json"
        final_data = {
            "hashtag": hashtag,
            "scraped_at": time.time(),
            "total_tweets": len(tweets_data),
            "tweets": tweets_data
        }
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(final_data, f, indent=2, ensure_ascii=False)
        
        print(f"Scraped {len(tweets_data)} tweets -> {filename}")
        
        return tweets_data
    
    finally:
        await scraper.close()

# Enhanced scrape function with sentiment analysis option
async def scrape_hashtag_with_sentiment(hashtag, max_tweets=1000, headless=True, skip_sentiment=False):
    """Scrape hashtag and optionally analyze sentiment"""
    tweets_data = await scrape_hashtag(hashtag, max_tweets, headless)
    
    if not skip_sentiment and FINBERT_AVAILABLE and len(tweets_data) > 0:
        try:
            print("Running FinBERT sentiment analysis...")
            analyzer = FinBERTAnalyzer()
            filename = f"{hashtag}_tweets.json"
            analyzer.analyze_tweets_file(filename)
        except Exception as e:
            print(f"Sentiment analysis failed: {e}")
    elif not FINBERT_AVAILABLE and not skip_sentiment:
        print("Install FinBERT for sentiment analysis: pip install transformers torch")
    
    return tweets_data

def parse_arguments():
    parser = argparse.ArgumentParser(description="X.com Hashtag Scraper")
    
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument('--login', action='store_true', help='Login and save session')
    action_group.add_argument('--hashtag', type=str, help='Hashtag to scrape')
    action_group.add_argument('--clear-session', action='store_true', help='Clear saved session')
    
    parser.add_argument('--count', type=int, default=1000, help='Number of tweets to scrape (default: 1000)')
    parser.add_argument('--headless', action='store_true', help='Run headless (no GUI)')
    parser.add_argument('--no-sentiment', action='store_true', help='Skip sentiment analysis')
    
    return parser.parse_args()

async def main():
    args = parse_arguments()
    
    print("X.com Hashtag Scraper")
    print("=" * 30)
    
    if args.login:
        await login_and_save()
        return
    
    if args.clear_session:
        scraper = WebScraper()
        await scraper.clear_session()
        return
    
    if args.hashtag:
        await scrape_hashtag_with_sentiment(args.hashtag, args.count, args.headless, args.no_sentiment)
        return

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)