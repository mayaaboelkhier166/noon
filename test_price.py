from core.scraper import NoonScraper
from bs4 import BeautifulSoup
import json

def test_single_scrape():
    url = "https://www.noon.com/egypt-en/electronics/"
    scraper = NoonScraper()
    
    print(f"Scraping: {url}...")
    driver = scraper._get_driver()
    driver.get(url)
    
    import time
    time.sleep(5)
    
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight / 2)")
    time.sleep(2)
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
    time.sleep(2)
    
    html = driver.page_source
    soup = BeautifulSoup(html, "html.parser")
    
    with open("test_price_out.txt", "w", encoding="utf-8") as f:
        f.write("Checking __NEXT_DATA__...\n")
        next_data = soup.find('script', id='__NEXT_DATA__')
        if next_data:
            f.write("  FOUND __NEXT_DATA__!\n")
        else:
            f.write("  NO __NEXT_DATA__\n")
            
        f.write("Checking JSON-LD...\n")
        json_lds = soup.find_all('script', type='application/ld+json')
        if json_lds:
            f.write(f"  FOUND {len(json_lds)} JSON-LD blocks!\n")
            # Print a sample price from JSON-LD
            for script in json_lds:
                try:
                    data = json.loads(script.string)
                    items = data if isinstance(data, list) else [data]
                    for item in items:
                        if item.get('@type') in ['Product', 'ItemList']:
                            if item.get('@type') == 'Product':
                                f.write("    Sample JSON-LD Product:\n")
                                f.write(f"      Name: {item.get('name')}\n")
                                f.write(f"      Price: {item.get('offers', {}).get('price')}\n")
                                f.write(f"      Offers keys: {list(item.get('offers', {}).keys())}\n")
                                if 'offers' in item:
                                    f.write(f"      Offers details: {item['offers']}\n")
                                break
                except Exception:
                    pass
        else:
            f.write("  NO JSON-LD\n")
        
        f.write("\nRunning full extraction logic...\n")
        
        raw_text = """Evolve 32 Inch HD LED Frameless TV - VLD32NA
4.0
124
EGP
3,899
4,999
22%
Free Delivery"""
        f.write("\nTesting mock _parse_product_card logic:\n")
        lines = [l.strip() for l in raw_text.split('\n') if l.strip()]
        price = ""
        for i, line in enumerate(lines):
            f.write(f"processing line: {line}\n")
            if re.search(r'\bEGP\b', line, re.I):
                f.write(f"  Matched EGP regex!\n")
                price_match = re.search(r'(?:EGP)\s*([\d,.]+)|([\d,.]+)\s*(?:EGP)', line, re.I)
                if price_match:
                    val = price_match.group(1) or price_match.group(2)
                    val = val.replace(',', '')
                    f.write(f"  Matched price_match: {val}\n")
                    try:
                        f_val = float(val)
                        if 1.0 <= f_val <= 5.0 and "EGP" not in line: 
                            continue
                        price = val
                        f.write(f"  Set price to {price}\n")
                    except ValueError:
                        pass
                elif line.strip().upper() == "EGP" and i + 1 < len(lines):
                    val = lines[i+1].replace(',', '').strip()
                    f.write(f"  EGP alone! Checking next line: {val}\n")
                    try:
                        f_val = float(val)
                        price = val
                        f.write(f"  Set price to {price}\n")
                    except ValueError as e:
                        f.write(f"  ValueError casting float: {val} - {e}\n")
                continue
        f.write(f"Final price: {price}\n")

if __name__ == "__main__":
    test_single_scrape()

