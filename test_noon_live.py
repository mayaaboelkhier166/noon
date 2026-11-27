"""Explore what Noon.com actually renders via Selenium so we can build the real scraper."""
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
import time, json

o = Options()
o.add_argument('--headless')
o.add_argument('--disable-gpu')
o.add_argument('--no-sandbox')
d = webdriver.Chrome(options=o)
d.set_page_load_timeout(30)
d.get('https://www.noon.com/egypt-en/electronics-and-mobiles/')
time.sleep(5)  # wait for JS rendering

html = d.page_source
soup = BeautifulSoup(html, 'html.parser')

# Save full HTML for inspection
with open("data/noon_rendered.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"Saved rendered HTML ({len(html)} chars) to data/noon_rendered.html")

# Try to find product cards by common CSS patterns
# Look at all data-qa attributes (Noon uses these)
data_qa_elements = soup.find_all(attrs={"data-qa": True})
print(f"\nElements with data-qa: {len(data_qa_elements)}")
data_qa_values = set()
for el in data_qa_elements:
    data_qa_values.add(el.get('data-qa'))
print(f"Unique data-qa values: {sorted(data_qa_values)[:30]}")

# Try finding product titles
spans = soup.find_all('span')
product_like = [s.text.strip() for s in spans if len(s.text.strip()) > 20 and len(s.text.strip()) < 200]
print(f"\nSpans with 20-200 chars text (potential product titles): {len(product_like)}")
for p in product_like[:5]:
    print(f"  - {p[:100]}")

# Try finding prices  
price_elements = soup.find_all(string=lambda t: t and 'EGP' in t)
print(f"\nElements containing 'EGP': {len(price_elements)}")
for p in price_elements[:5]:
    print(f"  - {p.strip()[:80]}")

# Try findall divs with specific class patterns
divs_with_class = soup.find_all('div', class_=True)
class_patterns = set()
for div in divs_with_class:
    for c in div.get('class', []):
        if 'product' in c.lower() or 'item' in c.lower() or 'card' in c.lower():
            class_patterns.add(c)
print(f"\nClasses containing 'product/item/card': {sorted(class_patterns)[:20]}")

# Check for JSON-LD structured data
json_ld = soup.find_all('script', type='application/ld+json')
print(f"\nJSON-LD scripts: {len(json_ld)}")
for jl in json_ld:
    try:
        data = json.loads(jl.string)
        print(f"  Type: {data.get('@type', 'unknown')}")
        if isinstance(data, list):
            for item in data[:2]:
                print(f"    - {item.get('@type', '?')}: {json.dumps(item, ensure_ascii=False)[:200]}")
        else:
            print(f"    {json.dumps(data, ensure_ascii=False)[:300]}")
    except:
        pass

d.quit()
print("\nDone!")
