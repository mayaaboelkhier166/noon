import cloudscraper
import requests
from bs4 import BeautifulSoup

def test_noon():
    url = 'https://www.noon.com/egypt-en/?utm_source=C1000088L&utm_medium=cpc&utm_campaign=C1000151355N_eg_en_web_searchxxexactandphrasexxbrandpurexx08082022_noon_web_c1000088l_acquisition_sembranded_&gad_source=1&gad_campaignid=17997274048&gbraid=0AAAAADH71hhL93ZPruIRiXBhocFHJlNFB&gclid=CjwKCAiAtq_NBhA_EiwA78nNWMOfWWx4DUy4S4DtIThDnGJDVMd-6ZP7kTOiwe44DGgXwhf_zYl2BBoCSTQQAvD_BwE'
    
    print('Testing with cloudscraper...')
    scraper = cloudscraper.create_scraper()
    response = scraper.get(url)
    print(f'Status: {response.status_code}')
    
    soup = BeautifulSoup(response.content, 'html.parser')
    print(f'Title: {soup.title.string if soup.title else "No Title"}')
    print(f'Content length: {len(response.content)}')
    
    # Check for product containers
    products = soup.find_all('div', attrs={'data-qa': 'product-name'})
    if not products:
        products = soup.select('.productContainer')
    
    print(f'Found {len(products)} products')

if __name__ == '__main__':
    test_noon()
