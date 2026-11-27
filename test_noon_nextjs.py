import cloudscraper
from bs4 import BeautifulSoup
import json

def test_noon():
    url = 'https://www.noon.com/egypt-en/?utm_source=C1000088L&utm_medium=cpc&utm_campaign=C1000151355N_eg_en_web_searchxxexactandphrasexxbrandpurexx08082022_noon_web_c1000088l_acquisition_sembranded_&gad_source=1&gad_campaignid=17997274048&gbraid=0AAAAADH71hhL93ZPruIRiXBhocFHJlNFB&gclid=CjwKCAiAtq_NBhA_EiwA78nNWMOfWWx4DUy4S4DtIThDnGJDVMd-6ZP7kTOiwe44DGgXwhf_zYl2BBoCSTQQAvD_BwE'
    scraper = cloudscraper.create_scraper()
    response = scraper.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Next.js injects page data as JSON
    script = soup.find('script', id='__NEXT_DATA__')
    if script:
        try:
            data = json.loads(script.string)
            print('Found Next.js data island.')
            return data
        except Exception as e:
            print(e)

if __name__ == '__main__':
    test_noon()
