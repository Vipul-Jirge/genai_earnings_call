# Try and extract all the names from jsons:
import json

from earnings_rag.paths import PARSED_DIR as INPUT_DIR

for src in sorted(INPUT_DIR.glob("*/*.json")):
    if 'hdfc' in str(src):
        with open(src, "r", encoding="utf-8") as f:
            company_quarter_txt = json.load(f)
        company_quarter_txt = ([i['text'] for i in company_quarter_txt])
        print('company_quarter_txt: ', company_quarter_txt)
        break
