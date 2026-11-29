import json
import re

from earnings_rag.paths import PARSED_DIR as INPUT_DIR

# RE_PATTERN_NAME_TOPIC = re.compile(r'(\\n)?[a-zA-Z\s&]{3,}:')
RE_PATTERN_NAME_TOPIC = re.compile(r'[a-zA-Z &]{2,}:|[a-zA-Z &]{2,}[\d:-– ]*\([[a-zA-Z &,:]+\)')

def split_by_pattern(text):
    result = []

    for match in RE_PATTERN_NAME_TOPIC.finditer(text):
        name_topic_match = match.group().strip()

        next_start = match.end()
        next_match = RE_PATTERN_NAME_TOPIC.search(text, next_start)
        next_end = next_match.start() if next_match else len(text)
        result.append([name_topic_match, text[next_start:next_end]])

    return result

for src in sorted(INPUT_DIR.glob("*/*.json")):
    if 'reliance' in str(src):
        with open(src, "r", encoding="utf-8") as f:
            company_quarter_txt = json.load(f)
        company_quarter_txt = "".join([i['text'] for i in company_quarter_txt])
        print('company_quarter_txt: ', company_quarter_txt,'\n\n')
        print(split_by_pattern(company_quarter_txt))
        break