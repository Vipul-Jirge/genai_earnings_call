# Read chunks from parsed pdf data, feed each page to LLM one by one, repeat until the prep portion begins; LLM stores name: position data of management; later, ones that are not found will be marked as questioner -- from regex

import json

from earnings_rag.llm import prompts
from earnings_rag.llm.groq_client import GroqLLM
from earnings_rag.paths import PARSED_DIR as INPUT_DIR

groq_llm = GroqLLM()
for src in sorted(INPUT_DIR.glob("*/*.json")):
    print('\nfile: ', src)
    if 'reliance' in str(src):
        with open(src, "r", encoding="utf-8") as f:
            company_quarter_txt = json.load(f)
        company_quarter_ls = [i['text'] for i in company_quarter_txt]
        name_position_raw_dict = {}
        for idx, company_quarter_page in enumerate(company_quarter_ls):
            response = groq_llm.api_call(
                                system_prompt=prompts.NAME_POSITION_SYSTEM_PROMPT,
                                user_prompt=prompts.name_position_user_prompt_gen(page_number = idx+1, 
                                                                                previous_output = name_position_raw_dict, 
                                                                                page_text = company_quarter_page))
            
            print('\nresponse: ', response)
            response = response.removeprefix('```json').removesuffix('```')
            name_position_raw_dict = json.loads(response)
            print(name_position_raw_dict)
            if name_position_raw_dict['continue'].lower() == 'no':
                break
        break


