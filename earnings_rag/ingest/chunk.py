# Takes in parsed PDF and creates conversational chunks:
# 1. name_position detection (LLM, page by page): name -> position of participants, call date
#    and the page where the business discussion (prep) begins. Everything before it is the intro chunk.
# 2. regex split: whole text is split into [label, content, page] lists, label being a possible
#    person / topic name and content being what follows it.
# 3. each label is classified: known participant names skip the classifier, rest go to JEV choice
#    (person_only / topic_only / description / person_plus_topic). JEV noul detects start of Q&A.
# 4. a new chunk starts at every person / topic label; 'description' labels are merged into the previous chunk.
#    Q&A -> one chunk per speaker turn, prep -> one chunk per topic / speaker.
# Tags of each chunk: company, fy, quarter, call date, page no, speaker[{name: position}], section, topic, chunk number

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # allow running as a plain script

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typesafe_sdk import Choice, Noul, NoulCriteria, TypeSafeClient

from earnings_rag.llm import prompts
from earnings_rag.llm.groq_client import GroqLLM
from earnings_rag.paths import CHUNKS_DIR, PARSED_DIR, ROOT, parse_period

load_dotenv(ROOT / ".env")
JEV_API_KEY = os.getenv("JEV_API_KEY")
groq_llm = GroqLLM()

RE_PATTERN_NAME_TOPIC = re.compile(r'[a-zA-Z. &]{2,}:|[a-zA-Z. &]{2,}[\d:\-– ]*\([a-zA-Z &,:\-–]+\)')
HONORIFICS = {'sh', 'shri', 'mr', 'mrs', 'ms', 'dr'}
CONTEXT_CHARS = 400  # max characters of neighbouring text sent to JEV as context
QA_THRESHOLD = 0.9


class ChunkTags(BaseModel):
    company: str
    financial_year: int = Field(ge=2000, le=2099)
    quarter: int = Field(ge=1, le=4)
    date: str
    page: int = Field(ge=1)
    speaker: list[dict[str, str]] = []
    section: Literal['intro', 'prep', 'qa'] = 'prep'
    topic: str | None = None
    chunk_no: int = 0


# ---------------------------------------------------------------- name & position detection

def detect_participants(company_quarter_txt):
    """
    Feeds pages to the LLM one by one until management starts discussing the business.
    Returns ({name: position}, call date, page number where prep begins).
    """
    name_position_raw_dict = {}
    prep_start_page = company_quarter_txt[0]['page_number']
    for page_data in company_quarter_txt:
        response = groq_llm.api_call(
                            system_prompt=prompts.NAME_POSITION_SYSTEM_PROMPT,
                            user_prompt=prompts.name_position_user_prompt_gen(page_number = page_data['page_number'],
                                                                                previous_output = name_position_raw_dict,
                                                                                page_text = page_data['text']))

        response = response.strip().removeprefix('```json').removesuffix('```')
        name_position_raw_dict = json.loads(response)
        if name_position_raw_dict['continue'].lower() == 'no':
            prep_start_page = page_data['page_number']
            break
        else:
            time.sleep(10)

    people = {name: position for person in name_position_raw_dict.get('people', []) for name, position in person.items()}
    call_date = name_position_raw_dict.get('call_date', '')
    return people, call_date, prep_start_page


# ---------------------------------------------------------------- regex split

def join_pages(company_quarter_txt):
    """Joins all page texts into one string and remembers the position at which each page starts."""
    text = ""
    page_starts = []
    for page_data in company_quarter_txt:
        page_starts.append((len(text), page_data['page_number']))
        text += page_data['text']
    return text, page_starts

def page_at(position, page_starts):
    """Page number of a character position in the joined text."""
    page = page_starts[0][1]
    for start, page_number in page_starts:
        if start <= position:
            page = page_number
    return page

def split_by_pattern(text, page_starts):
    """
    Splits text into [label, content, page] lists.
    Text before the first label is returned as the first element with an empty label.
    """
    first_match = RE_PATTERN_NAME_TOPIC.search(text)
    first_start = first_match.start() if first_match else len(text)
    result = [['', text[:first_start], page_at(0, page_starts)]]

    for match in RE_PATTERN_NAME_TOPIC.finditer(text):
        name_topic_match = match.group().strip()

        next_start = match.end()
        next_match = RE_PATTERN_NAME_TOPIC.search(text, next_start)
        next_end = next_match.start() if next_match else len(text)
        result.append([name_topic_match, text[next_start:next_end], page_at(match.start(), page_starts)])

    return result


# ---------------------------------------------------------------- label helpers

def clean_label(label):
    """'Sh V Srikanth 00:00:01 – 00:14:00 (Group Performance)' -> ('V Srikanth', 'Group Performance')"""
    topic_match = re.search(r'\(([^)]*)\)', label)
    topic = topic_match.group(1).strip() if topic_match else None

    name = re.sub(r'\(.*\)|[\d:\-–.]', ' ', label)
    name = ' '.join(word for word in name.split() if word.lower() not in HONORIFICS)
    return name, topic

def find_known_speaker(label, people):
    """Returns {name: position} if the label is a participant found by detect_participants, else None."""
    label_words = set(clean_label(label)[0].lower().split())
    if not label_words:
        return None

    for name, position in people.items():
        name_words = set(clean_label(name)[0].lower().split())
        if name_words and (label_words <= name_words or name_words <= label_words):
            return {name: position}
    return None


# ---------------------------------------------------------------- JEV classifiers

CRITERIA = {
"person_only": "Speaker label without any dialogue.",
"topic_only": "Topic heading only without any content",
"description": "Not a speaker/topic label; part of the ongoing speech or document text.",
"person_plus_topic": "Speaker label + topic heading only; no content or dialogue."
}

CHOICE_INSTRUCTIONS = """
You are being given current fragment which is a short label-like text ending
with ':' or '(...)', extracted from an earnings call PDF for an Indian Company.
Classify only current fragment. previous_context is the text before it and
next_context is the text that follows it.

Person = the speaker attributed to the following dialogue,
NOT a person merely mentioned in speech.

Topic = a heading/label governing the following discussion,
NOT a subject casually mentioned in a sentence, or a question.

Use context to distinguish real speaker/topic labels
from text that only looks like a label.

Rules:
- person_only: only speaker label (sometimes mentioned as Moderator / Questioner) (Example: 'Sashidhar Jagdishan:').
- person_plus_topic: speaker + topic labels only (Example: 'Sashidhar Jagdishan (Deforestation)', 'Sh V Srikanth 00:00:01 – 00:14:00 (Group Performance)').
- topic_only: only topic heading (Example: 'Deforestation:').
- description: anything else; end of a sentence, an abbreviation, a URL, an address or document boilerplate (Example: 'quarter one has delivered strong growth across all key metrics:', 'https:', 'Ph:', 'Enterprise Knowledge Garden (EKG)').

Classify the current fragment only, not its neighbouring fragments.
Choose exactly one category.
"""

NOUL_INSTRUCTIONS = """
You are being given current fragment which might be a statement, paragraph,
title or an announcement extracted from an earnings call PDF. It contains only
one section that implies that the Question and Answer (Q&A) session has NOW begun.
Is the current fragment that text?
PS: A Q&A heading/title itself counts as a section marker,even without an
explicit announcement.
"""

CHOICE_QUESTIONS = {
    "new_choice_1": Choice(
        instructions=CHOICE_INSTRUCTIONS,
        criteria=CRITERIA
    )
}

NOUL_QUESTIONS = {
    "new_noul_1": Noul(
        instructions=NOUL_INSTRUCTIONS,
        criteria=NoulCriteria(
            true="",
            false=""
        )
    )
}

def jev_state(previous_context, current_fragment, next_context):
    """Keeps the current fragment clearly sandwiched between its immediate neighbours."""
    if not current_fragment or not current_fragment.strip():
        raise ValueError("Current fragment cannot be empty.")

    return {
        "previous_context": previous_context.strip()[-CONTEXT_CHARS:],
        "current_fragment": current_fragment.strip(),
        "next_context": next_context.strip()[:CONTEXT_CHARS]
    }

def jev_classify_label(client, previous_context, current_fragment, next_context):
    """Returns one of the CRITERIA keys for a label."""
    response = client.system_one(
        state=jev_state(previous_context, current_fragment, next_context),
        questions=CHOICE_QUESTIONS
        )
    return response.choices["new_choice_1"].choice

def jev_qa_started_probability(client, previous_context, current_fragment, next_context):
    """Returns probability that the Q&A session begins in the current fragment."""
    response = client.system_one(
        state=jev_state(previous_context, current_fragment, next_context),
        questions=NOUL_QUESTIONS
        )
    return response.nouls["new_noul_1"].noul


# ---------------------------------------------------------------- chunking

def tag_txts(client, company_quarter_txt, company_name, file_name):
    fy, quarter = parse_period(file_name)
    people, call_date, prep_start_page = detect_participants(company_quarter_txt)

    def new_chunk(text, page, section, speaker, topic):
        return {
            'text': text,
            'chunk_tag': ChunkTags(
                company=company_name,
                financial_year=fy,
                quarter=quarter,
                date=call_date,
                page=page,
                speaker=[speaker] if speaker else [],
                section=section,
                topic=topic
            ),
            'page_number': page
        }

    text, page_starts = join_pages(company_quarter_txt)
    pieces = split_by_pattern(text, page_starts)

    first_page = company_quarter_txt[0]['page_number']
    chunks = [new_chunk('', first_page, 'intro', None, None)]
    speaker = None
    topic = None
    qa_started = False

    for idx, (label, content, page_number) in enumerate(pieces):
        # everything before the business discussion goes into the intro chunk
        if not label or page_number < prep_start_page:
            chunks[0]['text'] += label + content
            continue

        previous = pieces[idx-1][1]
        following = pieces[idx+1][0] + pieces[idx+1][1] if idx+1 != len(pieces) else ''

        if not qa_started and page_number != 1:
            qa_started = jev_qa_started_probability(client, previous, label + content, following) > QA_THRESHOLD

        # known participants skip the classifier
        known_speaker = find_known_speaker(label, people)
        name, label_topic = clean_label(label)
        if known_speaker:
            category = 'person_plus_topic' if label_topic else 'person_only'
        else:
            category = jev_classify_label(client, previous, label, content)

        if category == 'description':
            chunks[-1]['text'] += label + content
            continue

        if category in ('person_only', 'person_plus_topic'):
            speaker = known_speaker or {name or label: 'questioner'}
            topic = label_topic
        elif category == 'topic_only':
            topic = label.rstrip(':').strip()

        chunks.append(new_chunk(content, page_number, 'qa' if qa_started else 'prep', speaker, topic))

    # drop empty chunks (e.g. agenda lines with no content) and number the rest
    chunks = [chunk for chunk in chunks if chunk['text'].strip()]
    for chunk_no, chunk in enumerate(chunks, start=1):
        chunk['text'] = chunk['text'].strip()
        chunk['chunk_tag'].chunk_no = chunk_no

    return chunks

def json_serializer(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")

    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


if __name__ == "__main__":
    parsed_folder_path = PARSED_DIR
    json_folder_path = CHUNKS_DIR
    with TypeSafeClient(api_key=JEV_API_KEY) as client:
        for folder in os.listdir(parsed_folder_path):
            os.makedirs(os.path.join(json_folder_path, folder), exist_ok=True)
            for parsed_pdf_file in os.listdir(os.path.join(parsed_folder_path, folder)):
                parsed_pdf_path = os.path.join(parsed_folder_path, folder, parsed_pdf_file)
                json_path = os.path.join(json_folder_path, folder, parsed_pdf_file)
                if not os.path.exists(json_path):
                    with open(parsed_pdf_path, "r", encoding="utf-8") as f:
                        company_quarter_txt = json.load(f)

                    chunks = tag_txts(client, company_quarter_txt, folder, parsed_pdf_file)
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(chunks, f, ensure_ascii=False, indent=2, default=json_serializer)
