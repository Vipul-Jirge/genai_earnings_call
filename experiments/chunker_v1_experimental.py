# Takes in parsed PDF
# Paragraph based groups
# Assigns tags to each group
# Each tag is then asigned to a chunk using LLM calls
# There will always be 3 chunks in total: 
# 1. Intro chunk that contains names and roles of all speakers (+ irrelevant header formalities)
#    - The names will be converted to python dict and passed to LLM as and when needed (not yet decided)
# 2. Prepped section that management starts with
#    - Sub chunks: subjects on which they speak
# 3. Q&A section
#    - Sub chunks: Conversations with same topic
# Tags of each sub-chunk (add more as needed):
# Company, fy, quarter, call date, page no, speaker[], chunk number

import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typesafe_sdk import Choice, Noul, NoulCriteria, TypeSafeClient

from earnings_rag.paths import CHUNKS_V1_EXPERIMENTAL_DIR, PARSED_DIR, ROOT, parse_period

load_dotenv(ROOT / ".env")
JEV_API_KEY = os.getenv("JEV_API_KEY")

class ChunkTags(BaseModel):
    company: str
    financial_year: int = Field(ge=2000, le=2099)
    quarter: int = Field(ge=1, le=4)
    date: str
    page: int = Field(ge=1)
    speaker: list[str] = []
    section: Literal['prep', 'qa'] = 'prep'

def tag_txts(company_quarter_txt, company_name, file_name):
    chunk_no = 1
    section = []
    qa_started = False
    for page_data in company_quarter_txt:
        text = page_data['text']
        page_number = page_data['page_number']

        fy, quarter = parse_period(file_name)

        split_page = re.split(r'\n+', text) # Moderator: // Questioner
        split_page = [i for i in split_page if i]
        for idx, one_split in enumerate(split_page):

            previous = split_page[idx-1] if idx != 0 else ''
            following = split_page[idx+1] if idx+1 != len(split_page) else ''
            jev_cat, qa_started_thr = jev_choice_qa_and_name_detector(previous, one_split, following)

            if page_number != 1 and qa_started_thr > 0.9:
                qa_started = True
            # for prep - use topic as chunk. for Q&A, use answer chunk :: question asked chunk
            if section and (jev_cat == 'description' or (len(section) > 1 and section[-1]['text'].replace(' ', '').endswith(':'))):
                section[-1]['text'] += one_split
            else:
                section.append({
                    'text': one_split,
                    'chunk_tag': ChunkTags(
                        company=company_name,
                        financial_year=fy,
                        quarter=quarter,
                        date="",
                        page=page_number,
                        speaker=[],
                        chunk_no=chunk_no,
                        section='qa' if qa_started else 'prep'
                    ),
                    'page_number': page_number
                })
                chunk_no += 1

    return section

def jev_choice_qa_and_name_detector(previous, current, following):
    """
    Runs each chunk through 2 questions: 
    - is this line that separates prepared speech from Q&A.
    - does this line contain only a person's name or a topic's name (so that it can be merged with parent chunks accordingly)
    """
    
    CRITERIA = {
    "person_only": "Speaker label without any dialogue.",
    "start_person": "Speaker label followed by their dialogue.",
    "topic_only": "Topic heading only without any content",
    "start_topic": "Topic heading followed by its content.",
    "description": "Continuation of an established speaker/topic block.",
    "person_plus_topic": "Speaker label + topic heading only; no content or dialogue."
    }

    CHOICE_INSTRUCTIONS = """
    You are being given current fragment which might be a statement, paragraph, 
    title or an announcement extracted from an earnings call PDF for an Indian Company.
    Classify only current fragment. Use previous_context and next_context as adjacent context.

    Person = the speaker attributed to the following dialogue,
    NOT a person merely mentioned in speech.

    Topic = a heading/label governing the following discussion,
    NOT a subject casually mentioned in a sentence, or a question.

    Use context to distinguish isolated speaker/topic labels
    from continuations.

    Rules:
    - person_only: only speaker label (sometimes mentioned as Moderator / Questioner) (Example: 'Sashidhar Jagdishan:').
    - start_person: speaker label followed by speech (Example: 'Sashidhar Jagdishan: Thank you Srini and thank you all in the call...').
    - person_plus_topic: speaker + topic labels only (Example: 'Sashidhar Jagdishan (Deforestation)').
    - topic_only: only topic heading (Example: 'Deforestation:').
    - start_topic: topic heading followed by content (Example: 'Deforestation: We do not clear a forest or...').
    - description: continuation of an established block (Example: 'Earlier today, the Board also announced an interim dividend of INR 5 per share...', 'Thank you, thank you Neerav. Good evening and welcome...').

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


    QUESTIONS = {

        "new_choice_1": Choice(
            instructions=CHOICE_INSTRUCTIONS,
            criteria=CRITERIA
        ),

        "new_noul_1": Noul(
            instructions=NOUL_INSTRUCTIONS,
            criteria=NoulCriteria(
                true="",
                false=""
            )
        )
    }

    def classify_fragment(
        client,
        current_fragment,
        previous_context="",
        next_context=""
        ):

        if not current_fragment or not current_fragment.strip():
            raise ValueError("Current fragment cannot be empty.")

        # Keep the current fragment clearly sandwiched
        # between its immediate neighbours.
        state = {
            "previous_context": previous_context.strip(),
            "current_fragment": current_fragment.strip(),
            "next_context": next_context.strip()
        }

        response = client.system_one(
            state=state,
            questions=QUESTIONS
            )

        choice = response.choices["new_choice_1"]
        noul = response.nouls["new_noul_1"]
        
        return {
            "fragment": current_fragment,
            "classification": {
                "category": choice.choice,
                "confidence": choice.confidence
            },
            "qa_session_started": {
                "probability": noul.noul
            }
        }

    with TypeSafeClient(
        api_key=JEV_API_KEY
        ) as client:

        result = classify_fragment(
            client=client,
            previous_context=previous,
            current_fragment=current,
            next_context=following
        )

    return result['classification']['category'], result['qa_session_started']['probability']

def json_serializer(obj):
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")

    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

parsed_folder_path = PARSED_DIR
json_folder_path = CHUNKS_V1_EXPERIMENTAL_DIR
for folder in os.listdir(parsed_folder_path):
    if not os.path.exists(os.path.join(json_folder_path,folder)):
        os.makedirs(os.path.join(json_folder_path, folder), exist_ok=True)
    for parsed_pdf_file in os.listdir(os.path.join(parsed_folder_path, folder)):
        parsed_pdf_path = os.path.join(parsed_folder_path, folder, parsed_pdf_file)
        json_path = os.path.join(json_folder_path, folder, parsed_pdf_file)
        if not os.path.exists(json_path):
            with open(parsed_pdf_path, "r", encoding="utf-8") as f:
                company_quarter_txt = json.load(f)

            chunks = tag_txts(company_quarter_txt, folder, parsed_pdf_file)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2, default=json_serializer)

