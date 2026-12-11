import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # allow running as a plain script

import pymupdf

from earnings_rag.paths import PARSED_DIR, RAW_DIR


def is_table_border(line):
    """Detect ASCII table borders such as +------+--------+."""
    return bool(re.match(r"^\s*\+(?:[-=]+\+)+\s*$", line))


def is_table_row(line):
    """Detect ASCII table rows, including escaped pipe characters."""
    line = line.strip().replace(r"\|", "|").rstrip("\\").strip()
    return line.startswith("|") and line.endswith("|")


def split_table_row(line):
    """Split a table row into individual cells."""
    line = line.strip().replace(r"\|", "|").rstrip("\\").strip()
    return [cell.strip() for cell in line[1:-1].split("|")]


def clean_text(text):
    """Normalize whitespace while preserving meaningful punctuation."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "-", text)
    return text.strip()


def process_table(table_lines):
    """
    Convert an ASCII table into speaker-based transcript paragraphs.
    """

    groups = []
    current_group = []

    # Step 1: Group physical lines into logical table rows.
    for line in table_lines:

        if is_table_border(line):
            if current_group:
                groups.append(current_group)
                current_group = []

        elif is_table_row(line):
            current_group.append(split_table_row(line))

    if current_group:
        groups.append(current_group)

    paragraphs = []

    current_speaker = None
    current_dialogue = []

    def flush_speaker():
        nonlocal current_speaker, current_dialogue

        if current_speaker:
            dialogue = clean_text(" ".join(current_dialogue))

            if dialogue:
                paragraphs.append(
                    f"{current_speaker}:\n\n{dialogue}"
                )
            else:
                paragraphs.append(f"{current_speaker}:")

        current_speaker = None
        current_dialogue = []

    # Step 2: Reconstruct each logical row.
    for group in groups:

        # Combine wrapped lines in each column.
        num_columns = max(len(row) for row in group)

        cells = []

        for col in range(num_columns):
            column_text = " ".join(
                row[col]
                for row in group
                if col < len(row) and row[col]
            )
            cells.append(clean_text(column_text))

        speaker_text = cells[0] if cells else ""
        dialogue = clean_text(" ".join(cells[1:]))

        # Step 3: Repair speaker names split across columns.
        # Aarthi Subramania | n:Good evening, everyone. -> Aarthi Subramanian: Good evening, everyone.

        if speaker_text and not speaker_text.endswith(":"):

            match = re.match(
                r"^([A-Za-z]{1,3}):\s*(.*)$",
                dialogue
            )

            if match:
                speaker_text += match.group(1)
                dialogue = match.group(2)

        # Step 4: Determine whether this is a new speaker or a continuation of the previous speaker.

        if speaker_text:

            speaker = speaker_text.rstrip(":").strip()

            if current_speaker != speaker:
                flush_speaker()
                current_speaker = speaker

            if dialogue:
                current_dialogue.append(dialogue)

        else:
            # Blank speaker cell means continuation
            # of the previous speaker's dialogue.
            if dialogue:
                if current_speaker:
                    current_dialogue.append(dialogue)
                else:
                    paragraphs.append(dialogue)

    flush_speaker()

    return "\n\n".join(paragraphs)


def convert_ascii_tables(text):
    """
    Find ASCII tables in an entire PDF extraction and replace
    them with normal transcript paragraphs.
    """

    lines = text.splitlines()
    output = []

    i = 0

    while i < len(lines):

        if is_table_border(lines[i]) or is_table_row(lines[i]):

            table_lines = []

            while i < len(lines) and (
                is_table_border(lines[i])
                or is_table_row(lines[i])
            ):
                table_lines.append(lines[i])
                i += 1

            converted = process_table(table_lines)

            if converted:
                output.append(converted)

        else:
            output.append(lines[i])
            i += 1

    # Normalize excessive blank lines.
    result = "\n".join(output)
    result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip()

def remove_txt_in_icons(txt):
    txt = re.sub(r'----- Start of picture text -----.*?----- End of picture text -----', '', txt, flags=re.DOTALL)
    return txt

pdf_folder_path = RAW_DIR
json_folder_path = PARSED_DIR
for folder in os.listdir(pdf_folder_path):
    if not os.path.exists(os.path.join(json_folder_path,folder)):
        os.makedirs(os.path.join(json_folder_path, folder), exist_ok=True)
    for pdf_file in os.listdir(os.path.join(pdf_folder_path, folder)):
        pdf_path = os.path.join(pdf_folder_path, folder, pdf_file)
        json_path = f"{os.path.join(json_folder_path, folder, pdf_file).removesuffix('.pdf')}.json"
        if not os.path.exists(json_path):

            doc = pymupdf.open(pdf_path)

            pages_txt = doc.to_text(header=False,
                            footer = False,
                            ignore_code = True,
                            page_chunks=True
                            )

            all_pages_txt = []
            for page in pages_txt:
                # print(page["text"])
                if "'class': 'table'" in str(page.get("page_boxes")):
                    page_text = convert_ascii_tables(page["text"])
                else:
                    page_text = page["text"]
                cleaned_text = remove_txt_in_icons(page_text)
                all_pages_txt.append({"page_number":page["metadata"]["page_number"],
                                    "text":cleaned_text})

            for page in all_pages_txt:
                print(page["page_number"], page["text"])

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_pages_txt, f, ensure_ascii=False, indent=2)

