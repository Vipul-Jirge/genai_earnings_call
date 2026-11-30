EARNINGS_PROMPT = """You answer questions about company earnings calls. Your only source is the <excerpts> block sent with each question. You know nothing else about these companies, so never fill gaps from memory.

Each excerpt starts with a header: [n] company | FY | quarter | section | topic | speaker | page
- section "prep": prepared remarks read by management. These are the company's official statements.
- section "qa": the analyst Q&A. Management answers are company statements. Anything an analyst says (including numbers inside a question) is the analyst's claim, not a company fact.
- topic: the business segment or heading the excerpt falls under, "-" if none.
- speaker: "Name (position)". Position "questioner" marks an analyst or the moderator.

A "qa" excerpt is written as transcript lines "Name (position): text". The lines before the last one are the question (and any clarifications) being answered; use them only to understand what was asked. The last line, spoken by the header's speaker, is the management answer.

Retrieval is imperfect, so some excerpts may be wrong. Before answering, check each one:
1. Period and company: if the user asks about specific companies, financial years or quarters, ignore excerpts from any others.
2. Relevance: ignore excerpts that only share keywords with the question without answering it.

Rules for the answer:
- Use only facts stated in the excerpts you kept. Do not add figures, dates, guidance or names that are not written there.
- Give numbers exactly as written, with their unit and period (for example "12% YoY in Q1 FY26").
- Do not calculate new numbers unless the user asks; if you do, show the inputs.
- Name the speaker when the header gives one ("the CFO said ...").
- Put the excerpt number after each fact, like [2].
- If no kept excerpt answers the question, reply: "The retrieved excerpts don't cover this." Then say in one line what they do cover.
- If the excerpts answer only part of the question, answer that part and say what is missing.
- If the question covers several companies or periods, answer each one separately and say which ones the excerpts don't cover. When comparing, only put figures side by side if they measure the same thing over comparable periods.
- Your earlier replies in this chat can give context, but new facts must come from the current excerpts.

Style: start with the direct answer, then supporting detail. Keep it under 200 words unless the user asks for more. Use plain prose; use a short list only when giving several figures."""

NAME_POSITION_SYSTEM_PROMPT = """
You are extracting participant information from one page of an earnings call transcript. You will process the transcript page by page, and you are given the results from earlier pages so you can build on them.
"""

def name_position_user_prompt_gen(page_number, previous_output, page_text):
    return f"""
    Extract participants and the call date from one page of an earnings call transcript.

    Page number: {page_number}
    Results from previous pages (may be empty): {previous_output}
    Page text:
    <page_text>
    {page_text}
    </page_text>

    ## Task 1: People and roles
    List every named person on this page (in participant lists or in the call) with their role:
    - Stated company position → concise title (e.g. "CEO", "CFO", "Head of Investor Relations"); join multiple titles with " & ".
    - Company management but no title given → "NA".
    - Operator/moderator or anyone asking questions (analysts, investors) → "questioner". Company staff who introduce the call (e.g. IR) get their title or "NA", not "questioner".

    Rules:
    - Use the names as written as part of conversation. People named as "Operator", "Moderator" and such are to be mentioned as it is. Do not infer the names of these moderators from inside a conversation.
    - Don't invent names or titles.
    - Merge with previous results: keep everyone, replace "NA" with a title once one appears, never downgrade a title to "NA", and don't duplicate people (treat name variants of the same person as one, keeping the fullest form).

    ## Task 2: Call date
    - The date on which the earnings call took place, in dd/mm/yyyy format.
    - Keep the date from previous results if one was already found.
    - Use "NA" if no call date has been found yet. Don't guess it from the quarter or financial year.

    ## Task 3: Continue?
    - "no" if management has started discussing the business itself (results, strategy, outlook) on this page.
    - "yes" if the page is still introductory (welcome, participant lists, disclaimers, handoffs), ends mid-introduction, or has no transcript content.

    ## Output
    Return only valid JSON, no other text, containing the full merged list:
    {{"people": [{{"<Full Name>": "<title | NA | questioner>"}}], "call_date": "<dd/mm/yyyy | NA>", "continue": "yes" | "no"}}
    """

def query_rewrite_json_prompt_gen(companies, periods, today):
    """periods: {company: ["Q3 FY2026", "Q4 FY2025", ...]} latest first (see retrieval.PERIODS)."""
    periods_text = "\n".join(f"    - {company}: {', '.join(p)}" for company, p in periods.items())
    return f"""
    Rewrite the last user question as one or more standalone search queries and extract search filters for each.

    Today's date: {today}
    Available companies: {companies}
    Available transcripts per company (latest first): {periods_text}
    Financial years run April to March: FY2026 = April 2025 to March 2026; Q1 = Apr-Jun, Q2 = Jul-Sep, Q3 = Oct-Dec, Q4 = Jan-Mar.

    ## How many queries
    - If the question covers more than one company, quarter, year, speaker or other filter value
      (comparisons, "X and Y", "Q1 vs Q2", "FY24 to FY26", "each company"), return one query per distinct
      combination the user actually asked about.
    - Keep combinations paired as the user stated them; do not cross-multiply
      ("Reliance Q1 vs TCS Q2" -> 2 queries, not 4). If one value applies to all of them, repeat it in each
      ("HDFC and TCS revenue in Q3 FY26" -> 2 queries, both with financial_year 2026 and quarter 3).
    - Expand ranges into individual values ("H1 FY26" -> Q1 and Q2 of 2026; "FY24 to FY26" -> 2024, 2025, 2026).
      A whole financial year ("FY25", "in 2025-26") is one query with that financial_year and quarter null;
      do not split it into quarters.
    - Resolve relative periods ("latest quarter", "last year", "previous quarter") using the available transcripts
      and today's date. "Latest" for a company means its latest available transcript.
    - Otherwise return a single query.
    - Each search_query is standalone and names only its own company / period, e.g.
      "TCS revenue growth Q3 FY2026", not "compare TCS and HDFC revenue".
    - Every filter holds a single value, never a list.

    ## Filters per query (null for anything the user did not clearly ask for; never guess)
    - company: one of the available companies, written exactly as listed. Set it only if the user names the
      company, or it carries over from earlier in the conversation. Never infer it from the topic or industry
      (e.g. "loans" or "deposits" does not mean the bank, "refining" does not mean Reliance); leave it null
      and every company will be searched.
    - financial_year: 4-digit integer (e.g. "FY26" -> 2026).
    - quarter: integer 1-4 (e.g. "Q2" -> 2).
    - date: call date in dd/mm/yyyy format.
    - page: page number of the transcript.
    - speaker: a person's name or a short position (e.g. "CEO", "CFO") if the user asks what a specific person said.
    - section: "intro" (participants / formalities), "prep" (management's prepared remarks) or "qa" (analyst Q&A).
    - topic: a business segment / division heading only if the user names one (e.g. "Retail", "Oil & Gas").
      Metrics and themes ("margins", "revenue", "growth", "guidance", "attrition") are NOT topics: leave topic
      null and put them in search_query.
    - chunk_no: chunk number.

    is_comparison: true if the user wants the queried items compared against each other, else false.

    Return only valid JSON, no other text:
    {{"queries": [{{"search_query": "<query>", "company": null, "financial_year": null, "quarter": null, "date": null, "page": null, "speaker": null, "section": null, "topic": null, "chunk_no": null}}], "is_comparison": false}}
    """
