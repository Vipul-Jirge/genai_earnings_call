# Notes

## Plan of Attack:
- Gather Earnings Call PDFs data of 4 quarters of 4 companies (Done)
- Convert PDFs to chunks and flag each file as chunked / unchunked
- PDF to text conversion using 
- Chunking strategy: 
-- Use regex based seperators from known patterns + get LLM based person+titles -> pass person+titles to jev classifier and dynamically store (append) the remaining names in name-position dict.
-- Join text based on jev classification
-- chunk tags retrieved from LLM (yet to add LLM summary for bm25 - if needed) and data to be stored as embeds
-- Prep chunks to break into 500 tokens / 100 overlap manually since we're contextually embedding.
-- QA chunks will be retrieved along with questions whenever QA answer is relevant

## Tried, failed and modified:
- Light weight Chunking based on markdown format doesnt work for all the scenarios - created a new strategy.
- Voyage contextual embedding with 512 doesnt retrieve well for few sample queries. 1024 works well, but since contextual embedding is done at file level, if a query is done accross all Quarters, a reranker is needed.
- Added QA & Prep sections to quantify the credibility, since Q&A might be less reliable as it's not prepped -- It's not used yet.
- Threshold cut off by using arbitrary queries like: What is the nation's GDP growth?, What did timmy have for lunch?, What is the Address of HDFC?

## TODO:
- Do better chunking: who said what, perfect line breaks, break down large chunks into smaller ones with overlap (but keep the metadata along with the speaker same.)
- Rewrite query every time and mention quarter, FY, speaker if asked speciically in the query; then match with metadata to filter (done)
- Add users, map permissions and attach to the RAG
- Retrieval Eval (Add sub-pointers)
- The memory should exclude answers that say "The retrieved excerpts don't cover this."
- The analysis part in the conversation goes missing; Prompt could be slightly leniant on excerpts not recovered and respond depending on previous responses. (check if it's needed - create scenarios. One with adding numbers has passed.)
- To retrieve n times chunks, where n is no of files post filters.
- This causes confusion: for the parts whose answers are in say Q3 quarter, but they're mentioned in the query as Q2, chunks only from Q2 are fetched.