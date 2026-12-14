# Pitch outline: Route Evidence Assistant (Pristina), 5 minutes

Use for the Phase 2 workshops or the Phase 3 pitch, and as the storyline for any slides attached in Phase 1.
Every number below is on **synthetic** data; say so on slide 4 and in the video.

## Slides (7 slides, about 40 seconds each)

1. **Problem:** Pristina already collects transit, traffic, GPS and complaint data, but planners like Gent assemble the evidence by hand, system by system, so route reviews lag behind new neighbourhoods like Fatlume's.
2. **Solution:** a local tool where a planner asks in Albanian, Serbian or English and gets an answer with every source row cited, plus "Review suggested" flags he accepts or dismisses (image: `docs/screenshots/pristina-1-ask-albanian.png`).
3. **How it maps to the MVP:** retrieval in three languages, cited evidence, 5 flag rules raising 8 flags, human accept or dismiss with an exported memo, GIS and planning documents left out as the use case asks (image: `docs/screenshots/pristina-3-flag-cards.png`).
4. **Why it can be trusted:** the model never does arithmetic and never writes evidence; code computes every number, copies every citation and says "not in the sources" when that is true; all demo data is synthetic and labelled (image: `docs/screenshots/pristina-7-review-memo.png`).
5. **What we measured:** 50 planner questions in four language forms went from 0.44 to 1.00 with the planner tools (our own templates; a planner-written set is month 1), 30 multilingual document questions at 0.983, a clean Linux rerun, 678 tests.
6. **Cost and scale:** one small open model (1.4 GB) on one ordinary machine, no licence or per-question fee, about USD 55-155 a month per city by our estimate; each new city reuses the code and gets its own box so data stays local.
7. **Plan and ask:** 6 months with the Mobility Department (real exports, pseudonymised complaints, sign-in, planner test set, supervised use, measured time per review), a two-person team (team lead and lead engineer, data and evaluation engineer); we ask for the prototype grant and a data-access contact.

## 60-second video script: planner demo

Record the local page at http://127.0.0.1:8000 with the model server running. Start from a clean state (delete `demo/pristina/state/`).

| Time | On screen | Voice-over |
|---|---|---|
| 0-6 s | The page, yellow "SYNTHETIC DEMO DATA" banner, status line | "This is Route Evidence Assistant, a planner tool for Pristina. All data here is synthetic." |
| 6-18 s | Click the Albanian example chip, Ask. Answer: 22 complaints on line 5. Scroll the evidence lines | "A planner asks in Albanian: how many complaints for line 5? The answer cites the file, the row and the record, so he can check it in seconds." |
| 18-26 s | Click the Serbian Cyrillic chip, Ask. Answer: 9 for line 8 | "The same works in Serbian, in Cyrillic or Latin script, and in English." |
| 26-40 s | Scroll to the flag cards. Open the line 2 punctuality card (about 62 percent on time against 75 percent) | "The tool also flags where a review may be needed. Line 2 ran on time about 62 percent of the time against a 75 percent threshold. It suggests a review. It never recommends a change." |
| 40-50 s | Accept line 2 with a note; dismiss zone Z3 with "Already in the 2027 network plan"; open the map | "The planner decides. He accepts this one with a note and dismisses that one. The map shows new zones with no stop within 400 metres." |
| 50-60 s | Click "Download review-memo.md", show the memo | "One click exports a review memo with every flag, its evidence, the decision and the note. It runs offline on the city's own computer. Evidence in seconds, decisions stay with people." |
