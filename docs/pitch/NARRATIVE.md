# Narrative application: Route Evidence Assistant for Pristina (submission version)

**Use case:** Use Case 1, Pristina, Kosovo\*: Transit Route Planning AI Assistant. One use case only, as rule 7 requires.
**Submit through:** the IEEE Humanitarian Technologies GenAI for Good Funding Portal.
**Deadline:** 23:59 EST, Sunday 13 December 2026 (IEEE server clock) = 04:59 UTC and 10:29 IST, Monday 14 December 2026.

\* References to Kosovo shall be understood to be in the context of Security Council resolution 1244 (1999).

---

## 1. Problem
*Criterion: Use Case Alignment. Target: 150-180 words.*

Pristina is growing fast. New residential areas, shifting travel patterns and rising traffic mean bus routes need
review more often. The city already collects the data: the Smart City Platform, the Public Transport Management
and Monitoring Platform with the Trafiku Urban app, the Traffic Monitoring Platform and the GPS Tracking System.

The gap is evidence synthesis, not data collection. A mobility planner like Gent checks these systems one at a
time and assembles the evidence by hand. Most of his time goes into gathering and comparing data rather than
planning. Route reviews fall behind the city's growth, and the lag is worst in new neighbourhoods, where
conditions change fastest. Residents like Fatlume, on the city's edge, would take the bus to work if a route
matched their commute, but nobody has the evidence in one place to see that the route no longer fits.

Most municipal records are in Albanian, with some in Serbian and English, so any tool has to work in all three.

## 2. Solution
*Criterion: Use Case Alignment and Technical Approach. Target: 180-220 words.*

**Route Evidence Assistant** is a local web page for mobility planners. It does three things.

1. **Answers questions with sources.** A planner asks in Albanian, Serbian (Latin or Cyrillic script) or English,
   for example "Sa ankesa janë regjistruar gjithsej për linjën 5?" ("How many complaints were recorded for
   line 5?"). The answer comes with the file, row and quoted record of every piece of evidence it used.
2. **Flags routes, stops and zones for review.** Five transparent rules mark where the evidence suggests a
   review. Each flag says "Review suggested" and shows its evidence and threshold. It never recommends a change.
3. **Keeps the planner in charge.** The planner accepts or dismisses each flag with a note, then exports a
   review memo with every flag, its evidence, the decision and the note.

It runs offline on one ordinary computer with a small open model. No city or resident data leaves the
municipality, and there is no licence or per-question fee.

**Status:** a working prototype exists. Pristina's transit data is not public, so the prototype runs on a
**synthetic** data pack shaped like the real sources. Connecting the real exports with the Mobility Department
is month 1 of the plan.

See figures 1 to 7 (section 12).

## 3. Alignment with the Pristina use case
*Criterion: Use Case Alignment (20%). Target: 300-340 words including the table.*

| MVP feature in the use case | What the prototype does today (synthetic data) | Planned with the city |
|---|---|---|
| Natural-language evidence retrieval in Albanian, Serbian, English | Questions in Albanian, Serbian Latin, Serbian Cyrillic and English over routes and schedules, punctuality, traffic counts and complaints. Common planner questions are answered by fixed code in the language of the question (figures 1, 2) | Real exports from the transport, traffic and GPS platforms (months 1-2) |
| Evidence summaries with source attribution | Every answer lists file, row and the quoted record. These lines are copied from the data by code, never written by the model | Same, on real records |
| Route review flagging | Five rules: low punctuality on a line, many complaints on a line, many complaints at a stop, long scheduled waits at peak, new residential zones with no stop within 400 m. On the synthetic pack they raise 8 flags, each with its evidence rows and threshold (figures 3, 5) | Thresholds set with planners; new rules co-designed in workshops |
| Human-in-the-loop decision-making | Accept or dismiss each flag with a note; export a review memo (figures 4, 6) | Sign-off workflow agreed with the department |
| GIS layers and planning documents out of MVP scope | Respected. The zone check uses only stop coordinates and zone outlines | The engine already reads PDF reports, spreadsheets and map layers, so these can be added in a later phase |

**Personas.** Gent gets one place to ask, with a source trail his supervisor can check. Fatlume's case is what the
uncovered-zone rule looks for: a new neighbourhood with no stop within walking distance.

**Optional features** (resident feedback dashboard, social media sentiment, cross-department records) are not
built. When asked about data it does not hold, such as social media sentiment, fares or passenger boardings, the
tool says the sources do not contain it.

## 4. Impact and pilot metrics
*Criterion: Impact Potential (25%). Target: 270-300 words.*

**Expected value** (from the use case's own benefit list; not yet measured):
- **Planners:** evidence for a route review gathered in one place, the same way each time, with a source trail.
  The aim is that Gent spends his time on judgement, not on collecting data.
- **Residents:** new neighbourhoods without a stop within walking distance are flagged as soon as the data shows
  them, so cases like Fatlume's reach a planner sooner. Routes that keep pace with growth can make the bus a real
  alternative to driving, which helps congestion and air quality.
- **The city:** existing oversight is kept. Every review leaves a record of the evidence used and the decision
  taken, and that knowledge stays with the department when staff change.

**Pilot measures.** No time saving is claimed yet. The baseline is measured in month 1.

| Measure | How it is measured | Target to agree with the department |
|---|---|---|
| Minutes to assemble the evidence for one route review | Timed by hand in month 1, then with the tool in months 5-6 | To be agreed with the city (for example a 50% reduction) |
| Share of answers whose cited evidence the planner confirms as correct | Planner checks a sample each week | To be agreed with the city |
| Share of "not in the sources" answers that were correct | Planner checks each one | To be agreed with the city |
| Flags reviewed, accepted, dismissed | Counted from the exported memos | Reported, no target |
| Planner satisfaction | Short survey in month 6 | Reported, no target |

**Reuse.** The code is open (Apache-2.0) and the flag rules are plain configuration, so other municipalities in the
region can run it on their own data (see section 8).

## 5. Technical approach
*Criterion: Technical Approach (35%). Length today: about 670 words (the blind and real-data results added about 200); if the portal limit is lower, shorten the measurement bullets first.*

**Principle: the language model never does arithmetic and never writes evidence.** Small open models are
unreliable at both, so we keep them out of those jobs. Every answer is checkable, and costs stay low.

**How a question is answered:**
1. **Read the sources.** Each file type has a dedicated reader (CSV, timetables in the GTFS format, spreadsheets,
   map layers, PDF). Every record keeps its exact location: file and row, sheet and cell, or page.
2. **Planner tools first.** Common planner questions are recognised by keyword patterns in Albanian, Serbian
   (both scripts) and English, and answered by fixed code: on-time share of a line in a given week, complaints per
   line, stop or category, stops served by a line, headways, traffic at a junction, zones without a nearby stop.
   No model call is needed and the rows used are cited.
3. **General engine for everything else.** Search combines keyword matching with multilingual meaning-based
   retrieval. For table questions the model writes a small query (filters, grouping, total or average) restricted
   to the table's real column names, and code runs it. For text, the model copies a value and the passage it came
   from; values used in a calculation are checked against that passage before code computes the result.
4. **Say "not in the sources" when that is true**, and list what was checked.
5. **Flags come from computed indicators**, with all thresholds in one configuration, never from the model.

**Model and hardware.** One open model, Qwen3.5-2B (1.94 billion parameters, Apache-2.0, 1.4 GB file in 4-bit
form), run locally with llama.cpp. The prototype runs on a laptop with a 4 GB graphics card. A machine without a
graphics card also works, more slowly.

**How we incorporate GENIE.AI.** GENIE.AI, ITU's open-source framework for public-sector generative AI (built on GovStack, deployable on premises), is the platform the pilot runs on. GENIE.AI provides the planner-facing layer: the assistant interface, sign-in and roles for authorised planners, conversation history and the deployment on the municipal server. Our engine plugs in behind it as the answering service for route-review questions: GENIE.AI passes the planner's question to it, and it returns the cited answer, the review flags and the memo. The open model is served locally for both, so no data leaves the city. In month 2 GENIE.AI is installed on the municipal server following ITU's installation guide and our engine is connected as its route-review service; month 3 is buffer.

**What we have measured (all on synthetic data, scored by our own scripts):**
- **Pristina evaluation set, 50 questions** (Albanian 17, Serbian Latin 10, Serbian Cyrillic 9, English 14): the
  general engine alone scored 0.44; with the planner tools, 1.00. We wrote these questions from templates, so
  1.00 shows the tools work on the question types we designed for, not on unseen questions. 332 generated
  variants and about 120 rephrasings also pass. A test set written by planners is the first task of month 1.
- **Blind tests on new phrasings, 30 questions each**, written by a separate author and frozen before scoring: the
  first blind set scored 0.50, which showed the planner tools were fitted to our own wording. We then generalised
  the vocabulary and time handling (not the answers) and froze a second blind set before that work: it scored
  **0.70** (Albanian 0.90, Serbian Cyrillic 0.80, English 0.70, Serbian Latin 0.20). The first set now scores
  0.93, but its failures guided the fixes, so only the 0.70 counts as a blind result. Serbian Latin and
  distance questions between named stops are the weakest areas and are the first fixes after the grant.
- **Multilingual document benchmark, 30 questions** in English, Albanian, Ukrainian and Macedonian: 0.983 on the
  laptop with a graphics card (at most 2 model calls and 114 generated tokens per question, about 5 minutes for
  all 30). A clean rerun on Linux without a graphics card scored 0.950 (at most 3 calls and 663 tokens per
  question, 21 minutes).
- **First run on real competition questions** (Zindi Train set, 9 long multi-part questions from UK, Finnish and
  other city data): the first run scored 0.00 on our strict scorer. After general fixes (not answers fitted to single
  questions) the same 9 questions score 0.85; this is not a blind result, because the failures guided the fixes.
  Real questions are much harder than our synthetic ones, and this is why month 1 starts with a test set from
  Pristina staff rather than more synthetic data.
- 678 automated tests pass, and an audit log records every failure found and how it was fixed.

**Phase 1 technical assessment.** The same engine is our entry to the technical assessment on Zindi (600 questions
over Pristina, Rivne and Skopje sources). There the limits of 15 model calls and 12,000 generated tokens per
question are enforced in code and every model call is logged.

## 6. Responsible AI and data protection
*Criterion: Impact Potential (responsible, inclusive design). Target: 200-250 words.*

**Built today:**
- The tool suggests reviews. It never decides, and never recommends or changes a route.
- Every number is computed by code, and every answer cites its records.
- It says "not in the sources" rather than guessing.
- It runs on the city's own hardware. The demo accepts connections only from the same machine and sends no data
  to outside services.
- Albanian and Serbian (both scripts) are tested alongside English.
- Synthetic data is labelled on screen and in every exported memo.

**Known bias.** People who complain are not always the people who are underserved. Complaint flags therefore sit
in the same list as punctuality and coverage flags, never alone, and thresholds will be reviewed with planners.

**Planned for the pilot (not built yet):**
- sign-in for authorised planners only (the demo has no login);
- personal details in complaints removed or pseudonymised before they become searchable;
- all data kept on a municipal server, with a retention rule agreed with the city;
- compliance with Kosovo's Law on Personal Data Protection (No. 06/L-082), with the department's data
  protection contact involved from month 1.

## 7. Team
*Criterion: Team Capability (20%). Target: 150-250 words.*

Two-person team: a team lead and lead engineer, and a data and evaluation engineer.

**What the team has already built and shown:**
- a working question-answering system over municipal documents and data, entered in the Phase 1 technical
  assessment, with enforced compute limits, logged model calls and a clean rerun on Linux;
- a working route-review prototype for Pristina: questions in Albanian, Serbian and English, cited answers,
  review flags, and a human accept or dismiss step with an exported memo;
- careful engineering: 678 automated tests and an audit log of every fix.

## 8. Plan, budget and sustainability
*Criterion: Technical Approach (feasibility) and Impact Potential. Target: 550-620 words including tables; cut the cost table first if space is short.*

**Plan for the prototype (USD 10,000 grant):**

| Month | Milestone |
|---|---|
| 1 | Data inventory and access terms with the Mobility Department (route and schedule exports, GPS punctuality, traffic counts, complaints); baseline timing of one route review by hand; about 100 test questions written with planners in Albanian, Serbian and English |
| 2 | Readers for the real exports; removal or pseudonymisation of personal details in complaints; sign-in for authorised planners |
| 3 | Flag thresholds and new rules agreed with planners; planner page updated from their feedback |
| 4 | Evaluation on the planners' question set, per language; fixes; security review; installation on a municipal server |
| 5-6 | Supervised use in real route reviews; report on the pilot measures in section 4 |

**Indicative grant budget:**
- one on-premises machine with a graphics card, about USD 2,500-3,500 (if the city provides a server, this moves
  to development);
- development and evaluation, about USD 5,500;
- planner workshops and translation checks, about USD 1,000.

**Business viability.**

*Who pays.* The IEEE grant pays for the prototype (USD 10,000) and the innovation award for the pilot (up to
USD 30,000, through December 2027). After the pilot, the municipality pays only for running one machine, which
fits an IT operating budget. Rolling out to more cities is a natural fit for UNDP regional programmes and donor
digital-government funds. The code stays free (Apache-2.0); the team can earn from paid setup and support per
city.

*Running cost per city per month (estimates; assumptions below):*

| | GPU box | CPU-only box | Existing municipal server |
|---|---|---|---|
| Hardware | USD 1,500-3,000, spread over 36 months: USD 42-83 | USD 800-1,200 over 36 months: USD 22-33 | USD 0 |
| Electricity | about 100 W average, 73 kWh: about USD 11 | about 40 W, 29 kWh: about USD 4 | marginal |
| Upkeep (IT staff, 2-4 h) | USD 30-60 | USD 30-60 | USD 30-60 |
| **Total per month** | **about USD 85-155** | **about USD 55-100** | **about USD 30-60** |
| Answer time when the model is needed | seconds (about 8 s per question measured on a 4 GB laptop card) | 30 s to a few minutes (about 39 s per question across 4 parallel workers, measured) | depends on the server |

Questions handled by the planner tools need no model call and answer at once on either box. Flags and memos never
need the model.

*Assumptions:* the model needs 4 GB of graphics memory or 8 GB of RAM (1.4 GB model file plus working memory);
a department of 5 planners asking about 100 questions a day, about half needing the model, which is about 33
minutes of compute a day on the CPU box; electricity at USD 0.15 per kWh; IT staff at USD 15 per hour; hardware
written off over 3 years. Prices are typical retail ranges, not quotes. There are no licence or per-question fees.

*Break-even:* at an assumed planner cost of USD 10 per hour, USD 55-155 a month equals 6-16 planner hours a
month. The pilot measures in section 4 will show whether the tool saves more than that.

*Scaling to more cities:* the code, flag rules and language handling are reused as they are. Each city gets its
own machine so its data stays local. Per city the work is readers for its exports, thresholds agreed with its
planners, and a local test set: an estimated 4-6 weeks of engineering (assumption). The document engine already
handles Ukrainian and Macedonian; planner question templates exist today for Albanian, Serbian and English only.

## 9. Risks and how we handle them
*Criterion: Technical Approach (feasibility). Target: 150-200 words.*

| Risk | How we handle it |
|---|---|
| Real data differs from the synthetic pack, or access takes time | Start in month 1 with whatever the department can export; each new format needs a reader, not a redesign. Until then the demo stays labelled synthetic |
| A wrong answer is trusted | Code-computed numbers, cited records on every answer, "not in the sources" when evidence is missing, and the planner decides |
| Personal data in complaints | Pseudonymised before indexing (month 2), data kept on the municipal server, sign-in for authorised staff |
| Albanian and Serbian quality, in both scripts | Tested today on all four language forms; the month 1 test set is written by planners in each language |
| Flags reflect complaint bias | Complaint flags listed with punctuality and coverage flags, never alone; thresholds reviewed with planners |
| Dependence on one vendor | Open source, documented, reproducible from setup scripts, runs on ordinary hardware |
| GENIE.AI integration takes longer than planned | Our engine already runs on its own with a planner page, so the pilot is not blocked; the connection is a thin service interface |

## 10. Open source and licences
*Criterion: Impact Potential (open-source design) and rule 9. Target: 60-100 words.*

All our code is under Apache-2.0. No component is GPL or AGPL: most are Apache-2.0, MIT or BSD, and two small
support libraries (certifi, tqdm) are MPL-2.0, which allows use in Apache-2.0 projects. The model and the embedding
model are Apache-2.0, and PDF reading uses pypdfium2 and pdfplumber (we replaced a copyleft PDF library to meet
rule 9). No model was fine-tuned, so no training data needs publishing (rule 9c).

Repository: https://github.com/abhi-0404/cityqa-pristina

## 11. Figures

Files in `docs/screenshots/` (all 7 exist as of 13 Dec; check again before attaching or linking):

1. ![Albanian question with a cited answer](../screenshots/pristina-1-ask-albanian.png) Albanian question, answer and
   evidence lines (file, row, quoted record).
2. ![Serbian question with a cited answer](../screenshots/pristina-2-ask-serbian-cyrillic.png) Serbian question answered in
   Serbian, with evidence.
3. ![Review suggested flags](../screenshots/pristina-3-flag-cards.png) The 8 "Review suggested" flags, highest severity first.
4. ![Planner notes on flags](../screenshots/pristina-4-accept-with-note.png) The planner accepts or dismisses flags with notes.
5. ![Map of stops and uncovered zones](../screenshots/pristina-6-map.png) Map: uncovered new zones and the flagged stop.
6. ![Exported review memo](../screenshots/pristina-7-review-memo.png) Exported review memo with evidence, decisions and notes,
   marked synthetic on its first line.
7. ![A dismissed flag with a planner note](../screenshots/pristina-5-dismiss-with-note.png) A flag dismissed with a
   planner note.
