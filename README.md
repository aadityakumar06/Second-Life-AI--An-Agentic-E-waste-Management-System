# Second Life AI 🌿
### Agentic E-Waste Decision & Valuation System (LangGraph)

**Second Life AI** is an agentic e-waste triage and circular-economy decision system built for a university Agentic AI course project. It automates the appraisal, hazard detection, condition grading, economic valuation, partner routing, and communication drafting for discarded consumer electronics and salvageable spare components.

---

## 🏛️ Core Design Principle: *"The LLM Perceives, The Rules Decide"*

- **Perception Layer (LLM):** The vision-capable LLM analyzes user photos and notes to identify the item, spot physical hazards, grade physical condition (A through E), and draft formal communications. The LLM **never** invents prices, rupee figures, hazard advice, or partner names.
- **Decision Layer (Deterministic Rules Engine):** Pure Python code evaluates deterministic depreciation, repair costs, salvage economics, and partner matching using standardized CSV datasets (`devices.csv`, `depreciation.csv`, `repair_costs.csv`, `parts.csv`, `hazards.csv`, `partners.csv`).
- **Untested Components Guarantee:** Internal device components (e.g., RAM, SSD, internal battery) cannot be verified from a closed device photograph. They are listed from `parts.csv` and strictly labeled `tested: false` (*"untested, check at the parts buyer"*). Only visible parts (screen, charger) are judged from the photo.

---

## 🔄 Graph Architecture & Flow

The system is constructed with a stateful compiled LangGraph (`SLState`) featuring checkpointer persistence (`MemorySaver`) and two interactive human-in-the-loop pause points (`interrupt()`):

1. **Clarification Interrupt (`clarify`):** Triggers if identification confidence is `< 0.6` (up to 2 times).
2. **Approval Interrupt (`human_approval`):** Pauses before action execution, enabling the user to `approve`, `edit` (with feedback notes, up to 2 revisions), or `reject`.

```mermaid
graph TD;
    __start__([Start]) --> identify;
    identify -->|confidence < 0.6| clarify;
    clarify --> identify;
    identify -->|confidence >= 0.6| safety_check;
    safety_check -->|hazard detected| action_recycle;
    safety_check -->|no hazard| assess;
    assess --> estimate;
    estimate --> decide;
    decide -->|repair| action_repair;
    decide -->|resell| action_resell;
    decide -->|donate| action_donate;
    decide -->|harvest_parts| action_harvest;
    decide -->|recycle| action_recycle;
    action_repair --> human_approval;
    action_resell --> human_approval;
    action_donate --> human_approval;
    action_harvest --> human_approval;
    action_recycle --> human_approval;
    human_approval -->|edit| action_repair;
    human_approval -->|edit| action_resell;
    human_approval -->|edit| action_donate;
    human_approval -->|edit| action_harvest;
    human_approval -->|edit| action_recycle;
    human_approval -->|approve / reject| impact;
    impact --> __end__([End / Output Saved]);
```

Graph diagrams are exported to `outputs/graph.png` and `outputs/graph.mmd`.

---

## 📁 Project Structure

```
Second Life AI/
  data/
    devices.csv             # Device classes, base new prices, unit weights
    depreciation.csv        # Age band multipliers and condition grade multipliers
    repair_costs.csv        # Repairable faults, min/max costs, after-repair grades
    partners.csv            # Certified simulated partners (shops, NGOs, recyclers, buyers)
    hazards.csv             # Physical hazard signs and mandatory safety advice
    parts.csv               # Component salvage values and photo visibility flags
  test_cases/
    tc1.jpg, tc1.txt ... tc6.jpg, tc6.txt   # Standard benchmark inputs
  langgraph_app/
    __init__.py
    config.py               # Environment configuration, model factory, paths
    data.py                 # CSV loading, caching, and lookup helpers
    rules.py                # Pure-Python valuation and decision rules (Rules 1-10)
    schemas.py              # Pydantic v2 schemas and LangGraph SLState
    prompts.py              # Vision and text prompt templates
    nodes.py                # One function per LangGraph state node
    graph.py                # StateGraph assembly, conditional routing, checkpointer
    checklists.py           # Static data-safety checklists by category
  app_gradio.py             # Interactive single-page Gradio UI
  run_cases.py              # Automated test runner for TC1-TC6 with interrupt handling
  outputs/                  # Output JSON records (TC1.json - TC6.json) and graph diagram
  tests/
    test_rules.py           # Pytest unit tests for all decision and valuation rules
    test_workflow.py        # Pytest integration tests for routing, schema, data helpers
  langgraph.json            # LangGraph Studio configuration
  requirements.txt
  .env.example
  README.md
```

---

## ⚙️ Setup & Installation

### 1. Requirements
- Python 3.11+
- Virtual environment (recommended)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Open `.env` and configure your vision model provider and API key:
```env
MODEL_PROVIDER=google_genai
PRIMARY_MODEL_NAME=gemini-3.5-flash-lite
FOLLOWUP_MODEL_1=gemini-3.6-flash
FOLLOWUP_MODEL_2=gemini-3.5-flash
GOOGLE_API_KEY=your_gemini_api_key_here
```
- **Primary Model (`gemini-3.5-flash-lite`):** High-efficiency vision perception (`identify`, `safety_check`, `assess`).
- **Followup Models (`gemini-3.6-flash` & `gemini-3.5-flash`):** Used for downstream synthesis (`clarify`, algorithmic explanations, action drafts) with automatic fallback resilience.
*(Supports `google_genai`, `openai`, `anthropic`, etc. through `langchain.chat_models.init_chat_model`)*

---

## 🧪 Testing & Execution

### Run Rule Engine Unit Tests
Runs the test suite against pure-Python economic valuation, depreciation, partner matching, and hazard overrides:
```bash
python -m pytest tests/ -v
```

### Run Batch Benchmark (TC1 to TC6)
Executes all 6 standard benchmark test cases end-to-end, exercises both interrupts, logs agent updates, and writes validated outputs to `outputs/`:
```bash
python run_cases.py
```

### Benchmark Cases Overview
| Case | Item Description | Condition / Faults | Expected Path | Validation Check |
| :--- | :--- | :--- | :--- | :--- |
| **TC1** | Mid-range phone, ~2.5 yrs | Cracked screen, patchy touch | `repair` | As-is Rs 2,400; repair Rs 2,000; after-repair Rs 6,800; net gain Rs 2,400 |
| **TC2** | Budget laptop, ~8 yrs | Broken hinge, slow storage | `donate` | As-is Rs 2,100; repair uneconomic; below resale floor (Rs 3,000) |
| **TC3** | Budget phone | Bulging back cover | `recycle` | Immediate safety override for `swollen_battery` hazard |
| **TC4** | Blurry black device, no note | Power bank, ~3 yrs (clarified) | `clarify` → `donate` | Low confidence triggers `clarify` interrupt before routing |
| **TC5** | Budget laptop, ~6 yrs | Dead after liquid spill, screen/charger OK | `harvest_parts` | Unrepairable fault; parts total Rs 4,400 (internal parts untested) |
| **TC6** | Loose laptop RAM stick | Clean, Grade B | `resell` | Component value = 800 × 0.85 = Rs 680 (>= Rs 300 resale floor) |

---

## 🖥️ Interactive Demo UI (Gradio)

Launch the interactive single-page web app:
```bash
python app_gradio.py
```
Open your browser at `http://127.0.0.1:7860`:
- **Item Upload:** Drag and drop any device/part image and add an optional note.
- **Live Streamed Agent Logs:** Real-time visibility into each node's internal deductions.
- **Clarification Dialog:** Automatically pops up when confidence `< 0.6` to request input.
- **Human Review & Approval:** Displays financial breakdown and drafted message with `Approve`, `Edit with Notes`, and `Reject` actions.
- **Final Result Card:** Shows the decision, partner, impact weight diverted, and data wipe checklist (plus parts manifest table for salvage cases).

---

## 🎨 LangGraph Studio

To run and debug with LangGraph Studio:
```bash
langgraph dev
```
The graph is configured via `langgraph.json` pointing to `studio_graph` (without local checkpointer so Studio can provide its native persistence).

---

## 🔒 Security & Privacy

- **Secrets excluded from Git:** The root `.gitignore` excludes `.env`, `.env.*` (while keeping `.env.example`), keys/certificates, local databases, caches, editor settings, and live UI outputs (`outputs/UI_*.json`).
- **Keep the repo private:** `.gitignore` prevents secrets from being tracked — set your GitHub/GitLab repository visibility to **Private** if you want to restrict access to the source code itself.
- **No database or admin IPs:** All pricing, repair, partner, and hazard data are simulated static CSV files in `data/`. Gradio binds strictly to localhost (`127.0.0.1:7860`).
- **Image handling:** Uploaded photos are never saved to disk and are cleared from in-memory checkpoint state when a run completes (`node_impact`). Avoid uploading photos containing personal details, faces, serial/IMEI numbers, or logged-in screens because images are sent to your configured vision LLM provider.
- **Public hosting warning:** Do not expose `app_gradio.py` with `share=True` or `0.0.0.0` without adding authentication, rate limiting, and upload-size caps.

---

## ⚠️ Disclaimer
*All prices, repair quotes, and partner organizations are simulated for academic demonstration. Nothing is actually booked, posted, or paid for.*

