**AI Summary (Weekly Reports)**

- Purpose: Generate a stakeholder-friendly weekly summary from large support ticket sets using batch LLM calls and deterministic metrics.

**Key Constraints**
- Batch processing: tickets are split to fit model context.
- Deterministic logic outside LLM: counts, filtering, sorting, aggregation.
- LLM usage: themes, importance, narrative writing only.
- Transparency: each LLM prompt includes why batching is needed and why AI is used.
- Cost control: small configurable batch size; final call uses partial summaries, not raw tickets.

**Setup**
- Python 3.10+
- Dependencies in `pyproject.toml`: `python-dotenv`, `requests`.
- Create a `.env` file (same folder as `main.py`):

```
API_URL=https://api.openai.com/v1
API_KEY=your_api_key_here
MODEL=glm-4.6
BATCH_SIZE=8
```

To use z.ai, set `API_URL` to its OpenAI-compatible endpoint and keep `MODEL=glm-4.6`.

**Data**
- Input: `data/tickets.json` (array of ticket objects).

**Run**
```bash
uv sync
python main.py --input data/tickets.json --out output/weekly_report.md
```

Mock mode (no API calls):
```bash
python main.py --mock --input data/tickets.json --out output/weekly_report.md
```

Custom batch size or endpoint:
```bash
python main.py --batch-size 6 --api-url https://api.z.ai/v1 --model glm-4.6
```

**Output**
- Writes `output/weekly_report.md` with:
	- Executive report (LLM narrative using partial summaries)
	- Deterministic metrics (priority/status/customer counts)
	- Partial summaries per batch

**Notes**
- Numeric statistics are computed by Python only.
- Final LLM call uses partial summaries, not raw tickets.
