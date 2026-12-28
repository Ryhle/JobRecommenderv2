# NOC Career Mapper

JobRecommenderv2 is a local prototype for exploring Canadian National Occupational Classification (NOC) 2021 occupation groups. Upload a PDF resume or paste its text to receive five ranked NOC suggestions, with example job titles and employment requirements.

> This is an exploratory tool, not an official NOC classification, immigration assessment, job posting service, or eligibility decision. Verify the appropriate NOC and requirements using official sources.

## How it works

1. The API reads the NOC 2021 Version 1.0 elements dataset and groups its descriptions by occupation code.
2. The resume is split into sections and chunks. Experience and skills are weighted more heavily than education and other sections.
3. By default, the recommender combines TF-IDF matching with sentence embeddings from `all-mpnet-base-v2`. A heuristic education penalty can affect the ranking. A lighter whole-resume TF-IDF baseline is also available.
4. The React interface displays the top five occupation groups. Rankings are not confidence scores or proof that a person meets the requirements.

When the server runs on your computer, the model and resume are processed locally. If the app is hosted elsewhere, resumes are sent to that server. This prototype lacks the security controls needed for public deployment.

## Prerequisites

- Python 3.9 or newer and `pip`.
- Node.js 20 or newer and `npm`.
- The NOC dataset in `dataset/`.
- The sentence-transformer model in `models/all-mpnet-base-v2/`. **The model is Git-ignored and is not included in a fresh clone.**

## Setup

The commands below are for PowerShell, run from the project root.

### 1. Install the Python dependencies

Create and activate a virtual environment outside the project folder, or use an existing environment with the required packages:

```powershell
python -m venv ..\noc-career-mapper-venv
..\noc-career-mapper-venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

### 2. Download the model once

If `models/all-mpnet-base-v2/` is missing, download and save the public model locally:

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device='cpu', token=False).save(r'models\all-mpnet-base-v2')"
```

This step requires internet access and several hundred megabytes of disk space. It downloads the model from Hugging Face; it does not send a resume. Once saved, the recommender loads this local copy.

### 3. Install frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

## Run the application

On Windows, after completing setup, double-click `start-servers.bat` or run `.\start-servers.bat` from the project root. The launcher builds the React frontend and starts one FastAPI server. Open <http://127.0.0.1:8000/> once the server is ready; close its window to stop it.

The launcher uses an active virtual or Conda environment if available, then the documented virtual environment, a local Anaconda `tf` environment, or Python on `PATH`. It checks that port 8000 is available before starting.

Alternatively, build the frontend and start the server manually:

From the project root, with the Python environment activated:

```powershell
cd frontend
npm run build
cd ..
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. Choose **Upload PDF** or **Paste text**, then select **Explore my matches**. Expand a result to see example titles and requirements.

The first request loads the model and embeds the NOC descriptions, so it can take a while. Later requests reuse the loaded model while the API is running. Stop the server with `Ctrl+C` in its terminal.

### Frontend development

For Vite's live updates, run the API as above and start Vite in a second terminal:

```powershell
cd frontend
npm run dev
```

Open the localhost URL printed by Vite, normally <http://127.0.0.1:5173/>. Vite proxies `/api` requests to FastAPI on port 8000. Rebuild the frontend before using the single-server view after changing React files.

### Vercel frontend

The root `vercel.json` builds the React frontend when the Vercel project root is set to the repository root. It does not deploy FastAPI or the model. Deploy FastAPI separately and set the rewrite destination in `vercel.json` to the backend's public HTTPS origin followed by `/api/:path*`. Do not use the frontend's own URL as the backend origin.

The backend receives uploaded resumes and needs appropriate security and privacy controls before public use.

### Lightweight Render backend

The Render deployment can use the notebook's whole-resume TF-IDF baseline without PyTorch, sentence-transformers, or a model download. Set the Render service's Root Directory to the repository root (leave it blank), then use:

Build command:

```bash
pip install -r backend/requirements-render.txt
```

Start command:

```bash
NOC_RECOMMENDER_MODE=tfidf uvicorn backend.app:app --host 0.0.0.0 --port $PORT
```

Remove the previous model-download build command. The first request fits the TF-IDF index; later requests reuse it while the process remains running. Render's free instance has limited memory, so successful deployment and inference must still be verified. The default local mode remains `hybrid`, using `backend/requirements.txt` and the local model.

### Input limits

- PDF: maximum 5 MB and 30 pages; password-protected PDFs are not supported.
- Resume text: 40 to 100,000 characters.
- PDFs must contain extractable text. Scanned documents need OCR before upload.

## Evaluation and limitations

The analysis notebook compares the original TF-IDF baseline with the experimental hybrid on a Kaggle resume dataset. In the recorded held-out run, category hit@5 was 61.5% for the baseline and 62.3% for the hybrid across 1,243 resumes.

These are **category-level proxy metrics**, not verified NOC classification accuracy: the Kaggle labels are broad categories manually mapped to NOC codes, and one identical resume appeared on both sides of the split. Results can change with the mapping, data, and model settings. The education heuristic can also misinterpret qualifications and must not be used as an eligibility filter.

See [`ipynb/data_analytics.ipynb`](ipynb/data_analytics.ipynb) for the analysis and [`ipynb/noc_recommender.py`](ipynb/noc_recommender.py) for the hybrid recommender. Running the notebook's Kaggle cells requires `kagglehub` and internet access.

## Project layout

```text
backend/       FastAPI endpoints and API tests
dataset/       NOC 2021 elements CSV
frontend/      React and Vite application
ipynb/         Analysis notebook and recommendation logic
models/        Local model files (Git-ignored)
sample resume/ Local sample resumes (Git-ignored)
backup/        Local workflow backups (Git-ignored)
```

## Tests

From the project root, with the Python environment activated:

```powershell
python -m pip install pytest httpx
python -m pytest backend\test_app.py
cd frontend
npm run build
```

## Troubleshooting

- **Cannot reach the application:** Confirm FastAPI is running on port 8000. For Vite development, it must also be running for `/api` requests.
- **Frontend build not found:** Run `npm run build` in the `frontend` folder, then open the FastAPI URL.
- **Model not found:** Complete the one-time model download above and keep the files in `models/all-mpnet-base-v2/`.
- **No readable PDF text:** Try a text-based PDF or run OCR first.
- **Slow first search:** The first request prepares the selected recommender. The API health endpoint only confirms that the server is reachable; it does not initialize the recommender.

Review files before committing or sharing. `.gitignore` does not remove files already tracked in a repository or erase them from existing Git history.
