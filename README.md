# Resume ↔ Job Match

A small, local-first Streamlit app that compares resume text with a job description. It extracts selectable text from PDFs, detects skills using a transparent editable list, computes TF-IDF cosine similarity, and reports skills found in both documents, job skills not found in the resume, and practical editing suggestions.

> The percentage is a text similarity measure. It is not an ATS score, hiring probability, or measure of candidate quality.

## Quick start (Windows)

1. Install [Python 3.10 or newer](https://www.python.org/downloads/). During installation, enable **Add Python to PATH**.
2. Extract the ZIP to a folder you can find, such as `Documents\resume_job_matcher`.
3. Open that folder in File Explorer, click the address bar, type `powershell`, and press Enter.
4. Create and activate a private Python environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` in that same window, then activate again.

5. Install packages and start the app:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   streamlit run app.py
   ```

6. A browser tab opens. Upload a text-based PDF resume, or paste resume text, review/edit the sample job description, and click **Analyze match**.

The first package installation needs an internet connection. After installation, the app runs locally and does not use a paid API.

## Try the included sample

`sample_resume.pdf` is a generated sample resume. `samples/data_analyst_job_description.txt` is preloaded in the app. There is also a plain text resume at `samples/sample_resume.txt` for quick copying into the paste box.

See `screenshots/dashboard-preview.png` for an illustrative preview of the results layout. The displayed example metrics are sample values.

## What the score means

The app lowercases and lightly normalizes text, creates unigram and bigram TF-IDF vectors, and calculates their cosine similarity. A value closer to 100% means the two text vectors share more weighted terms. It does not judge qualifications and may be affected by document length, wording, and repeated terms.

Skill detection checks for whole-phrase matches against the built-in list in `app.py`; this is intentionally easy to inspect. Add role-specific names in **Extra skills to look for**. It does not infer synonyms or validate skill proficiency. Missing means “not found in the extracted text,” not “candidate does not have this skill.”

## Run the checks

After installing the requirements, run `python -m unittest discover -s tests`. The checks cover sample PDF extraction, skill matching, missing skills, and empty input handling.

## PDF notes

Text-based PDFs work best. If the app finds no text, the PDF may be a scan or image. Run OCR with an offline tool and upload the resulting searchable PDF. Complex columns and unusual layouts can affect extraction.

## Project files

```text
resume_job_matcher/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── sample_resume.pdf
├── screenshots/
│   └── dashboard-preview.png
└── samples/
    ├── data_analyst_job_description.txt
    └── sample_resume.txt
```

## GitHub

Create an empty repository on GitHub, then from this project folder:

```powershell
git init
git add .
git commit -m "Build resume and job description matcher"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your repository's URL. Never commit private resumes or secrets.

## Privacy

The app processes uploaded content within the local Streamlit process and does not call external APIs. Do not publish personal resumes in the repository. Streamlit's local server is intended for use on your own computer.
