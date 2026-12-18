from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Resume ↔ Job Match",
    page_icon="🎯",
    layout="wide",
)


SKILL_BANK = [
    "Python",
    "SQL",
    "R",
    "Java",
    "C++",
    "JavaScript",
    "Pandas",
    "NumPy",
    "Scikit-learn",
    "TensorFlow",
    "PyTorch",
    "Keras",
    "NLP",
    "spaCy",
    "NLTK",
    "Machine Learning",
    "Deep Learning",
    "Data Science",
    "Data Analysis",
    "Statistics",
    "Data Visualization",
    "Matplotlib",
    "Seaborn",
    "Power BI",
    "Tableau",
    "Excel",
    "ETL",
    "Data Engineering",
    "Big Data",
    "Spark",
    "Hadoop",
    "AWS",
    "Azure",
    "Google Cloud",
    "Docker",
    "Kubernetes",
    "Git",
    "Linux",
    "FastAPI",
    "Flask",
    "Django",
    "Streamlit",
    "REST API",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Airflow",
    "dbt",
    "MLOps",
    "Computer Vision",
    "Generative AI",
    "Large Language Models",
    "Prompt Engineering",
    "Feature Engineering",
    "A/B Testing",
]
SKILL_BANK = sorted(set(SKILL_BANK), key=str.lower)


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract selectable text from a PDF. Scanned PDFs need OCR first."""
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def clean_text(text: str) -> str:
    """Lowercase text and remove punctuation that is not useful for matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_skills(text: str, skills: list[str]) -> list[str]:
    """Find whole skill names or phrases in the supplied text."""
    normalized = clean_text(text)
    found = []

    for skill in skills:
        normalized_skill = clean_text(skill)
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(normalized_skill)
            + r"(?![a-z0-9])"
        )
        if re.search(pattern, normalized):
            found.append(skill)

    return found


def compare_texts(
    resume: str,
    job: str,
    skills: list[str] | None = None,
) -> tuple[float, list[str], list[str], list[str]]:
    """
    Compare two texts with TF-IDF and cosine similarity.

    The score is a text similarity measure, not an ATS score.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
    )

    try:
        vectors = vectorizer.fit_transform(
            [clean_text(resume), clean_text(job)]
        )
        score = float(
            cosine_similarity(vectors[0], vectors[1])[0, 0] * 100
        )
    except ValueError:
        score = 0.0

    skill_list = skills or SKILL_BANK
    resume_skills = find_skills(resume, skill_list)
    job_skills = find_skills(job, skill_list)

    matching = [skill for skill in job_skills if skill in resume_skills]
    missing = [skill for skill in job_skills if skill not in resume_skills]

    return score, matching, missing, resume_skills


def job_skill_coverage(
    matching: list[str],
    missing: list[str],
) -> float | None:
    """Calculate the share of detected job skills found in the resume."""
    total_job_skills = len(matching) + len(missing)

    if total_job_skills == 0:
        return None

    return len(matching) / total_job_skills * 100


def ats_readability_checks(resume: str) -> list[tuple[str, bool]]:
    """
    Run basic text checks.

    These checks do not represent a real ATS evaluation.
    """
    text = resume.strip()
    normalized = clean_text(text)

    has_email = bool(
        re.search(r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}", text)
    )

    common_headings = ("experience", "education", "skills", "projects")
    has_common_heading = any(
        re.search(
            r"(?<![a-z0-9])" + heading + r"(?![a-z0-9])",
            normalized,
        )
        for heading in common_headings
    )

    return [
        ("Selectable resume text is available", bool(text)),
        ("An email address is present", has_email),
        ("A common resume section heading is present", has_common_heading),
    ]


def make_suggestions(
    missing: list[str],
    resume_skills: list[str],
) -> list[str]:
    suggestions = []

    if missing:
        skill_names = ", ".join(missing[:6])
        suggestions.append(
            "If you have relevant experience with "
            + skill_names
            + ", add concrete evidence such as a project, result, or tool used."
        )

    if not resume_skills:
        suggestions.append(
            "Use standard names for tools and skills you genuinely know "
            "so they can be identified in the resume text."
        )

    suggestions.extend(
        [
            "Tailor the summary and project bullets to the role using "
            "accurate language from the job description.",
            "Add measurable outcomes to relevant experience, such as time "
            "saved, accuracy improved, or data volume handled.",
            "Keep important skills in selectable PDF text. Image-only or "
            "scanned resumes cannot be read without OCR.",
        ]
    )

    return suggestions


def main() -> None:
    st.title("Resume ↔ Job Match")
    st.caption(
        "A transparent, local-first tool for exploring how resume text "
        "aligns with a job description."
    )
    st.info(
    "This tool extracts resume text, compares it with a job description "
    "using TF-IDF, highlights matching and missing skills, and suggests "
    "resume improvements with basic readability checks."
    
    )

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("1 · Add your inputs")

        pdf = st.file_uploader(
            "Resume (PDF)",
            type=["pdf"],
            help=(
                "Text-based PDFs work best. Scanned documents need OCR "
                "before upload."
            ),
        )

        pdf_resume_text = ""

        if pdf:
            try:
                pdf_bytes = pdf.getvalue()
                pdf_resume_text = extract_pdf_text(pdf_bytes)

                if pdf_resume_text:
                    page_count = len(PdfReader(io.BytesIO(pdf_bytes)).pages)
                    st.success(f"Extracted text from {page_count} page(s).")
                else:
                    st.warning(
                        "No selectable text found. This may be a scanned "
                        "PDF; run OCR and upload it again."
                    )
            except Exception as exc:
                st.error(f"Could not read this PDF: {exc}")

        with st.expander("Or paste resume text"):
            pasted_resume_text = st.text_area(
                "Resume text",
                height=180,
                key="resume_paste",
            )

        resume_text = pasted_resume_text.strip() or pdf_resume_text

        jd_upload = st.file_uploader(
            "Or upload a job description (.txt)",
            type=["txt"],
        )

        sample_jd_path = (
            Path(__file__).parent
            / "samples"
            / "data_analyst_job_description.txt"
        )
        job_text_default = sample_jd_path.read_text(encoding="utf-8")

        if jd_upload:
            try:
                job_text_default = jd_upload.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("Please save the job description as UTF-8 text.")

        job_text = st.text_area(
            "Job description",
            value=job_text_default,
            height=220,
        )

        custom_skills = st.text_input(
            "Extra skills to look for (comma separated)",
            placeholder="e.g. Snowflake, GitHub Actions",
        )

        extra_skills = [
            skill.strip()
            for skill in custom_skills.split(",")
            if skill.strip()
        ]
        known_skill_names = {skill.lower() for skill in SKILL_BANK}
        skills = SKILL_BANK + [
            skill
            for skill in extra_skills
            if skill.lower() not in known_skill_names
        ]

        analyze = st.button(
            "Analyze match",
            type="primary",
            use_container_width=True,
            disabled=not bool(resume_text.strip() and job_text.strip()),
        )

    with right:
        st.subheader("2 · Review the comparison")

        if analyze:
            score, matching, missing, resume_skills = compare_texts(
                resume_text,
                job_text,
                skills,
            )
            suggestions = make_suggestions(missing, resume_skills)

            st.session_state["result"] = (
                score,
                matching,
                missing,
                resume_skills,
                suggestions,
            )

        if "result" not in st.session_state:
            st.markdown(
                "Upload or paste a resume, review the job description, "
                "then select **Analyze match**."
            )
        else:
            score, matching, missing, resume_skills, suggestions = (
                st.session_state["result"]
            )

            st.metric("TF-IDF text similarity", f"{score:.1f}%")
            st.progress(int(round(score)))
            st.caption(
                "Computed from unigram and bigram TF-IDF vectors "
                "with cosine similarity."
            )

            coverage = job_skill_coverage(matching, missing)
            coverage_display = (
                f"{coverage:.1f}%" if coverage is not None else "N/A"
            )

            st.metric("Job-skill coverage", coverage_display)
            st.caption(
                "Share of detected job skills also found in the resume "
                "text; this is not an ATS score."
            )

            with st.expander("Basic ATS readability checks"):
                st.caption(
                    "These checks are informational; they do not predict "
                    "hiring outcomes."
                )
                for label, passed in ats_readability_checks(resume_text):
                    mark = "✓" if passed else "○"
                    st.write(f"{mark} {label}")

            first_column, second_column = st.columns(2)
            first_column.metric("Matching job skills", len(matching))
            second_column.metric("Job skills not found", len(missing))

            st.markdown("#### Skills found in both")
            st.write(
                ", ".join(matching)
                if matching
                else "No shared skills from the current skill list were detected."
            )

            st.markdown("#### Job skills not found in resume text")
            st.write(
                ", ".join(missing)
                if missing
                else "No missing skills from the current skill list were detected."
            )

            with st.expander("All skills detected in resume"):
                st.write(
                    ", ".join(resume_skills)
                    if resume_skills
                    else "No listed skills detected."
                )

            st.markdown("#### Suggestions")
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")

            job_skills = sorted(
                set(find_skills(job_text, skills)),
                key=str.lower,
            )
            report = pd.DataFrame({"Job skill": job_skills})
            report["Status"] = report["Job skill"].apply(
                lambda skill: "Match" if skill in matching else "Not found"
            )

            st.download_button(
                "Download skill comparison CSV",
                report.to_csv(index=False).encode("utf-8"),
                "skill_comparison.csv",
                "text/csv",
            )

    st.divider()
    st.caption(
        "Privacy: processing happens in this app session; resume contents "
        "are not sent to an external API. For scanned PDF OCR, use an "
        "offline OCR tool before upload."
    )


if __name__ == "__main__":
    main()