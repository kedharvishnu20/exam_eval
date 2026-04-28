import json

import pandas as pd
import streamlit as st

from app_services import (
    RESULTS_DIR,
    call_model,
    format_key_prompt,
    get_grade,
    image_to_groq_content,
    list_results,
    list_subjects,
    load_all_results,
    load_answer_key,
    save_answer_key,
    save_result,
)


PAGE_OPTIONS = ["Upload Answer Key", "Grade Students", "View Results", "Reports"]


ANSWER_KEY_PROMPT = """Extract the answer key from this image.
Return ONLY this JSON:
{"questions":[{"q":1,"answer":"...","max_marks":0,"keywords":["..."],"partial_marks":0}]}
Rules:
- keywords: key concepts needed for full marks
- partial_marks: 0 if no partial credit
- For MCQ/OMR: answer is the option letter only (A/B/C/D)"""


GRADING_PROMPT_TEMPLATE = """You are a strict grader. Detect image type (handwritten/omr/pdf_typed) and grade.

Answer Key:
{key_prompt}

For OMR: detect filled bubbles. For handwritten/typed: match semantically using keywords.

STRICT RULES for JSON output:
- No apostrophes or single quotes anywhere (write Newtons law, not Newton's law)
- No contractions (write do not, not dont)
- No single-quoted phrases like 'equal and opposite', write equal and opposite instead
- Use double quotes only for all JSON strings
- No trailing commas

Return ONLY this JSON, nothing else:
{{"type":"...","questions":[{{"q":1,"marks":0,"max":0,"verdict":"Correct|Partial|Incorrect","feedback":"..."}}],"total":0,"max_total":{total_max}}}"""


def render_sidebar():
    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Go to:", PAGE_OPTIONS)
        st.divider()
        subjects = list_subjects()
        if subjects:
            st.success(f"{len(subjects)} exam key(s) stored")
            with st.expander("Stored subjects"):
                for s in subjects:
                    st.write(f"• {s}")
        else:
            st.warning("No answer keys yet.")
        st.divider()
        st.caption("Images auto-compressed to fit Groq limits")
    return page


def render_upload_answer_key():
    st.header("Upload Answer Key")
    st.info("Upload once per exam. All students will be graded against this key.")

    col1, col2 = st.columns(2)
    with col1:
        subject = st.text_input("Exam / Subject name", placeholder="e.g. science_chapter3")
    with col2:
        uploaded_key = st.file_uploader("Answer key image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_key:
        st.image(uploaded_key, caption="Answer Key Preview", use_container_width=True)

    if st.button("Extract & Store Answer Key", disabled=not (subject and uploaded_key), type="primary"):
        with st.spinner("Extracting answer key from image..."):
            try:
                uploaded_key.seek(0)
                image_url = image_to_groq_content(uploaded_key)

                answer_key = call_model(ANSWER_KEY_PROMPT, image_url)
                answer_key["subject"] = subject
                save_answer_key(subject, answer_key)

                st.success(f"Answer key stored for **{subject}**!")
                st.subheader("Extracted Key Preview")
                for q in answer_key["questions"]:
                    with st.expander(f"Q{q['q']} — {q['max_marks']} marks"):
                        st.write(f"**Answer:** {q['answer']}")
                        if q.get("keywords"):
                            st.write(f"**Keywords:** {', '.join(q['keywords'])}")
                        if q.get("partial_marks", 0) > 0:
                            st.write(f"**Partial:** {q['partial_marks']} marks")

            except Exception as e:
                st.error(f"Error: {e}")


def render_grade_students():
    st.header("Grade Multiple Students")

    subjects = list_subjects()
    if not subjects:
        st.error("No answer keys found. Upload one first.")
        st.stop()

    subject = st.selectbox("Select exam", subjects)
    st.divider()
    st.subheader("Add Students")
    st.caption("Add one or more students with their answer sheets below.")

    if "students" not in st.session_state:
        st.session_state.students = [{"name": "", "file": None}]

    def add_student():
        st.session_state.students.append({"name": "", "file": None})

    def remove_student(i):
        st.session_state.students.pop(i)

    for i in range(len(st.session_state.students)):
        col1, col2, col3 = st.columns([2, 3, 1])
        with col1:
            st.session_state.students[i]["name"] = st.text_input(
                f"Student {i+1} Name",
                value=st.session_state.students[i]["name"],
                key=f"name_{i}",
                placeholder="e.g. Rahul",
            )
        with col2:
            st.session_state.students[i]["file"] = st.file_uploader(
                f"Answer sheet {i+1}",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"file_{i}",
            )
        with col3:
            st.write("")
            st.write("")
            if st.button("Remove", key=f"del_{i}", help="Remove student"):
                remove_student(i)
                st.rerun()

    st.button("Add Another Student", on_click=add_student)
    st.divider()

    valid = len(st.session_state.students) > 0 and all(
        s["name"].strip() and s["file"] for s in st.session_state.students
    )

    if st.button("Grade All Students", disabled=not valid, type="primary"):
        answer_key = load_answer_key(subject)
        key_prompt = format_key_prompt(answer_key)
        total_max = sum(q["max_marks"] for q in answer_key["questions"])
        progress_bar = st.progress(0, text="Starting...")
        results_summary = []

        for idx, student in enumerate(st.session_state.students):
            name = student["name"].strip()
            progress_bar.progress(idx / len(st.session_state.students), text=f"Grading {name}...")

            try:
                student["file"].seek(0)
                image_url = image_to_groq_content(student["file"])

                prompt = GRADING_PROMPT_TEMPLATE.format(key_prompt=key_prompt, total_max=total_max)

                result = call_model(prompt, image_url)
                result["student"] = name
                result["percentage"] = round((result["total"] / result["max_total"]) * 100, 1)

                save_result(subject, name, result)

                results_summary.append(result)
                st.toast(f"{name}: {result['total']}/{result['max_total']} ({result['percentage']}%)")

            except Exception as e:
                st.error(f"Failed for {name}: {e}")

        progress_bar.progress(1.0, text="All done!")

        if results_summary:
            st.success(f"Graded {len(results_summary)} student(s) successfully!")
            st.subheader("Quick Summary")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Student": r["student"],
                            "Marks": f"{r['total']}/{r['max_total']}",
                            "Percentage": f"{r['percentage']}%",
                            "Grade": get_grade(r["percentage"]),
                        }
                        for r in results_summary
                    ]
                ),
                use_container_width=True,
            )
            st.session_state.students = [{"name": "", "file": None}]


def render_view_results():
    st.header("View Student Results")

    subjects = list_subjects()
    if not subjects:
        st.error("No exams found.")
        st.stop()

    subject = st.selectbox("Select exam", subjects)
    df = load_all_results(subject)

    if df.empty:
        st.warning("No results yet for this exam. Grade some students first.")
        st.stop()

    selected = st.selectbox("Select student", ["— Select —"] + df["Student"].tolist())

    if selected != "— Select —":
        row = df[df["Student"] == selected].iloc[0]
        with (RESULTS_DIR / row["_file"]).open(encoding="utf-8") as f:
            result = json.load(f)

        pct = result["percentage"]
        grade = get_grade(pct)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Marks", f"{result['total']}/{result['max_total']}")
        m2.metric("Percentage", f"{pct}%")
        m3.metric("Grade", grade)
        m4.metric("Sheet Type", result.get("type", "N/A").capitalize())
        st.progress(int(pct), text=f"{pct}% scored")

        st.subheader("Question-wise Breakdown")
        for q in result["questions"]:
            label_icon = "Correct" if q["verdict"] == "Correct" else "Partial" if q["verdict"] == "Partial" else "Incorrect"
            with st.expander(f"{label_icon} Q{q['q']} — {q['marks']}/{q['max']} marks ({q['verdict']})"):
                st.write(f"**Feedback:** {q['feedback']}")

        st.divider()
        st.download_button(
            label="Download Result JSON",
            data=json.dumps(result, indent=2),
            file_name=f"{subject}_{selected}_result.json",
            mime="application/json",
        )


def render_reports():
    st.header("Exam Reports")

    subjects = list_subjects()
    if not subjects:
        st.error("No exams found.")
        st.stop()

    subject = st.selectbox("Select exam", subjects)
    df = load_all_results(subject)

    if df.empty:
        st.warning("No results yet for this exam.")
        st.stop()

    st.divider()

    st.subheader("Class Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Students", len(df))
    c2.metric("Class Average", f"{df['Percentage'].mean():.1f}%")
    c3.metric("Highest Score", f"{df['Percentage'].max():.1f}%")
    c4.metric("Lowest Score", f"{df['Percentage'].min():.1f}%")
    c5.metric("Pass Rate (≥40%)", f"{(df['Percentage'] >= 40).sum()}/{len(df)}")

    st.divider()

    st.subheader("All Students Marks")
    display_df = df.drop(columns=["_file"]).sort_values("Percentage", ascending=False).reset_index(drop=True)
    display_df.index += 1
    st.dataframe(display_df, use_container_width=True)

    st.divider()

    st.subheader("Visual Reports")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Grade Distribution**")
        grade_counts = df["Grade"].value_counts().reindex(["A", "B", "C", "D", "F"], fill_value=0)
        st.bar_chart(pd.DataFrame({"Students": grade_counts}))

    with chart_col2:
        st.markdown("**Score per Student**")
        score_df = df[["Student", "Percentage"]].sort_values("Percentage", ascending=False)
        st.bar_chart(score_df.set_index("Student"))

    st.divider()

    st.subheader("Per-Question Analysis")
    answer_key = load_answer_key(subject)
    if answer_key:
        q_data = {}
        for fname in list_results(subject):
            with (RESULTS_DIR / fname).open(encoding="utf-8") as f:
                r = json.load(f)
            for q in r.get("questions", []):
                qn = f"Q{q['q']}"
                if qn not in q_data:
                    q_data[qn] = {"correct": 0, "partial": 0, "incorrect": 0}
                v = q["verdict"].lower()
                if v == "correct":
                    q_data[qn]["correct"] += 1
                elif "partial" in v:
                    q_data[qn]["partial"] += 1
                else:
                    q_data[qn]["incorrect"] += 1

        q_df = pd.DataFrame(
            [
                {
                    "Question": k,
                    "Correct": v["correct"],
                    "Partial": v["partial"],
                    "Incorrect": v["incorrect"],
                }
                for k, v in sorted(q_data.items())
            ]
        )
        st.dataframe(q_df, use_container_width=True)
        st.caption("Questions with high Incorrect count may need re-teaching.")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="Download Marks CSV",
            data=display_df.to_csv(index=False),
            file_name=f"{subject}_report.csv",
            mime="text/csv",
        )
    with col2:
        full_report = {
            "subject": subject,
            "total_students": len(df),
            "class_average": round(df["Percentage"].mean(), 1),
            "highest": df["Percentage"].max(),
            "lowest": df["Percentage"].min(),
            "pass_rate": f"{(df['Percentage'] >= 40).sum()}/{len(df)}",
            "students": display_df.to_dict(orient="records"),
        }
        st.download_button(
            label="Download Full Report JSON",
            data=json.dumps(full_report, indent=2),
            file_name=f"{subject}_full_report.json",
            mime="application/json",
        )


def render_page(page):
    if page == "Upload Answer Key":
        render_upload_answer_key()
    elif page == "Grade Students":
        render_grade_students()
    elif page == "View Results":
        render_view_results()
    elif page == "Reports":
        render_reports()
    else:
        st.warning("Unknown page selected.")