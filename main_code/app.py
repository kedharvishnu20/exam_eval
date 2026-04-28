import streamlit as st

from app_pages import render_page, render_sidebar


st.set_page_config(page_title="Worksheet Grader", page_icon="", layout="wide")
st.title("AI Worksheet Grader")
st.caption("Supports handwritten notes, OMR sheets, and typed PDFs · Powered by Groq + Llama 4 Scout")


page = render_sidebar()
render_page(page)