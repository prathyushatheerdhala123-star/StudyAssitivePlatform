import streamlit as st
import pandas as pd
import random
import os
import sys
import ast

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rl_agent.q_learning import QLearningAgent
from models.student_model import StudentModel

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="RL Intelligent Tutor", page_icon="🎓", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3.5em; background-color: #007bff; color: white; font-weight: bold; }
    .question-box { background-color: white; padding: 40px; border-radius: 15px; border-left: 8px solid #007bff; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 20px; }
    </style>
    """, unsafe_allow_html=True)

# ─── DATA & MODEL LOADING ─────────────────────────────────────────────────────
@st.cache_data(ttl=1)
def load_question_bank():
    path = r"D:\Prathyusha\IARE\2nd Year\IV Sem\Project Review\study_rl_project\data\questions.csv"
    if not os.path.exists(path):
        st.error(f"File not found at {path}")
        return pd.DataFrame()
    return pd.read_csv(path)

def load_trained_agent():
    agent = QLearningAgent(epsilon=0.0)
    model_path = r"D:\Prathyusha\IARE\2nd Year\IV Sem\Project Review\study_rl_project\models\q_table.pkl"
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        st.error(f"Model file not found at {model_path}. Please run main.py first!")
    return agent

# ─── SESSION STATE ────────────────────────────────────────────────────────────
if 'student' not in st.session_state:
    st.session_state.student = StudentModel()
    st.session_state.agent = load_trained_agent()

st.session_state.questions = load_question_bank()

if 'current_q' not in st.session_state:
    st.session_state.current_q = None
if 'feedback_given' not in st.session_state:
    st.session_state.feedback_given = False
if 'selected_subject' not in st.session_state:
    st.session_state.selected_subject = "Maths"

# ─── QUESTION SELECTOR ────────────────────────────────────────────────────────
def get_next_question():
    state = st.session_state.student.get_current_state()
    diff_idx = st.session_state.agent.choose_action(state)
    target_difficulty = {0: 'Easy', 1: 'Medium', 2: 'Hard'}[diff_idx]

    all_qs = st.session_state.questions
    subject = st.session_state.selected_subject

    if 'subject' in all_qs.columns:
        subject_pool = all_qs[all_qs['subject'] == subject]
    else:
        subject_pool = all_qs  # fallback: old CSV without subject column

    pool = subject_pool[subject_pool['difficulty'] == target_difficulty]
    if pool.empty:
        pool = subject_pool
    if pool.empty:
        pool = all_qs

    st.session_state.current_q = pool.sample(1).iloc[0]
    st.session_state.feedback_given = False
    st.session_state.last_result = None

if st.session_state.current_q is None and not st.session_state.questions.empty:
    get_next_question()

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Student Analytics")

    m_level = st.session_state.student.mastery
    m_text = ["🌱 Novice", "📐 Intermediate", "🏆 Expert"][m_level]
    st.markdown(f"### Current Level: **{m_text}**")
    st.metric("Current Streak", f"{st.session_state.student.streak} 🔥")

    st.divider()

    # ── Subject Selector ──────────────────────────────────────────────────────
    st.markdown("### 📚 Select Subject")
    subject_choice = st.radio(
        "Pick the subject you want to practice:",
        options=["Maths", "Physics", "Chemistry"],
        index=["Maths", "Physics", "Chemistry"].index(st.session_state.selected_subject),
        key="subject_radio"
    )
    if subject_choice != st.session_state.selected_subject:
        st.session_state.selected_subject = subject_choice
        st.session_state.student = StudentModel()   # reset progress on subject switch
        st.session_state.current_q = None
        get_next_question()
        st.rerun()

    st.divider()

    # ── Q-Value Chart ─────────────────────────────────────────────────────────
    st.markdown("### 🤖 RL Agent Brain (Q-Values)")
    st.caption("Higher bar = Agent's preferred difficulty for your current state.")
    q_vals = st.session_state.agent.get_q_values(
        st.session_state.student.get_current_state()
    )
    q_chart = pd.DataFrame(q_vals, index=["Easy", "Medium", "Hard"], columns=["Confidence Score"])
    st.bar_chart(q_chart)

    st.divider()

    # ════════════════════════════════════════════════════════════════════════
    #  GRAPH 1 — Questions trained per subject
    # ════════════════════════════════════════════════════════════════════════
    st.markdown("### 📊 Graph 1: Questions per Subject")
    st.caption("Total questions in the training dataset per subject.")

    all_qs = st.session_state.questions
    if not all_qs.empty:
        if 'subject' in all_qs.columns:
            subject_counts = (
                all_qs['subject']
                .value_counts()
                .reindex(["Maths", "Physics", "Chemistry"], fill_value=0)
                .reset_index()
            )
            subject_counts.columns = ["Subject", "Questions"]
            subject_counts = subject_counts.set_index("Subject")
        else:
            subject_counts = pd.DataFrame(
                {"Questions": [len(all_qs)]}, index=["Maths"]
            )
        st.bar_chart(subject_counts)
        # Numeric labels under chart
        for subj, row in subject_counts.iterrows():
            icons = {"Maths": "🔢", "Physics": "⚡", "Chemistry": "🧪"}
            st.markdown(f"{icons.get(subj,'📚')} **{subj}:** {int(row['Questions'])} questions")

    st.divider()

    # ════════════════════════════════════════════════════════════════════════
    #  GRAPH 2 — Easy / Medium / Hard breakdown for selected subject
    # ════════════════════════════════════════════════════════════════════════
    current_subject = st.session_state.selected_subject
    st.markdown(f"### 📊 Graph 2: Difficulty — {current_subject}")
    st.caption(f"Easy / Medium / Hard split for {current_subject} questions.")

    if not all_qs.empty:
        if 'subject' in all_qs.columns:
            subj_qs = all_qs[all_qs['subject'] == current_subject]
        else:
            subj_qs = all_qs

        if not subj_qs.empty:
            diff_counts = subj_qs['difficulty'].value_counts()
            diff_df = pd.DataFrame(
                {"Questions": [
                    diff_counts.get("Easy", 0),
                    diff_counts.get("Medium", 0),
                    diff_counts.get("Hard", 0),
                ]},
                index=["Easy", "Medium", "Hard"]
            )
            st.bar_chart(diff_df)
            icons = {"Easy": "🟢", "Medium": "🟡", "Hard": "🔴"}
            for level in ["Easy", "Medium", "Hard"]:
                st.markdown(f"{icons[level]} **{level}:** {int(diff_counts.get(level, 0))} questions")
        else:
            st.info(f"No {current_subject} questions found. Run fetch_real_questions.py first.")

    st.divider()

    if st.button("🔄 Reset Session"):
        st.session_state.student = StudentModel()
        get_next_question()
        st.rerun()

# ─── MAIN INTERFACE ───────────────────────────────────────────────────────────
subject_icons = {"Maths": "🔢", "Physics": "⚡", "Chemistry": "🧪"}
current_subject = st.session_state.selected_subject

st.title("Context-Aware Intelligent Tutor")
st.markdown(
    "This platform uses **Reinforcement Learning** to adapt problem difficulty "
    "based on your mastery and performance history."
)
st.markdown(
    f"**Currently practicing:** {subject_icons.get(current_subject, '📚')} **{current_subject}**"
)
st.divider()

if st.session_state.questions.empty:
    st.warning("Please ensure your dataset is prepared. Run data/fetch_real_questions.py first.")
else:
    q = st.session_state.current_q

    if q is not None:
        st.markdown(f"""
        <div class="question-box">
            <p style="color:#666; font-weight:bold; text-transform:uppercase; font-size:0.8em;">
                Subject: {q.get('subject', 'Maths')} &nbsp;|&nbsp;
                Topic: {q['skill_name']} &nbsp;|&nbsp;
                Difficulty: {q['difficulty']}
            </p>
            <h2>{q['question_text']}</h2>
        </div>
        """, unsafe_allow_html=True)

        try:
            options = ast.literal_eval(str(q['options']))
        except Exception:
            options = ["Error loading options"]

        user_choice = st.radio("Select the correct answer:", options, index=None, key="q_radio")

        col_sub, col_next = st.columns([1, 1])

        with col_sub:
            if st.button("Submit Answer") and not st.session_state.feedback_given:
                if user_choice:
                    is_correct = (str(user_choice) == str(q['correct_option']))
                    st.session_state.last_result = is_correct
                    diff_map = {"Easy": 0, "Medium": 1, "Hard": 2}
                    st.session_state.student.update_state(is_correct, diff_map[q['difficulty']])
                    if is_correct:
                        st.success(f"🎯 **Correct!** The answer is indeed: {q['correct_option']}.")
                        st.balloons()
                    else:
                        st.error(f"❌ **Incorrect.** The correct answer was: {q['correct_option']}.")
                    st.session_state.feedback_given = True
                else:
                    st.warning("⚠️ Please select an option before submitting.")

        with col_next:
            if st.session_state.feedback_given:
                if st.button("Next Question ➡️"):
                    get_next_question()
                    st.rerun()

st.divider()
st.caption("B.Tech IT IV Semester Project | RL-Based Intelligent Tutoring System")
