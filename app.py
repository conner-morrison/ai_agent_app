import streamlit as st
from agent_graph import graph

st.set_page_config(page_title="AI Research Agent")

st.title("AI Research Assistant")

st.write("Ask research questions and get structured reports.")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("Ask a research question")

if user_input:

    result = graph.invoke({
        "question": user_input
    })

    answer = result["final_answer"]

    st.session_state.history.append(("You", user_input))
    st.session_state.history.append(("AI", answer))


for role, message in st.session_state.history:

    if role == "You":
        st.markdown(f"**You:** {message}")
    else:
        st.markdown(f"**AI:** {message}")