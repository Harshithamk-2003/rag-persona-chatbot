import streamlit as st
from main import answer_query, persona

st.title("RAG Persona Chatbot 🤖")

st.write("Ask questions about the user:")

query = st.text_input("Enter your question")

if query:
    response = answer_query(query)
    st.write("Answer:", response)

st.subheader("Extracted Persona")
st.json(persona)