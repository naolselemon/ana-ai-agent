# User interface for Anna, the AI Coach for Entrepreneurs
# This file sets up a Streamlit app to interact with the AI coach   

import streamlit as st
from lang_chain import get_chain  

# streamlit set title for the app
st.title("Anna: AI Coach for Entrepreneurs")

qa = get_chain()  

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle new user input
if prompt := st.chat_input("Ask about your business idea..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        result = qa.invoke({"question": prompt})
        response = result["answer"]
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
