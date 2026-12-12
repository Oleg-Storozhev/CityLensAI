import os
from uuid import uuid4

import httpx
import streamlit as st

API_URL = os.getenv("CITYLENS_API_URL", "http://localhost:9999")

st.set_page_config(
    page_title="CityLens AI",
    page_icon="🏙️",
    layout="wide",
)

st.title("🏙️ CityLens AI")
st.caption("New York City Urban Analytics Assistant")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("CityLens AI")

    if st.button("New chat", use_container_width=True):
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages = []
        st.rerun()

    st.caption("Thread ID")
    st.code(st.session_state.thread_id)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me about New York City..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = httpx.post(
                    f"{API_URL}/chat",
                    json={
                        "message": prompt,
                        "thread_id": st.session_state.thread_id,
                    },
                    timeout=120.0,
                )

                response.raise_for_status()
                answer = response.json()["message"]

            except httpx.HTTPError:
                st.error("Failed to receive a response from the backend.")
                st.stop()

        st.markdown(answer)

    st.session_state.messages.append({"role": "user", "content": prompt})

    st.session_state.messages.append({"role": "assistant", "content": answer})
