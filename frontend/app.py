import os
from collections.abc import Iterator
from uuid import uuid4

import httpx
import streamlit as st

API_URL = os.getenv("CITYLENS_API_URL", "http://localhost:9999")
API_KEY = os.getenv("CITYLENS_API_KEY")

HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}


def stream_response(message: str, thread_id: str) -> Iterator[str]:
    with httpx.stream(
        "POST",
        f"{API_URL}/chat/stream",
        json={"message": message, "thread_id": thread_id},
        timeout=120.0,
        headers=HEADERS,
    ) as response:
        if response.is_error:
            response.read()
            print(response.text)
        response.raise_for_status()
        yield from response.iter_text()


st.set_page_config(page_title="CityLens AI", page_icon="🏙️", layout="wide")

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
        try:
            answer = st.write_stream(stream_response(message=prompt, thread_id=st.session_state.thread_id))

        except httpx.HTTPError:
            st.error("Failed to receive a response from the backend.")
            # st.error(f"{type(exc).__name__}: {exc}, {API_KEY}")
            st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})

    st.session_state.messages.append({"role": "assistant", "content": answer})
