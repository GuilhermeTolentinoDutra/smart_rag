import streamlit as st
import requests

API_URL = "http://localhost:8000/query"


def main():
    st.title("Smart RAG Enterprise")
    question = st.text_area("Ask a question about your documents:")

    if st.button("Ask") and question.strip():
        with st.spinner("Thinking..."):
            resp = requests.post(API_URL, json={"question": question})
        if resp.status_code == 200:
            data = resp.json()
            st.subheader("Answer")
            st.write(data.get("answer", ""))
            st.subheader("Sources")
            for src in data.get("sources", []):
                st.write(f"- {src}")
        else:
            st.error(f"API error: {resp.status_code}")


if __name__ == "__main__":
    main()
