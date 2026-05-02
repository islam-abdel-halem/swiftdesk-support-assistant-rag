import requests
import streamlit as st


API_URL = "http://127.0.0.1:8010"


st.set_page_config(page_title="SwiftDesk Support Assistant", page_icon="SD", layout="wide")
st.title("SwiftDesk IT Support Assistant")

with st.sidebar:
    st.header("Generation")
    prompt_style = st.selectbox("Prompt style", ["zero_shot", "few_shot", "reasoned"], index=1)
    use_rag = st.toggle("Use RAG", value=True)
    top_k = st.slider("Retrieved examples", min_value=0, max_value=5, value=3)
    backend_url = st.text_input("Backend URL", API_URL)

customer_issue = st.text_area(
    "Customer issue",
    height=180,
    placeholder="Example: I cannot access my account after resetting my password.",
)

if st.button("Generate draft", type="primary", disabled=not customer_issue.strip()):
    with st.spinner("Drafting reply..."):
        response = requests.post(
            f"{backend_url.rstrip('/')}/generate",
            json={
                "customer_issue": customer_issue,
                "prompt_style": prompt_style,
                "use_rag": use_rag,
                "top_k": top_k,
            },
            timeout=60,
        )
    if response.ok:
        result = response.json()
        st.subheader("Draft reply for human review")
        st.write(result["reply"])
        st.caption("Responsible AI: this is a draft and must be reviewed by a human agent before sending.")

        sources = result.get("retrieved_sources", [])
        if sources:
            st.subheader("Retrieved sources")
            for index, source in enumerate(sources, start=1):
                with st.expander(f"Source {index} | score {source.get('score', 0):.4f}"):
                    st.write("Customer issue")
                    st.info(source.get("customer_issue", ""))
                    st.write("Approved reply")
                    st.success(source.get("reference_reply", ""))
        else:
            st.info("No retrieved sources used for this draft.")
    else:
        st.error(f"Backend error {response.status_code}: {response.text}")
