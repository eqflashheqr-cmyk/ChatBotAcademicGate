import streamlit as st
from qdrant_client import QdrantClient
from retrieval.query_parser import parse_query
from retrieval.searcher import hybrid_search
from retrieval.reranker import rerank_results
from chatbot.llm_client import generate_answer
from config import QDRANT_URL, QDRANT_API_KEY, RERANK_TOP_N

st.set_page_config(page_title="Academic Jobs", page_icon="Academic", layout="wide")
st.title("Academic Job Search")
st.caption("Tim kiem thong minh · Hoi bang Tieng Viet hoac Tieng Anh")

with st.sidebar:
    st.header("Bo loc nhanh")
    continents = st.multiselect("Luc dia",
        ["EU", "NA", "AS", "OC", "SA", "AF"],
        format_func=lambda x: {"EU": "Chau Au", "NA": "Bac My", "AS": "Chau A",
                               "OC": "Chau Dai Duong", "SA": "Nam My", "AF": "Chau Phi"}[x])
    positions = st.multiselect("Loai vi tri",
        ["POSTDOC", "PROFESSOR", "LECTURER", "PHD", "MASTER", "RESEARCH", "STAFF"])
    areas = st.multiselect("Linh vuc",
        ["COMPUTER", "ENGINEER", "MEDIC", "LAW", "ECONOMIC", "BIOLO",
         "PHYSIC", "MATH", "EDUCATION", "SOCIAL", "PSYCH", "ARTS"])
    year_range = st.slider("Nam dang", 2020, 2024, (2022, 2024))
    st.divider()
    st.info("Ban cung co the mo ta tat ca trong cau hoi tu nhien!")

if "qdrant" not in st.session_state:
    st.session_state.qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("VD: Tim postdoc AI o Duc nam 2024, luong tot..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Dang tim kiem..."):
            parsed = parse_query(prompt)
            if continents:
                parsed["continents"] = continents
            if positions:
                parsed["position_types"] = positions
            if areas:
                parsed["research_areas"] = areas
            parsed["year_min"] = year_range[0]
            parsed["year_max"] = year_range[1]

            raw = hybrid_search(st.session_state.qdrant,
                                parsed.get("search_text", prompt), parsed)

            top = rerank_results(raw, parsed, top_n=RERANK_TOP_N)

            history = [{"role": m["role"], "content": m["content"]}
                       for m in st.session_state.messages[:-1]]
            answer = generate_answer(prompt, top, history)

        st.markdown(answer)

        if top:
            with st.expander(f"{len(top)} ket qua tim duoc"):
                for i, pt in enumerate(top, 1):
                    p = pt.payload
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{i}. {p.get('job_title','N/A')}**")
                        st.caption(f"Truong: {p.get('university_name','')} | Quoc gia: {p.get('country_name','')} | Deadline: {p.get('deadline','')}")
                    with col2:
                        if p.get("original_link"):
                            st.link_button("Xem chi tiet", p["original_link"])
                    st.divider()

    st.session_state.messages.append({"role": "assistant", "content": answer})
