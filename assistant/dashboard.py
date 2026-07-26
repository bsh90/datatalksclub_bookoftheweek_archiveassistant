import streamlit as st
from rag_assistant import RAGTraced
from evaluator import Evaluator
from db_feedback import FeebackCollector

assistant = RAGTraced(model='nvidia/nemotron-3-ultra-550b-a55b:free')
evaluator = Evaluator(model='nvidia/nemotron-3-ultra-550b-a55b:free')

st.markdown("### Data Talks Club")
st.markdown("# Book Archive Assistant")

user_input = st.text_input("Enter your question:")

if st.button("Ask"):
    with st.spinner("Processing..."):

        search_results = assistant.search(user_input)
        st.write(f"Retrieval first answer's book name: {search_results[0]['book_name']}")
        context = assistant.build_context(search_results)

        search_relevance, search_explanation, search_usage = evaluator.evaluate_relevance(user_input, context)
        st.write(f"Retrieval Relevance: {search_relevance}")
        st.write(f"Retrieval Explanation: {search_explanation}")

        st.write("Now processing LLM Answer and it's evaluation:")
        prompt = assistant.build_prompt(user_input, search_results)
        llm_answer = assistant.llm(prompt).output_text
        st.write(f"LLM Answer: {llm_answer}")

        rag_relevance, rag_explanation, rag_usage = evaluator.evaluate_relevance(user_input, llm_answer)
        st.write(f"LLM Relevance: {rag_relevance}")
        st.write(f"LLM Explanation: {rag_explanation}")
        st.write(f"LLM Total Token Usage: {rag_usage.total_tokens}")
        st.success("Completed RAG Process!")

feebackcollector = FeebackCollector()

st.markdown("#### Give us your Feedback:")
col1, col2 = st.columns(2)
with col1:
    if st.button("+1"):
        feebackcollector.save_user_feedback(score=1)
        st.write("Thanks!")

with col2:
    if st.button("-1"):
        feebackcollector.save_user_feedback(score=-1)
        st.write("Thanks for the feedback!")
