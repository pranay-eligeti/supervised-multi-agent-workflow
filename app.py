"""Streamlit UI: submit a request, read the handoff trail, review escalations."""
import os
from contextlib import closing
from pathlib import Path

import streamlit as st

import llm
import store
from workflow import Workflow, connect

DB = os.environ.get("WORKFLOW_DB") or str(Path(__file__).with_name("runs") / "workflow.db")

st.set_page_config(page_title="Supervised support agents", layout="wide")
st.title("Supervised support agents")
st.caption("Synthetic shop data. The local model proposes; code checks policy; nothing is "
           "written until you confirm.")

with closing(connect(DB)) as db:
    flow = Workflow(db, llm.OllamaLLM())
    with st.form("request"):
        customer = st.selectbox("Signed-in customer (demo stand-in for authentication)", ["C1", "C2"])
        text = st.text_area("Request", "I want to swap the red headphones from order A100 for the blue ones",
                            max_chars=600)
        submitted = st.form_submit_button("Run agents")
    if submitted:
        try:
            with st.spinner("Agents working..."):
                st.session_state.task_id = flow.handle(customer, text)["task_id"]
        except ValueError as exc:
            st.error(str(exc))

    if "task_id" in st.session_state:
        task = flow.task(st.session_state.task_id)
        show = st.success if task["status"] == "resolved" else st.warning
        outcome = task["outcome"] or {}
        show(f"{task['status']}: {outcome.get('reason', '')} {outcome.get('reply', '')}")
        if task["status"] == "awaiting_confirmation" and task["customer"] == customer:
            yes = st.button("Yes, open the return", key="yes" + task["task_id"])
            no = st.button("No, change nothing", key="no" + task["task_id"])
            if yes or no:
                try:
                    flow.confirm(task["task_id"], customer, "yes" if yes else "no")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        st.subheader("Handoff trail")
        st.dataframe([{"from": e["sender"], "to": e["recipient"], "phase": e["phase"],
                       "payload": str(e["payload"])} for e in flow.trail(task["task_id"])],
                     hide_index=True)

    st.subheader("Human review queue")
    queue = flow.pending()
    if not queue:
        st.write("Nothing waiting.")
    for item in queue:
        with st.container(border=True):
            st.write(f"**{item['task_id']}** ({item['customer']}): {item['outcome']['reason']}")
            st.text(item["request"])
            approve = st.button("Approve", key="a" + item["task_id"],
                                disabled=item["outcome"]["reason"] != "high_value_requires_approval")
            reject = st.button("Close without action", key="r" + item["task_id"])
            if approve or reject:
                try:
                    flow.review(item["task_id"], "ui-reviewer", approve)
                    st.session_state.task_id = item["task_id"]
                    st.rerun()
                except (ValueError, store.ToolError) as exc:
                    st.error(str(exc))
