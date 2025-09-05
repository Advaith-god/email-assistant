import pandas as pd
import streamlit as st
from datetime import datetime
import openai

# ----------------------------
# Email categorization
# ----------------------------
def categorize_email(text):
    text = str(text).lower()
    if "urgent" in text or "immediate" in text or "asap" in text:
        return "Urgent"
    elif "billing" in text or "payment" in text:
        return "Billing"
    elif "log in" in text or "password" in text or "account" in text:
        return "Login Issue"
    elif "api" in text or "integration" in text:
        return "API/Integration"
    else:
        return "General Query"

# ----------------------------
# Summarization
# ----------------------------
def summarize_text(text, max_words=20):
    words = str(text).split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")

# ----------------------------
# Auto-reply generation using LLM
# ----------------------------
def generate_reply(sender, subject, body, category):
    prompt = f"""
    You are an AI assistant for customer support.
    Draft a professional, empathetic reply to the following email.

    Sender: {sender}
    Subject: {subject}
    Category: {category}
    Email Body: {body}

    Reply should:
    - Acknowledge the sender
    - Be polite & professional
    - Provide a clear next step or reassurance
    """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful support assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=200,
        )
        return response["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"⚠️ Error generating reply: {str(e)}"

# ----------------------------
# Streamlit UI Setup
# ----------------------------
st.set_page_config(page_title="📧 AI Support Email Assistant", layout="wide")

st.title("📧 AI Support Email Assistant")
st.caption("Upload your email dataset → auto-categorize → analyze → prioritize → draft replies 🚀")

# API Key input (hidden from repo, enter manually when running)
api_key = st.text_input("🔑 Enter your OpenAI API Key", type="password")
if api_key:
    openai.api_key = api_key

# File uploader
uploaded_file = st.file_uploader("Upload a CSV file with email data", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Normalize column names
    df.columns = df.columns.str.strip().str.lower()
    if "sent_date" in df.columns:
        df["sent_date"] = pd.to_datetime(df["sent_date"], errors="coerce")
    else:
        df["sent_date"] = datetime.now()

    # Categorize + Summarize
    df["category"] = df["subject"].apply(categorize_email)
    df["summary"] = df["body"].apply(summarize_text)

    # ----------------------------
    # Dashboard Layout
    # ----------------------------
    st.subheader("📊 Insights Dashboard")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Emails", len(df))
    with col2:
        st.metric("Urgent Emails", sum(df["category"] == "Urgent"))
    with col3:
        st.metric("Unique Senders", df["sender"].nunique())

    colA, colB = st.columns(2)
    with colA:
        st.write("### 📌 Category Distribution")
        st.bar_chart(df["category"].value_counts())
    with colB:
        st.write("### 👤 Top 5 Senders")
        st.bar_chart(df["sender"].value_counts().head(5))

    # ----------------------------
    # Search & Filter Section
    # ----------------------------
    st.subheader("🔎 Search & Filter Emails")

    sender_filter = st.selectbox("Filter by Sender", ["All"] + sorted(df["sender"].unique().tolist()))
    category_filter = st.selectbox("Filter by Category", ["All"] + sorted(df["category"].unique().tolist()))
    keyword_filter = st.text_input("Search in Subject/Body")

    filtered_df = df.copy()
    if sender_filter != "All":
        filtered_df = filtered_df[filtered_df["sender"] == sender_filter]
    if category_filter != "All":
        filtered_df = filtered_df[filtered_df["category"] == category_filter]
    if keyword_filter:
        filtered_df = filtered_df[
            filtered_df["subject"].str.contains(keyword_filter, case=False, na=False) |
            filtered_df["body"].str.contains(keyword_filter, case=False, na=False)
        ]

    st.write(f"📩 Showing {len(filtered_df)} results")
    st.dataframe(filtered_df[["sender", "subject", "category", "summary", "sent_date"]], use_container_width=True)

    # ----------------------------
    # Urgent Emails Queue + Auto Replies
    # ----------------------------
    st.subheader("🚨 Urgent Emails (Priority Queue with Draft Replies)")
    urgent_df = df[df["category"] == "Urgent"].sort_values(by="sent_date", ascending=False)

    for _, row in urgent_df.iterrows():
        with st.expander(f"📧 {row['subject']} (from {row['sender']})"):
            st.write(f"**Received:** {row['sent_date']}")
            st.write(f"**Body:** {row['body']}")
            if api_key:
                reply = generate_reply(row['sender'], row['subject'], row['body'], row['category'])
                st.markdown("### ✍️ Draft Reply")
                st.write(reply)
            else:
                st.info("Enter API key above to generate replies.")

    # ----------------------------
    # Download Processed Data
    # ----------------------------
    st.download_button(
        label="⬇️ Download Processed Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Processed_Support_Emails.csv",
        mime="text/csv"
    )
