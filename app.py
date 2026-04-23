import streamlit as st
from search import search
from PIL import Image

st.title(" Intelligent Video Search Engine")

st.markdown("Search video content using natural language queries")

query = st.text_input("Enter your query (e.g., 'person walking after 10 sec')")

def format_time(seconds):
    hrs = seconds // 3600
    mins = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hrs:02}:{mins:02}:{secs:02}"

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter a query")
    else:
        results = search(query)

        st.subheader("Top Results")

        if len(results) == 0:
            st.error("No results found for this query")
        else:
            for r in results:
                st.write(
                    f" Time: {format_time(r['timestamp'])} |  Score: {round(r['score'], 2)}"
                )
                img = Image.open(f"frames/{r['frame']}")
                st.image(img, width=400)