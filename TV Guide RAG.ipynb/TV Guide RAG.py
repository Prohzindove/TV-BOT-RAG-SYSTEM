# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# DBTITLE 1,Building a RAG System for a TV Guide
# MAGIC %md
# MAGIC # Building a RAG System for a TV Guide
# MAGIC RAG Retrieval Augmented Generation is an AI architecture that connects a large language model to a knowledge source before it generates a response. When the systm is given a document it breaks it into smaller chunks and convert them into numeric embeddings.Then it stores it into a vector database.
# MAGIC This notebook builds a question-answering assistant over a week's worth of TV guide data. We use embeddings (numerical lists/vectors that represent complex data like words, images, audio, etc) in a way that machine learning models can process and compare to find relevant programmes, feed them to a language model, and turn the whole thing into a small chat bot.

# COMMAND ----------

# MAGIC %md
# MAGIC # Add the TV guide data
# MAGIC
# MAGIC The data lives in a Unity Catalog table, one row for every programme airing. I load it with the standard Databricks libraries and clean it up as I go.

# COMMAND ----------

# Load TV Guide data from Unity Catalog (same source as the TV Guide BOT)
import pandas as pd

MAX_PROGRAMMES = 12000  # limit on the number of programmes indexed

tv_df = spark.read.table("rag_bot.data.epg_export_30072024_filtered_in").toPandas()
tv_df = tv_df.drop_duplicates()  # remove exact duplicate rows
tv_df["event_date"] = pd.to_datetime(tv_df["event_date"], format="ISO8601", errors="coerce")
tv_df = tv_df[tv_df["event_date"].notna()]
tv_df[["EPG_LogLine", "EPG_LongSynopsis"]] = tv_df[["EPG_LogLine", "EPG_LongSynopsis"]].fillna("N/A")
tv_df = tv_df.drop_duplicates(
    ["duration", "event_date", "EPG_Program_Title", "EPG_LogLine", "EPG_LongSynopsis"]
)

# One document per programme, with the full airing schedule inside it —
# so the top 5 sources are different shows AND no airing times are lost.
titles = tv_df["EPG_Program_Title"].drop_duplicates().sample(
    n=min(MAX_PROGRAMMES, tv_df["EPG_Program_Title"].nunique()), random_state=42
)
tv_df = tv_df[tv_df["EPG_Program_Title"].isin(titles)]

documents = {}
for title, group in tv_df.groupby("EPG_Program_Title"):
    group = group.sort_values("event_date")
    channels = ", ".join(str(int(c)) for c in sorted(group["channel_number"].unique()))
    schedule = "\n".join(
        f"- {row['event_date'].strftime('%a %d %b %H:%M')} on Channel {int(row['channel_number'])}"
        for _, row in group.iterrows()
    )
    first = group.iloc[0]
    text = (
        f"Program Name: {title}\n"
        f"Channels: {channels}\n"
        f"Category: {first['EPG_LogLine']}\n"
        f"Synopsis: {first['EPG_LongSynopsis']}\n"
        f"Airing schedule:\n{schedule}"
    )
    documents[title] = text

print(f"Loaded {len(documents)} documents.")

# COMMAND ----------

# MAGIC %md
# MAGIC The guide covers a full week of programming, but the raw table is messier than it looks. Some rows have broken or missing dates, there are a few exact duplicates, and the same show airs over and over. After cleaning, I collapsed everything into one document per programme, holding its channels, category, synopsis and complete airing schedule. That left 1,766 documents, each named after its show so the assistant can point at where it found an answer.

# COMMAND ----------

# MAGIC %md
# MAGIC # Break the text into chunks

# COMMAND ----------

chunks = []

for source, text in documents.items():
    # A blank line marks the start of a new passage.
    paragraphs = text.split("\n\n")

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if paragraph:
            chunks.append({
                "chunk_id": len(chunks) + 1,
                "source": source,
                "text": paragraph,
            })

print(f"Created {len(chunks)} chunks.")

chunks_df = spark.createDataFrame(chunks)
display(chunks_df.select("chunk_id", "source", "text").orderBy("chunk_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC Each programme became exactly one chunk. I kept every programme's details together instead of splitting them mid-way, so a chunk always has the show's name, channels, category, synopsis and airing times in one place. Splitting a schedule across chunks would only make retrieval harder.

# COMMAND ----------

# MAGIC %md
# MAGIC # Create embeddings

# COMMAND ----------

# MAGIC %md
# MAGIC Install libraries

# COMMAND ----------

# MAGIC %pip install "langchain-huggingface" "sentence-transformers"

# COMMAND ----------

# MAGIC %md
# MAGIC I installed langchain-huggingface and sentence-transformers. LangChain provides the interface for calling the embedding model, and Sentence Transformers runs the model downloaded from Hugging Face.

# COMMAND ----------

from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

passages = [chunk["text"] for chunk in chunks]
passage_embeddings = embeddings.embed_documents(passages)

print(f"Passages embedded: {len(passage_embeddings)}")
print(f"Numbers per passage: {len(passage_embeddings[0])}")

# COMMAND ----------

# DBTITLE 1,What the embeddings capture
# MAGIC %md
# MAGIC I used a pretrained sentence-transformers model to turn each of the 1,766 programmes into an embedding, a list of 384 numbers that captures what the text means rather than which words it uses. Asking for a "medical drama" can still land close to a show described as "Medical Drama" even when the wording isn't identical.

# COMMAND ----------

# MAGIC %md
# MAGIC # Asking questions: Retrieval
# MAGIC This step finds the programmes most similar to the question.

# COMMAND ----------

question = "I want to watch a medical drama tonight, what do you recommend?"

question_embedding = embeddings.embed_query(question)
scores = cosine_similarity([question_embedding], passage_embeddings)[0]

top_indices = scores.argsort()[::-1][:5]

print(f"Question: {question}")

for index in top_indices:
    chunk = chunks[index]
    print(f"\nSource: {chunk['source']} | Similarity: {scores[index]:.2f}")
    print(chunk["text"])

# COMMAND ----------

# MAGIC %md
# MAGIC This is the retrieval step of RAG. I converted the question into an embedding, compared it with all 1,766 programme embeddings and kept the top five. Asking for a medical drama returned Chicago Med first at 0.63, then Hello Doctor, Becker and two surgery shows. Five genuinely different programmes, because each document was built one per show with the full schedule inside. In the next step, a language model will use the retrieved text to generate an answer.

# COMMAND ----------

# MAGIC %md
# MAGIC # Augment
# MAGIC
# MAGIC Augmenting builds one prompt that carries the viewer's question together with the five programmes retrieved above, so the model answers from the guide instead of from memory.

# COMMAND ----------

context = ""

for index in top_indices:
    chunk = chunks[index]
    context += f"Source: {chunk['source']}\n"
    context += f"{chunk['text']}\n\n"

prompt = f"""Answer the customer's question using the context below in about five sentences.
Cite the source by name. If the context does not contain the answer,
say that the available information does not answer the question.

Question: {question}

Context:
{context}
"""

print(prompt)

# COMMAND ----------

# MAGIC %md
# MAGIC I added the five retrieved programmes and their source names to the question. That's all the model gets to work with, which keeps its answer tied to the guide. I printed the prompt to eyeball it before sending it to the model.

# COMMAND ----------

# MAGIC %md
# MAGIC # Generative
# MAGIC This is where the language model uses that prompt to write the answer.

# COMMAND ----------

# Send the prompt from Augment section to the language model.
result = spark.sql(
    """
    SELECT ai_query(
        'system.ai.meta-llama-3-3-70b-instruct',
        :prompt
    ) AS answer
    """,
    args={"prompt": prompt},
)

# Print the generated answer.
print(result.first()["answer"])

# COMMAND ----------

# DBTITLE 1,TV Guide BOT — chat with the guide
# MAGIC %md
# MAGIC # TV Guide BOT - chat with the guide
# MAGIC Type any question about what's on TV. The bot retrieves the most relevant programmes with embeddings and answers with a language model.

# COMMAND ----------

# DBTITLE 1,How the bot function relates to the pipeline
# MAGIC %md
# MAGIC The ask_tv_guide_bot() function below packages the three RAG steps from above into one reusable bot:
# MAGIC * **Retrieval** (the cell with cosine_similarity): embeds the question and ranks all 1,766 programmes by similarity
# MAGIC * **Augment** (the cell that builds prompt): assembles the context from the top 5 sources
# MAGIC * **Generative** (the cell with ai_query): asks the LLM to answer using that context
# MAGIC
# MAGIC The logic is deliberately the same as those three cells — that's the point. The walkthrough above shows each step separately; the function runs all three, in order, for any question you give it. The chat UI cell after it is just an interface that calls the function.

# COMMAND ----------

# DBTITLE 1,TV Guide BOT function
# TV Guide BOT: retrieval + LLM answer for any question
from sklearn.metrics.pairwise import cosine_similarity

def ask_tv_guide_bot(question, top_k=5):
    """Answer a question about what's on TV using RAG over the TV guide data."""
    question_embedding = embeddings.embed_query(question)
    scores = cosine_similarity([question_embedding], passage_embeddings)[0]
    top_indices = scores.argsort()[::-1][:top_k]

    context = ""
    for index in top_indices:
        chunk = chunks[index]
        context += f"Source: {chunk['source']}\n{chunk['text']}\n\n"

    prompt = f"""Answer the customer's question using the context below in about five sentences.
Cite the source by name. If the context does not contain the answer,
say that the available information does not answer the question.

Question: {question}

Context:
{context}
"""
    result = spark.sql(
        """
        SELECT ai_query(
            'system.ai.meta-llama-3-3-70b-instruct',
            :prompt
        ) AS answer
        """,
        args={"prompt": prompt},
    )
    answer = result.first()["answer"]
    sources = [chunks[i]["source"] for i in top_indices]
    return answer, sources

# COMMAND ----------

# DBTITLE 1,TV Guide BOT chat UI
# Interactive chat UI — type a question and press the button
import ipywidgets as widgets
from IPython.display import display, clear_output

question_box = widgets.Text(
    placeholder="e.g. What cartoons can I watch tonight?",
    description="Ask:",
    layout=widgets.Layout(width="100%"),
)
ask_button = widgets.Button(description="Ask the bot", button_style="primary")
answer_area = widgets.Output()

def on_ask(_):
    with answer_area:
        clear_output()
        q = question_box.value.strip()
        if not q:
            print("Type a question first, then press 'Ask the bot'.")
            return
        print("Thinking...\n")
        answer, sources = ask_tv_guide_bot(q)
        print(answer)
        print(f"\nSources: {', '.join(sources)}")

ask_button.on_click(on_ask)
display(widgets.VBox([question_box, ask_button, answer_area]))

# COMMAND ----------

# DBTITLE 1,Send the bot's data to the web app
# MAGIC %md
# MAGIC # Send the bot's data to the web app
# MAGIC
# MAGIC The deployed app can't see notebook variables, so this cell writes the documents and their embeddings to a Unity Catalog volume. The app downloads them from there when it starts. I only run this after changing the pipeline, and then redeploy the app.

# COMMAND ----------

# DBTITLE 1,Export bot data to UC Volume
# Export the bot's knowledge (documents + embeddings) to a UC Volume for the web app
import json
import os

EXPORT_DIR = "/Volumes/rag_bot/data/tv_guide_bot_assets/provital_rag_bot"
os.makedirs(EXPORT_DIR, exist_ok=True)
with open(f"{EXPORT_DIR}/documents.json", "w") as f:
    json.dump(chunks, f)
with open(f"{EXPORT_DIR}/embeddings.json", "w") as f:
    json.dump([list(map(float, e)) for e in passage_embeddings], f)
print("Exported", len(chunks), "documents to", EXPORT_DIR)

# COMMAND ----------

# DBTITLE 1,Link to the deployed bot
# MAGIC %md
# MAGIC # Try the deployed bot
# MAGIC The same bot is also live as a web app — shareable by link, no notebook needed:
# MAGIC
# MAGIC **[https://tv-guide-chat-bot-7474651591713949.aws.databricksapps.com](https://tv-guide-chat-bot-7474651591713949.aws.databricksapps.com)**

# COMMAND ----------

# DBTITLE 1,Conclusion
# MAGIC %md
# MAGIC # Conclusion
# MAGIC
# MAGIC Searching with embeddings through LangChain doesn't depend on exact wording; it found the medical dramas from a question that never used a category name verbatim. With retrieval working, the rest followed naturally: a prompt with the retrieved context, an answer from the language model, and finally the chat bot and the deployed web app at the bottom of this notebook.
