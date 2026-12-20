<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/f7914b59-6a81-4f1b-9f4a-973f030de0f9" />
<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/5b290d81-d5d1-40f9-b561-e4636c19c249" />

# TV Guide RAG Bot

The TV Guide RAG Bot is a question-answering assistant that helps viewers find programmes, check channel numbers and airing times, and get recommendations from a one-week TV guide. It uses retrieval-augmented generation (RAG) to find relevant programme listings before generating an answer.

## How It Works

1. **Prepare the TV guide.** The Databricks notebook loads airing records from Unity Catalog, cleans the data, and groups listings by programme title. It creates 1,766 programme documents, each containing the title, channel numbers, category, synopsis, and recorded airing times.
2. **Create embeddings.** The notebook uses the `all-MiniLM-L6-v2` model to turn each programme document into a 384-dimensional vector.
3. **Retrieve relevant programmes.** When a viewer asks a question, the bot embeds it and uses cosine similarity to rank the programme documents. It retrieves the five highest-ranked programmes by default.
4. **Generate the answer.** The bot passes the retrieved listings and the viewer’s question to Llama 3.3 70B Instruct through Databricks `ai_query`. The prompt asks the model to cite programme titles and say when the listings provide insufficient information.

## Example Questions

- “I want to watch a medical drama tonight. What do you recommend?”
- “What cartoons can I watch tonight?”
- “What channel is Chicago Med on, and when does it air?”

Questions about airtimes refer to the week covered by the dataset.

## Tools Used

| Tool | Role |
| --- | --- |
| Databricks and Unity Catalog | Run the notebook, access TV guide data, and store exported bot assets. |
| PySpark and pandas | Load, clean, and group programme listings. |
| LangChain and Sentence Transformers | Generate embeddings for programme documents and viewer questions. |
| scikit-learn | Rank programme matches using cosine similarity. |
| Llama 3.3 70B Instruct | Generate answers from retrieved listings through Databricks `ai_query`. |
| ipywidgets | Provide an interactive chat interface inside the notebook. |

## Run the Notebook

1. Import `TV Guide RAG(1).ipynb` into a Databricks workspace.
2. Confirm access to a Unity Catalog table with compatible TV guide data and to the model endpoint used by `ai_query`. Update the table and endpoint references if your workspace uses different ones.
3. Run the notebook through the chat interface cell. Enter a question and select **Ask the bot** to see the answer and the retrieved programme titles.
4. To prepare assets for the web app, set the export path to a writable Unity Catalog volume and run the export cell. It writes `documents.json` and `embeddings.json`.

## Web App

[Open the TV Guide Bot](https://tv-guide-chat-bot-7474651591713949.aws.databricksapps.com)

## Limitations

The bot’s coverage is limited to the programmes and schedules in the dataset. Retrieval ranks listings by semantic similarity, so questions with specific channel or time constraints may require checking the cited programme schedules.

## Author

Proh Zindove
