from langchain_community.document_loaders import CSVLoader
import pandas as pd


"""
df = pd.read_csv("D:\AA\RAG\RAG\cleaned_data.csv")

df = df[["ticket_id", "issue_description", "priority","status","resolution_summary"]]
df = df[df["status"].isin(["Resolved", "Closed"])]
print(df.count())
df.to_csv("cleaned_data.csv", index=False)
"""

def load_doc():
    loader = CSVLoader(file_path="D:\AA\RAG\RAG\cleaned_data.csv")
    data = loader.load()
    #print(len(data))
    return data


