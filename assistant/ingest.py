import pandas as pd
from minsearch import Index


def load_data():
    df = pd.read_csv("data/datatalks_books_with_summaries.csv")
    documents = df.to_dict(orient="records")
    return build_index(documents)

def build_index(documents):
    index = Index(
        text_fields=[
            "book_name",
            "book_summary",
            "first_author_name",
            "first_author_summary",
            "date_period",
        ],
        keyword_fields=["book_name"],
    )
    index.fit(documents)
    return index