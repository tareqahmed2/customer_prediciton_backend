from sqlalchemy import create_engine, text
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()
DATABASE_URL = os.getenv("PLANETSCALE_URL")  # or your DB URL

engine = create_engine(DATABASE_URL)

def get_customers():
    query = "SELECT * FROM customers"
    with engine.connect() as conn:
        result = conn.execute(text(query))
        df = pd.DataFrame(result.fetchall(), columns=result.keys())
    return df
