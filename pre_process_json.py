import requests
import os
import json
import pandas as pd
import numpy as np 
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):

    r = requests.post("http://localhost:11434/api/embed", json={
        "model":"nomic-embed-text",
        "input":text_list
    })

    embedding = r.json()["embeddings"]
    return embedding



jsons = os.listdir("jsons") #list all the jsons 
print(json)
my_dict =[]
chunk_id =0
for json_file in jsons: # itrate all files 
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    embeddings = create_embedding([c['text'] for c in content['chunks']])
    for i,chunk in enumerate(content['chunks']):
        chunk["chunk_id"] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id+=1
        my_dict.append(chunk)
        # print(chunk)
    # break
# print(my_dict)

df = pd.DataFrame.from_records(my_dict)

#save this dataframe
joblib.dump(df,"embeddings.joblib")
# print(df)
# a = create_embedding(["Cat set on the met","mohan is mat"])
# print(a)
