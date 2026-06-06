
import pandas as pd
import numpy as np 
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests




def create_embedding(text_list):

    r = requests.post("http://localhost:11434/api/embed", json={
        "model":"nomic-embed-text",
        "input":text_list
    })
    # print("Status code ",r.status_code)
    # print("Response:",r.text)

    embedding = r.json()["embeddings"]
    return embedding
def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate" ,json={
        # "model":"deepseek-r1",
        "model":"llama3.2",
        "prompt":prompt,
        "stream":False
    })

    response = r.json()
    return response["response"]
df = joblib.load('embeddings.joblib')

incoming_query = input("Ask a question :")
question_embedding = create_embedding([incoming_query])[0]
# print(question_embedding)

#find simlarties of questions embedding with  other embedding 
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding'].shape))
similarities = cosine_similarity(np.vstack(df['embedding']),[question_embedding]).flatten()
print(similarities)
top_result = 5
max_idx = similarities.argsort()[::-1][0: top_result]
print(max_idx)
new_df = df.loc[max_idx]
print(new_df[["title","number","text"]])

prompt = f''' I am teaching mongodb using mongodbdatabasae course .Here are video subtitle chunks containing video title, video number , start tiem in seconds. end time in secondss, the text at that time:

{new_df[['title','number','start','end','text']].to_json(orient="records")}
_____________________________________________________
"{incoming_query}"
user asked this question realted to the video chunks, yout have to answer where ans how much content tought in whic video (in which video and at waht timestamp) and guide the user to go to that particular video. If user asks unrealted question, tell him that you can only answer questions realted to the course

'''

with open("prompt.txt","w") as f:
    f.write(prompt)

# for index ,item in new_df.iterrows():
#     print(index,item['title'],item['number'],item['text'],item['start'],item['end'])

response = inference(prompt)
print(response)
with open("response.txt","w") as f:
    f.write(response)