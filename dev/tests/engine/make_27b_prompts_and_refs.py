import json,urllib.request,sys
def post(path,d,t=900):
    r=urllib.request.Request("http://localhost:8095"+path,json.dumps(d).encode(),{"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=t))
raw={"code":"Write a Python class `LRUCache` with get and put methods in O(1) using an OrderedDict, include type hints and docstrings, then write a pytest test file for it.",
     "prose":"Explain how speculative decoding speeds up large language model inference, and discuss the tradeoffs involved in choosing the draft model size and the number of drafted tokens.",
     "edit":"Here is a function:\n\ndef add_user(db, name, email):\n    db.execute('INSERT INTO users (name, email) VALUES (?, ?)', (name, email))\n    db.commit()\n\nRewrite this function three times: once with logging, once with input validation, and once with retries on failure. Show the full function each time."}
chat={"c_bsearch":"Write a Python function that implements binary search on a sorted list, and explain its time complexity. Then write unit tests for it using pytest.",
      "c_chat2":"What are the main differences between TCP and UDP, and when would you pick each one?",
      "c_math":"Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nPlease reason step by step, and put your final answer within \\boxed{}.",
      "c_chat1":"Give me a 3-day itinerary for a first trip to Kyoto, with a short reason for each stop."}
items=[("r_"+k,v,False) for k,v in raw.items()]+[(k,v,True) for k,v in chat.items()]
for name,text,use_chat in items:
    if use_chat:
        try: p=post("/apply-template",{"messages":[{"role":"user","content":text}]})["prompt"]
        except Exception as e: print("apply-template failed",e); continue
    else: p=text
    ids=post("/tokenize",{"content":p,"add_special":False,"parse_special":True})["tokens"]
    open("q27_%s_ids.txt"%name,"w").write("\n".join(map(str,ids)))
    r=post("/completion",{"prompt":ids,"n_predict":192,"temperature":0,"top_k":1,"return_tokens":True,"cache_prompt":False,"seed":1})
    open("q27ref_%s.txt"%name,"w").write("\n".join(map(str,r["tokens"])))
    print(name,"prompt",len(ids),"gen",len(r["tokens"]),repr(r["content"][:70]))
