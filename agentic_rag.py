import math,re,collections
DOCS={
 "transformers":"Transformers use self-attention to process sequences in parallel. Positional encoding adds order information.",
 "rag":"Retrieval augmented generation grounds LLM answers in retrieved documents, reducing hallucination with citations.",
 "agents":"AI agents plan steps, call tools, observe results and iterate until a goal is complete, with human approval for risky actions.",
 "evals":"LLM evaluation measures faithfulness, relevance and context precision using labelled question answer pairs."}
def tok(s): return re.findall(r"[a-z]+",s.lower())
def bm25(q,doc,avg=12):
    score=0; tf=collections.Counter(tok(doc))
    for w in tok(q):
        if tf[w]: score+=tf[w]*2.2/(tf[w]+1.2*(0.25+0.75*len(tok(doc))/avg))
    return score
def answer(question):
    ranked=sorted(DOCS.items(),key=lambda kv:-bm25(question,kv[1]))
    top=ranked[:2]
    ctx=" ".join(v for _,v in top)
    return {"question":question,"answer":top[0][1],"citations":[k for k,_ in top],
            "faithfulness":round(len(set(tok(top[0][1]))&set(tok(ctx)))/max(1,len(set(tok(top[0][1])))),2),
            "context_precision":round(bm25(question,top[0][1])/(bm25(question,top[0][1])+bm25(question,top[1][1])+1e-9),2)}
for q in ["How does RAG reduce hallucination?","What do AI agents do with tools?","How are LLM answers evaluated?"]:
    print(answer(q))
