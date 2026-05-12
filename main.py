from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
import json
import os
import time
import string
from nltk.stem import PorterStemmer

# ==========================================
# Initialize App, LLM & ChromaDB
# ==========================================
app = FastAPI(title="SHL Assessment Agent API")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = chroma_client.get_or_create_collection(
    name="shl_assessments",
    embedding_function=sentence_transformer_ef
)

# ==========================================
# 1. MODELS
# ==========================================
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation] 
    end_of_conversation: bool

# ==========================================
# 2. CORE LOGIC
# ==========================================
def analyze_intent(messages: List[Message]):
    history_text = "\n".join([f"{m.role}: {m.content}" for m in messages])
    
    system_prompt = "You are a routing engine. Output ONLY valid JSON."
    user_prompt = f"""
    Analyze the conversation history.
    1. Classify intent: SEARCH, CLARIFY, or REFUSE.
    2. If SEARCH, extract all core requirements into a dense search string (include skills, seniority, industry, language, test types).
    
    HISTORY:
    {history_text}
    
    Return ONLY JSON: {{"intent": "...", "search_query": "..."}}
    """
    
    for attempt in range(3):
        try:
            response = groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model="llama-3.1-8b-instant",
                response_format={"type": "json_object"}
            )
            data = json.loads(response.choices[0].message.content)
            if isinstance(data, dict): return data
        except Exception as e:
            if attempt < 2: time.sleep(2)
            
    return {"intent": "CLARIFY", "search_query": ""}


# Initialize the stemmer globally so it doesn't reload every request
stemmer = PorterStemmer()

def retrieve_assessments(query: str):
    if not query: return "", []
    try:
        # STAGE 1: Broad Semantic Search (Get top 25, including distances!)
        results = collection.query(query_texts=[query], n_results=25)
        
        # STAGE 2: Generalized Keyword Reranking (with NLTK Stemming)
        clean_query = query.lower().translate(str.maketrans('', '', string.punctuation))
        stopwords = {"need", "for", "the", "role", "candidate", "looking", "hire", "hiring", "with", "and", "our", "what", "should", "use", "we", "are", "from", "that", "this"}
        
        # STEM THE QUERY
        query_words = set(stemmer.stem(word) for word in clean_query.split() if len(word) > 2 and word not in stopwords)
        
        scored_docs = []
        for i in range(len(results['documents'][0])):
            doc_text = results['documents'][0][i].lower()
            doc_name = results['metadatas'][0][i]['name'].lower()
            m = results['metadatas'][0][i]
            
            # UPGRADE: Get exact semantic distance (Negative because Chroma distance is lower=better)
            actual_semantic_score = -results['distances'][0][i]
            
            # STEM THE DOCUMENT TEXT
            doc_name_words = set(stemmer.stem(w) for w in doc_name.translate(str.maketrans('', '', string.punctuation)).split())
            doc_text_words = set(stemmer.stem(w) for w in doc_text.translate(str.maketrans('', '', string.punctuation)).split())
            
            # Score based on matching stems
            keyword_score = 0
            for w in query_words:
                if w in doc_name_words: keyword_score += 5
                elif w in doc_text_words: keyword_score += 1
                
            scored_docs.append((keyword_score, actual_semantic_score, m, results['documents'][0][i]))
            
        # Sort: Highest keyword score first. If tied, rely on EXACT semantic distance.
        scored_docs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        
        # STAGE 3: DEDUPLICATION & THRESHOLDING
        top_10 = []
        for item in scored_docs:
            kw_score, sem_score, m, desc = item
            
            # THRESHOLD: If it has 0 exact keyword matches AND it's a weak semantic match, trash it!
            # (Note: Chroma cosine distances are usually between 0.0 and 1.5. A negative score lower than -1.2 is usually bad)
            if kw_score == 0 and sem_score < -1.2:
                continue 
                
            # Group by the first two words of the test name
            family = " ".join(m['name'].split()[:2]).lower() 
            
            # Allow max 2 variants of the same test family
            family_count = sum(1 for _, _, existing_m, _ in top_10 if " ".join(existing_m['name'].split()[:2]).lower() == family)
            if family_count < 2:
                top_10.append(item)
                
            if len(top_10) == 10: break
            
        context = ""
        retrieved_items = []
        for idx, (kw_score, sem_score, m, desc) in enumerate(top_10):
            # NEW: Strip the hidden tags before handing the text to the LLM!
            clean_desc = desc.split("| HIDDEN TAGS:")[0].strip()
            
            context += f"[ID: {idx}] Name: {m['name']} | Type: {m['test_type']} | Desc: {clean_desc}\n\n"
            retrieved_items.append(m)
            
        return context, retrieved_items
    except Exception as e:
        print(f"ChromaDB Error: {e}")
        return "", []
    
        
def generate_final_response(messages, db_context, retrieved_items, turn_count):
    system_prompt = f"""
    You are an SHL Product Expert.
    
    RULES:
    1. If clarifying, set "recommended_ids" to [].
    2. You are on turn {turn_count} of 8. If turn 7 or 8, you MUST provide final recommendations.
    3. To recommend, put the EXACT integer ID from the context into the "recommended_ids" array. Do not invent IDs.
    
    CONTEXT:
    {db_context}
    
    RETURN ONLY STRICT JSON:
    {{
        "reply": "expert response text",
        "recommended_ids": [0, 2], 
        "end_of_conversation": bool
    }}
    """
    
    groq_messages = [{"role": "system", "content": system_prompt}]
    for m in messages:
        mapped_role = "assistant" if m.role in ["model", "assistant"] else "user"
        groq_messages.append({"role": mapped_role, "content": m.content})

    for attempt in range(3):
        try:
            response = groq_client.chat.completions.create(
                messages=groq_messages,
                model="llama-3.1-8b-instant",
                response_format={"type": "json_object"},
                max_tokens=250 
            )
            llm_data = json.loads(response.choices[0].message.content)
            
            safe_recommendations = []
            for idx in llm_data.get("recommended_ids", []):
                if isinstance(idx, int) and 0 <= idx < len(retrieved_items):
                    m = retrieved_items[idx]
                    safe_recommendations.append({
                        "name": m["name"],
                        "url": m["url"],
                        "test_type": m["test_type"]
                    })
            
            return {
                "reply": llm_data.get("reply", ""),
                "recommendations": safe_recommendations,
                "end_of_conversation": llm_data.get("end_of_conversation", False)
            }
            
        except Exception as e:
            if "tokens per day" in str(e).lower():
                return {"reply": "I am experiencing high traffic right now. Please hold.", "recommendations": [], "end_of_conversation": False}
            if attempt < 2: time.sleep(2)
            
    return {"reply": "I encountered an error.", "recommendations": [], "end_of_conversation": False}

# ==========================================
# 3. ENDPOINTS
# ==========================================
@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        turn_count = len(request.messages)
        decision = analyze_intent(request.messages)
        intent = decision.get("intent", "CLARIFY")
        query = decision.get("search_query", "")

        db_context, retrieved_items = retrieve_assessments(query) if intent == "SEARCH" else ("", [])
        final_data = generate_final_response(request.messages, db_context, retrieved_items, turn_count)
        
        is_finished = turn_count >= 8 or final_data.get("end_of_conversation", False)

        return ChatResponse(
            reply=final_data.get("reply", "How can I help you?"),
            recommendations=final_data.get("recommendations", []),
            end_of_conversation=is_finished
        )
    except Exception as e:
        print(f"CRITICAL API ERROR: {e}")
        return ChatResponse(
            reply="I encountered a server error. Let's start over.",
            recommendations=[],
            end_of_conversation=False
        )