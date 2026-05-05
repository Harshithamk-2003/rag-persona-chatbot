import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("STARTING PROGRAM...")

# Load CSV
df = pd.read_csv("data/conversations.csv")

# Extract full conversation text
conversation_text = df.columns[0]

# Convert into messages
messages = conversation_text.split("\n")

print("TOTAL MESSAGES:", len(messages))
print("FIRST 5 MESSAGES:", messages[:5])

# -------------------------------
# TOPIC DETECTION
# -------------------------------

print("\nDETECTING TOPICS...")

model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(messages)

topic_breaks = [0]

for i in range(1, len(messages)):
    sim = cosine_similarity([embeddings[i]], [embeddings[i-1]])[0][0]

    print(f"Similarity {i-1}-{i}: {sim:.2f}")

    if sim < 0.5:
        topic_breaks.append(i)

print("\nTOPIC BREAK POINTS:", topic_breaks)
# -------------------------------
# TOPIC CHECKPOINTS
# -------------------------------
print("\nCREATING TOPIC CHECKPOINTS...")

topics = []

for i in range(len(topic_breaks)):
    start = topic_breaks[i]

    if i + 1 < len(topic_breaks):
        end = topic_breaks[i+1]
    else:
        end = len(messages)

    chunk = messages[start:end]
    summary = " ".join(chunk[:2])

    topics.append({
        "topic_id": i + 1,
        "start": start,
        "end": end,
        "summary": summary
    })

for t in topics:
    print(f"\nTopic {t['topic_id']} - messages {t['start']} to {t['end']}")
    print("Summary:", t["summary"])


# -------------------------------
# 100 MESSAGE CHECKPOINTS
# -------------------------------
print("\nCREATING 100-MESSAGE CHECKPOINTS...")

hundred_checkpoints = []   # ✅ define first

for i in range(0, len(messages), 100):
    chunk = messages[i:i+100]

    summary = " ".join(chunk[:2])

    hundred_checkpoints.append({
        "start": i,
        "end": i + len(chunk),
        "summary": summary
    })

# ✅ now print
for c in hundred_checkpoints:
    print(f"\nMessages {c['start']} to {c['end']}")
    print("Summary:", c["summary"])
#-------------------------
#Persona Extract
#---------------------------
print("\nEXTRACTING PERSONA...")

persona = {
    "habits": set(),
    "personality": set(),
    "facts": set(),
    "communication_style": set()
}

for msg in messages:
    msg_lower = msg.lower()

    # -----------------
    # HABITS
    # -----------------
    if "sleep" in msg_lower:
        persona["habits"].add("sleep-related behavior")

    if "eat" in msg_lower or "food" in msg_lower:
        persona["habits"].add("food-related habit")

    if "moving" in msg_lower:
        persona["habits"].add("life changes / relocation")

    # -----------------
    # PERSONALITY
    # -----------------
    if "haha" in msg_lower or "lol" in msg_lower:
        persona["personality"].add("funny")

    if "excited" in msg_lower:
        persona["personality"].add("enthusiastic")

    if "thanks" in msg_lower:
        persona["personality"].add("polite")

    # -----------------
    # FACTS
    # -----------------
    if "portland" in msg_lower:
        persona["facts"].add("moving to Portland")

    if "student" in msg_lower:
        persona["facts"].add("is a student")

    # -----------------
    # COMMUNICATION STYLE
    # -----------------
    if len(msg.split()) < 6:
        persona["communication_style"].add("short messages")

    if "?" in msg:
        persona["communication_style"].add("asks questions")

    if any(e in msg for e in ["😊", "😂", "😄"]):
        persona["communication_style"].add("uses emojis")

# Convert sets to list
persona = {k: list(v) for k, v in persona.items()}

print("\nPERSONA OUTPUT:")
print(persona)
#--------------
#Add Answer Function
#---------------
def answer_query(query):
    query = query.lower()

    # Persona-based answers
    if "habit" in query:
        return f"Habits: {persona['habits']}"

    if "person" in query or "personality" in query:
        return f"Personality: {persona['personality']}"

    if "talk" in query or "communication" in query:
        return f"Communication Style: {persona['communication_style']}"

    if "fact" in query:
        return f"Facts: {persona['facts']}"

    # RAG-based (topic summaries)
    context = " ".join([t["summary"] for t in topics])
    return f"From conversation: {context}"
print("\nTESTING CHATBOT...")

print(answer_query("What are their habits?"))
print(answer_query("What kind of person is this?"))
print(answer_query("How do they talk?"))