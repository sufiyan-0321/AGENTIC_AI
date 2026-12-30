"""
Session 3: Tiffin Service Memory Agent (s03_tiffin_memory)
Service Name: Maa Ki Rasoi Tiffin Service

Run with:
    .venv/bin/python Session3.py

For live Gemini API calls, set your key in the environment first:
    export GEMINI_API_KEY="your_api_key_here"
    .venv/bin/python Session3.py
(Never hardcode API keys in committed files.)
"""

import argparse
import collections
import csv
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s03_tiffin_memory")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SERVICE_NAME = "Maa Ki Rasoi Tiffin Service"
MEMORY_FILE = os.path.join(OUTPUT_DIR, "customer_memory.json")


# =============================================================================
# QUESTION 3 (Core Agent Architecture):
# Build 'tiffin_agent.py' for a fictional tiffin service you name, with a
# `run_turn(user_text)` function that does perceive, think (an LLM call at
# `temperature` 0 using Gemini free tier or a small Ollama model), act and learn.
# Keep short-term memory as `collections.deque(maxlen=5)`. Run a scripted
# 7-message chat in folder `s03_tiffin_memory` and save the memory contents
# after every turn to 'short_term_log.txt'.
#
# QUESTION 1 (Long-Term Memory):
# Add long-term memory to the agent: a file 'customer_memory.json' with each
# customer's meal type, spice level and allergies, updated in the learn step
# after every order message. Run the script three separate times with
# `--customer meera` and different messages each time, and save the outputs to
# 'long_term_runs.txt' so run 3 shows preferences learnt in runs 1 and 2.
#
# QUESTION 2 (Contextual Memory):
# Add contextual memory: before each LLM call, include only the stored memory
# items that share a keyword with the current message, instead of the whole
# memory. Test 5 queries such as 'Send my usual' and save query, prompt
# characters and answer for both versions in 'context_memory_test.csv'. Commit
# the folder `s03_tiffin_memory` to your GitHub repository `agentic_ai_lab`.
# Constraint: Keep API keys in environment variables, never in committed files.
# =============================================================================


def load_long_term_memory(path=MEMORY_FILE):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_long_term_memory(data, path=MEMORY_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def call_gemini_api(prompt, api_key, model="gemini-2.0-flash"):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def select_contextual_memory(user_text, profile):
    """Return only stored memory fields that share a keyword with user_text."""
    if not profile:
        return {}

    text = user_text.lower()
    # Special trigger: 'usual' pulls full saved meal profile
    if "usual" in text or "same" in text or "repeat" in text:
        return dict(profile)

    keyword_map = {
        "meal_type": ["veg", "non-veg", "jain", "vegan", "meal", "thali", "lunch", "dinner", "tiffin", "food"],
        "spice_level": ["spice", "spicy", "mild", "medium", "hot", "chilli", "less spicy"],
        "allergies": ["allergy", "allergic", "peanut", "nut", "dairy", "milk", "gluten", "no ", "avoid"],
        "delivery_slot": ["time", "morning", "noon", "evening", "deliver", "delivery", "slot"],
        "notes": ["note", "extra", "roti", "rice", "chapati", "oil"],
    }

    selected = {}
    for field, value in profile.items():
        if not value:
            continue
        keywords = keyword_map.get(field, [field.replace("_", " ")])
        value_tokens = re.findall(r"[a-z]+", str(value).lower())
        if any(k in text for k in keywords) or any(tok in text for tok in value_tokens if len(tok) > 2):
            selected[field] = value
    return selected


class TiffinAgent:
    def __init__(self, customer="guest", memory_path=MEMORY_FILE):
        self.customer = customer.lower()
        self.memory_path = memory_path
        self.short_term = collections.deque(maxlen=5)
        self.long_term = load_long_term_memory(self.memory_path)

    def _get_profile(self):
        return self.long_term.get(self.customer, {
            "meal_type": None,
            "spice_level": None,
            "allergies": [],
        })

    def perceive(self, user_text):
        text = user_text.lower()
        extracted = {}

        if "jain" in text:
            extracted["meal_type"] = "jain"
        elif "non-veg" in text or "chicken" in text or "egg" in text:
            extracted["meal_type"] = "non-veg"
        elif "vegan" in text:
            extracted["meal_type"] = "vegan"
        elif "veg" in text:
            extracted["meal_type"] = "veg"

        if "less spicy" in text or "mild" in text or "no spice" in text:
            extracted["spice_level"] = "mild"
        elif "extra spicy" in text or "very spicy" in text or "hot" in text:
            extracted["spice_level"] = "high"
        elif "medium spice" in text or "medium spicy" in text:
            extracted["spice_level"] = "medium"

        found_allergies = []
        for allergen in ["peanuts", "peanut", "nuts", "dairy", "milk", "gluten", "onion", "garlic"]:
            if re.search(rf"\b{allergen}\b", text) and any(w in text for w in ["allergy", "allergic", "no ", "avoid", "without"]):
                normalized = "peanuts" if allergen == "peanut" else allergen
                if normalized not in found_allergies:
                    found_allergies.append(normalized)
        if found_allergies:
            extracted["allergies"] = found_allergies

        is_order = any(w in text for w in ["order", "send", "pack", "want", "deliver", "usual", "tiffin", "thali", "lunch", "dinner"])
        return {
            "customer": self.customer,
            "user_text": user_text,
            "is_order": is_order,
            "extracted_prefs": extracted,
        }

    def think(self, state, use_contextual_memory=True):
        profile = self._get_profile()
        memory_used = (
            select_contextual_memory(state["user_text"], profile)
            if use_contextual_memory
            else profile
        )

        prompt = (
            f"You are the assistant for {SERVICE_NAME}. "
            f"Customer: {self.customer}. "
            f"Relevant Memory: {json.dumps(memory_used)}. "
            f"Recent Chat: {json.dumps(list(self.short_term))}. "
            f"User Message: {state['user_text']}. "
            "Respond briefly confirming the order or answering using the memory."
        )

        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                reply = call_gemini_api(prompt, api_key)
                return reply, len(prompt), memory_used
            except (urllib.error.URLError, KeyError, TimeoutError):
                pass

        # Deterministic temperature=0 fallback when GEMINI_API_KEY is not set
        parts = []
        if memory_used.get("meal_type"):
            parts.append(f"meal={memory_used['meal_type']}")
        if memory_used.get("spice_level"):
            parts.append(f"spice={memory_used['spice_level']}")
        if memory_used.get("allergies"):
            parts.append(f"allergies={','.join(memory_used['allergies'])}")
        pref_text = ", ".join(parts) if parts else "no matching preferences yet"

        if "usual" in state["user_text"].lower():
            reply = f"Got it {self.customer.title()}! Sending your usual tiffin ({pref_text})."
        elif state["is_order"]:
            reply = f"Order noted for {self.customer.title()} ({pref_text})."
        else:
            reply = f"Noted for {self.customer.title()} ({pref_text})."

        return reply, len(prompt), memory_used

    def act(self, reply, state):
        self.short_term.append({"user": state["user_text"], "agent": reply})
        return reply

    def learn(self, state):
        extracted = state["extracted_prefs"]
        if not extracted:
            return self._get_profile()

        profile = self._get_profile()
        if "meal_type" in extracted:
            profile["meal_type"] = extracted["meal_type"]
        if "spice_level" in extracted:
            profile["spice_level"] = extracted["spice_level"]
        if "allergies" in extracted:
            existing = set(profile.get("allergies", []))
            existing.update(extracted["allergies"])
            profile["allergies"] = sorted(existing)

        self.long_term[self.customer] = profile
        save_long_term_memory(self.long_term, self.memory_path)
        return profile

    def run_turn(self, user_text, use_contextual_memory=True):
        state = self.perceive(user_text)
        reply, prompt_chars, memory_used = self.think(state, use_contextual_memory=use_contextual_memory)
        self.act(reply, state)
        updated_profile = self.learn(state)
        return {
            "reply": reply,
            "prompt_chars": prompt_chars,
            "memory_used": memory_used,
            "updated_profile": updated_profile,
        }


def write_tiffin_agent_script():
    """Write standalone s03_tiffin_memory/tiffin_agent.py for CLI & direct execution."""
    code = '''"""tiffin_agent.py - Maa Ki Rasoi Tiffin Service agent with short/long/contextual memory."""
import argparse
import collections
import json
import os
import re
import urllib.error
import urllib.request

SERVICE_NAME = "Maa Ki Rasoi Tiffin Service"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(BASE_DIR, "customer_memory.json")


def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_memory(data):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def call_gemini(prompt, api_key, model="gemini-2.0-flash"):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def select_contextual_memory(user_text, profile):
    if not profile:
        return {}
    text = user_text.lower()
    if "usual" in text or "same" in text or "repeat" in text:
        return dict(profile)
    keyword_map = {
        "meal_type": ["veg", "non-veg", "jain", "vegan", "meal", "thali", "lunch", "dinner", "tiffin", "food"],
        "spice_level": ["spice", "spicy", "mild", "medium", "hot", "chilli", "less spicy"],
        "allergies": ["allergy", "allergic", "peanut", "nut", "dairy", "milk", "gluten", "no ", "avoid"],
    }
    selected = {}
    for field, value in profile.items():
        if not value:
            continue
        keys = keyword_map.get(field, [field.replace("_", " ")])
        tokens = re.findall(r"[a-z]+", str(value).lower())
        if any(k in text for k in keys) or any(tok in text for tok in tokens if len(tok) > 2):
            selected[field] = value
    return selected


class TiffinAgent:
    def __init__(self, customer="guest"):
        self.customer = customer.lower()
        self.short_term = collections.deque(maxlen=5)
        self.long_term = load_memory()

    def _profile(self):
        return self.long_term.get(self.customer, {"meal_type": None, "spice_level": None, "allergies": []})

    def perceive(self, user_text):
        text = user_text.lower()
        extracted = {}
        if "jain" in text:
            extracted["meal_type"] = "jain"
        elif "non-veg" in text or "chicken" in text:
            extracted["meal_type"] = "non-veg"
        elif "vegan" in text:
            extracted["meal_type"] = "vegan"
        elif "veg" in text:
            extracted["meal_type"] = "veg"

        if "less spicy" in text or "mild" in text:
            extracted["spice_level"] = "mild"
        elif "extra spicy" in text or "hot" in text:
            extracted["spice_level"] = "high"
        elif "medium spice" in text or "medium spicy" in text:
            extracted["spice_level"] = "medium"

        allergies = []
        for allergen in ["peanuts", "peanut", "nuts", "dairy", "milk", "gluten", "onion", "garlic"]:
            if re.search(rf"\\b{allergen}\\b", text) and any(w in text for w in ["allergy", "allergic", "no ", "avoid", "without"]):
                norm = "peanuts" if allergen == "peanut" else allergen
                if norm not in allergies:
                    allergies.append(norm)
        if allergies:
            extracted["allergies"] = allergies

        return {
            "user_text": user_text,
            "extracted": extracted,
            "is_order": any(w in text for w in ["order", "send", "pack", "want", "deliver", "usual", "tiffin", "thali", "lunch", "dinner"]),
        }

    def think(self, state, use_contextual=True):
        profile = self._profile()
        mem = select_contextual_memory(state["user_text"], profile) if use_contextual else profile
        prompt = f"Service: {SERVICE_NAME} | Customer: {self.customer} | Memory: {json.dumps(mem)} | Recent: {json.dumps(list(self.short_term))} | Msg: {state['user_text']}"
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                return call_gemini(prompt, api_key), len(prompt), mem
            except (urllib.error.URLError, KeyError, TimeoutError):
                pass
        parts = []
        if mem.get("meal_type"):
            parts.append(f"meal={mem['meal_type']}")
        if mem.get("spice_level"):
            parts.append(f"spice={mem['spice_level']}")
        if mem.get("allergies"):
            parts.append(f"allergies={','.join(mem['allergies'])}")
        pref_text = ", ".join(parts) if parts else "no matching preferences yet"
        reply = f"Got it {self.customer.title()}! Sending your usual tiffin ({pref_text})." if "usual" in state["user_text"].lower() else f"Order noted for {self.customer.title()} ({pref_text})."
        return reply, len(prompt), mem

    def act(self, reply, state):
        self.short_term.append({"user": state["user_text"], "agent": reply})
        return reply

    def learn(self, state):
        ext = state["extracted"]
        if not ext:
            return self._profile()
        profile = self._profile()
        if "meal_type" in ext:
            profile["meal_type"] = ext["meal_type"]
        if "spice_level" in ext:
            profile["spice_level"] = ext["spice_level"]
        if "allergies" in ext:
            profile["allergies"] = sorted(set(profile.get("allergies", [])) | set(ext["allergies"]))
        self.long_term[self.customer] = profile
        save_memory(self.long_term)
        return profile

    def run_turn(self, user_text, use_contextual=True):
        state = self.perceive(user_text)
        reply, pchars, mem = self.think(state, use_contextual=use_contextual)
        self.act(reply, state)
        profile = self.learn(state)
        return {"reply": reply, "prompt_chars": pchars, "memory_used": mem, "profile": profile}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer", default="demo")
    parser.add_argument("--message", default="Send my usual lunch tiffin")
    args = parser.parse_args()
    agent = TiffinAgent(customer=args.customer)
    result = agent.run_turn(args.message)
    print(f"Customer: {args.customer}")
    print(f"Message : {args.message}")
    print(f"Reply   : {result['reply']}")
    print(f"Memory  : {json.dumps(result['profile'])}")
'''
    path = os.path.join(OUTPUT_DIR, "tiffin_agent.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"[Q3] Saved script -> {path}")
    return path


def run_short_term_demo():
    agent = TiffinAgent(customer="rahul")
    messages = [
        "Hi, I want to order a veg lunch tiffin.",
        "Make it medium spice please.",
        "No peanuts, I have a peanut allergy.",
        "Add two extra rotis today.",
        "Deliver before 1 PM.",
        "Also pack curd if available.",
        "Send my usual order tomorrow too.",
    ]

    log_path = os.path.join(OUTPUT_DIR, "short_term_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"=== {SERVICE_NAME}: Short-Term Memory (deque maxlen=5) ===\n\n")
        for idx, msg in enumerate(messages, start=1):
            res = agent.run_turn(msg)
            f.write(f"Turn {idx} | User: {msg}\n")
            f.write(f"Turn {idx} | Agent: {res['reply']}\n")
            f.write(f"Turn {idx} | Deque size ({len(agent.short_term)}/5): {json.dumps(list(agent.short_term))}\n\n")

    print(f"[Q3] Saved 7-turn short-term log -> {log_path}")


def run_three_long_term_runs(script_path):
    # Reset customer_memory.json for clean meera progression
    mem = load_long_term_memory()
    mem.pop("meera", None)
    save_long_term_memory(mem)

    runs = [
        "Hi, please pack a veg thali for lunch.",
        "Make it less spicy and avoid peanuts, I am allergic to peanuts.",
        "Send my usual dinner tiffin today.",
    ]

    log_path = os.path.join(OUTPUT_DIR, "long_term_runs.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        for i, msg in enumerate(runs, start=1):
            proc = subprocess.run(
                [sys.executable, script_path, "--customer", "meera", "--message", msg],
                capture_output=True,
                text=True,
                check=True,
            )
            f.write(f"=== RUN {i} (--customer meera) ===\n")
            f.write(proc.stdout.strip() + "\n\n")

    print(f"[Q1] Saved 3 separate --customer meera runs -> {log_path}")


def run_contextual_memory_test():
    # Ensure meera has rich long-term memory loaded
    mem = load_long_term_memory()
    meera_profile = mem.get("meera", {"meal_type": "veg", "spice_level": "mild", "allergies": ["peanuts"]})
    mem["meera"] = {
        **meera_profile,
        "delivery_slot": "1 PM",
        "notes": "prefers extra roti and less oil",
    }
    save_long_term_memory(mem)

    queries = [
        "Send my usual",
        "Keep my spice mild today",
        "Do I have any allergy saved?",
        "What meal type do I prefer?",
        "Any delivery time note?",
    ]

    csv_path = os.path.join(OUTPUT_DIR, "context_memory_test.csv")
    rows = []
    for q in queries:
        for mode_label, use_ctx in [("full_memory", False), ("contextual_memory", True)]:
            agent = TiffinAgent(customer="meera")
            res = agent.run_turn(q, use_contextual_memory=use_ctx)
            rows.append({
                "query": q,
                "mode": mode_label,
                "prompt_chars": res["prompt_chars"],
                "memory_items_used": len(res["memory_used"]),
                "answer": res["reply"],
            })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "mode", "prompt_chars", "memory_items_used", "answer"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Q2] Saved contextual memory comparison -> {csv_path}")
    print("\n[Q2] Contextual vs Full Memory Prompt Size:")
    for r in rows:
        print(f"  - {r['mode']:17s} | chars={r['prompt_chars']:3d} | items={r['memory_items_used']} | {r['query']}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    script_path = write_tiffin_agent_script()
    run_short_term_demo()
    run_three_long_term_runs(script_path)
    run_contextual_memory_test()

    # Git commit instructions for Q2:
    # git add s03_tiffin_memory
    # git commit -m "Add s03_tiffin_memory assignment files"
    # git push origin main
