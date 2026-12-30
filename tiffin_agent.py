"""tiffin_agent.py - Maa Ki Rasoi Tiffin Service agent with short/long/contextual memory."""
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
            if re.search(rf"\b{allergen}\b", text) and any(w in text for w in ["allergy", "allergic", "no ", "avoid", "without"]):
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
