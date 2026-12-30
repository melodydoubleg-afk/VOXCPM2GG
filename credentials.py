import os
import json
from typing import List
from google import genai

KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemini_keys.json")

def load_api_keys() -> List[str]:
    """
    Securely loads Gemini API keys from environment variables or local gemini_keys.json.
    Never prints or exposes raw API keys.
    """
    keys = []
    
    # 1. Check local gemini_keys.json first (user-provided pool)
    if os.path.exists(KEY_FILE):
        try:
            with open(KEY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for k in data:
                        if isinstance(k, str) and k.strip() and k.strip() not in keys:
                            keys.append(k.strip())
                elif isinstance(data, dict) and "keys" in data:
                    for k in data["keys"]:
                        if isinstance(k, str) and k.strip() and k.strip() not in keys:
                            keys.append(k.strip())
        except Exception:
            pass

    # 2. Check GEMINI_API_KEYS (comma or json formatted)
    env_keys = os.environ.get("GEMINI_API_KEYS")
    if env_keys:
        try:
            parsed = json.loads(env_keys)
            if isinstance(parsed, list):
                for k in parsed:
                    if k.strip() not in keys:
                        keys.append(k.strip())
            elif str(parsed).strip() not in keys:
                keys.append(str(parsed).strip())
        except Exception:
            for k in env_keys.split(","):
                if k.strip() and k.strip() not in keys:
                    keys.append(k.strip())
            
    # 3. Check single GEMINI_API_KEY
    single_key = os.environ.get("GEMINI_API_KEY")
    if single_key and single_key.strip() not in keys:
        keys.append(single_key.strip())
            
    if not keys:
        raise ValueError("No Gemini API keys found in environment or gemini_keys.json.")
        
    return keys

class SecureKeyManager:
    """
    Manages API key rotation and client creation without printing raw credentials.
    """
    def __init__(self, keys: List[str] = None):
        self.keys = keys or load_api_keys()
        if not self.keys:
            raise ValueError("Key list is empty.")
        self.current_idx = 0

    def get_client(self) -> genai.Client:
        return genai.Client(api_key=self.keys[self.current_idx])

    def get_key_label(self) -> str:
        masked = f"Key #{self.current_idx + 1} (...{self.keys[self.current_idx][-4:]})"
        return masked

    def rotate_key(self) -> genai.Client:
        old_idx = self.current_idx
        self.current_idx = (self.current_idx + 1) % len(self.keys)
        print(f"[KeyManager] Rotated from Key #{old_idx + 1} to Key #{self.current_idx + 1}", flush=True)
        return self.get_client()
