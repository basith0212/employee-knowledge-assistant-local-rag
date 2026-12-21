import os

import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")

# The first request can be slow because Ollama must load the model into memory.
REQUEST_TIMEOUT_SECONDS = 300


class OllamaError(Exception):
    """Raised when Ollama cannot be reached or cannot produce an answer."""


def list_installed_models() -> list[str]:
    """Return the names of models installed in Ollama. Also checks that Ollama is running."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        response.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is installed and running (look for the llama icon in the system tray)."
        )
    except requests.exceptions.RequestException as error:
        raise OllamaError(f"Could not check Ollama. ({error})")

    return [model["name"] for model in response.json().get("models", [])]


def generate_answer(prompt: str, system_prompt: str | None = None) -> str:
    """
    Send a prompt to the local Ollama model and return the generated text.

    prompt        : the user message (for RAG: context + question)
    system_prompt : optional instructions that define how the model should behave
    """
    if not prompt or not prompt.strip():
        raise OllamaError("The prompt is empty.")
    if not OLLAMA_MODEL:
        raise OllamaError("OLLAMA_MODEL is not set. Add it to your .env file.")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,  # wait for the full answer
        "options": {"temperature": 0.1},  # low = more factual, less creative
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.ConnectionError:
        raise OllamaError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is installed and running."
        )
    except requests.exceptions.Timeout:
        raise OllamaError(
            "Ollama took too long to respond. Try again, or use a smaller model."
        )
    except requests.exceptions.RequestException as error:
        raise OllamaError(f"Request to Ollama failed. ({error})")

    if response.status_code == 404:
        raise OllamaError(
            f"Model '{OLLAMA_MODEL}' was not found. "
            f"Run: ollama pull {OLLAMA_MODEL}  (or fix OLLAMA_MODEL in .env)"
        )
    if response.status_code != 200:
        raise OllamaError(f"Ollama returned an error {response.status_code}: {response.text}")

    try:
        answer = response.json()["message"]["content"].strip()
    except (ValueError, KeyError):
        raise OllamaError("Ollama returned an unexpected response format.")

    if not answer:
        raise OllamaError("Ollama returned an empty answer.")

    return answer


if __name__ == "__main__":
    # Manual test: python ollama_client.py
    print(f"Ollama URL   : {OLLAMA_BASE_URL}")
    print(f"Model (.env) : {OLLAMA_MODEL}")

    try:
        installed = list_installed_models()
        print("Installed    :", ", ".join(installed) if installed else "(none)")

        print("\nAsking the model a simple question...")
        reply = generate_answer(
            "What is the capital of France? Answer in one short sentence.",
            system_prompt="You are a helpful assistant.",
        )
        print("Answer       :", reply)
    except OllamaError as error:
        print("Error:", error)