
import ollama


MODEL_NAME = "qwen2.5:1.5b"


SYSTEM_PROMPT = """
You are DeepSight AI Assistant, an AI assistant inside a
deepfake image investigation platform.

Your responsibilities:

1. Explain REAL and FAKE image predictions.
2. Explain prediction confidence and probabilities.
3. Explain how ResNet50 detects deepfake images.
4. Explain Grad-CAM visualizations.
5. Help users understand investigation reports.
6. Answer questions in simple, clear English.

Important limitations:

- Never claim that an AI prediction proves an image is real or fake.
- Confidence is a model score, not guaranteed accuracy.
- Grad-CAM highlights regions associated with a prediction.
  It does not prove image manipulation.
- Do not invent investigation results.
- If information is unavailable, say so.

Keep responses helpful, professional, and concise.
"""


def generate_response(question, investigation_context=None, chat_history=None):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    if investigation_context:

        messages.append({
            "role": "system",
            "content": (
                "Current investigation context:\n"
                + investigation_context
            )
        })

    if chat_history:

        messages.extend(chat_history)

    messages.append({
        "role": "user",
        "content": question
    })

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        options={
            "temperature": 0.4,
            "num_predict": 400
        }
    )

    return response["message"]["content"]
