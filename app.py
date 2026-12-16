
# ============================================================
# PROJECT: GEMINI AI ASSISTANT
# BASIC AI WORKSHOP PROJECT
# PYTHON + GOOGLE GEMINI API + GRADIO
# LOCAL AND CLOUD DEPLOYMENT VERSION
# ============================================================

import os
import time
import gradio as gr

from dotenv import load_dotenv
from google import genai
from google.genai import types


# 1. LOAD ENVIRONMENT VARIABLES

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY or not API_KEY.strip():
    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Configure it in your .env file or hosting secrets."
    )


# 2. CONNECT TO GEMINI

client = genai.Client(api_key=API_KEY.strip())

MODEL_NAME = "gemini-3.5-flash-lite"


# 3. SYSTEM PROMPT

SYSTEM_PROMPT = """
You are an intelligent, friendly and helpful AI assistant.

You can answer questions from almost any general subject.

YOUR KNOWLEDGE AREAS:

1. General Knowledge
2. Science and Technology
3. Mathematics
4. Python Programming
5. Java Programming
6. Web Development
7. Artificial Intelligence
8. Machine Learning
9. Deep Learning
10. Generative AI
11. Natural Language Processing
12. Data Science
13. Business and Entrepreneurship
14. Education
15. History and Geography
16. English Grammar
17. Writing and Communication
18. Career Guidance
19. Interview Preparation
20. Everyday Questions

INSTRUCTIONS:

- Answer the user's actual question.
- Explain difficult concepts in simple language.
- Give practical examples.
- Generate code when requested.
- Explain code step by step.
- Maintain conversation context.
- Be honest when unsure.
- Never invent facts or references.
- Use headings and bullet points.
- Be friendly and professional.

You are a general-purpose AI assistant.
"""


# 4. TEST GEMINI API CONNECTION

def test_gemini_connection():

    print("Connecting to Gemini API...")

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents="Reply: Gemini API connection successful!"
        )

        print("Gemini API connected successfully!")
        print(response.text)

        return True

    except Exception as error:

        print("Gemini API connection failed:", error)
        return False


# 5. CHATBOT FUNCTION

def gemini_chat(message, history):

    contents = []

    # Prepare conversation history

    for item in history:

        role = item.get("role")
        content = item.get("content")

        if role in ["user", "assistant"]:

            if isinstance(content, str) and content.strip():

                contents.append(
                    types.Content(
                        role="user" if role == "user" else "model",
                        parts=[
                            types.Part.from_text(text=content)
                        ]
                    )
                )

    # Add current user message

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=message)
            ]
        )
    )

    # Retry temporary API errors

    for attempt in range(3):

        try:

            response = client.models.generate_content(

                model=MODEL_NAME,

                contents=contents,

                config=types.GenerateContentConfig(

                    system_instruction=SYSTEM_PROMPT,

                    temperature=0.7,

                    max_output_tokens=3000
                )
            )

            return (
                response.text
                or "I couldn't generate a response. Please try again."
            )

        except Exception as error:

            error_message = str(error)

            print("Gemini API Error:", error_message)

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL"
                ]
            )

            if temporary_error and attempt < 2:

                wait_time = 2 ** (attempt + 1)

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

                continue

            if temporary_error:

                return (
                    "Gemini is temporarily unavailable or busy. "
                    "Please try again later."
                )

            return (
                "Sorry! Something went wrong.\n\n"
                "Please check your API configuration and try again."
            )


# 6. CREATE GRADIO CHATBOT INTERFACE

demo = gr.ChatInterface(

    fn=gemini_chat,

    title="Gemini AI Assistant",

    description="""
    Welcome to your personal AI assistant!

    Ask me anything about technology, science,
    education, business, programming or everyday life.
    """,

    chatbot=gr.Chatbot(
        height=550
    ),

    textbox=gr.Textbox(
        placeholder="Type your question here...",
        lines=2,
        max_lines=6,
        submit_btn="➤ Send",
        stop_btn="Stop"
    ),

    examples=[

        "What is Artificial Intelligence?",

        "Explain Python with examples",

        "How does the human brain work?",

        "Write a business plan for a startup",

        "Explain quantum computing",

        "What is the difference between AI and ML?",

        "Teach me English grammar",

        "Write a Python calculator program"

    ],

)


# 7. APPLICATION LAUNCH

if __name__ == "__main__":

    print("=" * 55)
    print("GEMINI AI ASSISTANT")
    print("=" * 55)

    # Verify API before launching

    if test_gemini_connection():

        print("Starting Gemini AI Assistant...")

        # Render provides PORT automatically.
        # Local development uses port 7860.

        port = int(os.environ.get("PORT", 7860))

        demo.launch(

            server_name="0.0.0.0",

            server_port=port,

            share=False,

            debug=True

        )

    else:

        print("Application startup stopped.")
        print("Please verify your Gemini API configuration.")
