from openai import OpenAI
import json
import requests
import gradio as gr

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

# ---------------- TOOLS ----------------

def get_weather(city: str): #weather api calling logic, uses Open-Meteo (free, no API key, more reliable than wttr.in)
    try:
        # Step 1: convert city name to latitude/longitude
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_response = requests.get(geo_url, params={"name": city, "count": 1}, timeout=10)
        geo_data = geo_response.json()

        results = geo_data.get("results")
        if not results:
            return f"Could not find a location matching '{city}'."

        location = results[0]
        lat = location["latitude"]
        lon = location["longitude"]
        resolved_name = location.get("name", city)

        # Step 2: fetch current weather for those coordinates
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_response = requests.get(
            weather_url,
            params={"latitude": lat, "longitude": lon, "current_weather": True},
            timeout=10
        )
        weather_data = weather_response.json()
        current = weather_data.get("current_weather")

        if not current:
            return f"Weather data unavailable for {resolved_name}."

        temp = current.get("temperature")
        wind = current.get("windspeed")
        return f"The current temperature in {resolved_name} is {temp}°C with wind speed {wind} km/h."

    except Exception as e:
        return f"Something went wrong while fetching weather: {e}"

def wikipedia_search(query: str): #wikipedia search logic
    formatted_query = query.strip().replace(" ", "_")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{formatted_query}"
    headers = {
        "User-Agent": "AgentBot/1.0 (educational project; contact: example@example.com)"
    }
    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        data = response.json()
        extract = data.get("extract")
        if extract:
            return extract
        return f"No summary found for '{query}'."

    if response.status_code == 404:
        return f"No Wikipedia page found for '{query}'."

    return f"Something went wrong while searching Wikipedia (status code: {response.status_code})"

def calculator(expression: str): #calculator logic, safely evaluates math expressions
    import math

    allowed_names = {
        name: getattr(math, name) for name in dir(math) if not name.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round, "pow": pow, "min": min, "max": max})

    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"The result of '{expression}' is {result}."
    except Exception as e:
        return f"Error evaluating expression '{expression}': {e}"

available_tools = {
    "get_weather": get_weather,
    "wikipedia_search": wikipedia_search,
    "calculator": calculator
}

# ---------------- SYSTEM PROMPT ----------------

SYSTEM_PROMPT = f"""
    You are an helpfull AI Assistant who is specialized in resolving user query.
    You work on start, plan, action, observe mode.

    For the given user query and available tools, plan the step by step execution, based on the planning,
    select the relevant tool from the available tool. and based on the tool selection you perform an action to call the tool.

    Wait for the observation and based on the observation from the tool call resolve the user query.

    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for next input
    - Carefully analyse the user query
    - Respond with ONLY the JSON object, no extra text before or after it.

    Output JSON Format:
    {{
        "step": "string",
        "content": "string",
        "function": "The name of function if the step is action",
        "input": "The input parameter for the function"
    }}

    Available Tools:
    - "get_weather": Takes a city name as an input and returns the current weather for the city
    - "wikipedia_search": Takes a topic or keyword as an input and returns a short summary from Wikipedia for that topic.
    - "calculator": Takes a math expression as a string (e.g. "2 + 2", "sqrt(16)", "10 * (3 + 2)") and returns the evaluated result.

    Example:
    User Query: What is the weather of new york?
    Output: {{ "step": "plan", "content": "The user is interested in weather data of new york" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call get_weather" }}
    Output: {{ "step": "action", "function": "get_weather", "input": "new york" }}
    Output: {{ "step": "observe", "output": "12 Degree Cel" }}
    Output: {{ "step": "output", "content": "The weather for new york seems to be 12 degrees." }}

    Example:
    User Query: Who is Albert Einstein?
    Output: {{ "step": "plan", "content": "The user wants to know about Albert Einstein" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call wikipedia_search" }}
    Output: {{ "step": "action", "function": "wikipedia_search", "input": "Albert Einstein" }}
    Output: {{ "step": "observe", "output": "Albert Einstein was a German-born theoretical physicist..." }}
    Output: {{ "step": "output", "content": "Albert Einstein was a German-born theoretical physicist known for developing the theory of relativity." }}

    Example:
    User Query: What is 25 times 4 plus 10?
    Output: {{ "step": "plan", "content": "The user wants to evaluate a math expression" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call calculator" }}
    Output: {{ "step": "action", "function": "calculator", "input": "25 * 4 + 10" }}
    Output: {{ "step": "observe", "output": "The result of '25 * 4 + 10' is 110." }}
    Output: {{ "step": "output", "content": "25 times 4 plus 10 is 110." }}
"""

# ---------------- AGENT LOGIC (used by the website) ----------------

def run_agent(query: str):
    """Runs one full plan -> action -> observe -> output cycle for a single question.
    Returns a tuple: (final_answer, full_step_log) for display on the website.
    """
    if not query or not query.strip():
        return "Please type a question first.", ""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query}
    ]

    log_lines = []
    max_steps = 10  # safety cap so a stuck loop can't hang the website forever

    for _ in range(max_steps):
        try:
            response = client.chat.completions.create(
                model="qwen2.5-coder:3b",
                response_format={"type": "json_object"},
                messages=messages,
                temperature=0
            )
        except Exception as e:
            return f"⚠️ Error contacting the AI model: {e}", "\n".join(log_lines)

        raw_content = response.choices[0].message.content
        messages.append({"role": "assistant", "content": raw_content})

        print("MODEL OUTPUT:")
        print(raw_content)

        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            return "⚠️ The model returned invalid JSON. Please try rephrasing your question.", "\n".join(log_lines)

        step = parsed.get("step")

        if step == "plan":
            log_lines.append(f"🧠 {parsed.get('content')}")
            continue

        if step == "action":
            tool_name = parsed.get("function")
            tool_input = parsed.get("input")
            log_lines.append(f"🛠️ Calling tool: {tool_name} with input: {tool_input}")

            tool_fn = available_tools.get(tool_name)
            if tool_fn is not None:
                output = tool_fn(tool_input)
            else:
                output = f"Error: tool '{tool_name}' not found"

            log_lines.append(f"👀 Tool returned: {output}")

            messages.append({
                "role": "user",
                "content": json.dumps({"step": "observe", "output": output})
            })
            continue

        if step == "output":
            final_answer = parsed.get("content")
            return final_answer, "\n".join(log_lines)

    return "⚠️ The agent took too many steps without finishing. Please try again.", "\n".join(log_lines)

# ---------------- WEBSITE (Gradio UI) ----------------

with gr.Blocks(title="AI Tool Agent") as demo:
    gr.Markdown("## 🤖 Ask Me Anything\nWeather, Wikipedia facts, or math calculations.")
    question_box = gr.Textbox(
        label="Your question",
        placeholder="e.g. what is the current weather temperature in hyderabad?"
    )
    submit_btn = gr.Button("Ask")
    answer_box = gr.Textbox(label="Answer", interactive=False)
    steps_box = gr.Textbox(label="Agent's steps (for transparency)", interactive=False, lines=5)

    submit_btn.click(fn=run_agent, inputs=question_box, outputs=[answer_box, steps_box])
    question_box.submit(fn=run_agent, inputs=question_box, outputs=[answer_box, steps_box])

demo.launch(share=True)