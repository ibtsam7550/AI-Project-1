from email.mime import text

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()

# Initialize Gemini 3.5 Flash
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.7,
)

import requests

def get_weather(city: str):
    """
    Gets the current weather for a given city using the Open-Meteo API.
    """

    # Step 1: Convert city name to latitude & longitude
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json",
        },
        timeout=10,
    )

    geo_response.raise_for_status()

    geo_data = geo_response.json()

    if "results" not in geo_data:
        return {"error": f"Could not find city '{city}'"}

    location = geo_data["results"][0]

    latitude = location["latitude"]
    longitude = location["longitude"]

    # Step 2: Get current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "weather_code",
            ],
        },
        timeout=10,
    )

    weather_response.raise_for_status()

    weather = weather_response.json()["current"]

    return {
        "city": city.title(),
        "temperature": weather["temperature_2m"],
        "humidity": weather["relative_humidity_2m"],
        "precipitation": weather["precipitation"],
        "weather_code": weather["weather_code"],
    }


agent = create_agent(
    model=llm,
    tools=[get_weather],
)

response=agent.invoke({"messages":[{"role":"user","content":"What is the whether in rome?"}]})
print(response["messages"][-1].content[0]["text"])