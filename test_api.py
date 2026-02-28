import requests
import json

api_key = "pub_b759931bdcb84993bfc166c4f0f03264"
url = f"https://newsdata.io/api/1/latest?apikey={api_key}&language=en"

try:
    response = requests.get(url)
    data = response.json()
    print(json.dumps(data, indent=2))
except Exception as e:
    print(f"Error: {e}")
