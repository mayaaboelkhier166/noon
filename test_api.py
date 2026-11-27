import requests

def test_api():
    try:
        response = requests.post(
            "http://localhost:8000/ask",
            json={"question": "What is the price of iPhone 15 Pro Max?"}
        )
        print(f"Status Code: {response.status_code}")
        print("Response JSON:", response.json())
    except Exception as e:
        print(f"Failed to connect or parse: {e}")

if __name__ == "__main__":
    test_api()
