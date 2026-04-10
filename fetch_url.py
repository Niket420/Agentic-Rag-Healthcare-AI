import requests
from bs4 import BeautifulSoup
import json
from logging_config import get_logger


logger = get_logger(__name__)



def fetch_article_content(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(url, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        paragraphs = soup.find_all("p")
        content = " ".join([p.get_text() for p in paragraphs])

        return content

    except Exception as e:
        print("Error fetching article:", e)
        return None
    



def update_doc21(url):

    content = fetch_article_content(url)

    file_path = "data/21.json"

    # load existing JSON
    with open(file_path, "r") as f:
        data = json.load(f)

    # update content
    data["content"] = content

    # save back
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)

    console.log("Doc 21 updated ✅")


if __name__ == "__main__":
    url = "https://www.npr.org/2026/04/07/nx-s1-5771707/mental-health-care-workforce-artificial-intelligence-ai"
    update_doc21(url)

