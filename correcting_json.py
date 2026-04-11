import os
import json
import re

data_folder = "data"

def clean_text(text):
    # remove weird control characters
    text = re.sub(r'[\x00-\x1f\x7f]', ' ', text)
    # collapse spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

for file in os.listdir(data_folder):
    if file.endswith(".json"):
        path = os.path.join(data_folder, file)

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()

        try:
            # Try normal load first
            data = json.loads(raw)
        except:
            # 🔥 Extract fields manually (fallback)
            try:
                doc_id = re.search(r'"doc_id"\s*:\s*"(.*?)"', raw).group(1)
                title = re.search(r'"title"\s*:\s*"(.*?)"', raw).group(1)
                source = re.search(r'"source"\s*:\s*"(.*?)"', raw).group(1)

                # content = everything after "content":
                content_match = re.search(r'"content"\s*:\s*"(.*)', raw, re.DOTALL)
                content = content_match.group(1)

                content = clean_text(content)

                data = {
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "content": content
                }

            except Exception as e:
                print(f"❌ Cannot fix: {file}")
                continue

        # save clean JSON
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"✅ Fixed: {file}")