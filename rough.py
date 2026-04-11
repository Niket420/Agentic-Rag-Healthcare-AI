import os
import json

data_folder = "data"

print("🔍 Checking dataset...\n")

total_docs = 0
bad_docs = 0

for file in os.listdir(data_folder):
    if file.endswith(".json"):
        total_docs += 1
        file_path = os.path.join(data_folder, file)

        try:
            with open(file_path, "r") as f:
                doc = json.load(f)

            content = doc.get("content", None)

            # ❌ Check 1: Missing content
            if content is None:
                print(f"❌ MISSING CONTENT → {file}")
                bad_docs += 1
                continue

            # ❌ Check 2: Not string
            if not isinstance(content, str):
                print(f"❌ NOT STRING → {file}")
                bad_docs += 1
                continue

            # ❌ Check 3: Empty after cleaning
            cleaned = content.replace("\n", " ").strip()

            if not cleaned:
                print(f"❌ EMPTY CONTENT → {file}")
                bad_docs += 1
                continue

            # ❌ Check 4: Too small (very important)
            if len(cleaned.split()) < 5:
                print(f"⚠️ TOO SMALL (may cause issues) → {file}")

        except Exception as e:
            print(f"❌ ERROR READING → {file} | {e}")
            bad_docs += 1


print("\n---------------------------")
print(f"Total docs: {total_docs}")
print(f"Bad docs: {bad_docs}")
print("---------------------------")