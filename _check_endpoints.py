import re
with open('D:/VLM/templates/index.html', 'r', encoding='utf-8') as f:
    content = f.read()
# Find ALL fetch calls
matches = re.findall(r'fetch\(([^)]+)\)', content)
for m in matches:
    print(m.strip())
