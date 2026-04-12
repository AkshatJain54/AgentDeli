import re

# 1. Fix README.md — change sdk to docker
readme = open("README.md", encoding="utf-8").read()
readme = re.sub(r"sdk:\s*gradio", "sdk: docker", readme)
readme = re.sub(r'sdk_version:.*\n', '', readme)
open("README.md", "w", encoding="utf-8").write(readme)
print("README.md fixed")

# 2. Write Dockerfile with full control
dockerfile = """FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860
ENV PYTHONUNBUFFERED=1
ENV MPLBACKEND=Agg
CMD ["python", "app.py"]
"""
open("Dockerfile", "w", encoding="utf-8").write(dockerfile)
print("Dockerfile fixed")

# 3. Write requirements.txt with all exact pins
reqs = """pydantic==2.10.6
openai==1.30.0
numpy==1.26.4
matplotlib==3.8.4
python-dotenv==1.0.1
requests==2.31.0
gradio==4.44.1
folium==0.17.0
huggingface_hub==0.23.4
pandas==2.2.2
jinja2==3.1.3
markupsafe==2.1.5
"""
open("requirements.txt", "w", encoding="utf-8").write(reqs)
print("requirements.txt fixed")

# 4. Fix app.py launch line
content = open("app.py", encoding="utf-8").read()
content = re.sub(r'demo\.launch\([^)]*\)', 'demo.launch(server_name="0.0.0.0", server_port=7860)', content)
open("app.py", "w", encoding="utf-8").write(content)
print("app.py launch line fixed")

# 5. Verify
lines = open("app.py", encoding="utf-8").readlines()
print("Last 3 lines of app.py:")
print("".join(lines[-3:]))
print("README sdk line:", [l.strip() for l in open("README.md").readlines() if "sdk" in l])
