import os
import json
import re
import io
import uuid
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
MEMORY_FILE = ROOT / "memory.json"

MAX_FILES = 25
MAX_FILE_CHARS = 120000
generated_zips = {}

app = FastAPI(title="BuildMaster AI", version="3.0")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def default_memory():
    return {"preferences": [], "decisions": [], "ideas": []}


def load_memory():
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                defaults = default_memory()
                for key in defaults:
                    if isinstance(data.get(key), list):
                        defaults[key] = data[key][:100]
                return defaults
        except Exception:
            pass
    return default_memory()


def save_memory(data):
    MEMORY_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


class ChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=12000)


class BuildInput(BaseModel):
    description: str = Field(min_length=10, max_length=12000)
    project_name: str = Field(default="my-project", max_length=60)


class MemoryInput(BaseModel):
    preferences: list[str] | None = None
    decisions: list[str] | None = None
    ideas: list[str] | None = None


def get_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is missing in hosting environment."
        )
    return genai.Client(api_key=key)


def get_model():
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def clean_project_name(value):
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip())
    return (value.strip("-_") or "my-project")[:50]


def validate_project_files(raw: Any):
    if not isinstance(raw, dict) or not isinstance(raw.get("files"), list):
        raise ValueError("Invalid AI files response.")

    files = []
    seen = set()

    for item in raw["files"][:MAX_FILES]:
        if not isinstance(item, dict):
            continue

        path = str(item.get("path", "")).replace("\\", "/").strip()
        content = item.get("content", "")

        if not path or not isinstance(content, str):
            continue

        parts = Path(path).parts

        if path.startswith("/") or ".." in parts or ":" in path:
            continue

        if path in seen:
            continue

        seen.add(path)
        files.append({
            "path": path,
            "content": content[:MAX_FILE_CHARS]
        })

    if not files:
        raise ValueError("No safe project files returned.")

    return files


def ask_gemini(prompt, instructions):
    client = get_client()
    try:
        response = client.models.generate_content(
            model=get_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                max_output_tokens=8192,
                temperature=0.6
            )
        )
        if not response.text:
            raise ValueError("Gemini returned an empty response.")
        return response.text
    finally:
        client.close()


@app.get("/")
def home():
    index = ROOT / "index.html"
    static_index = STATIC_DIR / "index.html"

    if static_index.is_file():
        return FileResponse(static_index)

    if index.is_file():
        return FileResponse(index)

    return HTMLResponse("<h2>BuildMaster AI backend is running.</h2>")


@app.get("/api/health")
def health():
    configured = bool(os.getenv("GEMINI_API_KEY"))
    return {
        "ok": True,
        "provider": "Google Gemini",
        "ai_configured": configured,
        "build_enabled": configured
    }


@app.get("/api/memory")
def memory():
    return load_memory()


@app.post("/api/memory")
def update_memory(payload: MemoryInput):
    current = load_memory()

    for key in ("preferences", "decisions", "ideas"):
        value = getattr(payload, key)
        if value is not None:
            current[key] = [
                str(x)[:500]
                for x in value[:100]
                if str(x).strip()
            ]

    save_memory(current)
    return {"ok": True, "memory": current}


@app.post("/api/chat")
def chat(payload: ChatInput):
    memory_data = load_memory()

    instructions = (
        "You are BuildMaster AI, a personal software-building assistant. "
        "Help users plan, design, code and debug software. "
        "When the user writes Pashto or Roman Pashto, answer in simple "
        "Roman Pashto. Give short practical steps. "
        "Never claim code was tested or deployed unless it actually was. "
        "Treat saved memory as approved user context."
    )

    prompt = (
        "User message:\n" + payload.message +
        "\n\nApproved memory:\n" +
        json.dumps(memory_data, ensure_ascii=False)
    )

    try:
        reply = ask_gemini(prompt, instructions)
        return {"reply": reply, "memory": memory_data}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini error: {str(exc)[:200]}"
        )


@app.post("/api/build")
def build_project(payload: BuildInput):
    project_name = clean_project_name(payload.project_name)

    prompt = f"""
Create a complete starter software project for this request:

{payload.description}

Return ONLY valid JSON:
{{
  "summary": "short explanation",
  "files": [
    {{"path": "index.html", "content": "complete code"}}
  ]
}}

Rules:
- Create 3 to {MAX_FILES} files.
- Include README.md.
- Use safe relative file paths.
- No API keys or secrets.
- No binary files.
- Include complete file contents.
- Do not claim that files were tested or deployed.
"""

    client = get_client()

    try:
        try:
            response = client.models.generate_content(
                model=get_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are an expert software architect. "
                        "Return valid JSON only, without Markdown fences."
                    ),
                    response_mime_type="application/json",
                    max_output_tokens=16000,
                    temperature=0.4
                )
            )
        finally:
            client.close()

        result = json.loads(response.text)
        files = validate_project_files(result)

        archive = io.BytesIO()

        with zipfile.ZipFile(
            archive, "w", zipfile.ZIP_DEFLATED
        ) as zf:
            for file in files:
                zf.writestr(
                    f"{project_name}/{file['path']}",
                    file["content"]
                )

        download_id = str(uuid.uuid4())

        generated_zips[download_id] = (
            archive.getvalue(),
            f"{project_name}.zip"
        )

        while len(generated_zips) > 10:
            generated_zips.pop(next(iter(generated_zips)))

        return {
            "ok": True,
            "project_name": project_name,
            "summary": str(result.get("summary", ""))[:1500],
            "files": files,
            "download_url": f"/api/download/{download_id}",
            "note": "Files have not been run or tested."
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Build error: {str(exc)[:200]}"
        )


@app.get("/api/download/{download_id}")
def download_project(download_id: str):
    item = generated_zips.get(download_id)

    if not item:
        raise HTTPException(
            status_code=404,
            detail="ZIP expired. Generate the project again."
        )

    content, filename = item

    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )
