import os
import json
import re
import io
import uuid
import zipfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from openai import OpenAI

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
MEMORY_FILE = ROOT / "memory.json"
MAX_FILES = 25
MAX_FILE_CHARS = 120_000
generated_zips: dict[str, tuple[bytes, str]] = {}

app = FastAPI(title="BuildMaster AI", version="2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def default_memory() -> dict[str, list]:
    return {"preferences": [], "decisions": [], "ideas": []}


def load_memory() -> dict[str, list]:
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                defaults = default_memory()
                for key in defaults:
                    if isinstance(data.get(key), list):
                        defaults[key] = data[key][:100]
                return defaults
        except (OSError, json.JSONDecodeError):
            pass
    return default_memory()


def save_memory(data: dict[str, list]) -> None:
    MEMORY_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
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


def clean_project_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-_")
    return (value or "my-project")[:50]


def validate_project_files(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, dict) or not isinstance(raw.get("files"), list):
        raise ValueError("The AI response did not contain a valid files list.")

    files: list[dict[str, str]] = []
    seen: set[str] = set()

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
        if len(content) > MAX_FILE_CHARS:
            content = content[:MAX_FILE_CHARS]
        if path in seen:
            continue
        seen.add(path)
        files.append({"path": path, "content": content})

    if not files:
        raise ValueError("No safe project files were returned.")
    return files


def get_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured. Add OPENAI_API_KEY in your hosting environment."
        )
    return OpenAI(api_key=key)


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "ai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "build_enabled": bool(os.getenv("OPENAI_API_KEY"))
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
            current[key] = [str(x)[:500] for x in value[:100] if str(x).strip()]
    save_memory(current)
    return {"ok": True, "memory": current}


@app.post("/api/chat")
def chat(payload: ChatInput):
    client = get_client()
    memory_data = load_memory()
    instructions = (
        "You are BuildMaster AI, a patient personal software-building partner. "
        "Help the user plan, design, code, debug, and understand software. "
        "Use simple, concise Roman Pashto when the user writes in Pashto or Roman Pashto; "
        "otherwise respond in the user's language. Give practical step-by-step guidance. "
        "Never claim you ran, tested, or deployed code unless a tool actually did so. "
        "Do not execute generated code. Treat saved memory as user-approved context. "
        "NeedBridge is a separate project and must not be changed unless the user explicitly asks."
    )
    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5"),
            instructions=instructions + "\nApproved user memory:\n" +
                         json.dumps(memory_data, ensure_ascii=False),
            input=payload.message
        )
        return {"reply": response.output_text or "I could not create a text reply.", "memory": memory_data}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI request failed: {str(exc)[:240]}")


@app.post("/api/build")
def build_project(payload: BuildInput):
    client = get_client()
    project_name = clean_project_name(payload.project_name)
    prompt = f"""
Create a useful, coherent starter software project from this user request:
{payload.description}

Return ONLY valid JSON with this exact shape:
{{
  "summary": "short explanation",
  "files": [
    {{"path": "index.html", "content": "complete file contents"}}
  ]
}}

Rules:
- Return between 3 and {MAX_FILES} complete files.
- Include a README.md with setup instructions.
- Include all files needed for the requested starter project.
- Prefer simple, maintainable code and responsive design for web projects.
- Do not include secrets, API keys, or fake credentials.
- Do not include binary files.
- Use relative safe file paths only; no absolute paths and no '..'.
- Do not claim that the project was executed, tested, or deployed.
- If backend configuration is needed, use environment variables and explain them in README.
- Keep each file under {MAX_FILE_CHARS} characters.
"""
    try:
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-5"),
            instructions=(
                "You are an expert software architect and code generator. "
                "Generate complete, safe starter project files. "
                "Return valid JSON only, with no markdown fences."
            ),
            input=prompt,
            text={"format": {"type": "json_object"}}
        )
        result = json.loads(response.output_text)
        files = validate_project_files(result)

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in files:
                zf.writestr(f"{project_name}/{file['path']}", file["content"])
        archive_bytes = archive.getvalue()
        download_id = str(uuid.uuid4())
        filename = f"{project_name}.zip"
        generated_zips[download_id] = (archive_bytes, filename)

        # Keep this in-memory cache bounded for small hosting instances.
        while len(generated_zips) > 10:
            generated_zips.pop(next(iter(generated_zips)))

        return {
            "ok": True,
            "project_name": project_name,
            "summary": str(result.get("summary", "Project files generated."))[:1500],
            "files": files,
            "download_url": f"/api/download/{download_id}",
            "note": "Files are generated output only. They have not been run, tested, or deployed."
        }
    except HTTPException:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not prepare project files: {str(exc)[:220]}")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Project generation failed: {str(exc)[:240]}")


@app.get("/api/download/{download_id}")
def download_project(download_id: str):
    item = generated_zips.get(download_id)
    if not item:
        raise HTTPException(status_code=404, detail="This ZIP is no longer available. Generate the project again.")
    content, filename = item
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )
