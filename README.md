# BuildMaster AI — Python Edition

A personal software-building assistant using FastAPI and the OpenAI API.

## Features
- AI chat for planning, coding help, and debugging guidance.
- Generate starter project files from a plain-language description.
- Preview generated source files in the browser.
- Download generated projects as ZIP files.
- Review and save approved preferences, decisions, and ideas.

## Run locally
1. Install Python 3.10 or newer.
2. Install dependencies: `pip install -r requirements.txt`
3. Set `OPENAI_API_KEY` in your environment. Never commit this key.
4. Optional: set `OPENAI_MODEL` to a model available to your account (default: `gpt-5`).
5. Run: `uvicorn app:app --host 0.0.0.0 --port 8000`
6. Open `http://localhost:8000`.

## Deploy on Render
- Create a new Web Service from this repository, or use the included Blueprint.
- Add `OPENAI_API_KEY` as a secret environment variable in Render.
- Confirm `OPENAI_MODEL` is available to your API account.
- Hosting providers may require identity or payment verification.

## Important limitations
- OpenAI API usage may cost money; ChatGPT plan access does not automatically include API credits.
- Memory is stored in `memory.json` on the server. Some free hosts use temporary storage, so it is not reliable permanent cross-device memory.
- Generated code is output only. This app does not execute untrusted generated code, run tests, or autonomously deploy projects.
- Generated ZIP downloads are kept temporarily in server memory and may disappear after a restart.
- Do not paste API keys into chat or commit them to GitHub.
- NeedBridge is a separate project and is not included or modified.
