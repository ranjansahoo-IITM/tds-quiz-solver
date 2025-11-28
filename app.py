# app.py — FINAL AI PIPE VERSION (No Google Billing Required)
import os, json, asyncio, csv, re, base64, time, io
from urllib.parse import urljoin

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

import aiohttp
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from playwright.async_api import async_playwright
from openai import OpenAI  # NEW: We use OpenAI client for AI Pipe
from pypdf import PdfReader
import pandas as pd

# ---------------- ENV ----------------
load_dotenv()
EMAIL = os.getenv("MY_EMAIL")
SECRET = os.getenv("MY_SECRET")

# AI PIPE SETUP
# Get this token from https://aipipe.org/login
AIPIPE_TOKEN = os.getenv("AIPIPE_TOKEN") 

if not AIPIPE_TOKEN:
    print("⚠️ WARNING: AIPIPE_TOKEN is missing in .env file!")

# We connect to AI Pipe's OpenRouter endpoint
client = OpenAI(
    base_url="https://aipipe.org/openrouter/v1",
    api_key=AIPIPE_TOKEN
)

# Using Gemini via OpenRouter (through AI Pipe)
MODEL_NAME = "google/gemini-2.0-flash-lite-001"

app = FastAPI()

# ---------------- Core Helpers ----------------

async def fetch_file(url):
    """Downloads a file (CSV/PDF/HTML) from a URL."""
    print(f"[DEBUG] Fetching file: {url}")
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.read()

async def render_page(url):
    """Renders page + Screenshot for Vision"""
    print(f"[DEBUG] Rendering page: {url}")
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1280, "height": 1024}) 
        page = await context.new_page()
        
        try:
            await page.goto(url, wait_until="networkidle", timeout=25000)
        except:
            print("[DEBUG] NetworkIdle timeout, checking DOM...")
        
        await asyncio.sleep(2) 

        html = await page.content()
        txt = await page.inner_text("body")
        
        screenshot_bytes = await page.screenshot(full_page=True)
        screenshot_b64 = base64.b64encode(screenshot_bytes).decode('utf-8')

        await browser.close()
        return txt, html, screenshot_b64

# ---------------- LLM Helper (AI Pipe / OpenAI Compatible) ----------------

def ask_llm(prompt, image_b64=None):
    """
    Sends request to AI Pipe using the OpenAI format.
    """
    system_instruction = (
        "You are a data extraction agent. "
        "Return ONLY the requested answer. "
        "No Markdown, no explanations."
    )
    
    # Build the message payload
    messages = [
        {"role": "system", "content": system_instruction},
    ]

    user_content = []
    
    # 1. Add Text
    user_content.append({"type": "text", "text": prompt})

    # 2. Add Image (if present)
    if image_b64:
        user_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image_b64}"
            }
        })

    messages.append({"role": "user", "content": user_content})

    try:
        # Call AI Pipe
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1
        )
        
        answer = response.choices[0].message.content.strip()
        
        # Clean Markdown formatting
        if answer.startswith("```"):
            answer = re.sub(r"^```\w*\n", "", answer)
            answer = re.sub(r"\n```$", "", answer)
        return answer

    except Exception as e:
        print(f"[ERROR] AI Pipe Call Failed: {e}")
        return f"ERROR_LLM: {str(e)}"

# ---------------- Specific Solvers ----------------

async def solve_csv(html, base_url, question):
    """
    Smart CSV Solver: Using AI Pipe to generate Pandas code.
    """
    soup = BeautifulSoup(html, "html.parser")
    csv_url = None
    for a in soup.find_all("a", href=True):
        if ".csv" in a["href"].lower() or "csv" in a.text.lower():
            csv_url = urljoin(base_url, a["href"])
            break
    
    if not csv_url: return None

    print(f"[DEBUG] Detected CSV Task. Downloading: {csv_url}")
    
    try:
        csv_bytes = await fetch_file(csv_url)
        df = pd.read_csv(io.BytesIO(csv_bytes))
        
        # Handle headerless CSVs
        if len(df.columns) > 0 and str(df.columns[0]).replace('.','',1).isdigit():
            print("[DEBUG] Detected CSV without headers. Reloading...")
            df = pd.read_csv(io.BytesIO(csv_bytes), header=None)
            df.columns = [f"col_{i}" for i in range(len(df.columns))]
        
        columns = list(df.columns)
        
        # Ask AI Pipe for the code
        prompt = (
            f"I have a pandas DataFrame `df` with columns: {columns}\n"
            f"The user asks: {question}\n\n"
            "Write a single line of Python code to calculate the answer.\n"
            "CRITICAL RULES:\n"
            "1. DEFAULT to using `.sum()` for calculations involving filtering or cutoffs.\n"
            "2. ONLY use `.count()` if the question explicitly says 'how many' or 'count'.\n"
            "3. If the question says 'Cutoff: X', it means: `df[df['col'] > X]['col'].sum()`.\n"
            "4. Assign result to variable `result`.\n"
            "5. Do NOT use print().\n"
            "Return ONLY the code."
        )
        
        code_snippet = ask_llm(prompt)
        print(f"[DEBUG] AI Pipe Code: {code_snippet}")
        
        # Execute the code
        local_scope = {'df': df}
        exec(code_snippet, {}, local_scope)
        
        result = local_scope.get('result', 0)
        return str(result)

    except Exception as e:
        print(f"[ERROR] CSV Logic Failed: {e}")
        return "0"

async def solve_pdf(html, base_url, question):
    soup = BeautifulSoup(html, "html.parser")
    pdf_url = None
    for a in soup.find_all("a", href=True):
        if ".pdf" in a["href"].lower():
            pdf_url = urljoin(base_url, a["href"])
            break
            
    if not pdf_url: return None

    print(f"[DEBUG] Detected PDF Task. Downloading: {pdf_url}")
    try:
        pdf_bytes = await fetch_file(pdf_url)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pdf_text = ""
        for page in reader.pages:
            pdf_text += page.extract_text() + "\n"
        
        prompt = f"Context PDF Content:\n{pdf_text[:80000]}\n\nQuestion: {question}"
        return ask_llm(prompt)
    except Exception as e:
        return f"Error reading PDF: {e}"

async def solve_scrape(html, base_url, question):
    """
    Visits a secondary link to find the secret code.
    """
    soup = BeautifulSoup(html, "html.parser")
    candidates = []
    for a in soup.find_all("a", href=True):
        href = a["href"].lower()
        text = a.text.lower()
        if "submit" not in href and "submit" not in text and ".csv" not in href:
            candidates.append(urljoin(base_url, a["href"]))
    
    if not candidates: return None

    target_url = candidates[0]
    print(f"[DEBUG] Detected Scrape Task. Visiting: {target_url}")
    
    try:
        # Use render_page to handle JS
        txt, _, _ = await render_page(target_url)
        prompt = (
            f"I just visited a page and found this text:\n\n{txt[:20000]}\n\n"
            f"User Question: {question}\n\n"
            "Find the SECRET CODE or ANSWER. "
            "Ignore email addresses. Return ONLY the code/answer."
        )
        return ask_llm(prompt)
    except Exception as e:
        print(f"[ERROR] Scrape failed: {e}")
        return None

# ---------------- Dispatcher ----------------

async def solve_any(url):
    print(f"[DEBUG] Processing: {url}")
    txt, html, screenshot = await render_page(url)
    
    if "csv" in txt.lower() or "value column" in txt.lower():
        ans = await solve_csv(html, url, txt)
        if ans is not None: return ans

    if "pdf" in txt.lower() or "download" in txt.lower():
        ans = await solve_pdf(html, url, txt)
        if ans is not None: return ans

    if "scrape" in txt.lower() or "link" in txt.lower() or "code" in txt.lower():
        ans = await solve_scrape(html, url, txt)
        if ans is not None: return ans
            
    print("[DEBUG] Fallback to Multimodal LLM")
    prompt = f"Context HTML:\n{html[:80000]}\n\nQuestion: {txt}\n\nExtract the answer."
    return ask_llm(prompt, image_b64=screenshot)

# ---------------- URL Detection ----------------

def find_submit_url(txt, html, base_url):
    soup = BeautifulSoup(html, "html.parser")

    # 1. Base64
    b64_blocks = re.findall(r"atob\(`(.*?)`\)", html)
    for b64 in b64_blocks:
        try:
            decoded = base64.b64decode(b64).decode("utf-8", errors="ignore")
            if "submit" in decoded.lower():
                urls = re.findall(r"https?://[^\s\"'<]+", decoded)
                for u in urls: 
                    if "submit" in u.lower(): return u
        except: pass

    # 2. Forms
    form = soup.find("form", action=True)
    if form: return urljoin(base_url, form["action"])

    # 3. Regex
    match = re.search(r"Post your answer to\s*:?\s*((?:https?://|/)[^\\s\"'<]+)", txt + html, re.IGNORECASE)
    if match:
        raw = match.group(1).strip().strip('",\'.')
        return urljoin(base_url, raw)

    # 4. AI Pipe Backup
    print("[DEBUG] Regex URL detection failed. Asking AI Pipe...")
    prompt = (
        f"Analyze the text:\n{txt[:5000]}\n"
        "Find the URL to POST the answer to. Return only the URL."
    )
    llm_url = ask_llm(prompt)
    if llm_url and ("http" in llm_url or "/" in llm_url):
        return urljoin(base_url, llm_url.strip().strip('",\''))

    return None

# ---------------- Auto-chain Logic ----------------

async def solve_chain(start_url, deadline):
    url = start_url
    visited = set()

    while url and time.time() < deadline:
        if url in visited: 
            print("[WARN] Loop detected. Stopping.")
            break
        visited.add(url)

        answer = await solve_any(url)
        print(f"[DEBUG] Calculated Answer: {answer}")

        if answer is None or (isinstance(answer, str) and answer.startswith("ERROR")):
            return {"error": f"Extraction Failed: {answer}"}

        txt, html, _ = await render_page(url)
        submit_url = find_submit_url(txt, html, url)
        
        if not submit_url:
            return {"error": "No submit URL found", "last_url": url}

        payload = {
            "email": EMAIL,
            "secret": SECRET,
            "url": url,
            "answer": answer
        }
        
        print(f"[DEBUG] Submitting to {submit_url}...")

        try:
            async with aiohttp.ClientSession() as s:
                async with s.post(submit_url, json=payload) as r:
                    resp = await r.json()
                    print(f"[DEBUG] Server Response: {resp}")
                    
                    next_url = resp.get("url")
                    if next_url:
                        url = next_url
                    elif resp.get("correct") is True:
                        return resp 
                    else:
                        print("[DEBUG] Incorrect answer. Stopping.")
                        break

        except Exception as e:
            return {"error": str(e)}

    return {"status": "finished"}

@app.post("/")
async def main(request: Request):
    try:
        data = await request.json()
    except:
        raise HTTPException(400, "Invalid JSON")

    if data.get("secret") != SECRET:
        raise HTTPException(403, "Secret incorrect")

    quiz_url = data.get("url")
    if not quiz_url:
        raise HTTPException(400, "URL missing")

    deadline = time.time() + 175
    result = await solve_chain(quiz_url, deadline)
    return JSONResponse(content=result)