"""
Gemma 4 OCR Engine — 核心处理模块
通过 Ollama API 调用本地 Gemma 4 模型对图像进行 OCR 识别
"""

import base64
import json
import time
from pathlib import Path
from typing import Optional

import requests
from PIL import Image

# ── 默认配置 ─────────────────────────────────────────────
DEFAULT_MODEL = "gemma4:e4b"
OLLAMA_API_URL = "http://localhost:11434/api/chat"
DEFAULT_DPI = 300
MAX_IMAGE_LONG_EDGE = 1536  # 限制最长边像素，平衡 OCR 质量与推理速度

# ── Prompt 模板（按文档类型自动选择） ────────────────────
PROMPTS = {
    "general": (
        "You are a precise OCR engine. Extract ALL text from this image.\n"
        "Rules:\n"
        "1. Preserve the original layout, paragraph breaks, and formatting.\n"
        "2. For tables, output in Markdown table format.\n"
        "3. For mixed Chinese/English, keep original languages — do NOT translate.\n"
        "4. If text is unclear, mark it as [unclear: best_guess].\n"
        "5. Output ONLY the extracted text, no commentary."
    ),
    "table": (
        "You are a precise OCR engine specialized in tables and structured data.\n"
        "Extract ALL content from this image.\n"
        "Rules:\n"
        "1. Output tables in Markdown table format with proper alignment.\n"
        "2. Preserve all numbers, currencies, and units exactly.\n"
        "3. For merged cells, repeat the content in each spanned position.\n"
        "4. Keep original languages — do NOT translate.\n"
        "5. Output ONLY the extracted content, no commentary."
    ),
    "handwriting": (
        "You are a precise OCR engine specialized in handwritten text.\n"
        "Extract ALL handwritten and printed text from this image.\n"
        "Rules:\n"
        "1. Do your best to decipher handwriting accurately.\n"
        "2. If a word is ambiguous, provide your best guess marked as [guess: word].\n"
        "3. Preserve line breaks and spatial layout.\n"
        "4. Keep original languages — do NOT translate.\n"
        "5. Output ONLY the extracted text, no commentary."
    ),
    "scan": (
        "You are a precise OCR engine for scanned documents.\n"
        "Extract ALL text from this scanned page image.\n"
        "Rules:\n"
        "1. Ignore scanning artifacts, watermarks, and background noise.\n"
        "2. Preserve headings, paragraphs, lists, and table structures.\n"
        "3. For tables, use Markdown table format.\n"
        "4. Keep original languages — do NOT translate.\n"
        "5. Output ONLY the extracted text, no commentary."
    ),
}

# ── 自动检测 prompt ──────────────────────────────────────
AUTO_DETECT_PROMPT = (
    "Classify this image into exactly ONE category. "
    "Reply with ONLY the category name, nothing else.\n"
    "Categories: general, table, handwriting, scan"
)


def resize_image_if_needed(image: Image.Image, max_long_edge: int = MAX_IMAGE_LONG_EDGE) -> Image.Image:
    """如果图片过大，按比例缩小到 max_long_edge 像素"""
    w, h = image.size
    if max(w, h) <= max_long_edge:
        return image
    scale = max_long_edge / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.LANCZOS)


def image_to_base64(image_path: str, max_long_edge: int = MAX_IMAGE_LONG_EDGE) -> str:
    """读取图片并转为 base64 字符串，必要时缩放"""
    img = Image.open(image_path)
    img = resize_image_if_needed(img, max_long_edge)
    # 保存为 PNG 到内存
    from io import BytesIO
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_ollama(
    prompt: str,
    image_b64: str,
    model: str = DEFAULT_MODEL,
    num_ctx: int = 8192,
    temperature: float = 0.1,
    verbose: bool = False,
) -> dict:
    """
    调用 Ollama API 进行图像识别（流式模式，避免超时）

    使用 stream=True 逐块读取响应，不受 HTTP 超时限制。
    只要模型持续产出 token，连接就不会断开。
    """
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
        "stream": True,
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
        },
    }

    try:
        # 连接超时 30s，读取超时 None（流式模式下由 iter_lines 控制）
        resp = requests.post(
            OLLAMA_API_URL, json=payload,
            timeout=(30, None),
            stream=True,
        )
        resp.raise_for_status()

        # 逐块读取流式响应
        chunks = []
        last_chunk_data = {}
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            chunks.append(token)
            if verbose and token:
                print(token, end="", flush=True)
            # 最后一块包含统计信息
            if chunk.get("done"):
                last_chunk_data = chunk

        if verbose:
            print()  # 换行

        full_text = "".join(chunks)
        return {
            "text": full_text,
            "model": last_chunk_data.get("model", model),
            "eval_count": last_chunk_data.get("eval_count", 0),
            "eval_duration_ns": last_chunk_data.get("eval_duration", 0),
        }

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "无法连接 Ollama 服务。请确认已运行: ollama serve"
        )
    except requests.exceptions.ReadTimeout:
        raise RuntimeError(
            "Ollama 连接超时。模型可能正在首次加载到内存中，请稍候重试。"
        )


def detect_content_type(image_b64: str, model: str = DEFAULT_MODEL) -> str:
    """自动检测图片内容类型"""
    result = call_ollama(AUTO_DETECT_PROMPT, image_b64, model=model, num_ctx=256)
    detected = result["text"].strip().lower()
    # 容错：匹配最接近的类别
    for category in PROMPTS:
        if category in detected:
            return category
    return "general"


def ocr_single_image(
    image_path: str,
    doc_type: str = "auto",
    model: str = DEFAULT_MODEL,
    max_long_edge: int = MAX_IMAGE_LONG_EDGE,
) -> dict:
    """
    对单张图片执行 OCR

    Returns:
        {
            "text": str,           # 识别文本
            "doc_type": str,       # 文档类型
            "model": str,          # 使用的模型
            "tokens": int,         # 输出 token 数
            "duration_ms": float,  # 耗时（毫秒）
            "image_path": str,     # 图片路径
        }
    """
    image_b64 = image_to_base64(image_path, max_long_edge)

    # 自动检测文档类型
    if doc_type == "auto":
        doc_type = detect_content_type(image_b64, model)

    prompt = PROMPTS.get(doc_type, PROMPTS["general"])

    start = time.time()
    result = call_ollama(prompt, image_b64, model=model)
    duration_ms = (time.time() - start) * 1000

    return {
        "text": result["text"],
        "doc_type": doc_type,
        "model": result["model"],
        "tokens": result["eval_count"],
        "duration_ms": round(duration_ms, 1),
        "image_path": str(image_path),
    }
