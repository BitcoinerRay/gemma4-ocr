#!/usr/bin/env python3
"""
Gemma 4 OCR — 命令行工具
使用本地 Ollama + Gemma 4 对 PDF / 图片进行 OCR

用法:
    python ocr.py input.pdf                          # 基本用法，输出 JSON
    python ocr.py input.pdf -f md                    # 输出 Markdown
    python ocr.py input.pdf -f txt                   # 输出纯文本
    python ocr.py input.pdf -o result.json           # 指定输出文件
    python ocr.py input.pdf -p 1-5                   # 只处理第 1~5 页
    python ocr.py input.pdf -p 1,3,7-10              # 处理第 1、3、7~10 页
    python ocr.py ./pdf_folder/                      # 批量处理文件夹中所有 PDF
    python ocr.py input.pdf -t table                 # 指定文档类型
    python ocr.py input.pdf --model gemma4:26b       # 使用更大的模型
    python ocr.py image.png                          # 直接 OCR 图片
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from ocr_engine import (
    DEFAULT_DPI,
    DEFAULT_MODEL,
    MAX_IMAGE_LONG_EDGE,
    ocr_single_image,
)

# ── 支持的文件格式 ───────────────────────────────────────
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
PDF_EXT = ".pdf"
OUTPUT_FORMATS = {"json", "md", "txt"}
FORMAT_EXTENSIONS = {"json": ".json", "md": ".md", "txt": ".txt"}


# ── 页码解析 ─────────────────────────────────────────────
def parse_pages(page_str: str) -> list[int]:
    """
    解析页码字符串，如 "1-5", "1,3,7-10"
    返回排序后的页码列表（1-based）
    """
    pages = set()
    for part in page_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            pages.update(range(int(start), int(end) + 1))
        else:
            pages.add(int(part))
    return sorted(pages)


# ── PDF 转图片 ────────────────────────────────────────────
def pdf_to_images(
    pdf_path: str,
    output_dir: str,
    dpi: int = DEFAULT_DPI,
    pages: list[int] | None = None,
) -> list[Path]:
    """
    使用 pdftoppm (poppler) 将 PDF 转为 PNG 图片
    返回图片路径列表
    """
    if not shutil.which("pdftoppm"):
        print("错误: 未找到 pdftoppm，请先安装 poppler:")
        print("  macOS:  brew install poppler")
        print("  Ubuntu: sudo apt install poppler-utils")
        sys.exit(1)

    output_prefix = str(Path(output_dir) / "page")

    if pages:
        for p in pages:
            cmd = [
                "pdftoppm", "-png", "-r", str(dpi),
                "-f", str(p), "-l", str(p),
                pdf_path, output_prefix,
            ]
            subprocess.run(cmd, check=True, capture_output=True)
    else:
        cmd = ["pdftoppm", "-png", "-r", str(dpi), pdf_path, output_prefix]
        subprocess.run(cmd, check=True, capture_output=True)

    images = sorted(Path(output_dir).glob("page-*.png"))

    if not images:
        print(f"错误: 未能从 {pdf_path} 提取任何页面图片。")
        sys.exit(1)

    return images


def extract_page_number(image_path: Path) -> int:
    """从 pdftoppm 生成的文件名中提取页码（如 page-01.png → 1）"""
    stem = image_path.stem
    num_part = stem.split("-")[-1]
    return int(num_part)


# ── 单文件处理 ────────────────────────────────────────────
def process_single_file(
    file_path: str,
    doc_type: str = "auto",
    model: str = DEFAULT_MODEL,
    dpi: int = DEFAULT_DPI,
    pages: list[int] | None = None,
    max_long_edge: int = MAX_IMAGE_LONG_EDGE,
) -> dict:
    """处理单个 PDF 或图片文件，返回统一的结果结构"""
    file_path = Path(file_path)
    start_time = time.time()

    if file_path.suffix.lower() in IMAGE_EXTS:
        print(f"🔍 识别图片中...", end="", flush=True)
        result = ocr_single_image(str(file_path), doc_type, model, max_long_edge)
        secs = result["duration_ms"] / 1000
        print(f" ✓ ({secs:.1f}s, {result['tokens']} tokens)")
        total_ms = (time.time() - start_time) * 1000
        return {
            "file": str(file_path.resolve()),
            "total_pages": 1,
            "processed_pages": 1,
            "model": result["model"],
            "created_at": datetime.now().isoformat(),
            "total_duration_ms": round(total_ms, 1),
            "pages": [
                {
                    "page": 1,
                    "text": result["text"],
                    "doc_type": result["doc_type"],
                    "tokens": result["tokens"],
                    "duration_ms": result["duration_ms"],
                }
            ],
        }

    elif file_path.suffix.lower() == PDF_EXT:
        with tempfile.TemporaryDirectory(prefix="gemma4_ocr_") as tmpdir:
            print(f"📄 正在转换 PDF → 图片 (DPI={dpi})...")
            images = pdf_to_images(str(file_path), tmpdir, dpi, pages)

            page_results = []
            print(f"🔍 开始 OCR 识别，共 {len(images)} 页\n")

            for idx, img_path in enumerate(images):
                page_num = extract_page_number(img_path)
                print(f"  [{idx+1}/{len(images)}] 第 {page_num} 页 — 识别中...", end="", flush=True)
                result = ocr_single_image(
                    str(img_path), doc_type, model, max_long_edge
                )
                secs = result["duration_ms"] / 1000
                print(f" ✓ ({secs:.1f}s, {result['tokens']} tokens)")
                page_results.append(
                    {
                        "page": page_num,
                        "text": result["text"],
                        "doc_type": result["doc_type"],
                        "tokens": result["tokens"],
                        "duration_ms": result["duration_ms"],
                    }
                )

            total_ms = (time.time() - start_time) * 1000
            return {
                "file": str(file_path.resolve()),
                "total_pages": len(images),
                "processed_pages": len(page_results),
                "model": model,
                "created_at": datetime.now().isoformat(),
                "total_duration_ms": round(total_ms, 1),
                "pages": page_results,
            }
    else:
        print(f"错误: 不支持的文件格式 '{file_path.suffix}'")
        print(f"支持的格式: PDF, {', '.join(IMAGE_EXTS)}")
        sys.exit(1)


# ── 批量处理 ──────────────────────────────────────────────
def process_batch(
    folder_path: str,
    doc_type: str = "auto",
    model: str = DEFAULT_MODEL,
    dpi: int = DEFAULT_DPI,
    max_long_edge: int = MAX_IMAGE_LONG_EDGE,
) -> list[dict]:
    """批量处理文件夹中所有 PDF 和图片"""
    folder = Path(folder_path)
    files = sorted(
        f
        for f in folder.iterdir()
        if f.suffix.lower() in IMAGE_EXTS or f.suffix.lower() == PDF_EXT
    )

    if not files:
        print(f"错误: 在 {folder} 中未找到任何 PDF 或图片文件。")
        sys.exit(1)

    print(f"📁 批量模式: 找到 {len(files)} 个文件\n")
    results = []

    for i, f in enumerate(files, 1):
        print(f"\n{'━' * 60}")
        print(f"[{i}/{len(files)}] 正在处理: {f.name}")
        print(f"{'━' * 60}")
        result = process_single_file(str(f), doc_type, model, dpi)
        results.append(result)

    return results


# ── 输出格式化 ────────────────────────────────────────────
def format_as_json(data: dict | list[dict]) -> str:
    """输出为 JSON 格式"""
    return json.dumps(data, ensure_ascii=False, indent=2)


def format_as_markdown(data: dict | list[dict]) -> str:
    """输出为 Markdown 格式"""
    items = data if isinstance(data, list) else [data]
    parts = []

    for doc in items:
        filename = Path(doc["file"]).name
        model = doc.get("model", "unknown")
        created = doc.get("created_at", "")
        total_sec = doc.get("total_duration_ms", 0) / 1000

        parts.append(f"# OCR: {filename}\n")
        parts.append(f"> Model: `{model}` | Pages: {doc['processed_pages']} | "
                     f"Time: {total_sec:.1f}s | Date: {created}\n")

        for page in doc["pages"]:
            page_sec = page.get("duration_ms", 0) / 1000
            parts.append(f"\n---\n")
            parts.append(f"## Page {page['page']}\n")
            parts.append(f"<!-- type: {page.get('doc_type', 'unknown')} | "
                         f"{page_sec:.1f}s | {page.get('tokens', 0)} tokens -->\n")
            parts.append(f"\n{page['text']}\n")

    return "\n".join(parts)


def format_as_text(data: dict | list[dict]) -> str:
    """输出为纯文本格式"""
    items = data if isinstance(data, list) else [data]
    parts = []

    for doc in items:
        if len(items) > 1:
            filename = Path(doc["file"]).name
            parts.append(f"{'=' * 60}")
            parts.append(f"FILE: {filename}")
            parts.append(f"{'=' * 60}\n")

        for i, page in enumerate(doc["pages"]):
            if len(doc["pages"]) > 1:
                parts.append(f"--- Page {page['page']} ---\n")
            parts.append(page["text"])
            if i < len(doc["pages"]) - 1:
                parts.append("")  # 页间空行

    return "\n".join(parts)


FORMATTERS = {
    "json": format_as_json,
    "md": format_as_markdown,
    "txt": format_as_text,
}


# ── 打印摘要 ──────────────────────────────────────────────
def print_summary(data: dict | list[dict]):
    """打印处理结果摘要"""
    print(f"\n{'═' * 60}")
    print("📊 OCR 处理完成")
    print(f"{'═' * 60}")

    if isinstance(data, list):
        total_pages = sum(d["processed_pages"] for d in data)
        total_ms = sum(d["total_duration_ms"] for d in data)
        print(f"  文件数量:   {len(data)}")
        print(f"  总页数:     {total_pages}")
        print(f"  总耗时:     {total_ms / 1000:.1f} 秒")
        if total_pages > 0:
            print(f"  平均每页:   {total_ms / total_pages / 1000:.1f} 秒")
    else:
        print(f"  文件:       {Path(data['file']).name}")
        print(f"  处理页数:   {data['processed_pages']}")
        print(f"  总耗时:     {data['total_duration_ms'] / 1000:.1f} 秒")
        if data["processed_pages"] > 0:
            avg = data["total_duration_ms"] / data["processed_pages"] / 1000
            print(f"  平均每页:   {avg:.1f} 秒")
        print(f"  模型:       {data['model']}")


# ── CLI ───────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Gemma 4 OCR — 本地 AI 驱动的 PDF/图片文字识别工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python ocr.py document.pdf                    OCR 输出 JSON（默认）
  python ocr.py document.pdf -f md              OCR 输出 Markdown
  python ocr.py document.pdf -f txt             OCR 输出纯文本
  python ocr.py document.pdf -o result.md       指定输出文件（自动识别格式）
  python ocr.py document.pdf -p 1-5             只处理第 1~5 页
  python ocr.py document.pdf -p 1,3,7-10        处理指定页码
  python ocr.py ./pdfs/                         批量处理整个文件夹
  python ocr.py scan.pdf -t scan                指定扫描件类型
  python ocr.py photo.png                       直接 OCR 图片
  python ocr.py doc.pdf --model gemma4:26b      使用更强的模型
        """,
    )

    parser.add_argument(
        "input",
        help="PDF 文件、图片文件或包含它们的文件夹路径",
    )
    parser.add_argument(
        "-o", "--output",
        help="输出文件路径（根据扩展名自动识别格式，或配合 -f 使用）",
    )
    parser.add_argument(
        "-f", "--format",
        choices=["json", "md", "txt"],
        default=None,
        help="输出格式: json（默认）、md（Markdown）、txt（纯文本）",
    )
    parser.add_argument(
        "-p", "--pages",
        help="指定页码范围，如 '1-5' 或 '1,3,7-10'（仅 PDF 有效）",
    )
    parser.add_argument(
        "-t", "--type",
        choices=["auto", "general", "table", "handwriting", "scan"],
        default="auto",
        help="文档类型（默认: auto 自动检测）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama 模型名称（默认: {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PDF 转图片分辨率（默认: {DEFAULT_DPI}）",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=MAX_IMAGE_LONG_EDGE,
        help=f"图片最长边像素限制（默认: {MAX_IMAGE_LONG_EDGE}）",
    )

    args = parser.parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"错误: 路径不存在: {input_path}")
        sys.exit(1)

    # ── 确定输出格式 ──
    # 优先级: -f 参数 > -o 文件扩展名 > 默认 json
    output_fmt = args.format

    if args.output and not output_fmt:
        ext = Path(args.output).suffix.lower().lstrip(".")
        if ext in OUTPUT_FORMATS:
            output_fmt = ext

    if not output_fmt:
        output_fmt = "json"

    # ── 确定输出路径 ──
    if args.output:
        output_path = Path(args.output)
    elif input_path.is_dir():
        output_path = input_path / f"ocr_results{FORMAT_EXTENSIONS[output_fmt]}"
    else:
        output_path = input_path.with_name(
            f"{input_path.stem}_ocr{FORMAT_EXTENSIONS[output_fmt]}"
        )

    # 解析页码
    pages = parse_pages(args.pages) if args.pages else None

    # 执行 OCR
    if input_path.is_dir():
        result = process_batch(
            str(input_path), args.type, args.model, args.dpi, args.max_edge
        )
    else:
        result = process_single_file(
            str(input_path), args.type, args.model, args.dpi, pages, args.max_edge
        )

    # ── 写入文件 ──
    formatter = FORMATTERS[output_fmt]
    output_text = formatter(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)

    # 打印摘要
    print_summary(result)
    print(f"  格式:       {output_fmt.upper()}")
    print(f"\n💾 结果已保存: {output_path.resolve()}\n")


if __name__ == "__main__":
    main()
