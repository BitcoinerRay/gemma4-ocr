# Gemma 4 OCR

本地 AI 驱动的 PDF / 图片文字识别工具，基于 Ollama + Google Gemma 4 多模态模型。

## 环境要求

- macOS (Apple Silicon 推荐) 或 Linux
- Python 3.10+
- [Ollama](https://ollama.com) 已安装并运行
- Gemma 4 模型已下载（`ollama pull gemma4:e4b`）
- poppler（PDF 转图片依赖）

## 安装

```bash
# 1. 安装 poppler
brew install poppler          # macOS
# sudo apt install poppler-utils  # Ubuntu

# 2. 安装 Python 依赖
cd gemma4-ocr
pip3 install -r requirements.txt

# 3. 确保 Ollama 正在运行
ollama serve
```

## 使用方法

```bash
# 基本用法 — OCR 整个 PDF
python ocr.py document.pdf

# 指定输出文件
python ocr.py document.pdf -o result.json

# 只处理指定页码
python ocr.py document.pdf -p 1-5
python ocr.py document.pdf -p 1,3,7-10

# 批量处理文件夹中所有 PDF
python ocr.py ./my_pdfs/

# 指定文档类型（跳过自动检测，更快）
python ocr.py invoice.pdf -t table
python ocr.py note.pdf -t handwriting

# 直接 OCR 图片
python ocr.py photo.png

# 使用更强的模型
python ocr.py document.pdf --model gemma4:26b
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `input` | PDF / 图片文件或文件夹路径 | (必填) |
| `-o, --output` | 输出 JSON 文件路径 | `<input>_ocr.json` |
| `-p, --pages` | 指定页码，如 `1-5` 或 `1,3,7-10` | 全部页 |
| `-t, --type` | 文档类型: auto/general/table/handwriting/scan | auto |
| `--model` | Ollama 模型名称 | gemma4:e4b |
| `--dpi` | PDF 转图片分辨率 | 300 |
| `--max-edge` | 图片最长边像素限制 | 2048 |

## 输出格式 (JSON)

```json
{
  "file": "/path/to/document.pdf",
  "total_pages": 10,
  "processed_pages": 10,
  "model": "gemma4:e4b",
  "created_at": "2026-04-05T12:00:00",
  "total_duration_ms": 45000,
  "pages": [
    {
      "page": 1,
      "text": "识别出的文本内容...",
      "doc_type": "general",
      "tokens": 512,
      "duration_ms": 4500
    }
  ]
}
```

## 文档类型说明

| 类型 | 适用场景 |
|------|---------|
| `auto` | 自动判断（每页多一次 API 调用） |
| `general` | 通用中英文文档 |
| `table` | 表格、报表、财务数据 |
| `handwriting` | 手写体文字 |
| `scan` | 扫描件、拍照文档 |

## 项目结构

```
gemma4-ocr/
├── ocr.py              # CLI 入口
├── ocr_engine.py       # 核心 OCR 引擎（Ollama API 交互）
├── requirements.txt    # Python 依赖
└── README.md           # 本文件
```
