import os
import docx
from docx.text.paragraph import Paragraph
from docx.table import Table
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import logging
import uuid
import re
from typing import Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_NAME = 'BAAI/bge-base-en-v1.5'
QDRANT_HOST = "localhost"  
QDRANT_PORT = 6333
VECTOR_SIZE = 768
RETURN_COLLECTION = "return_policy_collection"

DELIVERY_COLLECTION = "delivery_policy_collection"

SIZE_COLLECTION = "size_guide_collection"


SIZE_ORDER = ["XS", "S", "M", "L", "XL", "XXL"]

WOMEN_KEYWORDS = ("woman", "women", "female", "girl", "ladies", "nữ", "nu", "her ")
MEN_KEYWORDS = (" man ", " men ", " male ", " boy ", " gentlemen ", " nam ", "his ")


def detect_gender(query: str) -> str | None:
    q = f" {query.lower()} "
    is_women = any(k in q for k in WOMEN_KEYWORDS) or q.strip().startswith(("woman", "women", "female"))
    is_men = any(k in q for k in MEN_KEYWORDS) or "men's" in q or "man's" in q
    if is_women and not is_men:
        return "women"
    if is_men and not is_women:
        return "men"
    return None


def extract_measurements(query: str) -> tuple[float, float] | None:
    height = None
    weight = None

    height_patterns = [
        r"(?:height|cao)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:cm)?",
        r"(\d+(?:\.\d+)?)\s*cm\b",
    ]
    weight_patterns = [
        r"(?:weight|cân|nặng)\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:kg)?",
        r"(\d+(?:\.\d+)?)\s*kg\b",
    ]

    for pattern in height_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            height = float(match.group(1))
            break

    for pattern in weight_patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            weight = float(match.group(1))
            break

    if height is not None and weight is not None:
        return height, weight
    return None


def parse_range_cell(text: str) -> dict[str, float] | None:
    text = text.strip().replace("–", "-").replace("—", "-")
    if text.startswith("<"):
        value = float(re.sub(r"[^\d.]", "", text[1:]))
        return {"lt": value}

    parts = [part.strip() for part in text.split("-") if part.strip()]
    if len(parts) == 2:
        return {"min": float(parts[0]), "max": float(parts[1])}
    return None


def parse_size_table_from_markdown(markdown: str) -> list[dict[str, Any]]:
    rows = []
    for line in markdown.splitlines():
        line = line.strip()
        if not line.startswith("|") or "---" in line:
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 3 or cells[0].lower() == "size":
            continue

        height_range = parse_range_cell(cells[1])
        weight_range = parse_range_cell(cells[2])
        if not height_range or not weight_range:
            continue

        row: dict[str, Any] = {"size": cells[0].upper()}
        row["height_min"] = height_range["min"]
        row["height_max"] = height_range["max"]

        if "lt" in weight_range:
            row["weight_lt"] = weight_range["lt"]
        else:
            row["weight_min"] = weight_range["min"]
            row["weight_max"] = weight_range["max"]

        rows.append(row)
    return rows


def _size_rank(size: str) -> int:
    normalized = size.upper()
    if normalized in SIZE_ORDER:
        return SIZE_ORDER.index(normalized)
    return -1


def _larger_size(a: str, b: str) -> str:
    return a if _size_rank(a) >= _size_rank(b) else b


def _height_matches(height: float, row: dict[str, Any]) -> bool:
    return row["height_min"] <= height <= row["height_max"]


def _weight_matches(weight: float, row: dict[str, Any]) -> bool:
    if "weight_lt" in row:
        return weight < row["weight_lt"]
    return row["weight_min"] <= weight <= row["weight_max"]


def recommend_size(rows: list[dict[str, Any]], height: float, weight: float) -> dict[str, Any] | None:
    if not rows:
        return None

    both_matches = [
        row for row in rows
        if _height_matches(height, row) and _weight_matches(weight, row)
    ]
    if len(both_matches) == 1:
        chosen = both_matches[0]["size"]
        return {
            "size": chosen,
            "height": height,
            "weight": weight,
            "method": "exact_match",
            "height_size": chosen,
            "weight_size": chosen,
        }

    if len(both_matches) > 1:
        chosen = max(both_matches, key=lambda row: _size_rank(row["size"]))["size"]
        return {
            "size": chosen,
            "height": height,
            "weight": weight,
            "method": "multiple_matches",
            "height_size": chosen,
            "weight_size": chosen,
        }

    height_sizes = [row["size"] for row in rows if _height_matches(height, row)]
    weight_sizes = [row["size"] for row in rows if _weight_matches(weight, row)]

    if not height_sizes or not weight_sizes:
        return None

    height_size = max(height_sizes, key=_size_rank)
    weight_size = max(weight_sizes, key=_size_rank)
    chosen = _larger_size(height_size, weight_size)

    return {
        "size": chosen,
        "height": height,
        "weight": weight,
        "method": "rule_larger_size",
        "height_size": height_size,
        "weight_size": weight_size,
    }


def format_size_answer(result: dict[str, Any], guide_name: str) -> str:
    size = result["size"]
    height = result["height"]
    weight = result["weight"]
    height_size = result.get("height_size")
    weight_size = result.get("weight_size")

    if result.get("method") == "rule_larger_size" and height_size != weight_size:
        return (
            f"Based on your height of {height:g}cm and weight of {weight:g}kg, "
            f"using the {guide_name}: height suggests size {height_size}, "
            f"weight suggests size {weight_size}. "
            f"Following the size selection rule (choose the larger size when they differ), "
            f"you should choose size {size}."
        )

    return (
        f"Based on your height of {height:g}cm and weight of {weight:g}kg, "
        f"using the {guide_name}, you should choose size {size}."
    )


def filter_size_hits(hits: list[dict[str, Any]], gender: str | None) -> list[dict[str, Any]]:
    if gender == "women":
        filtered = [
            hit for hit in hits
            if hit.get("payload", {}).get("context") == "Women Size Guide"
        ]
        return filtered or hits[:1]
    if gender == "men":
        filtered = [
            hit for hit in hits
            if hit.get("payload", {}).get("context") == "Men Size Guide"
        ]
        return filtered or hits[:1]
    return hits[:1]


def get_size_rows_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("size_rows")
    if rows:
        return rows
    return parse_size_table_from_markdown(payload.get("full_text", ""))

def _normalize_cell_text(text):
    return text.strip().replace("\n", " ")


def _detect_header_row_index(rows):
    """Bỏ qua hàng tiêu đề gộp (vd: Men Size | Men Size | Men Size)."""
    if len(rows) < 2:
        return 0

    first = [_normalize_cell_text(cell.text) for cell in rows[0].cells]
    second = [_normalize_cell_text(cell.text) for cell in rows[1].cells]

    if len(set(first)) == 1 and first[0]:
        return 1
    if len(set(first)) == 1 and len(set(second)) > 1:
        return 1
    return 0


def _make_unique_headers(headers):
    """Đặt tên cột duy nhất khi Word gộp ô và lặp lại header."""
    unique = []
    seen = {}

    for header in headers:
        base = header.strip() or "Column"
        key = base.lower()

        if key == "areas":
            suffix = "Region" if "areas" not in seen else "Area"
            seen["areas"] = seen.get("areas", 0) + 1
            unique.append(suffix)
            continue

        if key not in seen:
            seen[key] = 1
            unique.append(base)
        else:
            seen[key] += 1
            unique.append(f"{base} ({seen[key]})")

    return unique


def _forward_fill_row(cells, previous_row_data):
    filled = []
    for i, cell in enumerate(cells):
        value = cell if cell else (previous_row_data[i] if i < len(previous_row_data) else "")
        filled.append(value)
    return filled


def _row_to_semantic_sentence(headers, cells):
    pairs = [(h, c) for h, c in zip(headers, cells) if c and c != "-"]
    if not pairs:
        return ""

    header_map = {h.lower(): c for h, c in pairs}
    header_names = [h.lower() for h in headers]

    if "delivery time" in header_names:
        region = header_map.get("region")
        area = header_map.get("area")
        delivery_time = header_map.get("delivery time")
        if area and delivery_time:
            if region and region != area:
                return f"Delivery to {area} ({region}): {delivery_time}"
            return f"Delivery to {area}: {delivery_time}"

    if header_names and header_names[0] == "size":
        size_value = pairs[0][1]
        details = []
        for h, c in pairs[1:]:
            label = h.split("(")[0].strip().lower()
            details.append(f"{label} {c}")
        if details:
            return f"Size {size_value}: " + ", ".join(details)
        return f"Size {size_value}"

    if "delivery fee" in header_names and "order amount" in header_names:
        fee = header_map.get("delivery fee")
        amount = header_map.get("order amount")
        if fee and amount:
            return f"Delivery fee {fee} for orders {amount}"

    return ", ".join(f"{h}: {c}" for h, c in pairs)


def _build_size_rows(header_cells, data_rows):
    if not header_cells or header_cells[0].lower() != "size":
        return []

    size_rows = []
    previous_row_data = [""] * len(header_cells)

    for row in data_rows:
        cells = [_normalize_cell_text(cell.text) for cell in row.cells]
        cells = _forward_fill_row(cells, previous_row_data)
        previous_row_data = cells
        if len(cells) < 3:
            continue

        height_range = parse_range_cell(cells[1])
        weight_range = parse_range_cell(cells[2])
        if not height_range or not weight_range:
            continue

        size_row = {"size": cells[0].upper()}
        size_row["height_min"] = height_range["min"]
        size_row["height_max"] = height_range["max"]

        if "lt" in weight_range:
            size_row["weight_lt"] = weight_range["lt"]
        else:
            size_row["weight_min"] = weight_range["min"]
            size_row["weight_max"] = weight_range["max"]

        size_rows.append(size_row)

    return size_rows


# chuyển table trong word thành markdown table
def process_table_for_rag(table):
    rows = list(table.rows)
    if not rows:
        return "", ""

    header_row_idx = _detect_header_row_index(rows)
    raw_headers = [_normalize_cell_text(cell.text) for cell in rows[header_row_idx].cells]
    header_cells = _make_unique_headers(raw_headers)
    data_rows = rows[header_row_idx + 1:]

    table_title = ""
    if header_row_idx > 0:
        title_cells = [_normalize_cell_text(cell.text) for cell in rows[0].cells]
        table_title = next((cell for cell in title_cells if cell), "")

    markdown_lines = []
    if table_title:
        markdown_lines.append(f"**{table_title}**")
        markdown_lines.append("")
    markdown_lines.extend([
        "| " + " | ".join(header_cells) + " |",
        "| " + " | ".join(["---"] * len(header_cells)) + " |",
    ])
    semantic_sentences = []
    previous_row_data = [""] * len(header_cells)

    for row in data_rows:
        cells = [_normalize_cell_text(cell.text) for cell in row.cells]
        cells = _forward_fill_row(cells, previous_row_data)
        previous_row_data = cells

        markdown_lines.append("| " + " | ".join(cells) + " |")
        sentence = _row_to_semantic_sentence(header_cells, cells)
        if sentence:
            semantic_sentences.append(f"- {sentence}")

    markdown_table = "\n".join(markdown_lines)
    semantic_table = "\n".join(semantic_sentences)
    if table_title:
        semantic_table = f"[{table_title}]\n{semantic_table}"

    size_rows = _build_size_rows(header_cells, data_rows)
    return markdown_table, semantic_table, size_rows

# duyệt tuần tự để lấy cả paragraph và table theo thứ tự hiển thị 
def parse_elements_sequences(doc):
    elements = []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith('p'):
            p = Paragraph(child, doc)
            if p.text.strip():
                elements.append(("text", p.text.strip(), p.text.strip(), []))
        elif child.tag.endswith('tbl'):
            t = Table(child, doc)
            md_table, semantic_table, size_rows = process_table_for_rag(t)
            if md_table:
                elements.append(("table", md_table, semantic_table, size_rows))
    return elements

# structure-based + cumulative character chunking: gom gạch đầu dòng theo heading
# structure-based + cumulative character chunking: gom gạch đầu dòng theo heading
def chunk_return_policy(file_path, max_chunk_size=600):
    if not os.path.exists(file_path):
        logger.error(f"Không tìm thấy file: {file_path}")
        return []
    
    doc = docx.Document(file_path)
    elements = parse_elements_sequences(doc)
    chunks = []
    
    known_headings = [
        "Return and Exchange Deadline",
        "Items required for Returns and Exchanges",
        "Products that Cannot be Exchanged or Returned",
        "Additional items required for Exchange or Return"
    ]
    
    current_context = "Return and Exchange Policy"
    current_embed_pieces = []
    current_llm_pieces = []
    current_len = 0
    
    # Sửa lỗi Unpack 3 biến ở đây
    for el_type, md_content, semantic_content, _ in elements:
        if el_type == "text" and md_content in known_headings:
            if current_embed_pieces:
                chunks.append({
                    "context": current_context,
                    "type": "text",
                    "embed_text": f"[{current_context}]\n" + "\n".join(current_embed_pieces),
                    "llm_text": f"[{current_context}]\n" + "\n".join(current_llm_pieces)
                })
                current_embed_pieces = []
                current_llm_pieces = []
                current_len = 0
            current_context = md_content
            continue
        
        current_embed_pieces.append(semantic_content)
        current_llm_pieces.append(md_content)
        current_len += len(semantic_content)
        
        if current_len >= max_chunk_size:
            chunks.append({
                "context": current_context,
                "type": "text",
                "embed_text": f"[{current_context}]\n" + "\n".join(current_embed_pieces),
                "llm_text": f"[{current_context}]\n" + "\n".join(current_llm_pieces)
            })
            current_embed_pieces = []
            current_llm_pieces = []
            current_len = 0
            
    if current_embed_pieces:
        chunks.append({
            "context": current_context,
            "type": "text",
            "embed_text": f"[{current_context}]\n" + "\n".join(current_embed_pieces),
            "llm_text": f"[{current_context}]\n" + "\n".join(current_llm_pieces)
        })
        
    return chunks

# structure-based chunking: tách đoạn văn, giữ nguyên các bảng
def chunk_delivery_policy(file_path):
    if not os.path.exists(file_path):
        logger.error(f"Not found: {file_path}")
        return []
        
    doc = docx.Document(file_path)
    elements = parse_elements_sequences(doc)
    chunks = []
    
    current_context = "Delivery Policy"
    
    for el_type, md_content, semantic_content, _ in elements:
        if el_type == "text" and "Home Delivery" in md_content:
            current_context = "Home Delivery"
            
        if el_type == "table":
            chunks.append({
                "context": current_context,
                "type": "table",
                "embed_text": f"[{current_context} Table Details]\n{semantic_content}",
                "llm_text": f"[{current_context} Table]\n{md_content}"
            })
        else:
            chunks.append({
                "context": current_context,
                "type": "text",
                "embed_text": f"[{current_context}] {semantic_content}",
                "llm_text": f"[{current_context}] {md_content}"
            })
    return chunks

# table-level / whole-file chunking: gom trọn vẹn bảng size kèm quy tắc chọn size
def chunk_size_guide(file_path):
    if not os.path.exists(file_path):
        logger.error(f"Not found: {file_path}")
        return []
        
    doc = docx.Document(file_path)
    elements = parse_elements_sequences(doc)
    
    size_rule = "Size selection rule: If the height and weight fall into two different sizes, choose the larger size." 
    for el_type, md_content, semantic_content, _ in elements:
        if "Size selection rule" in semantic_content:
            size_rule = semantic_content
            break
            
    chunks = []
    for i, (el_type, md_content, semantic_content, size_rows) in enumerate(elements):
        if el_type != "table":
            continue

        context_source = semantic_content.lower()
        if i > 0:
            context_source = f"{elements[i - 1][2].lower()} {context_source}"

        if "women size" in context_source:
            context = "Women Size Guide"
        elif "men size" in context_source:
            context = "Men Size Guide"
        else:
            continue

        chunks.append({
            "context": context,
            "type": "table",
            "size_rows": size_rows,
            "embed_text": f"[{context} Table Details]\n{semantic_content}\n\n*Important Rule: {size_rule}",
            "llm_text": f"[{context} Table]\n{md_content}\n\n*Important Rule: {size_rule}"
        })
    return chunks

def ensure_collection(qdrant_client, collection_name):
    try:
        qdrant_client.get_collection(collection_name=collection_name)
        logger.info("%s already exists", collection_name)
    except Exception:
        logger.info("Creating %s", collection_name)
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        )

def main():
    logger.info(f"Loading Embedding Model...")
    model = SentenceTransformer(MODEL_NAME) 
    
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    for collection in [RETURN_COLLECTION, DELIVERY_COLLECTION, SIZE_COLLECTION]:
        try:
            qdrant_client.delete_collection(collection_name=collection)
            logger.info("Deleted old collection %s", collection)
        except:
            pass
            
    ensure_collection(qdrant_client, RETURN_COLLECTION)
    ensure_collection(qdrant_client, DELIVERY_COLLECTION)
    ensure_collection(qdrant_client, SIZE_COLLECTION)
        
    data_dir = "./data"
    
    # ---------------- 1. XỬ LÝ CHÍNH SÁCH ĐỔI TRẢ ----------------
    ret_chunks = chunk_return_policy(os.path.join(data_dir, "Return and Exchange Conditions.docx"))
    ret_points = []

    for chunk in ret_chunks:
        # Nhúng bằng embed_text
        vector = model.encode(chunk["embed_text"]).tolist()

        ret_points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "source_file": "Return and Exchange Conditions.docx",
                    "context": chunk["context"],
                    "type": chunk["type"],
                    # Lưu payload bằng llm_text (Markdown)
                    "full_text": chunk["llm_text"] 
                }
            )
        )
    if ret_points:
        qdrant_client.upsert(collection_name=RETURN_COLLECTION, points=ret_points)
        logger.info("Inserted %s return chunks", len(ret_points))

    # ---------------- 2. XỬ LÝ VẬN CHUYỂN ----------------
    del_chunks = chunk_delivery_policy(os.path.join(data_dir, "Delivery Method and Cost.docx"))
    delivery_points = []

    for chunk in del_chunks:
        vector = model.encode(chunk["embed_text"]).tolist()

        delivery_points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "source_file": "Delivery Method and Cost.docx",
                    "context": chunk["context"],
                    "type": chunk["type"],
                    "full_text": chunk["llm_text"]
                }
            )
        )
    if delivery_points:
        qdrant_client.upsert(collection_name=DELIVERY_COLLECTION, points=delivery_points)
        logger.info("Inserted %s delivery chunks", len(delivery_points))

    # ---------------- 3. XỬ LÝ BẢNG SIZE ----------------
    size_chunks = chunk_size_guide(os.path.join(data_dir, "Size.docx"))
    size_points = []

    for chunk in size_chunks:
        vector = model.encode(chunk["embed_text"]).tolist()

        size_points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "source_file": "Size.docx",
                    "context": chunk["context"],
                    "type": chunk["type"],
                    "full_text": chunk["llm_text"],
                    "size_rows": chunk.get("size_rows", []),
                }
            )
        )
    if size_points:
        qdrant_client.upsert(collection_name=SIZE_COLLECTION, points=size_points)
        logger.info("Inserted %s size chunks", len(size_points))

    # REPORT TỔNG KẾT
    for collection in [RETURN_COLLECTION, DELIVERY_COLLECTION, SIZE_COLLECTION]:
        count = qdrant_client.count(collection_name=collection)
        logger.info("%s : %s vectors", collection, count.count) 

if __name__ == "__main__":
    main()