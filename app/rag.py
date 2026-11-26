from __future__ import annotations
import re
import logging
from pathlib import Path
import asyncio
import httpx
import math
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.state import publish_document_event
from app.config import settings
from app.models import AgentDocument, Document, DocumentChunk

logger = logging.getLogger(__name__)

_embed_client: httpx.AsyncClient | None = None

def extract_text(path: Path, ext: str) -> str:
    ext = ext.lower()
    
    if ext == "pdf":
        import pymupdf4llm
        try:
            markdown_text = pymupdf4llm.to_markdown(str(path))
            return markdown_text
        except Exception as e:
            raise ValueError(f"Ошибка чтения PDF через pymupdf4llm: {e}")

    if ext in ("doc", "docx"):
        import anydoc
        try:
            markdown_text = anydoc.to_markdown(str(path))
            return markdown_text
        except Exception as e:
            raise ValueError(f"Ошибка чтения {ext.upper()}: {e}")

    if ext in ("txt", "md", "csv"):
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError(f"Неподдерживаемый формат: .{ext}")

def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    return sum(a * b for a, b in zip(v1, v2))

async def semantic_chunk_text(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    import re
    
    sections = re.split(r'\n(?=#{1,3} )', text)
    
    all_chunks = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(section) < settings.chunk_max_size:
            all_chunks.append(section)
            continue

        paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
        sentences = []
        for p in paragraphs:
            sents = re.split(r'(?<=[.!?])\s+', p)
            sentences.extend([s.strip() for s in sents if s.strip()])

        blocks = []
        current = ""
        for s in sentences:
            if len(current) + len(s) < 250:
                current = (current + " " + s).strip()
            else:
                if current: blocks.append(current)
                current = s
        if current: blocks.append(current)

        if not blocks:
            continue

        if len(blocks) <= 1:
            all_chunks.append(section)
            continue

        embeddings = await embedding_client.embed_passages(blocks)

        current_chunk = [blocks[0]]
        current_len = len(blocks[0])

        for i in range(1, len(blocks)):
            sim = _cosine_similarity(embeddings[i-1], embeddings[i])
            dist = 1.0 - sim
            
            if dist > settings.chunk_semantic_threshold or current_len + len(blocks[i]) > settings.chunk_max_size:
                all_chunks.append(" ".join(current_chunk))
                current_chunk = [blocks[i]]
                current_len = len(blocks[i])
            else:
                current_chunk.append(blocks[i])
                current_len += len(blocks[i])

        if current_chunk:
            all_chunks.append(" ".join(current_chunk))

    return all_chunks



def _get_embed_client() -> httpx.AsyncClient:
    global _embed_client
    if _embed_client is None or _embed_client.is_closed:
        _embed_client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0),
            limits=httpx.Limits(
                max_keepalive_connections=16,
                max_connections=32,
                keepalive_expiry=60.0,
            ),
        )
    return _embed_client


async def close_embedding_client() -> None:
    global _embed_client
    if _embed_client and not _embed_client.is_closed:
        await _embed_client.aclose()


class EmbeddingClient:
    def __init__(self) -> None:
        self.base_url = settings.embedding_base_url.rstrip("/")

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        inputs = [t if t.strip() else "." for t in inputs]

        results: list[list[float]] = []
        client = _get_embed_client()
        batch_size = 4  

        for i in range(0, len(inputs), batch_size):
            batch = inputs[i:i + batch_size]
            
            max_retries = 5  
            for attempt in range(max_retries):
                try:
                    response = await client.post(
                        f"{self.base_url}/embed",
                        json={"inputs": batch, "normalize": True},
                    )
                    response.raise_for_status()
                    results.extend(response.json())
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429 and attempt < max_retries - 1:
                        wait_time = 2 ** (attempt + 1)
                        logger.warning(
                            f"TEI вернул 429 (Too Many Requests). "
                            f"Повтор через {wait_time} сек..."
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        raise exc  #
            
            await asyncio.sleep(0.2) 

        return results
    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await self._embed([f"passage: {t}" for t in texts])

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([f"query: {text.strip()}"])
        return vectors[0]


embedding_client = EmbeddingClient()


async def search_chunks(
    db: AsyncSession,
    agent_id: int,
    query: str,
    top_k: int | None = None,
    max_distance: float | None = None,
) -> list[tuple[DocumentChunk, float]]:
    """Возвращает (chunk, distance), отфильтрованные по порогу."""
    top_k = top_k or settings.rag_retrieval_k  
    max_distance = (
        max_distance if max_distance is not None
        else settings.rag_max_distance
    )

    query_emb = await embedding_client.embed_query(query)
    distance_expr = DocumentChunk.embedding.cosine_distance(query_emb)

    stmt = (
        select(DocumentChunk, distance_expr.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .join(AgentDocument, AgentDocument.document_id == Document.id)
        .where(
            AgentDocument.agent_id == agent_id,
            AgentDocument.is_enabled.is_(True),
            Document.status == "ready",
            DocumentChunk.embedding.is_not(None),
        )
        .order_by(distance_expr)
        .limit(top_k)
    )
    rows = (await db.execute(stmt)).all()
    return [(chunk, float(dist)) for chunk, dist in rows if dist <= max_distance]

async def index_document_background(doc_id: int, path: Path, ext: str) -> None:
    from app.database import AsyncSessionLocal
    from app.models import Document
    
    async with AsyncSessionLocal() as db:
        doc = await db.get(Document, doc_id)
        if doc is None:
            return 
        await index_document(db, doc, path, ext)
async def index_document(db: AsyncSession, doc: Document, path: Path, ext: str) -> None:
    try:
        text = extract_text(path, ext)
        doc.text = text
        doc.status = "processing"
        await db.commit()

        chunks = await semantic_chunk_text(text)
        
        if not chunks:
            doc.status = "ready"
            doc.error_message = None
            await db.commit()
            return

        embeddings = await embedding_client.embed_passages(chunks)

        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=i,
                    content=chunk,
                    embedding_model=settings.embedding_model,
                    embedding=emb,
                    metadata_={"source": doc.filename},
                )
            )

        doc.status = "ready"
        doc.error_message = None
        await db.commit()

    except Exception as exc:
        logger.exception("Индексация документа %s не удалась", doc.id)
        doc.status = "failed"
        doc.error_message = str(exc)[:1000]
        await db.commit()
    finally:
        await publish_document_event(doc.id, doc.status, doc.uploaded_by)
 
async def rerank_chunks(
    query: str, 
    chunks: list[tuple[DocumentChunk, float]], 
    top_n: int = 3
) -> list[tuple[DocumentChunk, float]]:
    if not chunks:
        return []

    documents = [chunk.content for chunk, _ in chunks]
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.reranker_base_url}/rerank",
                json={"query": query, "texts": documents}
            )
            resp.raise_for_status()
            rerank_data = resp.json()
    except Exception as e:
        logger.error(f"Реранкер недоступен: {e}. Возвращаем топ по веркторам.")
        return chunks[:top_n] 

    sorted_results = sorted(rerank_data, key=lambda x: x["score"], reverse=True)
    
    final_chunks = []
    for item in sorted_results[:top_n]:
        original_chunk = chunks[item["index"]]
        final_chunks.append(original_chunk)
        
    return final_chunks
        