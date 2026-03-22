import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from api.services.kafka_producer import send_document_event
from ingestion.smart_scraper import smart_scrape
from ingestion.text_cleaner import clean_text
from shared.upload_status import create_upload_record
import os
import base64
import tempfile
import uuid
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

router = APIRouter()


class UploadRequest(BaseModel):
    content: str


class UrlRequest(BaseModel):
    url: str


@router.post("/upload")
def upload_document(request: UploadRequest):
    document_id = create_upload_record(
        source_type="text",
        source_name="manual_text",
        char_count=len(request.content)
    )
    send_document_event(request.content, document_id=document_id, content_type="text")
    return {"status": "Text document sent to processing queue", "document_id": document_id}


@router.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        pdf_content = await file.read()
        doc = fitz.open(stream=pdf_content, filetype="pdf")

        pages_data = []
        total_chars = 0
        for i, page in enumerate(doc):
            p_text = page.get_text()
            if p_text.strip():
                p_cleaned = clean_text(p_text)
                pages_data.append({"page_label": i + 1, "text": p_cleaned})
                total_chars += len(p_cleaned)
        doc.close()

        if not pages_data:
            raise HTTPException(status_code=400, detail="PDF is empty or contains no extractable text")

        document_id = create_upload_record(
            source_type="pdf",
            source_name=file.filename,
            char_count=total_chars
        )
        
        # We send the pages_data instead of a single string for PDF processing
        send_document_event(pages_data, document_id=document_id, content_type="pdf",
                            metadata={"filename": file.filename})

        return {
            "status": "PDF pages extracted and sent to processing queue",
            "filename": file.filename,
            "page_count": len(pages_data),
            "document_id": document_id
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@router.post("/upload-url")
async def upload_url(request: UrlRequest):
    try:
        # Use smart_scrape which handles both static and dynamic JS sites
        raw_text = smart_scrape(request.url)
        cleaned = clean_text(raw_text)

        if not cleaned.strip() or len(cleaned) < 100:
             logger.warning(f"[Upload] Smart scrape failed for {request.url}, text too short")
             raise HTTPException(status_code=400, detail="No sufficient text could be extracted from the URL")

        document_id = create_upload_record(
            source_type="url",
            source_name=request.url,
            char_count=len(cleaned)
        )
        send_document_event(cleaned, document_id=document_id, content_type="url",
                            metadata={"url": request.url})

        return {
            "status": "Website ingested via Smart Scraper and sent to queue",
            "url": request.url,
            "char_count": len(cleaned),
            "document_id": document_id
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[Upload] Error scraping URL {request.url}: {e}")
        raise HTTPException(status_code=500, detail=f"Error scraping URL: {str(e)}")


ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
MAX_IMAGE_SIZE = 50 * 1024 * 1024  # 50MB
TEMP_IMAGE_DIR = os.getenv("TEMP_IMAGE_DIR", tempfile.gettempdir())


@router.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {file.content_type}. Allowed: PNG, JPG, WEBP, GIF")

    try:
        image_bytes = await file.read()

        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(status_code=400, detail="Image exceeds 50MB size limit")

        # Save to temp directory to avoid Kafka size limits
        os.makedirs(TEMP_IMAGE_DIR, exist_ok=True)
        image_path = os.path.join(TEMP_IMAGE_DIR, f"{uuid.uuid4().hex}_{file.filename}")
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        document_id = create_upload_record(
            source_type="image",
            source_name=file.filename,
            char_count=len(image_bytes)
        )
        send_document_event(
            image_path,
            document_id=document_id,
            content_type="image",
            metadata={"filename": file.filename, "mime_type": file.content_type}
        )

        return {
            "status": "Image sent to processing queue",
            "filename": file.filename,
            "size_bytes": len(image_bytes),
            "document_id": document_id
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


ALLOWED_VIDEO_TYPES = {"video/mp4", "video/webm", "video/avi", "video/quicktime", "video/x-msvideo"}
MAX_VIDEO_SIZE = 500 * 1024 * 1024  # 500MB
TEMP_VIDEO_DIR = os.getenv("TEMP_VIDEO_DIR", tempfile.gettempdir())


@router.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported video type: {file.content_type}. Allowed: MP4, WEBM, AVI, MOV")

    try:
        video_bytes = await file.read()

        if len(video_bytes) > MAX_VIDEO_SIZE:
            raise HTTPException(status_code=400, detail="Video exceeds 500MB size limit")

        # Save to temp directory
        os.makedirs(TEMP_VIDEO_DIR, exist_ok=True)
        video_path = os.path.join(TEMP_VIDEO_DIR, file.filename)
        with open(video_path, "wb") as f:
            f.write(video_bytes)

        document_id = create_upload_record(
            source_type="video",
            source_name=file.filename,
            char_count=len(video_bytes)
        )
        send_document_event(
            video_path,
            document_id=document_id,
            content_type="video",
            metadata={"filename": file.filename, "mime_type": file.content_type}
        )

        return {
            "status": "Video sent to processing queue",
            "filename": file.filename,
            "size_bytes": len(video_bytes),
            "document_id": document_id
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")
