"""
Video worker: processes video uploads from the video_upload Kafka topic.
Pipeline: extract frames (OpenCV) + transcribe audio (Gemini) + describe frames (Gemini) -> embed -> store
"""
import sys
import os
import time
import logging
import tempfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("video_worker")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from shared.kafka_client import get_consumer, TOPIC_VIDEO_UPLOAD
from embedding_worker.services.chunking import chunk_text
from embedding_worker.services.embedding import generate_embeddings_batch
from shared.mongo_client import get_collection
collection = get_collection()
from shared.upload_status import update_upload_status

MAX_FRAMES = 60
FRAME_INTERVAL_SEC = 5


def _get_gemini_model():
    """Get a Gemini 2.0 Flash model instance."""
    import google.generativeai as genai
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.0-flash")


def _extract_frames(video_path: str) -> list[bytes]:
    """Extract frames every FRAME_INTERVAL_SEC seconds using OpenCV."""
    import cv2
    frames = []
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_interval = int(fps * FRAME_INTERVAL_SEC)
    frame_count = 0

    while cap.isOpened() and len(frames) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            success, buffer = cv2.imencode(".jpg", frame)
            if success:
                frames.append(buffer.tobytes())
        frame_count += 1

    cap.release()
    logger.info(f"Extracted {len(frames)} frames from video")
    return frames


def _extract_audio(video_path: str) -> str | None:
    """Extract audio from video using ffmpeg and save as WAV."""
    audio_path = video_path + ".wav"
    try:
        import subprocess
        result = subprocess.run(
            ["ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
             "-ar", "16000", "-ac", "1", audio_path, "-y"],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0 and os.path.exists(audio_path):
            return audio_path
        logger.warning(f"ffmpeg extraction failed: {result.stderr[:200]}")
    except FileNotFoundError:
        logger.warning("ffmpeg not found, skipping audio extraction")
    except Exception as e:
        logger.warning(f"Audio extraction failed: {e}")
    return None


def _transcribe_audio(audio_path: str) -> str:
    """Transcribe audio using Gemini 2.0 Flash."""
    import google.generativeai as genai

    model = _get_gemini_model()

    # Read audio file
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    try:
        response = model.generate_content([
            "Transcribe this audio accurately. Return only the transcription text, no commentary.",
            {"mime_type": "audio/wav", "data": audio_bytes}
        ])
        transcript = response.text.strip()
        logger.info(f"Transcribed {len(transcript)} chars of audio via Gemini")
        return transcript
    except Exception as e:
        logger.warning(f"Gemini audio transcription failed: {e}")
        return ""


def _describe_frames(frames: list[bytes]) -> list[str]:
    """Describe frames using Gemini-2.0-Flash vision."""
    model = _get_gemini_model()

    descriptions = []
    for i, frame_bytes in enumerate(frames):
        try:
            response = model.generate_content([
                f"Describe frame {i+1} of a video. What do you see? Be concise but include key details.",
                {"mime_type": "image/jpeg", "data": frame_bytes}
            ])
            descriptions.append(f"[Frame {i+1}] {response.text}")
        except Exception as e:
            logger.warning(f"Failed to describe frame {i+1}: {e}")
            descriptions.append(f"[Frame {i+1}] (description unavailable)")

    logger.info(f"Described {len(descriptions)} frames")
    return descriptions


def _process_video(message_value: dict, document_id: str):
    """Full video processing pipeline."""
    video_path = message_value.get("content", "")
    metadata = message_value.get("metadata", {})
    filename = metadata.get("filename", "unknown_video")

    logger.info(f"Processing video: {filename} (id={document_id})")

    if document_id:
        update_upload_status(document_id, "processing")

    start = time.time()

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # 1. Extract frames
    frames = _extract_frames(video_path)

    # 2. Extract and transcribe audio (using Gemini)
    transcript = ""
    audio_path = _extract_audio(video_path)
    if audio_path:
        transcript = _transcribe_audio(audio_path)
        # Clean up audio file
        try:
            os.remove(audio_path)
        except OSError:
            pass

    # 3. Describe frames with Gemini vision
    frame_descriptions = _describe_frames(frames)

    # 4. Combine transcript + frame descriptions
    combined_text = ""
    if transcript:
        combined_text += f"## Audio Transcript\n{transcript}\n\n"
    if frame_descriptions:
        combined_text += "## Visual Content\n" + "\n".join(frame_descriptions)

    if not combined_text.strip():
        logger.warning("No content extracted from video")
        if document_id:
            update_upload_status(document_id, "completed", chunk_count=0)
        return

    # 5. Chunk, embed, store
    chunks = chunk_text(combined_text)
    if not chunks:
        chunks = [combined_text]

    embeddings = generate_embeddings_batch(chunks)

    if collection is None:
        raise RuntimeError("MongoDB collection unavailable")

    docs = [
        {
            "content": chunk,
            "embedding": embedding,
            "source": filename,
            "content_type": "video",
            "document_id": document_id,
            "chunk_index": i,
            "char_count": len(chunk)
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]
    collection.insert_many(docs)

    # Clean up video file
    try:
        os.remove(video_path)
    except OSError:
        pass

    elapsed = time.time() - start
    logger.info(f"Processed video into {len(chunks)} chunks in {elapsed:.2f}s (id={document_id})")

    if document_id:
        update_upload_status(document_id, "completed", chunk_count=len(chunks))


def start_video_worker():
    logger.info(f"Video worker started... Listening on topic '{TOPIC_VIDEO_UPLOAD}'")

    consumer = get_consumer(TOPIC_VIDEO_UPLOAD, group_id="video_workers")

    for message in consumer:
        document_id = message.value.get("document_id")
        try:
            _process_video(message.value, document_id)
        except Exception as e:
            logger.error(f"Error processing video: {e}", exc_info=True)
            if document_id:
                update_upload_status(document_id, "failed", error=str(e))


if __name__ == "__main__":
    start_video_worker()
