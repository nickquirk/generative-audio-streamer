#!/usr/bin/env python3

"""
FastAPI application to stream generated music chunks from a Kafka topic.
"""

import os
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# --- Configuration ---
KAFKA_BROKER = "localhost:9092"
KAFKA_TOPIC = "generated-music-topic"

# --- FastAPI App Initialization ---
app = FastAPI(
    title="generative-audio-streamer",
    description="An API for streaming AI-generated focus music.",
    version="0.1.0",
)

# Add CORS middleware to allow browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Root Endpoint ---
@app.get("/")
async def read_root():
    """Serves the main HTML player page."""
    current_dir = os.path.dirname(os.path.realpath(__file__))
    html_path = os.path.join(current_dir, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return {"error": "index.html not found"}


# --- Kafka Consumer ---
consumer = None


def get_kafka_consumer():
    global consumer
    if consumer is None:
        print("Attempting to connect to Kafka consumer...")
        while consumer is None:
            try:
                consumer = KafkaConsumer(
                    KAFKA_TOPIC,
                    bootstrap_servers=[KAFKA_BROKER],
                    auto_offset_reset="latest",
                    consumer_timeout_ms=1000,  # Timeout to allow async checks
                )
                print("Successfully connected to Kafka consumer.")
            except NoBrokersAvailable:
                print(
                    "Kafka broker not available for consumer. Retrying in 5 seconds..."
                )
                import time

                time.sleep(5)
    return consumer


# --- Streaming Logic ---
async def midi_event_stream_generator():
    """
    Generator that consumes note events from Kafka and forwards them
    as Server-Sent Events (SSE) to the browser.
    """
    consumer = get_kafka_consumer()
    print("Starting to stream MIDI events from Kafka...")

    # Send initial connection message
    yield ": connected\n\n".encode("utf-8")

    try:
        while True:
            # Poll for messages (non-blocking)
            messages = consumer.poll(timeout_ms=100)

            if not messages:
                # Send a keepalive comment to prevent connection timeout
                yield ": keepalive\n\n".encode("utf-8")
                await asyncio.sleep(0.1)
                continue

            for topic_partition, records in messages.items():
                for message in records:
                    try:
                        # The message value is already a JSON string (from the producer)
                        # Decode it to dict
                        note_event = json.loads(message.value.decode("utf-8"))
                        print(f"{note_event}")

                        # Forward the event to the browser
                        yield f"data: {json.dumps(note_event)}\n\n".encode("utf-8")

                        print(
                            f"Forwarded {note_event['type']}: note {note_event['note']}"
                        )

                    except Exception as e:
                        print(f"Error processing note event: {e}")
                        continue

            await asyncio.sleep(0.01)

    except Exception as e:
        print(f"Error in MIDI event stream: {e}")
    finally:
        print("Stopping MIDI event stream.")


# --- Test Endpoint ---
@app.get("/test-stream")
async def test_stream():
    """Simple test endpoint to verify SSE is working."""

    async def test_generator():
        for i in range(10):
            yield f"data: {json.dumps({'count': i, 'message': 'test'})}\n\n".encode(
                "utf-8"
            )
            await asyncio.sleep(1)

    return StreamingResponse(
        test_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Stream Endpoint ---
@app.get("/stream")
async def stream_midi_events():
    """
    Streams generated MIDI events from the Kafka topic as Server-Sent Events.
    Each event contains note on/off information that can be played in the browser.
    """
    return StreamingResponse(
        midi_event_stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable buffering in nginx
        },
    )
