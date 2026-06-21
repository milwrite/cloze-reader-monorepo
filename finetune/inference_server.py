"""
Local inference server for fine-tuned cloze-reader model.
Mimics the cloze-reader API endpoint.

Usage:
    source unsloth_env/bin/activate
    python inference_server.py --port 8000

Then test:
    curl -X POST http://localhost:8000/api/ai/chat \
      -H "Content-Type: application/json" \
      -d '{"model": "cloze-reader", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "max_tokens": 300}'
"""

import argparse
import json
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template


# Global model and tokenizer
MODEL = None
TOKENIZER = None


def load_model(model_path="cloze_reader_merged", max_seq_length=2048):
    """Load the fine-tuned model."""
    global MODEL, TOKENIZER

    print(f"Loading model from {model_path}...")
    MODEL, TOKENIZER = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(MODEL)
    TOKENIZER = get_chat_template(TOKENIZER, chat_template="qwen-3")
    print("✓ Model loaded and ready for inference")


def generate_response(messages, max_tokens=300, temperature=0.5, top_p=0.9):
    """Generate a response from the model."""
    input_text = TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = TOKENIZER.tokenizer(input_text, return_tensors="pt").to(MODEL.device)
    outputs = MODEL.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=top_p,
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = TOKENIZER.tokenizer.decode(generated, skip_special_tokens=True).strip()

    # Strip thinking tags if present
    import re
    response = re.sub(r'<think>[\s\S]*?</think>\s*', '', response).strip()

    return response


class ChatHandler(BaseHTTPRequestHandler):
    """HTTP request handler for chat endpoint."""

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_POST(self):
        """Handle POST requests to /api/ai/chat"""
        if self.path not in ("/api/ai/chat", "/v1/chat/completions"):
            self.send_error(404, "Not found")
            return

        # Read request body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        # Extract parameters
        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 300)
        temperature = data.get("temperature", 0.5)
        top_p = data.get("top_p", 0.9)

        if not messages:
            self.send_error(400, "No messages provided")
            return

        try:
            # Generate response
            response_text = generate_response(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )

            # Return OpenAI-compatible response
            response = {
                "model": "cloze-reader",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": response_text,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,  # Not tracked
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps(response).encode("utf-8"))

        except Exception as e:
            self.send_error(500, f"Inference error: {str(e)}")

    def do_GET(self):
        """Handle health check."""
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode("utf-8"))
        else:
            self.send_error(404, "Not found")

    def log_message(self, format, *args):
        """Suppress default logging."""
        print(f"[{self.client_address[0]}] {format % args}")


def main():
    parser = argparse.ArgumentParser(description="Run local inference server for cloze-reader")
    parser.add_argument("--model", type=str, default="cloze_reader_merged",
                        help="Path to merged model")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Host to listen on")
    parser.add_argument("--port", type=int, default=1234,
                        help="Port to listen on")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    args = parser.parse_args()

    # Load model
    load_model(args.model, args.max_seq_length)

    # Start server
    server_address = (args.host, args.port)
    httpd = HTTPServer(server_address, ChatHandler)

    print(f"\n{'='*70}")
    print(f"Inference server running on http://{args.host}:{args.port}")
    print(f"{'='*70}")
    print(f"\nTest with:")
    print(f"  curl -X POST http://{args.host}:{args.port}/api/ai/chat \\")
    print(f"    -H 'Content-Type: application/json' \\")
    print(f"    -d '{{\"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}], \"max_tokens\": 100}}'")
    print(f"\nHealth check: http://{args.host}:{args.port}/health")
    print(f"\nPress Ctrl+C to stop.\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n✓ Server stopped")
        sys.exit(0)


if __name__ == "__main__":
    main()
