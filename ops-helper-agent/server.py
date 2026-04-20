"""
HTTP Server for Ops Helper Agent - AgentCore Runtime compatible
Implements /invocations (POST) and /ping (GET) on port 8080
"""

import json
import logging
import sys
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from agent import handler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
log = logging.getLogger(__name__)


class AgentRequestHandler(BaseHTTPRequestHandler):

    def do_POST(self):
        if self.path == '/invocations':
            self._handle_invocation()
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == '/ping':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "Healthy"}).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def _handle_invocation(self):
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length) if content_length > 0 else b'{}'
            event = json.loads(body.decode('utf-8'))
            log.info(f"Received invocation: {json.dumps(event)[:500]}")

            result = handler(event, None)
            response_body = json.dumps(result).encode('utf-8')

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)
        except Exception as e:
            log.error(f"Invocation error: {e}", exc_info=True)
            error_body = json.dumps({
                "statusCode": 500,
                "body": json.dumps({"error": str(e)})
            }).encode('utf-8')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(error_body)))
            self.end_headers()
            self.wfile.write(error_body)

    def log_message(self, format, *args):
        log.info(f"{self.client_address[0]} - {format % args}")


def run_server(host=None, port=8080):
    if host is None:
        host = os.environ.get('SERVER_HOST', '127.0.0.1')
    server = HTTPServer((host, port), AgentRequestHandler)
    log.info(f"Ops Helper Agent HTTP server listening on {host}:{port}")
    log.info("Endpoints: POST /invocations, GET /ping")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Server shutting down")
        server.server_close()


if __name__ == '__main__':
    run_server()
