"""Local transparent OpenAI proxy: only inject the two value-token exclusions.

The official evaluator, episode selection, seeds and sampling parameters are unchanged.
No network requests leave localhost. Streaming is intentionally unsupported here.
"""
import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--backend-port', type=int, required=True)
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    class Handler(BaseHTTPRequestHandler):
        def forward(self):
            if self.path not in ('/v1/models', '/v1/chat/completions', '/v1/completions'):
                self.send_error(404); return
            payload = None
            if self.command == 'POST':
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if data.get('stream'):
                    self.send_error(400, 'Non-streaming evaluation only'); return
                if data.get('logits_processors'):
                    self.send_error(400, 'Unexpected preexisting logits processors'); return
                data['logits_processors'] = [{
                    'qualname': 'verl.trainer.ppo.sapo.ReservedValueLogitsProcessor',
                    'kwargs': {'token_ids': [151665, 151666]},
                }]
                payload = json.dumps(data).encode()
            req = urllib.request.Request(f'http://127.0.0.1:{args.backend_port}{self.path}',
                                         data=payload, headers={'Content-Type': 'application/json'}, method=self.command)
            try:
                response = opener.open(req, timeout=1200)
            except urllib.error.HTTPError as error:
                response = error
            except Exception as error:
                self.send_error(502, str(error)); return
            with response:
                body = response.read()
                self.send_response(response.code)
                self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
                self.send_header('Content-Length', str(len(body)))
                self.end_headers(); self.wfile.write(body)

        do_GET = forward
        do_POST = forward

    print(f'SAPO value-mask proxy 127.0.0.1:{args.port} -> localhost:{args.backend_port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__': main()
