"""Static local preview with byte-range requests for reliable video seeking.
Usage: python3 scripts/preview.py [port]
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys


class RangeHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Accept-Ranges','bytes')
        super().end_headers()

    def do_GET(self):
        path=Path(self.translate_path(self.path))
        header=self.headers.get('Range')
        if not header or not path.is_file():
            try: return super().do_GET()
            except (BrokenPipeError,ConnectionResetError): return
        match=re.fullmatch(r'bytes=(\d*)-(\d*)',header.strip())
        size=path.stat().st_size
        if not match:
            self.send_error(416);return
        lo,hi=match.groups()
        start=int(lo) if lo else max(0,size-int(hi or size))
        end=min(size-1,int(hi) if lo and hi else size-1)
        if not 0<=start<=end<size:
            self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
        self.send_response(206)
        self.send_header('Content-Type',self.guess_type(str(path)))
        self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length',str(end-start+1))
        self.end_headers()
        try:
            with path.open('rb') as stream:
                stream.seek(start);remaining=end-start+1
                while remaining:
                    block=stream.read(min(65536,remaining))
                    if not block:break
                    self.wfile.write(block);remaining-=len(block)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8000
    directory=Path(__file__).resolve().parents[1]
    server=ThreadingHTTPServer(('127.0.0.1',port),partial(RangeHandler,directory=str(directory)))
    print(f'Preview: http://127.0.0.1:{port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
