import argparse
import base64
import contextlib
import hmac
import ipaddress
import json
import re
import secrets
import socket
import ssl
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # The portable Windows runtime uses a fixed ._pth search path.
from ppe import Engine
from webcam_engine import WebcamEngine

WEB = ROOT / 'web'
MAX_IMAGE = 6 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 18_000_000
warnings.simplefilter('error', Image.DecompressionBombWarning)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False


class App(BaseHTTPRequestHandler):
    def send_data(self, data, mime, status=200, headers=()):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        for name, value in headers:
            self.send_header(name, value)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.send_header('Permissions-Policy', 'camera=(self), microphone=()')
        try:
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:
            pass

    def json(self, value, status=200):
        self.send_data(json.dumps(value, ensure_ascii=False).encode(), 'application/json; charset=utf-8', status)

    def route(self):
        addr = ipaddress.ip_address(self.client_address[0])
        if not (addr.is_loopback or addr == self.server.client_ip):
            self.json({'error': '이 접속 주소는 실험 기기에만 열려 있습니다.'}, 403)
            return None
        path = urlsplit(self.path).path
        prefix, _, zone = path[1:].partition('/')
        if not prefix.isascii() or not hmac.compare_digest(prefix, self.server.token):
            self.json({'error': '실행 창에 표시된 접속 주소를 열어 주세요.'}, 404)
            return None
        return zone

    def do_GET(self):
        route = self.route()
        if route is None:
            return
        if route == 'status':
            self.json({'ready': True, 'transport': 'https' if self.server.tls else 'http'})
            return
        mime = {'': 'text/html; charset=utf-8', 'app.js': 'text/javascript; charset=utf-8',
                'app.css': 'text/css; charset=utf-8', 'samples.json': 'application/json; charset=utf-8'}
        mime.update({'wear': 'text/html; charset=utf-8', 'wear-experiment': 'text/html; charset=utf-8', 'webcam.js': 'text/javascript; charset=utf-8'})
        if route in mime:
            asset = WEB / ({'': 'webcam.html', 'wear': 'webcam.html', 'wear-experiment': 'index.html'}.get(route, route))
            content_type = mime[route]
        elif re.fullmatch(r'samples/[a-z0-9-]+\.jpg', route):
            asset = WEB / route
            content_type = 'image/jpeg'
        else:
            self.json({'error': '페이지를 찾을 수 없습니다.'}, 404)
            return
        if asset.is_file():
            self.send_data(asset.read_bytes(), content_type)
        else:
            self.json({'error': '파일을 찾을 수 없습니다.'}, 404)

    def do_POST(self):
        route = self.route()
        if route is None:
            return
        if route not in ('analyze', 'detect', 'pc-camera'):
            self.json({'error': '요청 경로를 확인해 주세요.'}, 404)
            return
        if self.headers.get('Sec-Fetch-Site') == 'cross-site':
            self.json({'error': 'PPE 실험 앱에서 사진을 보내 주세요.'}, 403)
            return
        if route == 'pc-camera':
            self.desktop_camera()
            return
        if self.headers.get_content_type() not in ('image/jpeg', 'image/png', 'image/webp'):
            self.json({'error': 'JPEG, PNG 또는 WebP 사진을 사용해 주세요.'}, 415)
            return
        try:
            length = int(self.headers.get('Content-Length', ''))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_IMAGE:
            self.json({'error': '사진 전송 크기가 6 MB를 초과했거나 비어 있습니다.'}, 413)
            return
        try:
            self.connection.settimeout(12)
            with Image.open(BytesIO(self.rfile.read(length)), formats=('JPEG', 'PNG', 'WEBP')) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
                image.thumbnail((1600, 1600))
                frame = np.asarray(image)[:, :, ::-1].copy()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError):
            self.json({'error': '사진을 읽지 못했습니다.'}, 400)
            return
        if not self.server.inference_lock.acquire(timeout=5):
            self.json({'error': '추론 서버가 사용 중입니다. 잠시 뒤 다시 시도해 주세요.'}, 503)
            return
        try:
            if route == 'detect':
                session = self.headers.get('X-Webcam-Session', '')
                if session and not re.fullmatch(r'[a-f0-9-]{36}', session):
                    self.json({'error': '카메라를 다시 시작해 주세요.'}, 400)
                    return
                combined = self.model_choice()
                if session and self.headers.get('X-PPE-Result') == 'boxes':
                    boxes, counts = self.server.webcam.render(frame, session, combined, boxes_only=True)
                    self.json({'boxes': boxes, 'counts': counts})
                    return
                image, counts = self.server.webcam.render(frame, session, combined)
                self.send_data(image, 'image/jpeg', headers=[('X-Object-Counts', ','.join(map(str, counts)))])
                return
            if self.server.engine is None:
                self.server.engine = Engine()
            result = self.server.engine.analyze(frame)
        except Exception:
            import traceback
            traceback.print_exc()
            self.json({'error': '모델 실행이 중단됐습니다. PC 실행 창을 확인해 주세요.'}, 500)
        else:
            self.json(result)
        finally:
            self.server.inference_lock.release()

    def desktop_camera(self):
        if (self.server.client_ip is not None or not ipaddress.ip_address(self.client_address[0]).is_loopback
                or self.headers.get('X-PPE-Camera') != 'desktop'):
            self.json({'error': 'PC 전용 접속 주소에서 실행해 주세요.'}, 403)
            return
        if not self.server.camera_lock.acquire(blocking=False):
            self.json({'error': '다른 웹캠 시험 창에서 카메라를 사용 중입니다.'}, 409)
            return
        try:
            self.connection.settimeout(8)
            combined = self.model_choice()
            with contextlib.closing(self.server.webcam.desktop_frames(self.server.inference_lock, combined)) as frames:
                try:
                    first = next(frames)
                except Exception as error:
                    self.json({'error': str(error)}, 503)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                image, counts = first
                while True:
                    data = {'counts': counts, 'jpeg': base64.b64encode(image).decode('ascii')}
                    self.wfile.write(json.dumps(data).encode('ascii') + b'\n')
                    image, counts = next(frames)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.server.camera_lock.release()

    def model_choice(self):
        mode = self.headers.get('X-PPE-Model')
        return mode if mode in ('ensemble', 'helmet-trial', 'helmet-26', 'loose-helmet') else False

    def log_message(self, format, *args):
        # Keep the per-run access link and camera requests out of logs.
        pass


def wifi_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(('192.0.2.1', 9))
            return sock.getsockname()[0]
        except OSError:
            return '127.0.0.1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--client-ip', type=ipaddress.IPv4Address)
    parser.add_argument('--cert', type=Path)
    parser.add_argument('--key', type=Path)
    parser.add_argument('--token-file', type=Path)
    parser.add_argument('--address-file', type=Path)
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error('--cert needs --key')
    if args.client_ip and (not args.client_ip.is_private or args.client_ip.is_loopback or not args.cert):
        parser.error('--client-ip requires a local iPad IPv4 address and HTTPS')
    bind = wifi_ip() if args.client_ip else '127.0.0.1'
    if args.client_ip and bind == '127.0.0.1':
        parser.error('No local Wi-Fi address found')
    print('Loading PPE models...', flush=True)
    webcam = WebcamEngine()
    with LocalServer((bind, args.port), App) as server:
        server.engine = None
        server.webcam = webcam
        server.client_ip = args.client_ip
        server.inference_lock = threading.Lock()
        server.camera_lock = threading.Lock()
        server.tls = bool(args.cert)
        server.token = args.token_file.read_text(encoding='ascii').strip() if args.token_file else secrets.token_urlsafe(12)
        if not server.token or not server.token.isascii() or not server.token.replace('-', '').replace('_', '').isalnum():
            parser.error('Invalid access token')
        if args.cert:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(args.cert, args.key)
            server.socket = context.wrap_socket(server.socket, server_side=True)
        protocol = 'https' if args.cert else 'http'
        address = f'{protocol}://{bind}:{server.server_port}/{server.token}/'
        if args.address_file:
            args.address_file.write_text(address, encoding='ascii')
        print(f'PPE Lab: {address}', flush=True)
        print('Ctrl+C stops the server.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
