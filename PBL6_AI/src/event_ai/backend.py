"""HTTP backend demo local cho một phiên video được cấu hình sẵn."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit
import uuid


def make_server(address, runner_factory, token):
    if not isinstance(token, str) or not token:
        raise ValueError('A nonempty API token is required')
    lock = threading.Lock()
    state = {'runner':None}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def log_message(self, *args):
            pass

        def reply(self, code, payload):
            body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(body)

        def authorized(self):
            supplied=self.headers.get('Authorization','').encode('utf-8')
            if not hmac.compare_digest(supplied,('Bearer '+token).encode('utf-8')):
                self.reply(401,{'error':'unauthorized'})
                return False
            return True

        def do_GET(self):
            if not self.authorized(): return
            url=urlsplit(self.path)
            with lock:
                runner=state['runner']
                if runner is None:
                    self.reply(404,{'error':'no_session'}); return
                if url.path=='/session' and not url.query:
                    self.reply(200,dict(session_id=runner.session.session_id,
                        status=runner.session.status,done=runner.done.is_set(),
                        failed=runner.error is not None))
                    return
                if url.path=='/events':
                    try:
                        query=parse_qs(url.query,keep_blank_values=True)
                        if set(query)-{'after'} or len(query.get('after',['0']))!=1:
                            raise ValueError()
                        after=int(query.get('after',['0'])[0])
                        if after<0: raise ValueError()
                    except ValueError:
                        self.reply(400,{'error':'invalid_cursor'}); return
                    events=[]
                    path=runner.session.directory/'output.jsonl'
                    if path.exists():
                        with path.open(encoding='utf-8') as handle:
                            for index,line in enumerate(handle):
                                if index<after: continue
                                if not line.endswith('\n'): break
                                events.append(json.loads(line))
                                if len(events)==100: break
                    self.reply(200,dict(session_id=runner.session.session_id,
                        events=events,next_cursor=after+len(events)))
                    return
                self.reply(404,{'error':'unknown_route'})

        def do_POST(self):
            if not self.authorized(): return
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError()
                length=int(self.headers.get('Content-Length','0'))
                if not 0<=length<=1024: raise ValueError()
                body=self.rfile.read(length)
                if len(body)!=length or (body and json.loads(body)!={}): raise ValueError()
            except (ValueError,UnicodeError):
                self.reply(400,{'error':'expected_empty_object'}); return
            with lock:
                runner=state['runner']
                try:
                    if self.path=='/session/start':
                        if runner is not None and not runner.done.is_set():
                            self.reply(409,{'error':'session_active'}); return
                        runner=runner_factory()
                        runner.start()
                        state['runner']=runner
                        self.reply(201,{'session_id':runner.session.session_id}); return
                    controls={'/session/pause':'pause','/session/resume':'resume','/session/stop':'stop'}
                    if self.path not in controls:
                        self.reply(404,{'error':'unknown_route'}); return
                    if runner is None:
                        self.reply(404,{'error':'no_session'}); return
                    getattr(runner,controls[self.path])()
                    self.reply(202 if self.path.endswith('/stop') else 200,
                               {'session_id':runner.session.session_id,'status':runner.session.status})
                except RuntimeError:
                    self.reply(409,{'error':'invalid_state'})
                except Exception:
                    self.reply(500,{'error':'session_operation_failed'})

    server=ThreadingHTTPServer(address,Handler)
    server.session_state=state
    return server


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True,type=Path)
    parser.add_argument('--model-path',required=True,type=Path)
    parser.add_argument('--adapter-path',type=Path)
    parser.add_argument('--runs',type=Path,default=Path('artifacts/private/sessions'))
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args(argv)
    token=os.environ.get('EVENT_AI_API_TOKEN')
    if not token: parser.error('Set EVENT_AI_API_TOKEN')
    if not args.video.is_file(): parser.error('Video does not exist')
    from .smolvlm import SmolVLMClient
    from .engine import Config, EventEngine
    from .session import Session
    from .video_session import VideoSession
    client=SmolVLMClient(args.model_path,adapter_path=args.adapter_path)
    def factory():
        # Never reuse the GPU client while a timed-out request is still alive.
        previous=server.session_state['runner']
        if previous is not None:
            worker=previous.session.engine.inference.worker
            if worker is not None and worker.is_alive():
                raise RuntimeError('Previous inference still running')
        return VideoSession(Session(EventEngine(Config(),client),args.runs/str(uuid.uuid4())),args.video)
    server=make_server(('127.0.0.1',args.port),factory,token)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner=server.session_state['runner']
        if runner is not None:
            runner.stop()
            runner.done.wait(12)
        server.server_close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
