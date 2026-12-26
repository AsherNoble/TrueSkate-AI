"""Keyboard playback against original native frames in an isolated headless Chrome."""
import base64
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image
import pytest

from trueskate_ai.idm.curved.capture import file_sha256
from trueskate_ai.policy.scene.finger_review import Review, server


FPS = 60
# A unique RGB triplet per frame lets a compositor screenshot identify its source.
PALETTE = np.array([(36 + 24*(i%8), 40 + 24*((i//8)%8), 48 + 29*(i//64))
                    for i in range(FPS*6)], dtype=np.int16)


def moving_source(root, ffmpeg, gestures=None):
    video = root/'moving.mp4'
    label = root/'gestures.json'
    frames = np.empty((len(PALETTE), 192, 96, 3),dtype=np.uint8)
    for i, color in enumerate(PALETTE):
        frames[i] = color
        # A moving white stripe sits below the frame-identification region.
        x = i%90
        frames[i,105:165,x:x+6] = 245
    subprocess.run([ffmpeg,'-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','96x192',
                    '-framerate',str(FPS),'-i','pipe:0','-c:v','libx264','-crf','12',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],
                   input=frames.tobytes(),check=True,timeout=30)
    if gestures is None:
        gestures = [dict(onset_s=1.0, release_s=4.7, times_ms=[0,3700], points=[[.55,.6],[.65,.7]],
                         review_visible=dict(onset_s=1.0, release_s=4.7))]
    label.write_text(json.dumps(gestures))
    return dict(id='moving',video=video,label=label,gestures=gestures,
                video_sha256=file_sha256(video),gesture_sha256=file_sha256(label))


def debug_tab(port, timeout=2):
    """Chrome's blank tab, or None while Chrome is still too busy to answer."""
    try:
        with urlopen(f'http://127.0.0.1:{port}/json/list',timeout=timeout) as listing:
            return next((t for t in json.load(listing) if t['url']=='about:blank'),None)
    except OSError:  # includes a timed-out or refused request
        return None


def eventually(read, timeout=10):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        value = read()
        if value:
            return value
        time.sleep(.025)
    raise AssertionError(f'timed out waiting for {read!r}')


class ChromePage:
    def __init__(self, sock):
        self.socket = sock
        self.sequence = 0

    def call(self, method, **params):
        self.sequence += 1
        self.socket.send(json.dumps(dict(id=self.sequence,method=method,params=params)))
        while True:
            response = json.loads(self.socket.recv())
            if response.get('id') == self.sequence:
                assert 'error' not in response,response
                return response['result']

    def evaluate(self, expression):
        result = self.call('Runtime.evaluate',expression=expression,returnByValue=True)
        assert 'exceptionDetails' not in result,result
        return result['result'].get('value')

    def key(self, code):
        key, number = {'Space':(' ',32), 'ArrowRight':('ArrowRight',39)}[code]
        for event in ('rawKeyDown','keyUp'):
            self.call('Input.dispatchKeyEvent',type=event,key=key,code=code,
                      windowsVirtualKeyCode=number,nativeVirtualKeyCode=number)

    def background_sample(self):
        clip = self.evaluate("""(()=>{const r=document.querySelector('#picture').getBoundingClientRect();
            return {x:r.x+.18*r.width,y:r.y+.22*r.height,width:8,height:8,scale:1};})()""")
        data = self.call('Page.captureScreenshot',format='png',clip=clip,fromSurface=True)['data']
        rgb = np.array(Image.open(BytesIO(base64.b64decode(data))).convert('RGB'))
        return np.median(rgb, axis=(0,1))

    def displayed_frame(self):
        rgb = self.background_sample()
        error = np.abs(PALETTE-rgb).max(axis=1)
        assert error.min()<10, f'No source frame matches the displayed color: {rgb}'
        return int(error.argmin())


@contextmanager
def isolated_review(tmp_path, gestures=None):
    websocket = pytest.importorskip('websocket')
    chrome = next((p for p in (shutil.which('google-chrome'),shutil.which('chromium'),
                   '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome') if p and Path(p).is_file()),None)
    ffmpeg = shutil.which('ffmpeg')
    if not chrome or not ffmpeg or not shutil.which('ffprobe'):
        pytest.skip('Chrome, ffmpeg and ffprobe required for native playback regression')
    source = moving_source(tmp_path, ffmpeg, gestures)
    with ExitStack() as stack:
        http = stack.enter_context(server(Review([source],tmp_path/'review'),0))
        thread = threading.Thread(target=http.serve_forever,daemon=True)
        thread.start()
        stack.callback(thread.join,5)
        stack.callback(http.shutdown)
        address = f'http://127.0.0.1:{http.server_port}/'
        profile = tmp_path/'chrome'
        process = stack.enter_context(subprocess.Popen([chrome,'--headless=new','--no-first-run',
            '--disable-background-networking','--disable-extensions','--no-default-browser-check',
            '--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL))
        stack.callback(process.terminate)
        port_file = profile/'DevToolsActivePort'
        def debug_port():
            if process.poll() is not None:
                pytest.fail(f'Chrome exited during startup: {process.returncode}')
            lines = port_file.read_text().splitlines() if port_file.is_file() else []
            return lines[0] if lines else None
        port = eventually(debug_port, timeout=60)  # Chrome can start slowly on a busy CI machine
        tab = eventually(lambda: debug_tab(port), timeout=60)
        sock = websocket.create_connection(tab['webSocketDebuggerUrl'],suppress_origin=True,timeout=30)
        stack.callback(sock.close)
        page = ChromePage(sock)
        page.call('Emulation.setDeviceMetricsOverride',width=1000,height=900,deviceScaleFactor=1,mobile=False)
        # Install before page scripts run. A broken native video surface must
        # never turn the reviewer black or prevent keyboard playback.
        page.call('Page.addScriptToEvaluateOnNewDocument',source="""
            HTMLMediaElement.prototype.play = function() {
                return Promise.reject(new DOMException('Synthetic decoder failure','NotSupportedError'));
            };
        """)
        yield page, address


def test_a_slow_first_answer_from_chrome_is_asked_again():
    requests = []

    class SlowStart(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if len(requests) == 1:
                time.sleep(.5)  # longer than the client waits
                return
            body = json.dumps([dict(url='about:blank', id='tab')]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), SlowStart) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        assert debug_tab(http.server_port, timeout=.1) is None
        assert eventually(lambda: debug_tab(http.server_port), timeout=5)['id'] == 'tab'
        http.shutdown()


def test_space_pauses_and_resumes_visible_native_frame(tmp_path):
    with isolated_review(tmp_path) as (page, address):
        page.call('Page.navigate',url=address+'?queue=kickflip&source=moving&gesture=1')
        js = page.evaluate
        def index():
            return int(js("document.querySelector('#time').value"))
        def button():
            return js("document.querySelector('#play').textContent")
        def track_display_changes():
            js("""(() => {
                window.stampedFrames=[];
                window.frameObserver?.disconnect();
                window.frameObserver=new MutationObserver(() => {
                    const index=Number(document.querySelector('#time').value);
                    if (window.stampedFrames.at(-1)!==index) window.stampedFrames.push(index);
                });
                window.frameObserver.observe(document.querySelector('#stamp'),{childList:true,subtree:true});
            })()""")
        def assert_resume_from(frame):
            observed = eventually(lambda: js('window.stampedFrames.length && [...window.stampedFrames]'))
            assert frame <= observed[0] <= frame+5, (frame,observed)
        eventually(lambda: js("document.querySelector('#time')?.disabled===false && Boolean(document.querySelector('#screen'))"))
        try:
            eventually(lambda: js("document.querySelector('#screen').naturalWidth>0 && !document.querySelector('#screen').hidden"))
        except AssertionError:
            pytest.fail(js("[document.querySelector('#mediaStatus').textContent,document.querySelector('#message').textContent,document.querySelector('#stamp').textContent].join(' / ')"))
        assert button()=='Play'
        before = page.displayed_frame()
        assert before==index()

        # Both body and timeline focus receive real keyboard events. Pause must
        # preserve the visible source frame and the displayed native timestamp.
        for timeline_focus in (False,True):
            if timeline_focus:
                js("document.querySelector('#time').focus()")
                assert js("document.activeElement.id")=='time'
            before = page.displayed_frame()
            track_display_changes()
            page.key('Space')
            eventually(lambda: button()=='Pause')
            eventually(lambda: index()>=before+6)
            moving = page.displayed_frame()
            assert moving>before and button()=='Pause'
            assert_resume_from(before)
            page.key('Space')
            eventually(lambda: button()=='Play')
            frame = page.displayed_frame()
            assert moving <= frame == index()
            stamp = js("document.querySelector('#stamp').textContent")
            assert f'{frame/FPS:.3f} s' in stamp
            time.sleep(.15)
            assert page.displayed_frame()==frame==index()
            assert js("document.querySelector('#stamp').textContent")==stamp

        js('document.activeElement.blur()')
        before = index()
        page.key('ArrowRight')
        eventually(lambda: index()==before+1)
        eventually(lambda: page.displayed_frame()==before+1)
        assert button()=='Play'
        track_display_changes()
        page.key('Space')
        eventually(lambda: button()=='Pause')
        eventually(lambda: page.displayed_frame() > before+1)
        assert_resume_from(before+1)


def test_gesture_loop_isolates_selected_path_and_retains_assignment_identity(tmp_path):
    def gesture(start, end, start_x):
        return dict(onset_s=start, release_s=end, times_ms=[0, (end-start)*1000],
                    points=[[start_x, .4], [start_x, .6]])

    gestures = [gesture(.89, .97, .12), gesture(1.078, 1.204, .35),
                gesture(1.081, 1.190, .72), gesture(1.209, 1.298, .52),
                gesture(1.328, 1.331, .65)]
    # The visible trail in the movie starts 75 ms before the fitted contact.
    gestures[1]['review_visible'] = dict(onset_s=1.003, release_s=1.129)
    with isolated_review(tmp_path, gestures) as (page, address):
        js = page.evaluate

        def frame():
            return int(js("document.querySelector('#time').value"))

        def ready():
            return js("document.querySelector('#screen')?.naturalWidth>0 && !document.querySelector('#screen').hidden")

        page.call('Page.navigate', url=address+'?queue=kickflip&source=moving&gesture=2')
        eventually(ready)
        # Native frame 60 predates the checked interval by 3 ms. A second fitted
        # path becomes active mid-loop and must not be overlaid on this target.
        assert frame() == page.displayed_frame() == 61
        # The highlighted position follows the verified phase on this frame.
        phase = (61/FPS - 1.003) / (1.129 - 1.003)
        marker_y = js("Number(document.querySelector('#overlay ellipse').getAttribute('cy'))")
        assert marker_y == pytest.approx(400 + 200*phase, abs=.01)
        js("""window.rendered = [];
            new MutationObserver(() => {
                const paths = [...document.querySelectorAll('#overlay polyline')];
                window.rendered.push({
                    frame: +document.querySelector('#time').value,
                    paths: paths.map(p => p.points.getItem(0).x)
                });
            }).observe(document.querySelector('#stamp'),{childList:true,subtree:true})""")
        page.key('Space')
        eventually(lambda: js("rendered.some((sample, i) => i && sample.frame < rendered[i-1].frame)"))
        page.key('Space')
        observed = js("rendered")
        assert len({row['frame'] for row in observed}) >= 2
        assert all(61 <= row['frame'] <= 67 for row in observed), observed
        assert all(set(row['paths']) == {350} for row in observed), observed

        # Scrubbing to a neighboring gesture remains inside this selection.
        js("const slider = document.querySelector('#time'); slider.value=100; slider.dispatchEvent(new Event('input'))")
        eventually(lambda: page.displayed_frame() == 67)
        page.key('ArrowRight')
        assert frame() == page.displayed_frame() == 67

        js("document.querySelector('#fullPlay').click()")
        eventually(lambda: frame() < 61)
        js("document.querySelector('#loopPlay').click()")
        eventually(lambda: 61 <= frame() <= 67)
        js("document.querySelector('#roleMiddle').click()")
        saved = tmp_path/'review'/'role-assignments.json'
        eventually(saved.is_file)
        record, = json.loads(saved.read_text())['recordings']
        assert [row['role'] for row in record['gestures']] == [None, 'middle', None, None, None]

        # An isolated proposal still plays its native footage at the fitted
        # times. The reviewer can also explicitly choose to see only its path.
        page.call('Page.navigate', url=address+'?queue=kickflip&source=moving&gesture=4')
        eventually(ready)
        assert frame() == page.displayed_frame() == 73
        page.key('ArrowRight')
        eventually(lambda: page.displayed_frame() == 74)
        js("document.querySelector('#pathOnly').click()")
        eventually(lambda: 'path' in js("document.querySelector('#stamp').innerText").lower())
        if js("document.querySelector('#play').textContent") == 'Pause':
            page.key('Space')
        backdrop = page.background_sample()
        js("const track = document.querySelector('#time'); track.value=76; track.dispatchEvent(new Event('input'))")
        eventually(lambda: frame() == 76)
        assert np.array_equal(backdrop, page.background_sample())

        # A second, overlapping proposal has no checked native interval. Its
        # moving marker uses a single backdrop so the neighbor cannot intrude.
        page.call('Page.navigate', url=address+'?queue=kickflip&source=moving&gesture=3')
        eventually(ready)
        assert frame() == 65
        backdrop = page.background_sample()
        overlay = js("document.querySelector('#overlay').innerHTML")
        page.key('ArrowRight')
        eventually(lambda: frame() == 66)
        assert js("document.querySelector('#overlay').innerHTML") != overlay
        assert np.array_equal(backdrop, page.background_sample())

        # The last gesture falls between frames 79 and 80, nearer frame 80.
        page.call('Page.navigate', url=address+'?queue=kickflip&source=moving&gesture=5')
        eventually(ready)
        assert frame() == 80
        assert 'between recorded frames' in js("document.querySelector('#mediaStatus').innerText").lower()
