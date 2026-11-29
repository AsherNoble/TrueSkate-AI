"""Encode a finite 60 Hz numbered PiP marker video with a synthesized silent audio track."""
import subprocess


FPS=60
FRAMES=3600


def frame(code):
    """160x64 RGB24 using the same guard columns and complementary rows as the Metal marker."""
    if not 1<=code<=FRAMES:
        raise ValueError('invalid finite marker ID')
    dark=bytes([16]*3)*8
    white=bytes([248]*3)*8
    black=bytes([8]*3)*8
    magenta=bytes([255,0,255])*8
    cyan=bytes([0,255,255])*8
    def band(inverted):
        bits=[white if bool(code&(1<<i))!=inverted else black for i in range(16)]
        return (dark+magenta+b''.join(bits)+cyan+dark)*16
    borders=dark*20*16
    return borders+band(False)+band(True)+borders


def encode(path, frames=FRAMES):
    if not 1<=frames<=FRAMES:
        raise ValueError('invalid bounded clip duration')
    command=['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-pixel_format','rgb24',
             '-video_size','160x64','-framerate',str(FPS),'-i','pipe:0','-f','lavfi','-i',
             'anullsrc=r=48000:cl=mono','-map','0:v:0','-map','1:a:0','-vf','scale=320:128:flags=neighbor',
             '-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','12','-bf','0',
             '-c:a','aac','-b:a','32k','-t',str(frames/FPS),'-movflags','+faststart',str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        for code in range(1,frames+1):
            process.stdin.write(frame(code))
        process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError('failed to encode the bounded PiP test asset')
