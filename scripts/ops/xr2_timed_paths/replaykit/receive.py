"""Receive a single bounded ReplayKit session from the registered phone on the rig LAN."""
import argparse
import hmac
import json
import os
from pathlib import Path
import plistlib
import socket
import time
import uuid


def operator_wait_seconds(value):
    seconds = int(value)
    if not 1 <= seconds <= 1800:
        raise argparse.ArgumentTypeError('wait for broadcast consent must be 1 to 1800 seconds')
    return seconds


def receive(config, phone_ip, out, *, wait_seconds=90):
    stream = None
    deadline = time.monotonic() + wait_seconds
    count = 0
    out.mkdir(parents=True,exist_ok=False)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock, (out/'samples.jsonl').open('x') as log:
        sock.bind((config['receiver'],config['port']))
        while (remaining:=deadline-time.monotonic())>0 and count<5000:
            sock.settimeout(remaining)
            try:
                packet, peer = sock.recvfrom(2048)
            except TimeoutError:
                break
            if peer[0]!=phone_ip or len(packet)>=1472:
                continue
            try:
                msg=json.loads(packet)
                if not isinstance(msg,dict) or not isinstance(msg.get('key'),str):
                    continue
                if not hmac.compare_digest(msg.pop('key'),config['key']):
                    continue
                uid=str(uuid.UUID(msg['stream']))
            except (KeyError,ValueError,TypeError,AttributeError):
                continue
            if stream is None:
                if (msg.get('kind')!='start' or msg.get('sequence')!=0
                        or msg.get('schema')!='xr2-replaykit-pts-v1'):
                    continue
                stream=uid
                deadline=time.monotonic()+65
            elif msg.get('kind')=='start':
                continue
            if uid!=stream:
                continue
            log.write(json.dumps(msg,allow_nan=False)+'\n')
            log.flush()
            count+=1
            if msg.get('kind')=='end':
                return dict(complete=True,packets=count)
    return dict(complete=False,packets=count)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--phone-ip',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--wait-seconds',type=operator_wait_seconds,default=90,help='wait for the operator to start one broadcast')
    a=p.parse_args()
    os.umask(0o077)
    result=receive(plistlib.loads(a.config.read_bytes()),a.phone_ip,a.out,wait_seconds=a.wait_seconds)
    print(json.dumps(result))
    raise SystemExit(0 if result['complete'] else 1)
