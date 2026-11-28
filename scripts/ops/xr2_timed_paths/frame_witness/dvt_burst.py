"""Read raw screen images between two Mach samples on the same paired XR2."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time


def mach(raw):
    if not isinstance(raw, (dict,list,tuple)) or len(raw)<3:
        raise ValueError('unknown device Mach response')
    ticks,n,d = (raw[i] for i in range(3))
    if any(type(v) is not int or v<=0 for v in (ticks,n,d)):
        raise ValueError('unexpected device Mach ticks or timebase')
    return dict(ticks=ticks,numer=n,denom=d,seconds=ticks*n/d/1e9)


async def sample(args):
    from pymobiledevice3.remote.remote_service_discovery import RemoteServiceDiscoveryService
    from pymobiledevice3.services.dvt.instruments.device_info import DeviceInfo
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider
    from pymobiledevice3.services.dvt.instruments.screenshot import Screenshot
    async with RemoteServiceDiscoveryService((args.rsd[0],int(args.rsd[1]))) as rsd:
        if rsd.udid.casefold()!=args.device_id_file.read_text().strip().casefold():
            raise ValueError('DVT device differs from registered XR2')
        async with DvtProvider(rsd) as dvt, DeviceInfo(dvt) as device, Screenshot(dvt) as screen:
            # Keeping one pair of channels open avoids setup and file/encoding inside the burst.
            lo = mach(await device.mach_time_info())
            images = []
            since = time.monotonic()
            for _ in range(args.count):
                data = await screen.get_screenshot()
                hi = mach(await device.mach_time_info())
                if ((lo['numer'],lo['denom']) != (hi['numer'],hi['denom'])
                        or hi['ticks'] <= lo['ticks'] or not isinstance(data,bytes) or not data):
                    raise ValueError('unknown screenshot payload or discontinuous device clock')
                images.append((lo,hi,data))
                lo = hi
                if time.monotonic()-since > 2:
                    break
    return images


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rsd',nargs=2,required=True)
    p.add_argument('--device-id-file',type=Path,required=True)
    p.add_argument('--count',type=int,choices=range(1,9),default=8)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(exist_ok=False)
    async def run():
        return await asyncio.wait_for(sample(args),12)
    rows=[]
    for i,(lo,hi,data) in enumerate(asyncio.run(run())):
        # The device service determines the actual image format; retain all original bytes.
        path=args.out/f'{i:02d}.image'
        path.write_bytes(data)
        rows.append(dict(path=path.name,sha256=hashlib.sha256(data).hexdigest(),before=lo,after=hi))
    print(json.dumps(rows))


if __name__=='__main__':
    main()
